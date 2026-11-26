"""Single-band, fixed-cell GPU NEB with an independent ASE replay boundary."""
from __future__ import annotations

from dataclasses import dataclass, replace
import gc
import math
import time

import numpy as np
import torch
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator

from fastmd.adapters import load_adapter
from fastmd.adapters.negotiate import check_system_batching
from fastmd.config import InferenceConfig, resolve_config
from fastmd.engine.entry_config import use_adapter, release_adapter
from fastmd.execution.neb import BandFIRE, BandFIREParameters
from fastmd.execution.neb_runner import NEBGraphRunner
from fastmd.execution.replica_batch import union_builder, union_demand, union_capacity, union_triplet_capacity, union_headrooms
from fastmd.execution.whole_step_cuda_graph import FixedCapacityOverflow


def grow_band_capacity(u, t, error, *, line, replicas):
    """Grow each overflowing dimension from measured demand, not both by 2x.

    An extra pair is retained for line-graph padding. A count at capacity is
    grown too, since a fixed builder may require a padding row at that boundary.
    No-progress errors are explicit rather than repeatedly allocating more.
    """
    pairs = (error.edge_count + 1) // 2
    hu, ht = union_headrooms()
    next_u, next_t = u, t
    if pairs >= u:
        next_u = max(u + 1, pairs + int(line), union_capacity(pairs, headroom=hu, line_graph=line))
    if line and error.triplet_count >= t:
        next_t = max(t + 1, error.triplet_count + 1,
                     union_triplet_capacity(error.triplet_count, headroom=ht, replicas=replicas))
    if (next_u, next_t) == (u, t):
        raise RuntimeError('NEB capacity overflow did not report a saturated dimension') from error
    return next_u, next_t


def validate_images(images):
    if len(images) < 3 or not all(isinstance(a, Atoms) for a in images):
        raise ValueError('NEB requires at least three ASE Atoms images including endpoints')
    first = images[0]
    if len(first) == 0 or not np.isfinite(first.cell.array).all() or abs(np.linalg.det(first.cell)) < 1e-12:
        raise ValueError('NEB requires a finite nonsingular cell and nonempty images')
    for a in images:
        if not np.array_equal(a.numbers, first.numbers):
            raise ValueError('images must have identical atom counts and element ordering')
        if not np.array_equal(a.cell.array, first.cell.array) or not a.pbc.all():
            raise ValueError('images must share one fixed fully periodic cell')
        if a.constraints:
            raise ValueError('NEB v1 does not support atomic constraints')
        if not np.isfinite(a.positions).all():
            raise ValueError('image positions must be finite')


@dataclass
class NEBResult:
    images: list[Atoms]
    energies: np.ndarray
    forces: np.ndarray
    neb_forces: np.ndarray
    fmax: float
    steps: int
    status: str
    imax: int
    barrier_forward: float
    barrier_reverse: float
    stats: dict
    trajectory: list[dict] | None = None

    @property
    def converged(self):
        return self.status == 'converged'


class NEBOptimizer:
    """GPU NEB on copies of prepared images (interpolation is an explicit CPU step).

    All images, including fixed endpoints, retain the same inference batch width.
    ``record=True`` stores every accepted step and requires steps_per_launch=1;
    production execution need not transfer optimizer state to the host per step.
    """

    def __init__(self, model='matris_10m_oam', *, model_path=None, device='cuda', config=None,
                 k=0.1, climb=True, method='improvedtangent', fire_kwargs=None,
                 steps_per_launch=1, enable_compile=False):
        if method != 'improvedtangent':
            raise ValueError('NEB v1 supports only improvedtangent')
        if not isinstance(k, (int, float)) or not math.isfinite(k) or k <= 0:
            raise ValueError('k must be a positive finite scalar')
        if not isinstance(steps_per_launch, int) or steps_per_launch < 1:
            raise ValueError('steps_per_launch must be a positive integer')
        self.device = torch.device(device)
        if self.device.type != 'cuda':
            raise ValueError('NEBOptimizer requires a CUDA device')
        config = config or InferenceConfig(execution='whole_step')
        if config.execution in (None, 'auto'):
            config = replace(config, execution='whole_step')
        if config.execution not in ('eager', 'whole_step'):
            raise ValueError('NEB supports eager or whole_step execution')
        if config.matmul_precision not in (None, 'highest') or config.triton_dot_precision not in (None, 'ieee'):
            raise ValueError('NEB uses IEEE FP32 model inference (TF32 disabled)')
        config = replace(config, matmul_precision='highest', triton_dot_precision='ieee')
        self.config = resolve_config(config, default_execution='whole_step')
        self.k, self.climb = float(k), bool(climb)
        self.parameters = BandFIREParameters(**(fire_kwargs or {}))
        self.steps_per_launch = steps_per_launch
        with self.config.scope(), torch.cuda.device(self.device):
            self._adapter = load_adapter(model, model_path=model_path, device=str(self.device),
                                         optimization_profile=self.config.optimization_profile,
                                         enable_compile=enable_compile, enable_checkpoint=self.config.checkpoint_enabled)
            use_adapter(self, model)
            self._source_adapter = self._adapter
            try:
                # Ownership stays with the source adapter; model-specific NEB
                # changes live in a private copy, never in a caller's MD model.
                factory = getattr(self._adapter, 'neb_adapter', None)
                if factory is not None:
                    self._adapter = factory()
                check_system_batching(self._adapter)
            except BaseException:
                release_adapter(self)
                raise
        self.closed = False

    @property
    def adapter(self):
        return self._adapter

    def run(self, images, fmax=0.05, steps=250, *, record=False):
        if self.closed:
            raise RuntimeError('NEBOptimizer is closed')
        validate_images(images)
        if not math.isfinite(fmax) or fmax <= 0 or not isinstance(steps, int) or steps < 0:
            raise ValueError('fmax must be positive and finite; steps must be a nonnegative integer')
        if record and self.steps_per_launch != 1:
            raise ValueError('per-step recording requires steps_per_launch=1')
        with self.config.scope(), torch.cuda.device(self.device):
            return self._run(images, fmax, steps, record)

    def _run(self, images, fmax, steps, record):
        started = time.perf_counter()
        state = BandFIRE(np.stack([a.positions for a in images]), images[0].cell.array,
                         fmax=fmax, steps=steps, k=self.k, climb=self.climb,
                         parameters=self.parameters, device=self.device)
        cell = torch.as_tensor(images[0].cell.array, dtype=torch.float64, device=self.device)
        numbers = torch.as_tensor(images[0].numbers, dtype=torch.int32, device=self.device)
        pbc = torch.ones(3, dtype=torch.bool, device=self.device)
        skin = self.config.capacity.candidate_skin
        geometry = dict(replicas=len(images), cell=cell, atomic_numbers=numbers, pbc=pbc,
                        candidate_skin=skin, device=self.device)
        pairs, triplets = union_demand(self.adapter, state.positions, **geometry)
        line = self.adapter.topology_spec().triplet_cutoff is not None
        u = union_capacity(pairs, line_graph=line)
        t = union_triplet_capacity(triplets, replicas=len(images)) if line else 0
        totals = dict(launches=0, candidate_refreshes=0, fallback_windows=0, recovery_replays=0)
        captures, growths, runner = [], 0, None
        growth_events = []
        trace = [] if record else None
        run_seconds = 0.0

        def collect():
            if runner is not None:
                for key in totals: totals[key] += runner.stats()[key]

        while True:
            if runner is None:
                saved = state.snapshot()
                torch.cuda.synchronize(self.device)
                tic = time.perf_counter()
                try:
                    builder = union_builder(self.adapter, u_capacity=u, t_capacity=t,
                                            n_dummy=self.config.capacity.n_dummy, **geometry)
                    runner = NEBGraphRunner(model=self.adapter, builder=builder, integrator=state,
                                            positions=state.positions, momenta=state.momenta,
                                            eager=self.config.execution == 'eager',
                                            steps_per_launch=self.steps_per_launch, config=self.config,
                                            validate_isolated_atoms=not self.config.handle_isolated_atoms)
                except FixedCapacityOverflow as error:
                    state.load_snapshot(saved)
                    old = (u, t)
                    u, t = grow_band_capacity(u, t, error, line=line, replicas=len(images))
                    growth_events.append(dict(before=old, after=(u, t), edges=error.edge_count, triplets=error.triplet_count))
                    growths += 1
                    if growths > 8: raise RuntimeError('NEB capacity did not stabilize after 8 growths') from error
                    continue
                torch.cuda.synchronize(self.device)
                captures.append(time.perf_counter() - tic)
                if record and not trace: trace.append(state.record())
            if int(state.data['phase'].item()) != 0:
                break
            tic = time.perf_counter()
            try:
                runner.replay()
            except FixedCapacityOverflow as error:
                # Existing runner restores the complete BandFIRE backup first.
                collect()
                runner = None
                del builder
                gc.collect()
                torch.cuda.empty_cache()
                old = (u, t)
                u, t = grow_band_capacity(u, t, error, line=line, replicas=len(images))
                growth_events.append(dict(before=old, after=(u, t), edges=error.edge_count, triplets=error.triplet_count))
                growths += 1
                if growths > 8: raise RuntimeError('NEB capacity did not stabilize after 8 growths') from error
                continue
            torch.cuda.synchronize(self.device)
            run_seconds += time.perf_counter() - tic
            if record: trace.append(state.record())
        collect()
        final = state.record()
        result_images = [a.copy() for a in images]
        for i, a in enumerate(result_images):
            a.positions[:] = final['q'][i]
            a.calc = SinglePointCalculator(a, energy=float(final['energy'][i]), forces=final['f'][i])
        energies = final['energy']
        peak = float(np.max(energies))
        stats = dict(**totals, execution=self.config.execution, capacity_growths=growths, capacity_growth_events=growth_events,
                     setup_seconds=sum(captures), capture_seconds=captures, run_seconds=run_seconds,
                     total_seconds=time.perf_counter() - started, u_capacity=u, t_capacity=t,
                     images=len(images), steps_per_launch=self.steps_per_launch,
                     peak_allocated=torch.cuda.max_memory_allocated(self.device),
                     peak_reserved=torch.cuda.max_memory_reserved(self.device))
        return NEBResult(result_images, energies, final['f'], final['g'], float(final['fmax']),
                         int(final['steps']), ('active', 'converged', 'max_steps', 'failed')[int(final['phase'])],
                         int(final['imax']), peak - float(energies[0]), peak - float(energies[-1]), stats, trace)

    def close(self):
        if not self.closed:
            release_adapter(self)
            self._adapter = None
            self._source_adapter = None
            self.closed = True

    def __enter__(self): return self
    def __exit__(self, *args): self.close()
