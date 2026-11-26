"""CUDA NEB capture, transaction and real union-builder tests (no ML weights)."""
import unittest
from unittest.mock import patch

import numpy as np
import torch
from ase import Atoms

from fastmd.accuracy.neb import replay_trace
from fastmd.execution.neb import BandFIRE
from fastmd.execution.neb_runner import NEBGraphRunner
from fastmd.execution.replica_batch import union_builder, union_demand, union_capacity
from fastmd.execution.whole_step_cuda_graph import FixedCapacityOverflow
from fastmd import NEBOptimizer, InferenceConfig, CapacityConfig
from tests.pair_potential_adapter import UnionPairAdapter, SmoothPairPotential


def band():
    images = []
    for t in np.linspace(0, 1, 7):
        q = [[1., 1., 1.], [2. + .5*t, 1. + .15*np.sin(t*np.pi), 1.],
             [1.4, 2.3, 1.2], [2.4, 2.4, 1.4]]
        images.append(Atoms('Li4', positions=q, cell=[[7, 0, 0], [2, 7, 0], [-1, 1, 7]], pbc=True))
    return images


def adapter():
    return UnionPairAdapter(SmoothPairPotential(cutoff=3., strength=1.).cuda())


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
class NEBGPUTest(unittest.TestCase):
    def test_convergence_inside_five_step_window(self):
        images = band()
        s = BandFIRE(np.stack([a.positions for a in images]), images[0].cell, fmax=1e-12, steps=20, device='cuda')
        def evaluate():
            f = torch.ones_like(s.data['q']) * (s.data['steps'] < 3)
            s.step_post_force(f, torch.zeros_like(s.data['energy']))
        evaluate(); initial = s.snapshot()
        def body():
            for _ in range(5): s.step_pre_force(); evaluate()
        stream = torch.cuda.Stream(); stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream): body()
        torch.cuda.current_stream().wait_stream(stream); s.load_snapshot(initial)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph): body()
        s.load_snapshot(initial); graph.replay()
        self.assertEqual(int(s.data['steps']), 3)
        self.assertEqual(int(s.data['phase']), 1)
        final = s.record(); graph.replay()
        for key in final: np.testing.assert_array_equal(final[key], s.record()[key])

    def test_failed_capture_restores_initialized_state(self):
        images, model = band(), adapter()
        s = BandFIRE(np.stack([a.positions for a in images]), images[0].cell, fmax=1e-12, steps=20, device='cuda')
        geometry = dict(replicas=7, cell=torch.tensor(images[0].cell.array, device='cuda'),
                        atomic_numbers=torch.tensor(images[0].numbers, dtype=torch.int32, device='cuda'),
                        pbc=torch.ones(3, dtype=torch.bool, device='cuda'), candidate_skin=2., device='cuda')
        count, _ = union_demand(model, s.positions, **geometry)
        builder = union_builder(model, u_capacity=union_capacity(count), **geometry)
        initialized = []
        class Failed(NEBGraphRunner):
            def _capture(self):
                initialized.append(s.record())
                super()._capture()
            def _window_body(self, record=False):
                super()._window_body(record)
                raise RuntimeError('injected warmup failure')
        with self.assertRaisesRegex(RuntimeError, 'injected warmup failure'):
            Failed(model=model, builder=builder, integrator=s, positions=s.positions, momenta=s.momenta)
        for key in initialized[0]: np.testing.assert_array_equal(initialized[0][key], s.record()[key])

    def test_analytic_capture_windows_and_terminal(self):
        images = band()
        q = np.stack([a.positions for a in images])
        def evaluate(s):
            x = s.data['q']
            energy = ((x[..., 0]**2 - 1)**2 + x[..., 1]**2 + .5*x[..., 2]**2).sum(1)
            force = torch.stack((-4*x[..., 0]*(x[..., 0]**2-1), -2*x[..., 1], -x[..., 2]), -1)
            s.step_post_force(force, energy)
        outputs = []
        for window in (1, 5):
            s = BandFIRE(q, images[0].cell, fmax=1e-12, steps=13, device='cuda')
            evaluate(s)
            initial = s.snapshot()
            def body():
                s.backup()
                for _ in range(window): s.step_pre_force(); evaluate(s)
            stream = torch.cuda.Stream(); stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream): body()
            torch.cuda.current_stream().wait_stream(stream); s.load_snapshot(initial)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph): body()
            s.load_snapshot(initial)
            for name, value in initial[0].items(): torch.testing.assert_close(s.data[name], value, rtol=0, atol=0)
            trace = [s.record()]
            for _ in range((13 + window - 1)//window):
                graph.replay()
                if window == 1: trace.append(s.record())
            if window == 1: replay_trace(images, trace, fmax=1e-12, steps=13)
            output = s.record(); self.assertEqual(int(output['steps']), 13)
            graph.replay()
            for name, value in output.items(): np.testing.assert_array_equal(s.record()[name], value)
            outputs.append(output)
        for key in outputs[0]: np.testing.assert_allclose(outputs[0][key], outputs[1][key], atol=1e-10, rtol=1e-9)

    def test_union_eager_capture_replay_and_growth(self):
        images = band()
        answers = []
        for execution, window in [('eager', 1), ('whole_step', 1), ('whole_step', 5)]:
            with NEBOptimizer(adapter(), config=InferenceConfig(execution=execution, optimization_profile='generic',
                              capacity=CapacityConfig(candidate_skin=.02)), steps_per_launch=window) as opt:
                result = opt.run(images, fmax=1e-12, steps=13, record=window == 1)
            if window == 1: replay_trace(images, result.trajectory, fmax=1e-12, steps=13)
            self.assertEqual(result.steps, 13)
            self.assertEqual(result.status, 'max_steps')
            answers.append(result)
        for result in answers[1:]:
            np.testing.assert_allclose(np.stack([a.positions for a in result.images]),
                                       np.stack([a.positions for a in answers[0].images]), atol=1e-8, rtol=1e-8)
        # Deliberately under-size initial capacity. A complete fresh band is
        # retained across construction failure; capacity is grown, not split.
        with patch('fastmd.interfaces.neb.union_capacity', return_value=1):
            with NEBOptimizer(adapter(), config=InferenceConfig(execution='eager', optimization_profile='generic')) as opt:
                result = opt.run(images, steps=0)
        self.assertGreater(result.stats['capacity_growths'], 0)
        self.assertEqual(result.steps, 0)

    def test_window_overflow_restores_whole_band_before_replay(self):
        images, model = band(), adapter()
        s = BandFIRE(np.stack([a.positions for a in images]), images[0].cell, fmax=1e-12, steps=20, device='cuda')
        geometry = dict(replicas=7, cell=torch.tensor(images[0].cell.array, device='cuda'),
                        atomic_numbers=torch.tensor(images[0].numbers, dtype=torch.int32, device='cuda'),
                        pbc=torch.ones(3, dtype=torch.bool, device='cuda'), candidate_skin=2., device='cuda')
        count, _ = union_demand(model, s.positions, **geometry)
        builder = union_builder(model, u_capacity=union_capacity(count), **geometry)
        inject = torch.zeros((), dtype=torch.bool, device='cuda')
        class Injected(NEBGraphRunner):
            def _window_body(self, record=False):
                super()._window_body(record)
                self.window_capacity_overflow.logical_or_(inject)
                self.window_overflow.logical_or_(inject)
                self._window_record[0].copy_(self.window_overflow[0].double())
        runner = Injected(model=model, builder=builder, integrator=s, positions=s.positions, momenta=s.momenta,
                          steps_per_launch=5)
        before = s.record()
        inject.fill_(True)
        with self.assertRaises(FixedCapacityOverflow): runner.replay()
        for key, value in before.items(): np.testing.assert_array_equal(s.record()[key], value)
        inject.zero_(); runner.replay()
        self.assertEqual(int(s.data['steps']), 5)


if __name__ == '__main__': unittest.main()
