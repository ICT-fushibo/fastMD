"""Capture-safe, FP64 improved-tangent NEB and one FIRE state for a whole band.

This module contains no model evaluation. Its inputs are extensive energies (eV)
and Cartesian physical forces (eV/Angstrom), making independent replay possible.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import math

import numpy as np
import torch
from ase.geometry import minkowski_reduce

from .gpu_integrator import StatefulIntegrator


@dataclass(frozen=True)
class BandFIREParameters:
    dt: float = 0.1
    maxstep: float = 0.2
    dtmax: float = 1.0
    Nmin: int = 5
    finc: float = 1.1
    fdec: float = 0.5
    astart: float = 0.1
    fa: float = 0.99
    a: float = 0.1

    def __post_init__(self):
        for name in ('dt', 'maxstep', 'dtmax', 'finc', 'fdec', 'astart', 'fa', 'a'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be positive and finite')
        if not isinstance(self.Nmin, int) or self.Nmin < 0:
            raise ValueError('Nmin must be a nonnegative integer')


class BandMIC:
    """ASE general_find_mic on a fixed, fully periodic cell; reduction is setup only."""

    def __init__(self, cell, device='cpu'):
        reduced, _ = minkowski_reduce(np.asarray(cell, dtype=float), pbc=True)
        self.cell = torch.as_tensor(np.asarray(reduced), dtype=torch.float64, device=device)
        self.inverse = torch.linalg.inv(self.cell)
        shifts = [(0, 0, 0)] + list(product((-1, 0, 1), repeat=3))
        self.shifts = torch.tensor(shifts, dtype=torch.float64, device=device) @ self.cell

    def __call__(self, vectors):
        shape = vectors.shape
        frac = vectors.reshape(-1, 3) @ self.inverse
        wrapped = (frac - torch.floor(frac)) @ self.cell
        candidates = wrapped[None] + self.shifts[:, None]
        index = candidates.square().sum(-1).argmin(0)
        return candidates.gather(0, index[None, :, None].expand(1, -1, 3))[0].reshape(shape)


def project_neb(positions, energies, forces, mic, *, k=0.1, climb=True):
    """Return (internal NEB forces, normalized tangents, highest internal index).

    Equal highest energies choose the largest internal image index. Zero tangents
    stay zero, matching ASE 3.29's improved-tangent normalization.
    """
    delta = mic(positions[1:] - positions[:-1])
    before, after = delta[:-1], delta[1:]
    left, center, right = energies[:-2], energies[1:-1], energies[2:]
    up = (right > center) & (center > left)
    down = (right < center) & (center < left)
    d1, d2 = (right - center).abs(), (left - center).abs()
    hi, lo = torch.maximum(d1, d2), torch.minimum(d1, d2)
    w1 = torch.where(right > left, hi, lo)[:, None, None]
    w2 = torch.where(right > left, lo, hi)[:, None, None]
    tangent = torch.where(up[:, None, None], after,
                          torch.where(down[:, None, None], before, after * w1 + before * w2))
    norm = tangent.square().sum((1, 2)).sqrt()
    tangent = tangent / torch.where(norm > 0, norm, torch.ones_like(norm))[:, None, None]
    parallel = (forces[1:-1] * tangent).sum((1, 2))[:, None, None]
    lengths = delta.square().sum((1, 2)).sqrt()
    projected = forces[1:-1] - parallel * tangent + k * (lengths[1:] - lengths[:-1])[:, None, None] * tangent
    imax = energies.shape[0] - 2 - torch.flip(energies[1:-1], (0,)).argmax()
    if climb:
        mask = torch.arange(1, energies.shape[0] - 1, device=energies.device) == imax
        projected = torch.where(mask[:, None, None], forces[1:-1] - 2 * parallel * tangent, projected)
    return projected, tangent, imax


class BandFIRE(StatefulIntegrator):
    """One coupled optimizer, not independent optimizers for the images.

    Tensor state and backups include the cached physical and NEB forces. Every
    step after convergence/failure/step limit is a no-op, even within a graph.
    phase: 0 active, 1 converged, 2 step limit, 3 non-finite state.
    """

    def __init__(self, positions, cell, *, fmax, steps, k=0.1, climb=True,
                 parameters=None, device='cpu'):
        self.device = torch.device(device)
        q = torch.as_tensor(positions, dtype=torch.float64, device=self.device).clone()
        self.replicas, self.n_atoms, _ = q.shape
        self.mic = BandMIC(cell, device)
        self.parameters = parameters or BandFIREParameters()
        self.k, self.climb, self.threshold, self.limit = float(k), bool(climb), float(fmax), int(steps)
        scalar = lambda x: torch.tensor(float(x), dtype=torch.float64, device=self.device)
        self.data = dict(q=q, v=torch.zeros_like(q), f=torch.zeros_like(q),
                         energy=torch.zeros(self.replicas, dtype=torch.float64, device=self.device),
                         g=torch.zeros_like(q[1:-1]), tangent=torch.zeros_like(q[1:-1]),
                         dt=scalar(self.parameters.dt), a=scalar(self.parameters.a), npos=scalar(0),
                         steps=scalar(0), fresh=scalar(1), initialized=scalar(0), moved=scalar(0),
                         phase=scalar(0), fmax=scalar(float('inf')), imax=scalar(1))
        self.saved = {name: torch.empty_like(value) for name, value in self.data.items()}
        self.backup()

    @property
    def positions(self): return self.data['q'].reshape(-1, 3)
    @property
    def momenta(self): return self.data['v'].reshape(-1, 3)
    @property
    def forces(self): return self.data['f'].reshape(-1, 3)
    @property
    def potential_energy(self): return self.data['energy']

    @torch.no_grad()
    def set_forces(self, forces, energy=None):
        if energy is not None:
            self.step_post_force(forces, energy)

    @torch.no_grad()
    def step_pre_force(self):
        s, p = self.data, self.parameters
        active = s['phase'] == 0
        v, g = s['v'][1:-1], s['g']
        fresh = s['fresh'] != 0
        positive = (v * g).sum() > 0
        grow = positive & (s['npos'] > p.Nmin)
        dt = torch.where(fresh, s['dt'], torch.where(positive,
                         torch.where(grow, torch.clamp(s['dt'] * p.finc, max=p.dtmax), s['dt']), s['dt'] * p.fdec))
        a = torch.where(fresh, s['a'], torch.where(positive,
                        torch.where(grow, s['a'] * p.fa, s['a']), torch.full_like(s['a'], p.astart)))
        # ASE mixes with the OLD a, then updates a for the next step.
        mixed = (1 - s['a']) * v + s['a'] * g * (v.square().sum() / g.square().sum().clamp_min(1e-300)).sqrt()
        next_v = torch.where(fresh, v, torch.where(positive, mixed, torch.zeros_like(v))) + dt * g
        dr = dt * next_v
        dr = dr * torch.clamp(p.maxstep / dr.square().sum().sqrt().clamp_min(1e-300), max=1.0)
        s['q'][1:-1].add_(torch.where(active, dr, torch.zeros_like(dr)))
        v.copy_(torch.where(active, next_v, v))
        s['dt'].copy_(torch.where(active, dt, s['dt']))
        s['a'].copy_(torch.where(active, a, s['a']))
        npos = torch.where(fresh, s['npos'], torch.where(positive, s['npos'] + 1, torch.zeros_like(s['npos'])))
        s['npos'].copy_(torch.where(active, npos, s['npos']))
        s['fresh'].copy_(torch.where(active, torch.zeros_like(s['fresh']), s['fresh']))
        s['steps'].add_(active.to(torch.float64))
        s['moved'].copy_(active.to(torch.float64))
        return self.positions

    @torch.no_grad()
    def step_post_force(self, forces, energy=None, **kwargs):
        s = self.data
        evaluate = (s['initialized'] == 0) | (s['moved'] != 0)
        f = forces.to(torch.float64).reshape_as(s['f'])
        e = energy.to(torch.float64).reshape_as(s['energy'])
        g, tangent, imax = project_neb(s['q'], e, f, self.mic, k=self.k, climb=self.climb)
        finite = torch.isfinite(s['q']).all() & torch.isfinite(f).all() & torch.isfinite(e).all() & torch.isfinite(g).all()
        fmax = g.square().sum(-1).max().sqrt()
        phase = torch.where(~finite, 3., torch.where(fmax < self.threshold, 1.,
                            torch.where(s['steps'] >= self.limit, 2., 0.)))
        for name, value in dict(f=f, energy=e, g=g, tangent=tangent, imax=imax,
                                fmax=torch.where(finite, fmax, torch.full_like(fmax, float('inf'))), phase=phase).items():
            s[name].copy_(torch.where(evaluate, value, s[name]))
        s['initialized'].fill_(1)
        s['moved'].zero_()

    @torch.no_grad()
    def backup(self):
        for name in self.data: self.saved[name].copy_(self.data[name])

    @torch.no_grad()
    def restore(self, target=None):
        if target is not None:
            raise ValueError('NEB does not pipeline overlapping windows')
        for name in self.data: self.data[name].copy_(self.saved[name])

    def snapshot(self):
        return ({name: value.clone() for name, value in self.data.items()},
                {name: value.clone() for name, value in self.saved.items()})

    @torch.no_grad()
    def load_snapshot(self, snapshot):
        for dst, src in zip((self.data, self.saved), snapshot):
            for name in dst: dst[name].copy_(src[name])

    def record(self):
        return {name: value.detach().cpu().numpy().copy() for name, value in self.data.items()}
