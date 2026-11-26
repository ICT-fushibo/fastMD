"""Model-independent ASE replay of an accepted NEB trace (validation only)."""
from dataclasses import asdict
from unittest.mock import patch

import numpy as np
from ase.calculators.singlepoint import SinglePointCalculator
from ase.mep import NEB
from ase.mep.neb import NEBState
from ase.optimize import FIRE

from fastmd.execution.neb import BandFIREParameters


class _LastMaximumState(NEBState):
    @property
    def imax(self):
        e = self.energies[1:-1]
        return len(e) - int(np.argmax(e[::-1]))


def ase_band(images, record, *, k=0.1, climb=True):
    frames = [a.copy() for a in images]
    for i, a in enumerate(frames):
        a.positions[:] = record['q'][i]
        a.calc = SinglePointCalculator(a, energy=float(record['energy'][i]), forces=record['f'][i].copy())
    return NEB(frames, k=k, climb=climb, method='improvedtangent')


def replay_trace(images, trace, *, k=0.1, climb=True, fmax=0.05, steps=250, parameters=None):
    """Check every accepted state and update, without another MLIP evaluation.

    The patch changes only exact energy-tie selection to the documented GPU
    rule; stock ASE computes MIC, tangents, forces and FIRE. Not thread-safe.
    """
    if not trace:
        raise ValueError('a nonempty per-step trace is required')
    params = parameters or BandFIREParameters()
    maxima = dict(neb_force=0., position=0., velocity=0., fire_scalar=0.)
    comparisons = 0
    endpoints = trace[0]['q'][[0, -1]].copy()
    with patch('ase.mep.neb.NEBState', _LastMaximumState):
        for index, frame in enumerate(trace):
            np.testing.assert_array_equal(frame['q'][[0, -1]], endpoints)
            assert int(frame['steps']) == index, ('nonconsecutive trace', index, frame['steps'])
            if not all(np.isfinite(frame[key]).all() for key in ('q', 'f', 'energy')):
                assert int(frame['phase']) == 3
                assert index == len(trace) - 1
                continue
            neb = ase_band(images, frame, k=k, climb=climb)
            force = neb.get_forces().reshape(frame['g'].shape)
            np.testing.assert_allclose(frame['g'], force, atol=1e-8, rtol=1e-8)
            maxima['neb_force'] = max(maxima['neb_force'], float(np.max(np.abs(force - frame['g']))))
            assert int(frame['imax']) == neb.imax
            residual = float(np.linalg.norm(force, axis=-1).max())
            np.testing.assert_allclose(frame['fmax'], residual, atol=1e-8, rtol=1e-8)
            phase = 1 if residual < fmax else 2 if index >= steps else 0
            assert int(frame['phase']) == phase
            if index + 1 == len(trace):
                continue
            assert phase == 0, 'a terminal band must not take another step'
            following = trace[index + 1]
            fire = FIRE(neb, logfile=None, **asdict(params))
            if not bool(frame['fresh']):
                fire.vel = frame['v'][1:-1].reshape(-1).copy()
            fire.dt, fire.a, fire.Nsteps = float(frame['dt']), float(frame['a']), int(frame['npos'])
            fire.step()
            expected = neb.get_positions().reshape(following['q'][1:-1].shape)
            velocity = fire.vel.reshape(following['v'][1:-1].shape)
            np.testing.assert_allclose(following['q'][1:-1], expected, atol=1e-9, rtol=1e-8)
            np.testing.assert_allclose(following['v'][1:-1], velocity, atol=1e-9, rtol=1e-8)
            maxima['position'] = max(maxima['position'], float(np.max(np.abs(expected - following['q'][1:-1]))))
            maxima['velocity'] = max(maxima['velocity'], float(np.max(np.abs(velocity - following['v'][1:-1]))))
            for name, value in [('dt', fire.dt), ('a', fire.a), ('npos', fire.Nsteps)]:
                np.testing.assert_allclose(following[name], value, atol=1e-9, rtol=1e-8)
                maxima['fire_scalar'] = max(maxima['fire_scalar'], abs(float(following[name]) - value))
            assert int(following['npos']) == fire.Nsteps
            comparisons += 1
    return dict(passed=True, frames=len(trace), steps_checked=comparisons, max_absolute_errors=maxima,
                model_recomputed=False, tie_policy='largest_internal_index')
