"""NEB numerical contracts against independent ASE, without a model or GPU."""
from dataclasses import asdict
import unittest
from unittest.mock import patch

import numpy as np
import torch
from ase import Atoms
from ase.geometry import find_mic
from ase.optimize import FIRE

from fastmd.accuracy.neb import ase_band, replay_trace, _LastMaximumState
from fastmd.execution.neb import BandMIC, BandFIRE, BandFIREParameters, project_neb
from fastmd.interfaces.neb import validate_images


def fixture(images=7):
    rng = np.random.default_rng(104)
    cell = np.array([[7., 0, 0], [5.9, 3.1, 0], [-2.7, 1.4, 5.]])
    q = rng.normal(size=(images, 4, 3)) * .15 + np.arange(images)[:, None, None] * .2
    e = np.array([0., .2, .8, 1.3, .9, .4, -.1]) if images == 7 else rng.normal(size=images)
    f = rng.normal(size=q.shape)
    atoms = [Atoms('Li4', positions=x, cell=cell, pbc=True) for x in q]
    return atoms, dict(q=q, energy=e, f=f)


class NEBAlgorithmTest(unittest.TestCase):
    def test_input_validation(self):
        from ase.constraints import FixAtoms
        atoms, _ = fixture()
        validate_images(atoms)
        for kind in ('count', 'order', 'cell', 'pbc', 'constraint', 'nonfinite'):
            copies = [a.copy() for a in atoms]
            if kind == 'count': del copies[2][-1]
            if kind == 'order': copies[2].numbers[0] = 8
            if kind == 'cell': copies[2].cell[0, 0] += .01
            if kind == 'pbc': copies[2].pbc[2] = False
            if kind == 'constraint': copies[2].set_constraint(FixAtoms(indices=[0]))
            if kind == 'nonfinite': copies[2].positions[0, 0] = np.nan
            with self.subTest(kind=kind), self.assertRaises(ValueError): validate_images(copies)
        with self.assertRaises(ValueError): validate_images(atoms[:2])

    def test_matris_intensive_energy_conversion_keeps_images_separate(self):
        from fastmd.models.matris.adapter import MatRISAdapter
        from fastmd.execution.replica_batch import replica_energy_derivative
        class Model:
            is_intensive = True
            def __call__(self, *args, **kwargs):
                return {'e': torch.tensor([1., 3., 2.]), 'f': [torch.zeros(14, 3)]}
        model = MatRISAdapter(Model())
        energy, force = replica_energy_derivative(model, None, None, replicas=3, replica_atoms=4)
        torch.testing.assert_close(energy, torch.tensor([4., 12., 8.], dtype=torch.float64))
        self.assertEqual(force.shape, (12, 3))

    def test_mic_skew_large_vectors_and_boundary(self):
        atoms, _ = fixture()
        rng = np.random.default_rng(21)
        for cell in (atoms[0].cell.array, np.diag([4., 5., 6.]),
                     np.array([[3., 0, 0], [17., 2., 0], [-9., 7., 1.5]])):
            vectors = np.concatenate((rng.normal(size=(200, 3)) * 30, cell / 2, -cell / 2))
            expected, _ = find_mic(vectors, cell, pbc=True)
            actual = BandMIC(cell)(torch.tensor(vectors)).numpy()
            # Exact half-cell ties may have different equally short vectors.
            np.testing.assert_allclose(actual[:200], expected[:200], atol=1e-11, rtol=1e-11)
            np.testing.assert_allclose(np.linalg.norm(actual, axis=1), np.linalg.norm(expected, axis=1), atol=1e-11)

    def test_projection_branches_and_ties(self):
        atoms, frame = fixture()
        profiles = [frame['energy'], np.arange(7.), -np.arange(7.), np.zeros(7),
                    np.array([10., 1., 2., 2., 1., 2., 9.]), np.array([0., 2., 0., -1., 0., 1., 0.])]
        for climb in (False, True):
            for energies in profiles:
                for duplicate in (False, True):
                    fr = {**frame, 'energy': energies, 'q': frame['q'].copy()}
                    if duplicate: fr['q'][3] = fr['q'][2]
                    neb = ase_band(atoms, fr, climb=climb)
                    with patch('ase.mep.neb.NEBState', _LastMaximumState): expected = neb.get_forces()
                    actual, _, imax = project_neb(torch.tensor(fr['q']), torch.tensor(energies),
                                                  torch.tensor(fr['f']), BandMIC(atoms[0].cell), climb=climb)
                    np.testing.assert_allclose(actual.reshape(-1, 3), expected, atol=1e-9, rtol=1e-9)
                    self.assertEqual(int(imax), neb.imax)

    def test_fire_each_step_and_replay(self):
        atoms, frame = fixture()
        state = BandFIRE(frame['q'], atoms[0].cell, fmax=1e-12, steps=40)
        rng = np.random.default_rng(44)
        trace = []
        for step in range(41):
            # Nonconstant supplied forces test power reset/growth and maxstep.
            forces = frame['f'] * (1 if step < 20 else -1) + rng.normal(size=frame['f'].shape) * .01
            state.step_post_force(torch.tensor(forces), torch.tensor(frame['energy']))
            trace.append(state.record())
            if step < 40: state.step_pre_force()
        report = replay_trace(atoms, trace, fmax=1e-12, steps=40)
        self.assertTrue(report['passed'])
        self.assertEqual(report['steps_checked'], 40)
        self.assertGreater(max(float(f['dt']) for f in trace), .1)
        for before, after in zip(trace, trace[1:]):
            self.assertLessEqual(np.linalg.norm(after['q'] - before['q']), .2 + 1e-12)

    def test_terminal_and_transaction(self):
        atoms, frame = fixture()
        for threshold, steps, nan, phase in [(1e9, 10, False, 1), (1e-12, 0, False, 2), (1e-12, 10, True, 3)]:
            s = BandFIRE(frame['q'], atoms[0].cell, fmax=threshold, steps=steps)
            f = torch.tensor(frame['f'])
            if nan: f[2, 0, 0] = float('nan')
            s.set_forces(f, torch.tensor(frame['energy']))
            self.assertEqual(int(s.data['phase']), phase)
            saved = s.snapshot()
            for _ in range(5):
                s.step_pre_force(); s.step_post_force(f, torch.tensor(frame['energy']))
            for name, value in saved[0].items(): torch.testing.assert_close(s.data[name], value, equal_nan=True)
        s = BandFIRE(frame['q'], atoms[0].cell, fmax=1e-12, steps=40)
        s.set_forces(torch.tensor(frame['f']), torch.tensor(frame['energy']))
        s.backup(); old = s.snapshot(); s.step_pre_force(); s.restore()
        for name, value in old[0].items(): torch.testing.assert_close(s.data[name], value)

    def test_translation_reverse_and_periodic_images(self):
        atoms, fr = fixture()
        cell = atoms[0].cell.array
        def project(q, e, f):
            return project_neb(torch.tensor(q), torch.tensor(e.copy()), torch.tensor(f.copy()), BandMIC(cell))[0].numpy()
        expected = project(fr['q'], fr['energy'], fr['f'])
        shifted = fr['q'] + [9., -12., 17.]
        shifted[2] += 2 * cell[1]
        np.testing.assert_allclose(project(shifted, fr['energy'], fr['f']), expected, atol=1e-10)
        np.testing.assert_allclose(project(fr['q'][::-1].copy(), fr['energy'][::-1], fr['f'][::-1])[::-1], expected, atol=1e-10)


if __name__ == '__main__': unittest.main()
