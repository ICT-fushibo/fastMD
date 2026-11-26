"""Exercise the upstream ORB nearest-neighbor cap inside a NEB image union."""
import numpy as np
from ase.neighborlist import neighbor_list

from fastmd import InferenceConfig, MLIPCalculator, NEBOptimizer
from fastmd.accuracy.neb import replay_trace
from tests.adapters.test_orb_adapter import ORBTestCase, dense_diamond


class ORBNEBNeighbourCapTest(ORBTestCase):
    def test_dense_band_matches_single_images_and_ase_replay(self):
        adapter = self.orb()
        self.addCleanup(adapter.close)
        initial = dense_diamond(16)
        images = []
        for distance in (0., .02, .04):
            atoms = initial.copy()
            atoms.positions[0, 0] += distance
            images.append(atoms)
        counts = np.bincount(neighbor_list('i', initial, adapter.topology_spec().cutoff))
        self.assertGreater(int(counts.min()), adapter.topology_spec().max_neighbors)

        energies, forces = [], []
        with MLIPCalculator(model=adapter, device='cuda', task='ef', enable_compile=False,
                            config=InferenceConfig(execution='eager', optimization_profile='generic',
                                                   matmul_precision='highest')) as calc:
            for atoms in images:
                copy = atoms.copy()
                copy.calc = calc
                energies.append(copy.get_potential_energy())
                forces.append(copy.get_forces())
        for mode in ('eager', 'whole_step'):
            with self.subTest(mode=mode), NEBOptimizer(
                adapter, config=InferenceConfig(execution=mode, optimization_profile='generic'),
            ) as optimizer:
                result = optimizer.run(images, fmax=1e-10, steps=2, record=True)
            first = result.trajectory[0]
            np.testing.assert_allclose(first['energy'] / len(initial),
                                       np.asarray(energies) / len(initial), atol=1e-5, rtol=0)
            np.testing.assert_allclose(first['f'], forces, atol=2e-4, rtol=0)
            self.assertTrue(replay_trace(images, result.trajectory, fmax=1e-10, steps=2)['passed'])
            np.testing.assert_array_equal(result.images[0].positions, images[0].positions)
            np.testing.assert_array_equal(result.images[-1].positions, images[-1].positions)


if __name__ == '__main__':
    import unittest
    unittest.main()
