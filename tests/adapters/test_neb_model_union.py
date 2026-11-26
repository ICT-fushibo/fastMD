"""Actual optional networks: heterogeneous components must remain independent."""
import dataclasses
import importlib.metadata
import importlib.util
import unittest

import numpy as np
import torch
from ase import Atoms
from ase.neighborlist import neighbor_list

from fastmd.adapters.protocol import GraphBatch, SystemSegments


def graph(atoms, adapter, dtype):
    i, j, shifts = neighbor_list('ijS', atoms, adapter.topology_spec().cutoff)
    return GraphBatch(positions=torch.tensor(atoms.positions, dtype=dtype),
        frac_coords=torch.tensor(atoms.get_scaled_positions(), dtype=dtype),
        cell=torch.tensor(atoms.cell.array, dtype=dtype), species=torch.tensor(atoms.numbers),
        n_real=len(atoms), edge_index=torch.tensor(np.stack([i, j], axis=1)),
        edge_image=torch.tensor(shifts, dtype=dtype), n_edges=None,
        cutoff=adapter.topology_spec().cutoff, padding=None)


def check_components(test, adapter, dtype, tolerance):
    cell = [[20., 0., 0.], [2., 19., 0.], [1., 2., 21.]]
    atoms = [Atoms('HO', positions=[[.3, 1., 1.], [1.7, 1.3, 1.]], cell=cell, pbc=True),
             Atoms('C', positions=[[7., 8., 9.]], cell=cell, pbc=True),
             Atoms('HCO', positions=[[1., 1., 1.], [2.1, 1.4, 1.], [3.3, 2., 1.8]], cell=cell, pbc=True)]
    graphs = [graph(a, adapter, dtype) for a in atoms]
    def evaluate(b):
        pos = b.positions.clone().requires_grad_(True)
        energy = adapter.node_energy(adapter.prepare(b), pos, b.cell)
        force = -torch.autograd.grad(energy.sum(), pos)[0]
        return energy.detach(), force.detach()
    single = [evaluate(b) for b in graphs]
    ptr = torch.tensor([0, 2, 3, 6])
    joined = dataclasses.replace(graphs[0],
        positions=torch.cat([b.positions for b in graphs]),
        frac_coords=torch.cat([b.frac_coords for b in graphs]),
        species=torch.cat([b.species for b in graphs]), n_real=6,
        edge_index=torch.cat([b.edge_index + ptr[i] for i, b in enumerate(graphs)]),
        edge_image=torch.cat([b.edge_image for b in graphs]),
        systems=SystemSegments(3, ptr, torch.tensor([0, 0, 1, 2, 2, 2])))
    for padded in (False, True):
        b = joined
        if padded:
            loops = torch.arange(6)
            b = dataclasses.replace(b, padding=adapter.padding_rule(),
                edge_index=torch.cat([b.edge_index, torch.stack([loops, loops], dim=1)]),
                edge_image=torch.cat([b.edge_image, torch.tensor([[2., 0., 0.]], dtype=dtype).repeat(6, 1)]))
        energies, forces = evaluate(b)
        for i, (energy, force) in enumerate(single):
            section = slice(int(ptr[i]), int(ptr[i+1]))
            torch.testing.assert_close(energies[section].sum(), energy.sum(), atol=tolerance, rtol=tolerance)
            torch.testing.assert_close(forces[section], force, atol=tolerance, rtol=tolerance)
        test.assertEqual(float(forces[2].abs().max()), 0.)


try:
    ESEN = importlib.metadata.version('fairchem-core') == '1.10.0'
except importlib.metadata.PackageNotFoundError:
    ESEN = False


class ActualUnionTest(unittest.TestCase):
    @unittest.skipUnless(ESEN, 'requires fairchem-core 1.10')
    def test_esen_mixed_empty_bonded_ragged_and_padded(self):
        from fairchem.core.models.esen.esen import eSEN_Backbone, MLP_EFS_Head
        from fastmd.models.esen import ESENAdapter
        torch.set_num_threads(2)
        torch.manual_seed(19)
        module = torch.nn.Module()
        module.backbone = eSEN_Backbone(sphere_channels=8, hidden_channels=8, edge_channels=8,
            num_layers=2, lmax=2, mmax=1, regress_forces=True, regress_stress=True,
            cutoff=6., direct_forces=False, use_envelope=True, act_type='gate', mlp_type='spectral')
        module.output_heads = torch.nn.ModuleDict({'head': MLP_EFS_Head(module.backbone)})
        normalizers = {k: dict(mean=torch.tensor(6. if k == 'energy' else 0.), rmsd=torch.tensor(1.))
                       for k in ('energy', 'forces', 'stress')}
        adapter = ESENAdapter(module, normalizers=normalizers, reference=torch.zeros(119))
        self.addCleanup(adapter.close)
        check_components(self, adapter.neb_adapter(), torch.float32, 1e-5)

    @unittest.skipUnless(importlib.util.find_spec('nequip'), 'requires NequIP')
    def test_nequip_mixed_empty_bonded_ragged_and_padded(self):
        from tests.adapters.test_nequip_adapter import NequIPAdapterTest
        from fastmd.models.nequip import NequIPAdapter
        NequIPAdapterTest.setUpClass()
        adapter = NequIPAdapter(NequIPAdapterTest.model, fixed_shape=True)
        check_components(self, adapter.neb_adapter(), torch.float64, 1e-12)


if __name__ == '__main__':
    unittest.main()
