"""Batch normalization and empty-image isolation without optional model packages."""
import types
import unittest

import torch

from fastmd.adapters.protocol import GraphBatch, PaddingRule, SystemSegments
from fastmd.models.esen import ESENAdapter
from fastmd.models.nequip import NequIPAdapter


class AddOne(torch.nn.Module):
    def forward(self, x):
        return x + 1


class Backbone(torch.nn.Module):
    cutoff = 3.
    max_num_elements = 119

    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList([AddOne(), AddOne()])

    def forward(self, data):
        x = data['pos'][:, :1, None] * 0
        if data['_fastmd_graph']['edge_index'].shape[1]:
            for block in self.blocks:
                x = block(x)
        return {'node_embedding': x}


class BatchIsolationTest(unittest.TestCase):
    def adapter(self):
        adapter = ESENAdapter.__new__(ESENAdapter)
        adapter.module = types.SimpleNamespace(backbone=Backbone())
        adapter.head = types.SimpleNamespace(energy_block=torch.nn.Identity())
        adapter.scale, adapter.mean = 2., 6.
        adapter.reference = torch.arange(119, dtype=torch.float64)
        adapter._checked_species = None
        return adapter

    def test_esen_mean_and_empty_blocks_are_per_image(self):
        # A bonded dimer and an isolated atom. The second image must neither
        # receive the first image's blocks nor lose its own normalization mean.
        pos = torch.tensor([[0., 0., 0.], [1., 0., 0.], [8., 0., 0.]], dtype=torch.float64)
        for padded in (False, True):
            edges = [[0, 1], [1, 0]] + ([[2, 2]] if padded else [])
            shifts = [[0., 0., 0.], [0., 0., 0.]] + ([[1., 0., 0.]] if padded else [])
            graph = GraphBatch(positions=pos, frac_coords=pos / 20, cell=torch.eye(3)*20,
                species=torch.tensor([3, 3, 8]), n_real=3, edge_index=torch.tensor(edges),
                edge_image=torch.tensor(shifts), n_edges=None, cutoff=3.,
                padding=PaddingRule('far_self_loops') if padded else None,
                systems=SystemSegments(2, torch.tensor([0, 2, 3]), torch.tensor([0, 0, 1])))
            original = self.adapter()
            adapter = original.neb_adapter()
            self.assertFalse(hasattr(original, 'system_batching'))
            self.assertIsNot(adapter.module, original.module)
            prepared = adapter.prepare(graph)
            energy = adapter.node_energy(prepared, pos, graph.cell.double())
            torch.testing.assert_close(energy, torch.tensor([10., 10., 14.], dtype=torch.float64), rtol=0, atol=0)
            self.assertEqual(adapter.system_batching(), 'segments')
            self.assertTrue(all(not block._forward_hooks for block in adapter.module.backbone.blocks))

    def test_nequip_declaration_requires_completed_network_audit(self):
        adapter = NequIPAdapter.__new__(NequIPAdapter)
        for fixed, validation, expected in [(False, None, None), (True, None, None),
                                           (True, {'validated': True}, 'union')]:
            adapter.fixed_shape, adapter.padding_validation = fixed, validation
            self.assertFalse(hasattr(adapter, 'system_batching'))
            self.assertEqual(adapter.neb_adapter().system_batching(), expected)


if __name__ == '__main__':
    unittest.main()
