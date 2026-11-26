"""NEB must not alter adapters subsequently used by MD or relaxation."""
import unittest
from unittest.mock import patch
from contextlib import nullcontext

import torch

from fastmd.models.sevennet import SevenNetAdapter, _FixedModalInput
from fastmd.models.nequip import NequIPAdapter
from tests.adapters import test_neb_batching


@torch.jit.script
def scripted_activation(x: torch.Tensor) -> torch.Tensor:
    return x * x


class NEBAdapterIsolationTest(unittest.TestCase):
    def sevennet(self):
        adapter = SevenNetAdapter.__new__(SevenNetAdapter)
        adapter.module = torch.nn.Module()
        adapter.module.add_module('modal_input_prepare', _FixedModalInput(1))
        adapter.module.register_parameter('weight', torch.nn.Parameter(torch.tensor([2.])))
        adapter._patches = []
        return adapter

    def test_scripted_code_can_be_shared_without_sharing_model_state(self):
        source = self.sevennet()
        source.module.activation = scripted_activation
        private = source.neb_adapter()
        self.assertIs(private.module.activation, source.module.activation)
        with torch.no_grad():
            private.module.weight.fill_(3.)
        torch.testing.assert_close(source.module.activation(source.module.weight), torch.tensor([4.]))
        torch.testing.assert_close(private.module.activation(private.module.weight), torch.tensor([9.]))

    def test_modal_copy_does_not_change_source_storage_or_public_constructor(self):
        source = self.sevennet()
        private = source.neb_adapter()
        original_index = source.module.modal_input_prepare.index
        self.assertEqual(original_index.shape, (1,))
        self.assertEqual(private.module.modal_input_prepare.index.shape, (1,))
        self.assertNotEqual(original_index.data_ptr(), private.module.modal_input_prepare.index.data_ptr())
        self.assertNotEqual(source.module.weight.data_ptr(), private.module.weight.data_ptr())
        private.module.modal_input_prepare.index.fill_(0)
        private.close()
        self.assertEqual(int(original_index), 1)
        self.assertEqual(_FixedModalInput(1).index.shape, (1,))

    def test_neb_entry_uses_private_copy_and_keeps_borrowed_source_open(self):
        from fastmd.interfaces.neb import NEBOptimizer
        source = self.sevennet()
        with patch('fastmd.interfaces.neb.load_adapter', return_value=source), \
             patch('fastmd.interfaces.neb.check_system_batching') as check, \
             patch('torch.cuda.device', return_value=nullcontext()):
            with NEBOptimizer(source) as neb:
                self.assertIsNot(neb.adapter, source)
                self.assertIs(neb._source_adapter, source)
                check.assert_called_once_with(neb.adapter)
                self.assertEqual(source.module.modal_input_prepare.index.shape, (1,))
        self.assertEqual(source.module.modal_input_prepare.index.shape, (1,))

    def test_esen_and_nequip_capabilities_remain_private(self):
        esen = test_neb_batching.BatchIsolationTest().adapter()
        private = esen.neb_adapter()
        self.assertFalse(hasattr(esen, 'system_batching'))
        self.assertEqual(private.system_batching(), 'segments')
        self.assertIsNot(esen.module.backbone, private.module.backbone)
        self.assertIsNot(esen.reference, private.reference)
        nequip = NequIPAdapter.__new__(NequIPAdapter)
        nequip.fixed_shape, nequip.padding_validation = True, {'validated': True}
        self.assertFalse(hasattr(nequip, 'system_batching'))
        self.assertEqual(nequip.neb_adapter().system_batching(), 'union')


if __name__ == '__main__':
    unittest.main()
