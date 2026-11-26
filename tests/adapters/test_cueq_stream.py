"""The stream fix preserves storage and confines its behavior to cuEq capture."""
import unittest
import sys
from types import ModuleType
from types import SimpleNamespace
from unittest.mock import patch

import torch

from fastmd.adapters.cueq_stream import _StreamExport, _wrap_binding, ensure_cueq_stream_bridge


class CuEqStreamTest(unittest.TestCase):
    def test_version_gating_idempotence_and_no_global_tensor_patch(self):
        parent=ModuleType('cuequivariance_ops_torch')
        ext=ModuleType('cuequivariance_ops_torch._ext')
        ops=ModuleType('cuequivariance_ops_torch.uniform_1d')
        def original(*args): return None
        ext.segmented_transpose=original
        ops.ext=SimpleNamespace(uniform_1d=SimpleNamespace(run=original))
        parent._ext=ext;parent.uniform_1d=ops
        before=torch.Tensor.__dlpack__
        modules={parent.__name__:parent,ext.__name__:ext,ops.__name__:ops}
        with patch.dict(sys.modules,modules), patch('fastmd.adapters.cueq_stream.version',return_value='0.9.1'):
            self.assertTrue(ensure_cueq_stream_bridge()['installed'])
            first=ops.ext.uniform_1d.run
            self.assertTrue(ensure_cueq_stream_bridge()['installed'])
            self.assertIs(ops.ext.uniform_1d.run,first)
            self.assertIs(torch.Tensor.__dlpack__,before)
        with patch('fastmd.adapters.cueq_stream.version',return_value='0.10.0'):
            self.assertFalse(ensure_cueq_stream_bridge()['installed'])

    def test_export_preserves_storage_and_passes_consumer_stream(self):
        x = torch.arange(6., requires_grad=True).reshape(2, 3)
        exported = _StreamExport(x, 123)
        self.assertEqual(exported.tensor.data_ptr(), x.data_ptr())
        self.assertEqual(exported.tensor.stride(), x.stride())
        self.assertTrue(x.requires_grad)
        with patch.object(torch.Tensor, '__dlpack__') as dlpack:
            exported.__dlpack__(max_version=(1, 0))
            self.assertEqual(dlpack.call_args.kwargs, {'stream': 123, 'max_version': (1, 0)})
        self.assertEqual(_StreamExport(x, 0).stream, 1)

    def test_eager_passes_original_objects(self):
        x = torch.ones(3)
        arguments = ('descriptor', [x], 17)
        observed = []
        def original(*args):
            observed.append(args)
            return x
        with patch('torch.cuda.is_current_stream_capturing', return_value=False):
            self.assertIs(_wrap_binding(original, uniform=True)(*arguments), x)
        self.assertIs(observed[0][1], arguments[1])

    def test_capture_wraps_inputs_and_outputs_without_changing_storage(self):
        x, out = torch.arange(3.), torch.empty(3)
        def original(name, tensors, stream):
            self.assertEqual((name, stream), ('descriptor', 17))
            self.assertTrue(all(isinstance(t, _StreamExport) for t in tensors))
            tensors[1].tensor.copy_(tensors[0].tensor)
        with patch('torch.cuda.is_current_stream_capturing', return_value=True), \
             patch('torch.cuda.current_stream', return_value=SimpleNamespace(cuda_stream=17)):
            _wrap_binding(original, uniform=True)('descriptor', [x, out], 17)
        torch.testing.assert_close(out, x, rtol=0, atol=0)

    def test_transpose_keeps_scalar_arguments_and_rejects_wrong_stream(self):
        x = torch.ones(2)
        def original(tensor, flag, stream):
            self.assertIsInstance(tensor, _StreamExport)
            self.assertIs(flag, True)
            self.assertEqual(stream, 17)
        with patch('torch.cuda.is_current_stream_capturing', return_value=True), \
             patch('torch.cuda.current_stream', return_value=SimpleNamespace(cuda_stream=17)):
            run = _wrap_binding(original, uniform=False)
            run(x, True, 17)
            with self.assertRaisesRegex(RuntimeError, 'current capture stream'):
                run(x, True, 18)


if __name__ == '__main__':
    unittest.main()
