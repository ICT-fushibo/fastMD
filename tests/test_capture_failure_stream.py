"""Failed CUDA captures must not leak PyTorch's private capture stream."""
from contextlib import nullcontext
import gc
import unittest
from unittest.mock import patch

import torch

from fastmd.engine._graph_capture import capture_graph


class CaptureFailureStreamTest(unittest.TestCase):
    def test_restore_on_capture_begin_and_end_failure(self):
        previous = object()
        for failure in ('begin', 'end'):
            with self.subTest(failure=failure):
                class Broken:
                    def __enter__(self):
                        if failure == 'begin': raise RuntimeError('capture begin failed')
                    def __exit__(self, *args):
                        raise RuntimeError('capture end failed')
                enabled = gc.isenabled()
                with patch('torch.cuda.current_stream',return_value=previous), \
                     patch('torch.cuda.set_stream') as restore, \
                     patch('torch.cuda.graph',return_value=Broken()), \
                     patch('fastmd.engine._graph_capture.capture_retention',return_value=nullcontext()):
                    with self.assertRaisesRegex(RuntimeError,'capture .* failed'):
                        with capture_graph(object()):
                            self.assertFalse(gc.isenabled())
                    restore.assert_called_once_with(previous)
                self.assertEqual(gc.isenabled(),enabled)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_actual_invalid_capture_restores_stream_and_allows_next_graph(self):
        for outer in (torch.cuda.default_stream(), torch.cuda.Stream()):
            with torch.cuda.stream(outer):
                original=torch.cuda.current_stream()
                x=torch.arange(16.,device='cuda')
                with self.assertRaises(RuntimeError):
                    with capture_graph(torch.cuda.CUDAGraph()):
                        x.sum().item()  # prohibited synchronization invalidates capture
                self.assertEqual(torch.cuda.current_stream(),original)
                graph=torch.cuda.CUDAGraph()
                with capture_graph(graph):
                    y=x+2
                x.add_(1);graph.replay()
                torch.testing.assert_close(y,x+2,rtol=0,atol=0)
                self.assertEqual(torch.cuda.current_stream(),original)


if __name__=='__main__':unittest.main()
