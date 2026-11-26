"""cuEquivariance 0.9.1's DLPack boundary on captured PyTorch streams.

The binary binding calls Tensor.__dlpack__ without a consumer stream. With
PyTorch 2.9 that waits on the default stream, which invalidates a capture on
another stream (cudaErrorStreamCaptureIsolation). The binding already receives
the actual kernel stream. Supply it to DLPack too, without changing a tensor,
kernel, dtype, or the custom operator's autograd registration.

The two small, version-gated binding wrappers are process-wide and idempotent:
cuEq's custom operators share these extension functions. They retain no model
or tensor state. Eager calls are forwarded unchanged; CUDA graph replay never
runs these Python wrappers. Do not patch torch.Tensor or disable CUDA checks.
"""
from __future__ import annotations

from functools import wraps
from importlib.metadata import PackageNotFoundError, version

import torch

_MARKER = '_cueq_explicit_dlpack_stream_v1'


class _StreamExport:
    def __init__(self, tensor, stream):
        # cuEq's custom operator owns autograd; this is only the storage export.
        self.tensor = tensor.detach()
        self.stream = stream or 1  # DLPack uses 1 for CUDA's legacy stream.

    def __dlpack_device__(self):
        return self.tensor.__dlpack_device__()

    def __dlpack__(self, stream=None, **kwargs):
        return self.tensor.__dlpack__(stream=self.stream, **kwargs)


def _wrap_binding(original, *, uniform):
    @wraps(original)
    def run(*args):
        if not torch.cuda.is_current_stream_capturing():
            return original(*args)
        stream = int(args[-1])
        if stream != torch.cuda.current_stream().cuda_stream:
            raise RuntimeError('cuEq DLPack bridge requires the kernel on the current capture stream')
        if uniform:
            exports = [_StreamExport(t, stream) for t in args[-2]]
            return original(*args[:-2], exports, args[-1])
        exports = tuple(_StreamExport(t, stream) if isinstance(t, torch.Tensor) else t for t in args)
        return original(*exports)
    setattr(run, _MARKER, True)
    return run


def ensure_cueq_stream_bridge():
    """Install only for the validated cu12 0.9.1 binding; leave other versions alone.

    Return a small record callers may save with their kernel diagnostics. The
    marker also makes independently installed single-family runtimes coexist:
    they reuse the binding fix, rather than nesting export wrappers.
    """
    try:
        installed = version('cuequivariance-ops-torch-cu12')
    except PackageNotFoundError:
        return {'installed': False, 'reason': 'cu12 binding not installed'}
    if installed != '0.9.1':
        return {'installed': False, 'version': installed, 'reason': 'not the validated 0.9.1 binding'}
    import cuequivariance_ops_torch._ext as extension
    import cuequivariance_ops_torch.uniform_1d as uniform_ops

    for owner, name, uniform in ((uniform_ops.ext.uniform_1d, 'run', True),
                                 (extension, 'segmented_transpose', False)):
        original = getattr(owner, name)
        if not getattr(original, _MARKER, False):
            setattr(owner, name, _wrap_binding(original, uniform=uniform))
    return {'installed': True, 'version': installed,
            'bindings': ['uniform_1d.run', 'segmented_transpose'], 'scope': 'capture_only'}
