from functools import lru_cache
from weakref import WeakValueDictionary

import torch

from . import _native, has_cuda
from ._torch_layout import layout_data


@lru_cache(maxsize=64)
def _layout(spec, device):
    if not has_cuda():
        raise RuntimeError("CUDA unavailable, check the driver, device and NVRTC")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("warm up the CUDA problem before graph capture")
    data, k = layout_data(spec)
    return torch.tensor(data, dtype=torch.float32, device=device), k


_graphs = WeakValueDictionary()
_unmanaged_layouts = {}


def _capture_start(graph):
    _graphs[torch.cuda.current_stream()] = graph


if hasattr(torch.cuda.graphs, "register_graph_capture_start_hook"):
    torch.cuda.graphs.register_graph_capture_start_hook(_capture_start)


def _launch(backward, dims, device, state, io, p, y, mask, layout):
    b, n, m, fixed, k = dims
    width = 1 + 3 * n + 4 * m if backward else max(n + 4, k)
    sizes = (
        b * (2 + 12 * n + 8 * m),
        b * width,
        b * (fixed + 4 * m),
        b * 2 * n,
        b,
        3 + 5 * n + m,
    )
    buffers = []
    for i, (tensor, size) in enumerate(zip((state, io, p, y, mask, layout), sizes)):
        dtype = torch.bool if i == 4 else torch.float32
        if not tensor.is_cuda or tensor.device != device or tensor.dtype != dtype:
            raise TypeError(f"CUDA buffer {i} must be {dtype} on {device}")
        if not tensor.is_contiguous() or tensor.numel() != size:
            raise ValueError(f"CUDA buffer {i} must have {size} contiguous elements")
        buffers.append((tensor.data_ptr(), size))
    stream = torch.cuda.current_stream(device)
    if torch.cuda.is_current_stream_capturing():
        graph = _graphs.get(stream)
        if graph is None:
            _unmanaged_layouts[layout.data_ptr()] = layout
        else:
            graph.retain_object(layout, synchronize_before_release=True)
    else:
        layout.record_stream(stream)
    _native.cuda_launch(backward, dims, buffers, stream.cuda_stream, device.index)


class Solve(torch.autograd.Function):
    @staticmethod
    def forward(ctx, p, spec):
        batch = p.shape[0] if p.ndim == 2 else 1
        if p.ndim not in (1, 2) or not batch or p.shape[-1] != spec.inputs:
            raise ValueError(f"expected ({spec.inputs},) or (batch,{spec.inputs})")
        if not spec.inputs:
            raise ValueError("CUDA requires at least one parameter")
        n, m = len(spec.nodes), len(spec.rows)
        stride = 2 + 12 * n + 8 * m
        if (
            batch > 65536
            or n > 1024
            or m > 8192
            or batch * (stride + 1 + 3 * n + 4 * m) > 1 << 26
        ):
            raise ValueError("CUDA problem exceeds shape or allocation limits")
        layout, k = _layout(spec, p.device)
        dims = batch, n, m, spec.kinds.count("fixed"), k
        snapshot = p.detach().resolve_neg().clone(memory_format=torch.contiguous_format)
        state = p.new_empty((batch, stride)).zero_()
        io = p.new_empty((batch, max(n + 4, k))).zero_()
        y = p.new_empty((*p.shape[:-1], 2 * n))
        mask = p.new_empty(p.shape[:-1], dtype=torch.bool)
        _launch(False, dims, p.device, state, io, snapshot, y, mask, layout)
        ctx.mark_non_differentiable(mask)
        ctx.save_for_backward(p, mask.clone(), state)
        ctx.layout = layout
        ctx.dims = dims
        return y, mask

    @staticmethod
    def backward(ctx, grad, _mask):
        if torch.is_grad_enabled():
            raise RuntimeError("ChronoPath supports first-order backward only")
        p, mask, state = ctx.saved_tensors
        batch, n, m, _, _ = ctx.dims
        with torch.cuda.device(p.device):
            io = p.new_empty((batch, 1 + 3 * n + 4 * m)).zero_()
            result = p.new_empty(p.shape)
            _launch(
                True,
                ctx.dims,
                p.device,
                state.clone(),
                io,
                result,
                grad.resolve_neg().contiguous(),
                mask,
                ctx.layout,
            )
        return result, None
