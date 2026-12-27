from functools import lru_cache
from weakref import WeakKeyDictionary, WeakValueDictionary

import torch

from . import _native, has_cuda
from ._torch_layout import cuda_row_settings, cuda_stride, layout_data


@lru_cache(maxsize=64)
def _layout(spec, device, dtype):
    if not has_cuda():
        raise RuntimeError("CUDA unavailable, check the driver, device and NVRTC")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("warm up the CUDA problem before graph capture")
    data, k = layout_data(spec, dtype == torch.float64)
    return torch.tensor(data, dtype=dtype, device=device), k


_active_graphs = WeakValueDictionary()
_graph_capture_ids = WeakKeyDictionary()
_unmanaged_layouts = {}


def _capture_start(graph):
    capture_id = _native.cuda_capture_info()
    if capture_id is not None:
        previous = _graph_capture_ids.pop(graph, None)
        if previous is not None and _active_graphs.get(previous) is graph:
            _active_graphs.pop(previous, None)
        _graph_capture_ids[graph] = capture_id
        _active_graphs[capture_id] = graph


def _capture_end(graph):
    capture_id = _graph_capture_ids.pop(graph, None)
    if capture_id is not None and _active_graphs.get(capture_id) is graph:
        _active_graphs.pop(capture_id, None)


if (
    hasattr(_native, "cuda_capture_info")
    and hasattr(torch.cuda.graphs, "register_graph_capture_start_hook")
    and hasattr(torch.cuda.graphs, "register_graph_capture_end_hook")
):
    torch.cuda.graphs.register_graph_capture_start_hook(_capture_start)
    torch.cuda.graphs.register_graph_capture_end_hook(_capture_end)


def _plain(tensor):
    if type(tensor) is torch.nn.Parameter:
        return torch.Tensor.as_subclass(tensor, torch.Tensor)
    if type(tensor) is not torch.Tensor:
        raise TypeError("expected an exact torch.Tensor")
    return tensor


def _launch(backward, dims, state, io, p, y, mask, layout, **options):
    capture_id = _native.cuda_launch(
        backward,
        dims,
        _plain(state),
        _plain(io),
        _plain(p),
        _plain(y),
        _plain(mask),
        _plain(layout),
        **options,
    )
    if capture_id is not None:
        graph = _active_graphs.get(capture_id)
        if graph is None:
            _unmanaged_layouts[layout.data_ptr()] = layout
        else:
            graph.retain_object(layout, synchronize_before_release=True)


class _FirstOrderOnly(torch.autograd.Function):
    @staticmethod
    def forward(ctx, result, primal, tangent):
        return result.detach()

    @staticmethod
    def backward(ctx, grad):
        raise RuntimeError("ChronoPath supports first-order derivatives only")


def first_order(result, primal, tangent):
    if torch.is_grad_enabled() and (primal.requires_grad or tangent.requires_grad):
        return _FirstOrderOnly.apply(result, primal, tangent)
    return result


class Solve(torch.autograd.Function):
    @staticmethod
    def forward(ctx, p, spec):
        batch = p.shape[0] if p.ndim == 2 else 1
        if p.ndim not in (1, 2) or not batch or p.shape[-1] != spec.inputs:
            raise ValueError(f"expected ({spec.inputs},) or (batch,{spec.inputs})")
        if not spec.inputs:
            raise ValueError("CUDA requires at least one parameter")
        n, m = len(spec.nodes), len(spec.rows)
        double = p.dtype == torch.float64
        stride = cuda_stride(spec, double)
        if (
            batch > 65536
            or n > 1024
            or m > 8192
            or batch * (stride + 1 + 3 * n + 4 * m + spec.cost_inputs) > 1 << (25 if double else 26)
        ):
            raise ValueError("CUDA problem exceeds shape or allocation limits")
        layout, k = _layout(spec, p.device, p.dtype)
        dims = batch, n, m, spec.kinds.count("fixed"), cuda_row_settings(spec, k)
        base = _plain(p.detach())
        snapshot = base.resolve_neg().clone(memory_format=torch.contiguous_format)
        state = base.new_empty((batch, stride)).zero_()
        io = base.new_empty((batch, max(n + 4, k))).zero_()
        y = base.new_empty((*p.shape[:-1], 2 * n))
        mask = base.new_empty(p.shape[:-1], dtype=torch.bool)
        _launch(False, dims, state, io, snapshot, y, mask, layout)
        ctx.mark_non_differentiable(mask)
        saved_mask = mask.clone()
        ctx.save_for_backward(p, saved_mask, state)
        ctx.save_for_forward(p, saved_mask, state)
        ctx.cost_inputs = spec.cost_inputs
        ctx.kinds = spec.kinds
        ctx.layout = layout
        ctx.dims = dims
        return y, mask

    @staticmethod
    def jvp(ctx, tangent, _spec):
        p, mask, state = ctx.saved_tensors
        result = Solve._tangent(ctx, mask, state, tangent)
        return first_order(result, p, tangent), None

    @staticmethod
    @torch.no_grad()
    def _tangent(ctx, mask, state, tangent):
        batch, n, m, fixed, _ = ctx.dims
        double = state.dtype == torch.float64
        seed = _plain(tangent).resolve_neg().contiguous()
        if seed.device != state.device:
            raise TypeError("CUDA tangent device must match the primal")
        if seed.dtype != state.dtype:
            raise TypeError("CUDA tangent dtype must match the primal")
        with torch.cuda.device(state.device):
            io = state.new_zeros((batch, 1 + 3 * n + (4 if double else 6) * m + ctx.cost_inputs))
            result = state.new_empty((*seed.shape[:-1], 2 * n))
            if double:
                rows = seed.reshape(batch, -1)
                io[:, 0].copy_(mask.reshape(batch))
                index = 0
                for i, kind in enumerate(ctx.kinds):
                    if kind == "fixed":
                        io[:, 1 + i].copy_(rows[:, index])
                        index += 1
                io[:, 1 + n : 1 + n + 4 * m + ctx.cost_inputs].copy_(rows[:, fixed:])
            _launch(
                False,
                ctx.dims,
                state.resolve_neg().clone(memory_format=torch.contiguous_format),
                io,
                seed,
                result,
                mask.contiguous(),
                ctx.layout,
                jvp=True,
            )
            if double:
                result = torch.where(
                    io[:, :1] == 1, io[:, -2 * n :], torch.nan
                ).view_as(result)
            return result

    @staticmethod
    def backward(ctx, grad, _mask):
        if torch.is_grad_enabled():
            raise RuntimeError("ChronoPath supports first-order backward only")
        p, mask, state = ctx.saved_tensors
        batch, n, m, _, _ = ctx.dims
        with torch.cuda.device(p.device):
            base = _plain(p.detach())
            io = base.new_empty((batch, 1 + 3 * n + 4 * m + ctx.cost_inputs)).zero_()
            result = base.new_empty(p.shape)
            _launch(
                True,
                ctx.dims,
                state.resolve_neg().clone(memory_format=torch.contiguous_format),
                io,
                result,
                grad.resolve_neg().contiguous(),
                mask.contiguous(),
                ctx.layout,
            )
        return result, None
