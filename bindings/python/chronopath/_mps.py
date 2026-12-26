"""Fixed-grid MPSStream dispatch for eager PyTorch."""

from collections import Counter
from functools import lru_cache

import numpy as np
import torch

from . import _native


@lru_cache(maxsize=1)
def _library():
    if not _native.has_metal() or not hasattr(torch.mps, "compile_shader"):
        raise RuntimeError("MPS requires a Metal wheel and torch.mps.compile_shader")
    return torch.mps.compile_shader(
        "#define CHRONOPATH_TORCH\n" + _native.metal_source()
    )


def layout_data(spec):
    spans = 2 * np.diff(spec.nodes)
    head = spans.astype("f")
    tail = (spans - head).astype("f")
    remainder = (spans - head - tail).astype("f")
    mu = np.float32(spec.mu)
    tiny = np.finfo("f").tiny
    if (
        not np.isfinite(mu)
        or mu < tiny
        or not np.isfinite(head).all()
        or (head < tiny).any()
        or ((tail != 0) & (abs(tail) < tiny)).any()
        or ((remainder != 0) & (abs(remainder) < tiny)).any()
        or (spans - head - tail - remainder).any()
    ):
        raise ValueError("GPU grid and mu must have normal FP32 components")
    fixed = spec.kinds.count("fixed")
    data = [mu, spec.inputs, fixed]
    index = begin = 0
    for i, kind in enumerate(spec.kinds):
        if kind == "fixed":
            index += 1
        while begin < len(spec.rows) and spec.rows[begin][0] < i:
            begin += 1
        span = (head[i], tail[i], remainder[i]) if i < len(spans) else (0, 0, 0)
        data.extend((index if kind == "fixed" else -int(kind == "stop"), *span, begin))
    data.extend(2 * i + right for i, right in spec.rows)
    counts = Counter(i for i, _ in spec.rows)
    return data, max(counts.values(), default=0)


@lru_cache(maxsize=64)
def _layout(spec):
    data, k = layout_data(spec)
    return torch.tensor(data, dtype=torch.float32, device="mps"), k


@lru_cache(maxsize=128)
def _params(batch, n, stride, width):
    return torch.tensor([batch, n, stride, width], dtype=torch.uint32, device="mps")


class Solve(torch.autograd.Function):
    @staticmethod
    def forward(ctx, p, spec):
        batch = p.shape[0] if p.ndim == 2 else 1
        n, m = len(spec.nodes), len(spec.rows)
        stride = 2 + 12 * n + 8 * m
        width = 1 + 3 * n + 4 * m
        if p.ndim not in (1, 2) or not batch or p.shape[-1] != spec.inputs:
            raise ValueError(f"expected ({spec.inputs},) or (batch,{spec.inputs})")
        if batch > 65536 or n > 1024 or m > 8192 or batch * (stride + width) > 1 << 26:
            raise ValueError("MPS problem exceeds Metal shape or allocation limits")
        if not spec.inputs:
            raise ValueError("MPS requires at least one parameter")
        lib = _library()
        layout, max_rows = _layout(spec)
        result_width = max(n + 4, max_rows)
        params = _params(batch, n, stride, result_width)
        snapshot = p.detach().resolve_neg().clone(memory_format=torch.contiguous_format)
        state = p.new_empty((batch, stride))
        result = p.new_empty((batch, result_width))
        y = p.new_empty((*p.shape[:-1], 2 * n))
        mask = p.new_empty(p.shape[:-1], dtype=torch.bool)
        if max_rows <= 1:
            lib.pack_single(state, snapshot, layout, params, threads=batch)
        elif max_rows <= 4:
            lib.pack_small(state, snapshot, layout, params, threads=batch)
        else:
            lib.pack_and_phase_one(state, snapshot, layout, params, result, threads=batch)
        lib.forward(state, result, params, threads=batch)
        lib.unpack_forward(
            y, mask, result, snapshot, layout, params, state, threads=batch
        )
        ctx.mark_non_differentiable(mask)
        ctx.save_for_backward(p, mask.clone(), state)
        ctx.layout = layout
        ctx.params = _params(batch, n, stride, width)
        ctx.width = width
        return y, mask

    @staticmethod
    def backward(ctx, grad, _mask):
        if torch.is_grad_enabled():
            raise RuntimeError("ChronoPath supports first-order backward only")
        p, mask, state = ctx.saved_tensors
        batch = state.shape[0]
        io = p.new_empty((batch, ctx.width))
        result = p.new_empty(p.shape)
        lib = _library()
        lib.pack_vjp(
            io, grad.resolve_neg().contiguous(), mask, ctx.params, threads=batch
        )
        lib.products(state, io, ctx.params, threads=batch)
        lib.unpack_vjp(result, io, mask, ctx.layout, ctx.params, threads=batch)
        return result, None
