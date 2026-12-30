from functools import lru_cache

import torch

from . import _native
from ._jerk_torch import _retain
from ._smooth_v2 import cpu


@lru_cache(maxsize=64)
def constant(values, shape, device, dtype):
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("warm up smooth CUDA constants before capture")
    return torch.tensor(values, dtype=dtype, device=device).reshape(shape)


def _run(spec, mode, p, *saved):
    b = len(p)
    args = [a.detach().resolve_neg().contiguous() for a in (p, *saved)]
    if not p.is_cuda:
        return tuple(
            torch.from_numpy(a) for a in cpu(spec, mode, *(a.numpy() for a in args))
        )
    with torch.cuda.device(p.device):
        meta = spec.meta(mode, b)
        h = constant(spec.h, (-1,), p.device, p.dtype)
        rows = constant(meta[-1], (-1, 4), p.device, torch.int32)
        _retain(h, rows)
        out = p.new_empty((b, spec.inputs if mode == 2 else spec.outputs))
        code = p.new_empty((b,), dtype=torch.int32)
        scratch = p.new_empty((spec.scratch(mode, b),), dtype=torch.uint8)
        buffers = [h, rows, *args, out, code]
        if mode:
            _native.smooth_v2_cuda_products_raw(meta, [*buffers, scratch])
            return out, code, None
        state = p.new_empty((b, 5 * spec.n - 1))
        _native.smooth_v2_cuda_forward_raw(meta, [*buffers, state, scratch])
        return out, code, state


_ERROR = "smooth endpoints support first-order differentiation only"


def _product(ctx, mode, seed):
    p, state, code = ctx.saved_tensors
    ok = code[:, None] == 0
    out, status, _ = _run(ctx.spec, mode, p, state, code, torch.where(ok, seed, 0.0))
    return torch.where(ok, torch.where(status[:, None] == 0, out, torch.nan), 0.0)


class _FirstOrder(torch.autograd.Function):
    @staticmethod
    def forward(ctx, result, primal, tangent):
        return result.detach()

    @staticmethod
    def backward(ctx, grad):
        raise NotImplementedError(_ERROR)


class _Solve(torch.autograd.Function):
    @staticmethod
    def forward(ctx, p, spec):
        y, code, state = _run(spec, 0, p)
        ctx.spec = spec
        ctx.mark_non_differentiable(code)
        ctx.save_for_backward(p, state, code)
        ctx.save_for_forward(p, state, code)
        return y, code

    @staticmethod
    def backward(ctx, seed, unused):
        ad = torch.autograd.forward_ad
        probe = getattr(ctx, "dual_probe", None)
        if (
            torch.is_grad_enabled()
            or ad.unpack_dual(seed).tangent is not None
            or (probe is not None and ad.unpack_dual(probe).tangent is not None)
        ):
            raise NotImplementedError(_ERROR)
        return _product(ctx, 2, seed), None

    @staticmethod
    def jvp(ctx, v, unused):
        zero = torch.zeros((), device="cpu", dtype=torch.float64)
        ctx.dual_probe = torch.autograd.forward_ad.make_dual(zero, zero)
        primal = ctx.saved_tensors[0]
        y = _product(ctx, 1, v)
        if torch.is_grad_enabled() and (primal.requires_grad or v.requires_grad):
            y = _FirstOrder.apply(y, primal, v)
        return y, None


def apply(spec, p):
    if p.device.type != spec.backend:
        raise ValueError("smooth backend and tensor device must match")
    y, code = _Solve.apply(p.reshape(-1, spec.inputs), spec)
    return y.reshape(*p.shape[:-1], spec.outputs), code.reshape(p.shape[:-1])
