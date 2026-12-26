"""Eager first-order PyTorch autograd.

ChronoPath rejects mixed floating dtypes at its entry points. PyTorch's
torch.autograd.grad casts grad_outputs to the primal output dtype before
calling Function.backward.

MPS (FP32) and CUDA (FP32/FP64) use asynchronous device checks. Failed lanes
return NaNs and zero gradients for zero cotangents. Nonzero failed cotangents
and unsuccessful products return NaN gradients. Use solve_with_status to mask
losses, or audit=True for synchronous Rust Phase I, FP64 replay and exceptions.
CPU tensors always use the host path. Budget certification uses Problem.solve_budget
on host arrays. Reuse its mu_used in a fixed-mu Problem for differentiation.
"""
import numpy as np
import torch

from . import Problem, _cuda, _mps


def _host(tensor):
    return tensor.detach().resolve_neg().cpu().numpy().copy()


def _checked_cast(values, dtype, valid, strict):
    if values.dtype == dtype:
        return values, valid
    finite_in = np.isfinite(values).all(axis=-1)
    with np.errstate(over="ignore"):
        values = values.astype(dtype)
    overflow = valid & finite_in & ~np.isfinite(values).all(axis=-1)
    if strict and overflow.any():
        raise RuntimeError("ChronoPath output exceeds float32 range")
    return values, np.asarray(valid & ~overflow)


class _Solve(torch.autograd.Function):
    @staticmethod
    def forward(ctx, p, spec, strict):
        source = _host(p)
        params = source.astype(np.float64, copy=False) if spec.backend == "cpu" else source
        params.setflags(write=False)
        prepared = spec.prepare(params)
        result = prepared.result
        if strict:
            result.require()
        valid = np.array([s == "Converged" for s in result.status]).reshape(p.shape[:-1])
        values, valid = _checked_cast(result.values, source.dtype, valid, strict)
        values = np.where(valid[..., None], values, np.nan)
        mask = torch.from_numpy(valid).to(p.device)
        ctx.mark_non_differentiable(mask)
        ctx.save_for_backward(p)
        ctx.save_for_forward(p)
        ctx.dtype = source.dtype
        ctx.strict = strict
        ctx.params = params if ctx.needs_input_grad[0] else None
        ctx.state = prepared
        ctx.valid = valid.copy()
        return torch.from_numpy(values).to(p.device), mask

    @staticmethod
    def jvp(ctx, tangent, _spec, _strict):
        p, = ctx.saved_tensors
        if tangent.dtype != p.dtype or tangent.device != p.device:
            raise TypeError("tangent dtype and device must match the primal")
        seed = _host(tangent).astype(ctx.state.result.values.dtype, copy=False)
        result = ctx.state.jvp(seed)
        values, valid = _checked_cast(result.values, ctx.dtype, ctx.valid, ctx.strict)
        j = torch.from_numpy(np.where(valid[..., None], values, np.nan)).to(p.device)
        return _cuda.first_order(j, p, tangent), None

    @staticmethod
    def backward(ctx, grad, _mask):
        if torch.is_grad_enabled():
            raise RuntimeError("ChronoPath supports first-order backward only")
        p, = ctx.saved_tensors
        loss = _host(grad).astype(ctx.state.result.values.dtype, copy=False)
        if np.any((~ctx.valid[..., None]) & (loss != 0)):
            raise RuntimeError("nonzero cotangent on failed lane")
        result = ctx.state.vjp(loss)
        for i, (ok, status) in enumerate(zip(ctx.valid.flat, result.status)):
            if ok and status != "Ok":
                raise RuntimeError(f"ChronoPath backward lane {i}: {status}")
        values, _ = _checked_cast(result.values, ctx.dtype, ctx.valid, True)
        values = np.where(ctx.valid[..., None], values, 0.)
        return torch.from_numpy(values).to(p.device), None, None


def _dispatch(spec, p, strict, audit):
    if not isinstance(spec, Problem):
        raise TypeError("expected Problem")
    if spec.backend == "cuda" and type(p) is not torch.Tensor and type(p) is not torch.nn.Parameter:
        raise TypeError("expected an exact torch.Tensor or torch.nn.Parameter")
    if p.layout != torch.strided or p.device.type not in ("cpu", "mps", "cuda"):
        raise TypeError("expected strided CPU, CUDA or MPS inputs")
    if p.is_cuda != (spec.backend == "cuda"):
        raise TypeError("CUDA tensors require backend='cuda' and vice versa")
    if p.device.type == "mps" and spec.backend != "metal":
        raise TypeError("MPS requires backend='metal'")
    if spec.backend == "cuda":
        if p.dtype not in (torch.float32, torch.float64):
            raise TypeError("CUDA requires float32 or float64")
    elif spec.quadratic and p.dtype == torch.float32:
        values, mask = _Solve.apply(p, spec, strict)
        if not strict:
            primal, tangent = torch.autograd.forward_ad.unpack_dual(values)
            if tangent is not None:
                mask = mask & torch.isfinite(tangent).all(dim=-1)
                values = torch.autograd.forward_ad.make_dual(
                    primal.masked_fill(~mask[..., None], torch.nan), tangent
                )
        return values, mask
    elif p.dtype != (torch.float64 if spec.backend == "cpu" else torch.float32):
        raise TypeError("tensor dtype must match the selected backend")
    if p.is_cuda:
        with torch.cuda.device(p.device):
            if audit:
                return _Solve.apply(p, spec, strict)
            return _cuda.Solve.apply(p, spec)
    if p.device.type == "mps" and not audit:
        return _mps.Solve.apply(p, spec)
    return _Solve.apply(p, spec, strict)


def solve(spec, p, *, audit=False):
    """Return x, u and T. Failures raise except on asynchronous MPS or CUDA (NaN)."""
    return _dispatch(spec, p, True, audit)[0]


def solve_with_status(spec, p, *, audit=False):
    """Return (values, converged). Exclude failed lanes from the loss."""
    return _dispatch(spec, p, False, audit)
