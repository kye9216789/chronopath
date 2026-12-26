"""Eager first-order PyTorch autograd with immutable host input snapshots."""
import numpy as np
import torch

from . import Problem


def _host(tensor):
    return tensor.detach().resolve_neg().cpu().numpy().copy()


class _Solve(torch.autograd.Function):
    @staticmethod
    def forward(ctx, p, spec, strict):
        if not isinstance(spec, Problem):
            raise TypeError("expected Problem")
        if p.layout != torch.strided or p.device.type not in ("cpu", "mps"):
            raise TypeError("only strided CPU and explicit Metal MPS inputs are supported")
        if p.device.type == "mps" and spec.backend != "metal":
            raise TypeError("MPS requires backend='metal'")
        if p.dtype != (torch.float64 if spec.backend == "cpu" else torch.float32):
            raise TypeError("tensor dtype must match the selected backend")
        params = _host(p)
        params.setflags(write=False)
        prepared = spec.prepare(params)
        result = prepared.result
        if strict:
            result.require()
        valid = np.array([s == "Converged" for s in result.status]).reshape(p.shape[:-1])
        values = np.where(valid[..., None], result.values, np.nan)
        mask = torch.from_numpy(valid).to(p.device)
        ctx.mark_non_differentiable(mask)
        ctx.save_for_backward(p)
        ctx.params = params if ctx.needs_input_grad[0] else None
        ctx.state = prepared if ctx.needs_input_grad[0] else None
        ctx.valid = valid.copy()
        return torch.from_numpy(values).to(p.device), mask

    @staticmethod
    def backward(ctx, grad, _mask):
        if torch.is_grad_enabled():
            raise RuntimeError("ChronoPath supports first-order backward only")
        p, = ctx.saved_tensors
        loss = _host(grad)
        if np.any((~ctx.valid[..., None]) & (loss != 0)):
            raise RuntimeError("nonzero cotangent on failed lane")
        result = ctx.state.vjp(loss)
        for i, (ok, status) in enumerate(zip(ctx.valid.flat, result.status)):
            if ok and status != "Ok":
                raise RuntimeError(f"ChronoPath backward lane {i}: {status}")
        values = np.where(ctx.valid[..., None], result.values, 0.)
        return torch.from_numpy(values).to(p.device), None, None


def solve(spec, p):
    """Strict solve. Return concatenated x, u and T on the input device."""
    return _Solve.apply(p, spec, True)[0]


def solve_with_status(spec, p):
    """Return (values, converged). Exclude failed lanes from the loss."""
    return _Solve.apply(p, spec, False)
