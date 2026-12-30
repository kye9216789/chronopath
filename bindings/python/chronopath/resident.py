"""First-order tensor retiming on a static grid with arbitrary batch axes."""

from typing import Any, NamedTuple

from . import clock, trajectory


class Result(NamedTuple):
    profile: Any
    feasible: Any

    @property
    def duration(self):
        """Zero invalid times before using them to form moving queries."""
        xp = clock._namespace(self.profile)
        return xp.where(self.feasible, self.profile[..., -1], 0.0)

    def evaluate(self, path, grid, times):
        """Use the device copy of the solver grid and absolute sample times."""
        return trajectory.evaluate(path, grid, self.profile, times)


def solve(spec, params, terminal=None):
    """Solve (..., inputs) and return (..., 2K) [x,u,T] and (...) validity.

    Failed profiles retain NaNs with zero derivatives. CPU solves use FP64
    internally (enable JAX x64), Metal uses FP32 and CUDA accepts either.
    Warm the static layout before CUDA graph capture.
    """
    from ._smooth_v2 import Spec, solve as smooth

    if isinstance(spec, Spec):
        y, code = smooth(spec, params)
        return Result(y, code == 0)
    xp = clock._namespace(params)
    if params.ndim < 1 or params.shape[-1] != spec.inputs or 0 in params.shape:
        raise ValueError("expected nonempty batches of packed parameters")
    if params.dtype not in (xp.float32, xp.float64):
        raise TypeError("expected float32 or float64 parameters")
    batch = params.shape[:-1]
    flat = params.reshape((-1, spec.inputs))
    promote = spec.backend == "cpu" and params.dtype == xp.float32
    if promote:
        flat = flat.double() if xp.__name__ == "torch" else flat.astype(xp.float64)
    y, ok = trajectory.solve_with_status(spec, flat)
    if promote:
        y = y.float() if xp.__name__ == "torch" else y.astype(xp.float32)
        ok = ok & xp.isfinite(y).all(-1)
    ok = ok.reshape(batch)
    if terminal is not None:
        if terminal.shape != batch or terminal.dtype != xp.bool:
            raise ValueError("expected a boolean terminal mask per lane")
        ok = ok & terminal
    profile = xp.where(ok[..., None], y.reshape((*batch, spec.outputs)), xp.nan)
    return Result(profile, ok)


def retime(
    nodes,
    *,
    velocity=None,
    acceleration=None,
    linear=None,
    xbound=None,
    safety_margin=0.0,
    linear_margin="reject",
    xbound_margin="reject",
    **options,
):
    """Compile joint velocity and affine acceleration or torque constraints.

    nodes is a static sequence. velocity=(q_s, lo, hi), linear=(a,b,c,lo,hi)
    constrain lo <= a*u + b*x + c <= hi with (..., nodes, rows) coefficients.
    On CPU or CUDA, acceleration=(q_s, q_ss, lo, hi) adds joint rows and
    xbound supplies node intervals on squared speed. Metal supports the
    legacy velocity and linear fields. Collocation checks the terminal
    rows separately. See compile_constraints for options.
    """
    from .constraints import _reference, compile_constraints

    xp = clock._namespace(_reference(velocity, acceleration, linear, xbound))
    return solve(
        *compile_constraints(
            nodes,
            velocity=velocity,
            acceleration=acceleration,
            linear=linear,
            xbound=xbound,
            safety_margin=safety_margin,
            linear_margin=linear_margin,
            xbound_margin=xbound_margin,
            xp=xp,
            check_terminal=True,
            **options,
        )
    )
