"""First-order tensor retiming on a static grid with arbitrary batch axes."""

import sys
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
    from ._smooth_v2 import Spec
    from ._smooth_v2 import solve as smooth

    if isinstance(spec, Spec):
        y, code = smooth(spec, params)
        return Result(y, code == 0)
    xp = clock._namespace(params)
    if params.ndim < 1 or params.shape[-1] != spec.inputs or 0 in params.shape:
        raise ValueError("expected nonempty batches of packed parameters")
    if params.dtype not in (xp.float32, xp.float64):
        raise TypeError("expected float32 or float64 parameters")
    batch = params.shape[:-1]
    if spec.backend == "cuda" and params.ndim > 2 and xp.__name__ == "torch" and not params.is_contiguous():
        from math import prod

        from ._torch_layout import cuda_workspace

        cuda_workspace(spec, params.dtype == xp.float64, prod(batch), 0)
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


def pack_smooth_rows(problem, values):
    """Pack a stopped Problem's independent two-sided rows for smooth FP64.

    Supply a NumPy CPU array or a Torch tensor on problem.backend (cpu or
    cuda), shaped (..., len(problem.rows), 4). Each [a, b, lo, hi] bounds
    a*u[i] + b*x[i + right] at the corresponding (stage i, right) entry.
    Order by stage, left before right. Repeated rows remain independent.
    Any masked NumPy entry raises ValueError for the entire input.
    Nonfinite entries or inverted bounds invalidate their lane.

    Only free interiors, two stopped ends and no quadratic cost are supported.
    The target mu, tolerance and iteration limit come from problem. Use
    spec, params = resident.pack_smooth_rows(problem, values) followed by
    result = resident.solve(spec, params). Check result.feasible per lane.
    """
    import numpy as np

    from . import Problem
    from ._smooth_v2 import Spec, validate_arrays

    if not isinstance(problem, Problem):
        raise TypeError("expected a Problem")
    kinds = ("stop",) + ("free",) * (len(problem.nodes) - 2) + ("stop",)
    if problem.quadratic or problem.kinds != kinds:
        raise ValueError("expected stopped ends, free interiors and no quadratic cost")
    if not 0 < problem.iterations < 2**32:
        raise ValueError("expected a positive uint32 iteration limit")
    if any(a > b for a, b in zip(problem.rows, problem.rows[1:])):
        raise ValueError("expected left rows before right rows within each stage")
    h = tuple(2 * (b - a) for a, b in zip(problem.nodes, problem.nodes[1:]))
    if not np.isfinite(h).all():
        raise ValueError("expected finite doubled grid spans")

    torch = sys.modules.get("torch")
    if isinstance(values, np.ndarray):
        if np.ma.is_masked(values):
            raise ValueError("expected smooth rows without masked entries")
        xp = np
    elif (
        torch is not None
        and isinstance(values, torch.Tensor)
        and values.layout == torch.strided
    ):
        xp = torch
    else:
        raise TypeError("expected a NumPy array or strided Torch tensor")
    if values.shape[-2:] != (len(problem.rows), 4) or 0 in values.shape:
        raise ValueError("expected nonempty (..., rows, 4) values")
    validate_arrays(problem.backend, values)
    rows = tuple((i, int(right), 0, 0) for i, right in problem.rows)
    options = (problem.mu, problem.tolerance, problem.iterations)
    spec = Spec(h, rows, len(rows), 0, options, problem.backend)
    stops = xp.zeros_like(values[..., 0, :])
    flat = values.reshape(*values.shape[:-2], -1)
    finite_rows = xp.where(xp.isfinite(flat), flat, xp.nan)
    return spec, xp.concatenate((stops, finite_rows), -1)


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


class CudaLimits(NamedTuple):
    route: str
    dtype: str
    mode: str
    nodes: int
    batch: int
    inputs: int
    actual_rows: int
    limiting_checks: tuple[str, ...]
    supported: bool
    max_supported_rows: int | None = None
    max_rows_for_batch: int | None = None
    max_batch: int | None = None
    stage_peak_rows: int | None = None
    stage_peak_index: int | None = None
    stage_cap: int | None = None
    stride: int | None = None
    io_words: int | None = None
    io_bytes: int | None = None
    scratch_bytes: int | None = None
    budget_words: int | None = None
    budget_bytes: int | None = None
    faces: int | None = None


def _cuda_dtype(dtype):
    import numpy as np

    if dtype is float:
        return np.dtype(np.float64)
    for scalar, alias in ((np.float32, "f32"), (np.float64, "f64")):
        name = scalar.__name__
        if dtype is scalar or (type(dtype) is str and dtype in (name, alias)):
            return np.dtype(scalar)
        if isinstance(dtype, np.dtype) and dtype == np.dtype(scalar):
            return dtype
        for module in ("torch", "jax.numpy"):
            framework = sys.modules.get(module)
            if framework is not None and dtype is getattr(framework, name, scalar):
                return np.dtype(scalar)
    raise TypeError("dtype must be float32 or float64")


def cuda_limits(spec, *, dtype, batch=1, mode="forward", route="tensor"):
    """Query CUDA layout limits without probing a device or checking lane values.

    Problem stride, IO and budget words are per lane. Byte counts cover the
    batch. Scratch includes state and mode IO, excluding snapshots and outputs.
    The static budget can reserve product space or exclude host FP64 cost
    extensions. Row capacity holds span scratch fixed and assumes rows can be
    redistributed. Host batch counts valid lanes. Oversized Problem batches
    retain their requested byte counts and are reported as unsupported.
    No free memory is checked.

    Smooth rows count descriptors. Face-dependent native scratch queries
    require a CUDA build. Hardware availability is independent of support.
    """
    from numbers import Integral

    from . import Problem, _native
    from ._smooth_v2 import Spec
    from ._torch_layout import cuda_dimensions

    if isinstance(batch, bool) or not isinstance(batch, Integral) or batch < 1:
        raise ValueError("batch must be a positive integer")
    batch = int(batch)
    if route not in ("tensor", "host"):
        raise ValueError("expected tensor or host route")
    modes = ("forward", "jvp", "vjp", "phase_one")
    if mode not in modes:
        raise ValueError("expected forward, jvp, vjp or phase_one")
    code = modes.index(mode)
    dtype = _cuda_dtype(dtype)
    double = dtype.itemsize == 8
    if not isinstance(spec, (Problem, Spec)):
        raise TypeError("expected Problem or smooth endpoint Spec")
    common = {"route": route, "dtype": dtype.name, "mode": mode, "batch": batch,
                  "inputs": spec.inputs, "actual_rows": len(spec.rows)}
    if isinstance(spec, Spec):
        from itertools import takewhile

        terminal = sum(1 for _ in takewhile(lambda r: r[1] == 3, reversed(spec.rows[:spec.m])))
        cones = len(spec.rows) - spec.m
        projected = 2 if cones and spec.rows[-1][1] == 3 else terminal * (terminal + 2)
        faces = 2 * spec.m + cones + projected
        checks = []
        scratch = None
        if not double or route != "tensor" or code == 3:
            checks.append("smooth_requires_fp64_tensor_products_or_forward")
        elif not hasattr(_native, "smooth_v2_forward_scratch_bytes"):
            checks.append("native_scratch_unavailable")
        else:
            try:
                scratch = spec.scratch(code, batch)
            except (ValueError, OverflowError):
                checks.append("smooth_dimensions_or_descriptors")
        return CudaLimits(**common, nodes=spec.n, faces=faces, scratch_bytes=scratch,
                          limiting_checks=tuple(checks), supported=not checks)
    if code == 3 and (not double or route != "host" or spec.quadratic):
        raise ValueError("phase_one requires a host float64 Problem without costs")
    native_batch = min(batch, sys.maxsize)
    result = cuda_dimensions(spec, double, native_batch, code, route == "tensor").copy()
    result.pop("error", None)
    checks = tuple(result.pop("limiting_checks"))
    width = result["io_words"]
    return CudaLimits(**common, **result, nodes=len(spec.nodes),
                      limiting_checks=checks, supported=not checks,
                      io_bytes=batch * width * dtype.itemsize,
                      scratch_bytes=batch * (result["stride"] + width) * dtype.itemsize)
