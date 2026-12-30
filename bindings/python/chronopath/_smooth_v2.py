from dataclasses import dataclass
from math import prod

import numpy as np

from . import _native
from ._endpoints import parse_speed
from .paths import _namespace


@dataclass(frozen=True)
class Spec:
    h: tuple
    rows: tuple
    m: int
    r: int
    options: tuple
    backend: str

    @property
    def n(self):
        return len(self.h) + 1

    @property
    def inputs(self):
        return 4 + self.m + 3 * (len(self.rows) + self.r)

    @property
    def outputs(self):
        return 2 * self.n

    def meta(self, mode, b):
        return (
            (2, mode, b, self.n, self.m, len(self.rows) - self.m, self.r),
            self.options,
            self.h,
            sum_rows(self.rows),
        )

    def scratch(self, mode, b):
        size = (
            _native.smooth_v2_products_scratch_bytes
            if mode
            else _native.smooth_v2_forward_scratch_bytes
        )
        return size(self.meta(mode, b))


def sum_rows(rows):
    return tuple(x for row in rows for x in row)


def cpu(spec, mode, p, *saved):
    settings, options, h, rows = spec.meta(mode, len(p))
    args = [np.asarray(h), np.asarray(rows, np.int32).reshape(-1, 4), p, *saved]
    out, status, state = _native.chronopath_smooth_v2(settings, options, args)
    return (
        np.asarray(out).reshape(len(p), -1),
        np.asarray(status, np.int32),
        np.asarray(state).reshape(len(p), -1),
    )


def solve(spec, p):
    xp = _namespace(p)
    if (
        p.dtype != xp.float64
        or spec.backend not in ("cpu", "cuda")
        or not p.ndim
        or p.shape[-1] != spec.inputs
        or not prod(p.shape)
    ):
        raise ValueError(
            "smooth endpoint bounds require nonempty FP64 CPU or CUDA arrays"
        )
    if xp is np:
        if spec.backend != "cpu":
            raise ValueError("use a CUDA tensor path for CUDA smooth endpoints")
        y, code, _ = cpu(spec, 0, np.ascontiguousarray(p.reshape(-1, spec.inputs)))
        return y.reshape(*p.shape[:-1], spec.outputs), code.reshape(p.shape[:-1])
    if xp.__name__ == "torch":
        from ._smooth_v2_torch import apply
    else:
        from ._smooth_v2_jax import apply
    return apply(spec, p)


def validate_arrays(backend, ref, *values):
    from . import has_cuda
    from .toppra.parametrizer import _tracing

    backend = "cuda" if backend == "cuda64" else backend
    if backend not in ("cpu", "cuda") or (backend == "cuda" and not has_cuda()):
        raise ValueError(
            "smooth endpoints require an available FP64 CPU or CUDA backend"
        )
    xp = _namespace(ref)
    devices = None
    for v in (ref, *values):
        if type(v) in (float, int) or v is None:
            continue
        if _namespace(v) is not xp or getattr(v, "dtype", None) != xp.float64:
            raise ValueError("expected matching FP64 smooth endpoint arrays")
        if xp is np:
            if backend != "cpu":
                raise ValueError("CUDA requires tensor inputs")
        elif xp.__name__ == "torch":
            if v.device.type != backend or v.device != ref.device:
                raise ValueError("FP64 smooth backend and tensor device must match")
        elif not _tracing(v):
            current = v.devices()
            if any(
                d.platform != ("gpu" if backend == "cuda" else "cpu") for d in current
            ) or (devices is not None and devices != current):
                raise ValueError("FP64 smooth backend and JAX device must match")
            devices = current


def validate_inputs(path, constraints, backend, ref, start, end):
    from .toppra.constraint.linear_constraint import _leaves

    def limits(c):
        if not getattr(c, "_fp64_inputs", True):
            raise ValueError("expected FP64 smooth constraints")
        for name in (
            "vlim",
            "alim",
            "tau_lim",
            "fs_coef",
            "ellipsoid_axes_lengths",
            "params",
        ):
            yield from _leaves(getattr(c, name, None))
        if hasattr(c, "base_constraint"):
            yield from limits(c.base_constraint)

    arrays = [v for c in constraints for v in limits(c) if hasattr(v, "dtype")]
    geometry = [
        getattr(path, name, None) for name in ("ctrlpts", "knots", "weights", "c", "x")
    ]
    values = [v for v in (*geometry, *arrays) if hasattr(v, "dtype")]
    if any(v.dtype != _namespace(v).float64 for v in values):
        raise ValueError("expected FP64 smooth geometry and constraints")
    tensors = [v for v in values if _namespace(v) is not np]
    if ref is None or _namespace(ref) is np:
        ref = next((v for v in (*start, *end) if _namespace(v) is not np), ref)
    if ref is not None:
        validate_arrays(backend, ref, *start, *end, *tensors)


def bounds(value):
    if isinstance(value, str) and value == "stop":
        value = 0.0
    pair = value if isinstance(value, tuple) else (value, value)
    if len(pair) != 2:
        raise ValueError("expected two endpoint bounds")
    if any(isinstance(v, np.generic) and v.dtype != np.float64 for v in pair):
        raise ValueError("expected FP64 endpoint scalars")
    if not any(hasattr(v, "shape") and not isinstance(v, np.generic) for v in pair):
        e = parse_speed(value)
        return e.lo, e.hi
    from ._endpoints import _bound

    return tuple(
        v
        if hasattr(v, "shape") and not isinstance(v, np.generic)
        else _bound(v, upper=i == 1)[0]
        for i, v in enumerate(pair)
    )


def pack(
    nodes, blocks, start, end, *, mu, backend="cpu", tolerance=1e-11, max_iterations=100
):
    backend = "cuda" if backend == "cuda64" else backend
    n = len(nodes)
    ref = blocks[0][1]
    xp = _namespace(ref)
    speeds = (*bounds(start), *bounds(end))
    validate_arrays(backend, ref, *speeds, *(a for _, v, m in blocks for a in (v, m)))
    zero = xp.zeros_like(ref[..., 0, 0, 0])
    speeds = [zero + v for v in speeds]
    batch = np.broadcast_shapes(
        *(v.shape for v in speeds),
        *(v.shape[:-3] for _, v, _ in blocks),
        *(m.shape[:-4] for _, _, m in blocks if m is not None),
    )
    parts = [xp.stack(tuple(xp.broadcast_to(v, batch) for v in speeds), -1)]
    descriptors = []
    r = 0
    for conic in (False, True):
        groups = [[], [], [], []]
        for scheme, values, matrix in blocks:
            if (matrix is not None) != conic:
                continue
            if values.shape[-3] != n or values.dtype != xp.float64:
                raise ValueError("smooth endpoint bounds require FP64 node rows")

            values = xp.broadcast_to(values, (*batch, *values.shape[-3:]))
            if matrix is not None:
                matrix = xp.broadcast_to(matrix, (*batch, *matrix.shape[-4:]))

            def add(side, sl):
                groups[side].append(
                    (
                        values[..., sl, :, :],
                        None if matrix is None else matrix[..., sl, :, :, :],
                    )
                )

            add(0, slice(None, -1))
            if scheme == "interpolation":
                add(1, slice(1, None))
            elif scheme == "node":
                add(2, slice(-1, None))
            elif scheme == "paired":
                continue
            elif scheme == "collocation":
                add(3, slice(-1, None))
            else:
                raise ValueError("unknown discretization")
        matrices = []
        for sides in ((0, 1), (2, 3)):
            group = [(s, v, p) for s in sides for v, p in groups[s]]
            if not group:
                continue

            def flatten(a):
                return xp.broadcast_to(
                    a.reshape((*a.shape[:-3], -1)), (*batch, prod(a.shape[-3:]))
                )

            parts.append(flatten(xp.concatenate([v for _, v, _ in group], -2)))
            if conic:
                matrices.append(
                    flatten(
                        xp.concatenate(
                            [p.reshape((*p.shape[:-3], -1, 3)) for _, _, p in group], -2
                        )
                    )
                )
            for i in range(n - 1) if sides[0] == 0 else (n - 1,):
                for side, v, p in group:
                    count = 0 if p is None else p.shape[-2]
                    for _ in range(v.shape[-2]):
                        descriptors.append((i, side, r, count))
                        r += count
        if not conic:
            m = len(descriptors)
        parts.extend(matrices)
    spec = Spec(
        tuple(map(float, 2 * np.diff(nodes))),
        tuple(descriptors),
        m,
        r,
        (mu, tolerance, max_iterations),
        backend,
    )
    return spec, xp.concatenate(parts, -1)


def _checked_values(values, backend, ref):
    from .toppra.constraint.linear_constraint import _leaves

    for v in _leaves(values):
        if v is None or type(v) in (float, int):
            continue
        if getattr(v, "dtype", None) != _namespace(v).float64:
            raise ValueError("expected FP64 smooth callback values")
        if _namespace(v) is not np:
            validate_arrays(backend, ref, v)
    return values


def _checked_constraint(c, backend, ref, *, collocation_copy=None):
    from copy import copy

    from .toppra.constraint import (
        JointVelocityConstraintVarying,
        RobustLinearConstraint,
        SecondOrderConstraint,
    )
    from .toppra.constraint.constraint import _canonical_params
    from .toppra.constraint.linear_constraint import _canonical_override

    def checked(callback):
        def sample(*args):
            return _checked_values(callback(*args), backend, ref)

        return sample

    if isinstance(c, RobustLinearConstraint):

        def base_params(base, path, grid):
            base = _checked_constraint(
                c.base_constraint, backend, ref, collocation_copy=base
            )
            return _checked_values(
                tuple(base.compute_constraint_params(path, grid)), backend, ref
            )

        result = copy(c)
        result._base_params = base_params
        return result

    override = _canonical_override(c)
    params = getattr(c, "params", None)
    raw = isinstance(params, tuple) and params and callable(params[0])
    if (
        override is None
        and not raw
        and not isinstance(c, (JointVelocityConstraintVarying, SecondOrderConstraint))
    ):
        return c if collocation_copy is None else collocation_copy

    result = copy(c) if collocation_copy is None else collocation_copy
    if isinstance(c, JointVelocityConstraintVarying):
        result.vlim_func = checked(c.vlim_func)
    if raw:
        result.params = (
            lambda path, grid: _checked_values(
                tuple(params[0](path, grid)), backend, ref
            ),
            *params[1:],
        )
    if isinstance(c, SecondOrderConstraint):
        for name in ("inv_dyn", "constraint_F", "constraint_g", "custom_term"):
            callback = getattr(c, name)
            if callable(callback):
                setattr(result, name, checked(callback))
    if override is not None:
        if getattr(override, "__self__", None) is c:
            override = override.__func__.__get__(result)
        result.compute_constraint_params = lambda path, grid: _checked_values(
            tuple(_canonical_params(override, path, grid)), backend, ref
        )
    return result


def facade(
    path, constraints, grid, start, end, mu, backend, parametrizer, return_data, margin
):
    from .retime import (
        _blocks,
        _sample,
        Diagnostics,
        RetimeResult,
        RetimeStatus,
        Profile,
        clock,
    )
    from .toppra.constraint import (
        DiscretizationType,
        RobustLinearConstraint,
        JointAccelerationConstraint,
        JointVelocityConstraint,
        LinearConstraint,
    )
    from .toppra.constraint.constraint import _is_conic
    from .toppra.constraint.linear_constraint import _canonical_override, _like
    from .toppra.parametrizer import ParametrizeConstAccel, ParametrizeSpline, _tracing

    from .paths import PiecewisePolynomial

    s, jets = _sample(path, grid, smooth_backend=backend)
    original_path, original_jets = path, jets
    ref = jets[0]
    if _namespace(ref) is np:
        ref = next((v for v in (*start, *end) if _namespace(v) is not np), ref)
        if _namespace(ref) is not np:
            if not isinstance(path, PiecewisePolynomial):
                raise ValueError(
                    "tensor endpoints require tensor or polynomial geometry"
                )
            path = PiecewisePolynomial(_like(path.x, ref), _like(path.c, ref))
            jets = tuple(_like(v, ref) for v in jets)
    xp = _namespace(ref)
    if _namespace(s) is np and xp is not np:
        validate_inputs(path, constraints, backend, ref, start, end)
    validate_arrays(backend, ref, *jets, *start, *end)
    s = _like(s, ref)
    blocks = []

    def scheme(c):
        return (
            "interpolation" if c == DiscretizationType.Interpolation else "collocation"
        )

    ordinary = []
    for constraint in constraints:
        c = _checked_constraint(constraint, backend, ref)
        if not _is_conic(c):
            ordinary.append(c)
            continue
        kind = scheme(c.get_discretization_type())
        if (
            type(c) is RobustLinearConstraint
            and type(c.base_constraint) is JointAccelerationConstraint
            and _canonical_override(c.base_constraint) is None
        ):
            _, rows = next(_blocks(path, [c.base_constraint], grid, jets))
            rows = _like(rows, ref)
            a, b, lo, hi = (rows[..., i] for i in range(4))

            def cat(x, y):
                return xp.concatenate((x, y), -1)

            values = xp.stack((cat(a, -a), cat(b, -b), cat(hi, -lo)), -1)
            if kind == "interpolation":
                right = xp.concatenate((values[1:], values[-1:]), 0)
                step = _like(2 * np.diff(grid, append=grid[-1]), ref)
                shifted = right[..., 0] + step[:, None] * right[..., 1]
                right = xp.stack((shifted, right[..., 1], right[..., 2]), -1)
                values = xp.concatenate((values, right), 1)
                kind = "paired"
            axes = _like(c.ellipsoid_axes_lengths, ref)
            axes = xp.where((axes >= 0) & xp.isfinite(axes), axes, xp.nan)
            matrix = xp.broadcast_to(xp.diag(axes), (*values.shape[:-1], 3, 3))
        else:
            if _namespace(original_jets[0]) is not np:
                raise NotImplementedError("canonical callbacks require host geometry")
            a, b, d, p, u, x = _checked_values(
                tuple(c.compute_constraint_params(original_path, grid)), backend, ref
            )
            a, b, d, p = map(np.asarray, (a, b, d, p))
            if (
                a.ndim != 2
                or p.ndim != 4
                or p.shape[0] != len(grid)
                or p.shape[1] < a.shape[1]
                or p.shape[2] != 3
                or not p.shape[3]
            ):
                raise ValueError("invalid conic rows")
            values = _like(np.stack((a, b, -d), -1), ref)
            matrix = _like(p[:, : a.shape[1]].swapaxes(-1, -2), ref)
            if u is not None or x is not None:
                ordinary.append(LinearConstraint(ubound=u, xbound=x))
            if kind == "interpolation" and getattr(
                c, "interpolation_rows_paired", False
            ):
                kind = "paired"
        blocks.append((kind, values, matrix))
    for c in ordinary:
        native = isinstance(c, (JointAccelerationConstraint, JointVelocityConstraint))
        native = native and _canonical_override(c) is None
        row_path, row_jets = (path, jets) if native else (original_path, original_jets)
        for kind, rows in _blocks(row_path, [c], grid, row_jets):
            blocks.append(
                ("node" if kind == "node" else scheme(kind), _like(rows, ref), None)
            )
    spec, p = pack(
        grid,
        blocks,
        start,
        end,
        mu=mu,
        backend="cuda" if backend == "cuda64" else backend,
    )
    interval = path.path_interval
    if any(_tracing(v) for v in interval):
        valid = (s[0] == interval[0]) & (s[-1] == interval[1])
        p = xp.where(valid, p, xp.nan)
    y, code = solve(spec, p)
    ok = code == 0
    data = (spec, p, code) if return_data else None
    diag = Diagnostics(mu, backend, converged=ok, safety_margin=margin)
    deferred = bool(code.ndim) or _tracing(y) or _tracing(code)
    if not deferred and code:
        status = (
            RetimeStatus.Ok,
            RetimeStatus.InvalidInput,
            RetimeStatus.Infeasible,
            RetimeStatus.SolverFailure,
            RetimeStatus.Unbounded,
            RetimeStatus.UnresolvedPredicate,
            RetimeStatus.SolverFailure,
            RetimeStatus.SolverFailure,
        )[int(code)]
        return RetimeResult(status, None, None, diag, data)
    x, u = y[..., : len(grid)], y[..., len(grid) : -1]
    sd = xp.where(ok[..., None], clock._speeds(xp, x), xp.nan)

    def endpoint(offset, speed):
        lo, hi = p[..., offset], p[..., offset + 1]
        return xp.where(ok & (lo == hi), 0.5 * (lo + hi), speed)

    sd = xp.concatenate(
        (
            endpoint(0, sd[..., 0])[..., None],
            sd[..., 1:-1],
            endpoint(2, sd[..., -1])[..., None],
        ),
        -1,
    )
    profile = Profile(s, x, u, y[..., -1], sd, u)
    cls = ParametrizeConstAccel if parametrizer == "const_accel" else ParametrizeSpline
    if cls is ParametrizeConstAccel:
        times = clock.evaluate(s, y, s[:1] * 0, _speeds_override=sd).prefix
        curve = cls._from_prefix(path, s, y, times)
        curve._speeds = sd
    else:
        curve = cls(path, s, sd, packed=y)
    return RetimeResult(
        RetimeStatus.Traced if deferred else RetimeStatus.Ok,
        curve,
        profile,
        diag,
        data,
    )
