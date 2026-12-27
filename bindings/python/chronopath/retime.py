from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from typing import NamedTuple

import numpy as np

from . import _native, clock, trajectory
from .grid import _mesh, propose_gridpoints
from .paths import PiecewisePolynomial, _namespace
from .nurbs import DynamicNurbsPath


class RetimeStatus(str, Enum):
    Ok = "Ok"
    InvalidInput = "InvalidInput"
    Infeasible = "Infeasible"
    GreedyStop = "GreedyStop"
    UnresolvedPredicate = "UnresolvedPredicate"
    Unbounded = "Unbounded"
    SolverFailure = "SolverFailure"
    Traced = "Traced"


class Profile(NamedTuple):
    s: object
    x: object
    u: object
    T: object
    sd: object
    sdd: object


@dataclass(frozen=True)
class Diagnostics:
    mu: float
    backend: str
    X: object = None
    K: object = None
    L: object = None
    active_ties: bool | None = None
    monotone_successor: bool | None = None
    unresolved_predicates: int | None = None
    greedy_stop_stage: int | None = None
    message: str = ""
    converged: object = None

    feasible = property(lambda self: self.X)
    controllable = property(lambda self: self.K)
    reachable = property(lambda self: self.L)


@dataclass(frozen=True)
class RetimeResult:
    status: RetimeStatus
    trajectory: object
    profile: Profile | None
    diagnostics: Diagnostics
    data: object = None


def _host(a):
    return (
        a.detach().cpu().numpy() if _namespace(a).__name__ == "torch" else np.asarray(a)
    )


def _geometry(path):
    if isinstance(path, DynamicNurbsPath) and isinstance(path.ctrlpts, np.ndarray):
        if path.ctrlpts.dtype != np.float64:
            weights = None if path.weights is None else path.weights.astype(float)
            return DynamicNurbsPath(
                path.knots.astype(float),
                path.degree,
                path.ctrlpts.astype(float),
                weights,
            )
    if isinstance(path, PiecewisePolynomial) and path.axis:
        return PiecewisePolynomial(path.x, path.c)
    return path


def _grid(path, gridpoints):
    interval = np.array([float(v) for v in path.path_interval])
    if gridpoints is None:
        from .toppra.constraint import _like

        ref = getattr(path, "ctrlpts", getattr(path, "c", interval))
        if _namespace(ref) is np:
            return propose_gridpoints(path, gridpoints=interval)

        class HostPath:
            path_interval = interval

            def __call__(self, s, order):
                return _host(path(_like(s, ref), order))

        return propose_gridpoints(HostPath())
    grid = _mesh(_host(gridpoints))
    if not np.array_equal(grid[[0, -1]], interval):
        raise ValueError("grid must span path interval")
    return grid


def _sample(path, grid):
    from .toppra.constraint import _like
    from .toppra.parametrizer import _check

    ref = getattr(path, "ctrlpts", getattr(path, "c", grid))
    s = _like(grid, ref) if _namespace(ref) is not np else grid
    _check(s[1:] > s[:-1], "grid collapsed in path precision")
    jets = (
        path.jets(s, 2)
        if hasattr(path, "jets")
        else tuple(path(s, i) for i in range(3))
    )
    xp = _namespace(jets[0])
    for value in jets:
        if (
            value.shape != jets[0].shape
            or value.ndim not in (1, 2)
            or len(value) != len(s)
        ):
            raise ValueError("expected scalar or joint vector per node")
        _check(xp.isfinite(value), "nonfinite path jets")
    if xp is np:
        jets = tuple(np.asarray(a, dtype=float) for a in jets)
    return s, tuple(a.reshape(len(s), -1) for a in jets)


def _blocks(path, constraints, grid, jets, endpoints=None):
    from .constraints import _velocity_nodes, velocity_rows
    from .toppra.constraint import JointVelocityConstraint

    xp = _namespace(jets[0])
    for constraint in constraints:
        if isinstance(constraint, JointVelocityConstraint):
            limits = constraint.limits(grid, jets[1])
            if endpoints is None:
                yield "node", velocity_rows(*limits, xp=xp)
            else:
                first, rest = _velocity_nodes(limits, endpoints, xp)
                yield "node", xp.concatenate((first[None], rest), 0)
        else:
            yield from constraint.blocks(path, grid, jets)


def _terminal(rows):
    """Project free terminal acceleration onto squared speed."""
    lower, upper, static = [], [], []
    for a, b, lo, hi in rows:
        if a == 0:
            static.append((a, b, lo, hi))
            continue
        if a < 0:
            a, b, lo, hi = -a, -b, -hi, -lo
        if np.isfinite(lo):
            lower.append(tuple(map(Fraction, (a, b, lo))))
        if np.isfinite(hi):
            upper.append(tuple(map(Fraction, (a, b, hi))))
    for a, b, lo in lower:
        for c, d, hi in upper:
            slope, bound = a * d - b * c, a * hi - c * lo
            if slope == 0 and bound >= 0:
                continue
            scale = max(abs(slope), abs(bound))
            coefficient, limit = float(slope / scale), float(bound / scale)
            if (slope and not coefficient) or (bound and not limit):
                raise ValueError("unrepresentable terminal projection")
            static.append((0.0, coefficient, -np.inf, limit))
    return static


def _stages(path, constraints, grid):
    from .toppra.constraint import DiscretizationType

    _, jets = _sample(path, grid)
    if _namespace(jets[0]) is not np:
        raise NotImplementedError("exact reachability requires host paths")
    rows = []
    for scheme, block in _blocks(path, constraints, grid, jets):
        if (
            not np.isfinite(block[..., :2]).all()
            or not (block[..., 2] <= block[..., 3]).all()
        ):
            raise ValueError("invalid linear row")
        rows.append(block)
        if scheme == DiscretizationType.Interpolation:
            right = block.copy()
            right[:-1] = block[1:]
            right[:-1, :, 0] += 2 * np.diff(grid)[:, None] * right[:-1, :, 1]
            right[-1] = [0, 0, -1, 1]
            rows.append(right)
    stages = np.concatenate(rows, 1).tolist()
    stages[-1] = _terminal(stages[-1])
    return stages


def _reach(grid, lanes, backend):
    from . import has_cuda

    if backend == "cuda":
        backend = "cuda64"
    if backend not in ("cpu", "cuda32", "cuda64"):
        raise NotImplementedError(f"exact reachability unavailable for {backend}")
    if backend != "cpu" and not has_cuda():
        raise RuntimeError("CUDA reachability unavailable")
    return _native.reachability(grid.tolist(), lanes, backend)


def _sets(values):
    return np.array([(np.nan, np.nan) if pair is None else pair for pair in values])


def _smooth(path, constraints, grid, start, end, mu, backend):
    from . import Problem
    from .constraints import _endpoint
    from .toppra.constraint import DiscretizationType

    s, jets = _sample(path, grid)
    xp = _namespace(s)
    if backend in ("cuda32", "cuda64"):
        if xp is not np and s.dtype != (
            xp.float32 if backend == "cuda32" else xp.float64
        ):
            raise TypeError("requested precision does not match path")
        solver = "cuda"
    else:
        solver = backend
    if (s.dtype == xp.float32 or backend in ("metal", "cuda32")) and any(
        v > 0 and np.float32(v) ** np.float32(2) == 0 for v in (start, end)
    ):
        raise ValueError("squared endpoint speed underflow in solver precision")
    endpoints = tuple(_endpoint(v, s[0] * 0, xp) for v in (start, end))
    kinds = (endpoints[0][0],) + ("free",) * (len(grid) - 2) + (endpoints[1][0],)
    prefix = [v.reshape(1) ** 2 for kind, v in endpoints if kind == "fixed"]
    stages, sides, initial = [], [], []
    for scheme, rows in _blocks(path, constraints, grid, jets, endpoints):
        if scheme == "node":
            initial.append(rows[0].reshape(-1))
        else:
            stages.append(rows[:-1])
            sides.extend([False] * rows.shape[1])
        if scheme == "node" or scheme == DiscretizationType.Interpolation:
            stages.append(rows[1:])
            sides.extend([True] * rows.shape[1])
    prefix.extend(initial)
    topology = ((0, False),) * (sum(len(a) for a in initial) // 4)
    topology += tuple((i, right) for i in range(len(grid) - 1) for right in sides)
    spec = Problem(grid, kinds, topology, mu=mu, backend=solver)
    params = xp.concatenate((*prefix, xp.concatenate(stages, 1).reshape(-1)))
    if xp is np:
        dtype = np.float32 if backend in ("cuda32", "metal") else np.float64
        body = params[kinds.count("fixed") :].reshape(-1, 4)
        if not np.isfinite(body).all():
            from .dynamics import _finite_sides

            if (
                dtype != np.float64
                or not np.isfinite(body[:, :2]).all()
                or np.isnan(body).any()
            ):
                raise ValueError(
                    "one-sided barrier constraints require finite FP64 coefficients"
                )
            _finite_sides(
                2 * np.diff(grid), topology, body, [kind == "stop" for kind in kinds]
            )
        result = spec.solve(params.astype(dtype))
        message = result.status[0]
        return (
            s,
            result.values.astype(float),
            message in ("Converged", "Ok"),
            message,
            result,
        )
    packed, valid = trajectory.solve_with_status(spec, params)
    return s, packed, valid, "", (spec, params)


def _result(path, s, packed, parametrizer, diagnostics, data):
    from .toppra.parametrizer import ParametrizeConstAccel, ParametrizeSpline, _tracing

    x, u = packed[: len(s)], packed[len(s) : -1]
    sd = clock._speeds(_namespace(x), x)
    profile = Profile(s, x, u, packed[-1], sd, u)
    cls = ParametrizeConstAccel if parametrizer == "const_accel" else ParametrizeSpline
    curve = cls(path, s, sd, packed=packed)
    status = RetimeStatus.Traced if _tracing(packed) else RetimeStatus.Ok
    return RetimeResult(status, curve, profile, diagnostics, data)


def _exact(paths, constraints, grid, start, end, backend, parametrizer, return_data):
    lanes = [
        (_stages(path, constraints, grid), (start**2,) * 2, (end**2,) * 2)
        for path in paths
    ]
    results = []
    for path, raw in zip(paths, _reach(grid, lanes, backend)):
        status = RetimeStatus(raw["status"])
        diagnostics = Diagnostics(
            0.0,
            backend,
            *(_sets(raw[k]) for k in ("feasible", "controllable", "reachable")),
            raw["active_ties"],
            raw["monotone_successor"],
            raw["unresolved_predicates"],
            raw["greedy_stop_stage"],
        )
        data = raw if return_data else None
        if status != RetimeStatus.Ok:
            result = RetimeResult(status, None, None, diagnostics, data)
        else:
            packed = np.r_[raw["x"], raw["u"], raw["seconds"]]
            result = _result(path, grid, packed, parametrizer, diagnostics, data)
        results.append(result)
    return results


def retime(
    path,
    constraints,
    *,
    gridpoints=None,
    v_start=0.0,
    v_end=0.0,
    parametrizer="const_accel",
    mu=0.0,
    backend="cpu",
    return_data=False,
):
    """Solve a path or a list of exact paths sharing one grid and constraints.

    Positive mu uses the array backend of the path. Supply a fixed host
    grid for AD. During JAX tracing inspect diagnostics.converged at runtime.
    Exact cuda selects cuda64. Set return_data for raw solver data.
    One-sided host barrier rows require FP64 and finite implied opposite
    bounds. The added redundant sides also contribute to the barrier.
    A successful nonmonotone greedy profile need not minimize time.
    """
    from .toppra.parametrizer import _tracing

    batch = isinstance(path, (list, tuple))
    paths = [_geometry(p) for p in path] if batch else [_geometry(path)]
    if batch and not paths:
        raise ValueError("expected a nonempty path batch")
    if backend not in ("cpu", "metal", "cuda", "cuda32", "cuda64"):
        raise NotImplementedError(f"unsupported backend {backend}")
    if parametrizer not in ("const_accel", "spline"):
        raise NotImplementedError(f"unsupported parametrizer {parametrizer}")
    try:
        constraints = tuple(constraints)
        if (
            not constraints
            or not np.isfinite([mu, v_start, v_end]).all()
            or min(mu, v_start, v_end) < 0
        ):
            raise ValueError(
                "expected paths, constraints and finite nonnegative speeds and mu"
            )
        if any(v > 0 and float(v) ** 2 == 0 for v in (v_start, v_end)):
            raise ValueError("squared endpoint speed underflow")
        grid = _grid(paths[0], gridpoints)
        for other in paths[1:]:
            _grid(other, grid)
        if mu == 0:
            results = _exact(
                paths,
                constraints,
                grid,
                float(v_start),
                float(v_end),
                backend,
                parametrizer,
                return_data,
            )
            return results if batch else results[0]
        if batch:
            raise NotImplementedError("use a single path for positive mu")
        s, packed, valid, message, raw = _smooth(
            paths[0], constraints, grid, v_start, v_end, mu, backend
        )
        diagnostics = Diagnostics(mu, backend, message=message, converged=valid)
        data = raw if return_data else None
        if not _tracing(valid) and not bool(valid):
            status = (
                RetimeStatus.Infeasible
                if message == "Infeasible"
                else RetimeStatus.SolverFailure
            )
            return RetimeResult(status, None, None, diagnostics, data)
        return _result(paths[0], s, packed, parametrizer, diagnostics, data)
    except (ValueError, OverflowError, FloatingPointError) as error:
        invalid = RetimeResult(
            RetimeStatus.InvalidInput,
            None,
            None,
            Diagnostics(mu, backend, message=str(error)),
        )
        return [invalid for _ in paths] if batch else invalid
