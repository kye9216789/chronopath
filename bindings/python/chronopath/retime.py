from dataclasses import dataclass, replace
from enum import Enum
from fractions import Fraction
from typing import NamedTuple

import numpy as np

from . import _native, clock, trajectory
from ._endpoints import Speed, parse_speed
from ._margin import MarginError, preflight, tighten, validate_margin
from .grid import _mesh, propose_gridpoints
from .paths import PiecewisePolynomial, _namespace
from .nurbs import DynamicNurbsPath


def __getattr__(name):
    if name == "EnclosureError":
        from .validation import EnclosureError

        return EnclosureError
    raise AttributeError(name)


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
    internode: object = None
    safety_margin: float = 0.0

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


def _path_reference(path, fallback):
    for name in ("ctrlpts", "c"):
        value = getattr(path, name, None)
        xp = _namespace(value)
        if xp.__name__ == "torch":
            if isinstance(value, xp.Tensor) and value.is_floating_point():
                return value
        elif isinstance(value, xp.ndarray) and xp.issubdtype(value.dtype, xp.floating):
            return value
    return fallback


def _propose(path, **options):
    from .toppra.constraint import _like

    interval = np.array([float(v) for v in path.path_interval])
    ref = _path_reference(path, interval)

    class HostPath:
        path_interval = interval

        def __call__(self, s, order):
            return _host(path(_like(s, ref), order))

    return propose_gridpoints(HostPath(), **options)


def _grid(path, gridpoints):
    from .toppra.parametrizer import _tracing

    if gridpoints is None:
        return _propose(path)
    grid = _mesh(_host(gridpoints))
    interval = path.path_interval
    if any(_tracing(v) for v in interval):
        return grid
    interval = [float(v) for v in interval]
    if not np.array_equal(grid[[0, -1]], interval):
        raise ValueError("grid must span path interval")
    return grid


def _sample(path, grid, *, smooth_backend=None):
    from .toppra.constraint import _like
    from .toppra.parametrizer import _check

    ref = _path_reference(path, grid)
    s = _like(grid, ref) if _namespace(ref) is not np else grid
    _check(s[1:] > s[:-1], "grid collapsed in path precision")
    jets = trajectory._path_jets(path, s)
    xp = _namespace(jets[0])
    if smooth_backend is not None:
        from ._smooth_v2 import validate_arrays

        validate_arrays("cpu" if xp is np else smooth_backend, *jets)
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
    from .toppra.constraint import DiscretizationType, JointVelocityConstraint
    from .toppra.constraint.constraint import _canonical_params
    from .toppra.constraint.linear_constraint import _canonical_override, _linear_blocks

    xp = _namespace(jets[0])
    for constraint in constraints:
        callback = _canonical_override(constraint)
        if callback is not None:
            if xp is not np:
                raise NotImplementedError("canonical callbacks require host geometry")
            params = _canonical_params(callback, path, grid)
            yield from _linear_blocks(params, grid, DiscretizationType.Collocation)
        elif isinstance(constraint, JointVelocityConstraint):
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


def _node_rows(path, constraints, grid):
    from .toppra.constraint import DiscretizationType

    _, jets = _sample(path, grid)
    if _namespace(jets[0]) is not np:
        raise NotImplementedError(
            "exact reachability requires host paths; canonical callbacks require host geometry"
        )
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
    return np.ascontiguousarray(np.concatenate(rows, 1), dtype=float)


def _stages(path, constraints, grid):
    stages = _node_rows(path, constraints, grid).tolist()
    stages[-1] = _terminal(stages[-1])
    return stages


def _exact_backend(backend):
    from . import has_cuda

    if backend == "cuda":
        backend = "cuda64"
    if backend not in ("cpu", "cuda32", "cuda64"):
        raise NotImplementedError(f"exact reachability unavailable for {backend}")
    if backend != "cpu" and not has_cuda():
        raise RuntimeError("CUDA reachability unavailable")
    return backend


def _reach(grid, lanes, backend):
    if backend == "cpu" and len(lanes) == 1 and isinstance(lanes[0][0], np.ndarray):
        rows, start, end = lanes[0]
        profiles, sets, flags = _packed(grid, rows[None], start, end)
        return [_raw(profiles[0], sets[0], flags[0])]
    return _native.reachability(grid.tolist(), lanes, _exact_backend(backend))


def _sets(values):
    return np.array([(np.nan, np.nan) if pair is None else pair for pair in values])


def _terminal_feasible(rows, x, xp):
    if xp is np:
        lower, upper = -np.inf, np.inf
        x = Fraction(float(x))
        for a, b, lo, hi in rows.tolist():
            if not np.isfinite([a, b]).all() or not lo <= hi:
                raise ValueError("invalid terminal row")
            if a < 0:
                a, b, lo, hi = -a, -b, -hi, -lo
            offset = Fraction(b) * x
            if not a:
                if not lo <= offset <= hi:
                    return False
                continue
            left = (Fraction(lo) - offset) / Fraction(a) if np.isfinite(lo) else lo
            right = (Fraction(hi) - offset) / Fraction(a) if np.isfinite(hi) else hi
            lower, upper = max(lower, left), min(upper, right)
        return -np.inf < upper and lower < np.inf and lower <= upper

    a, b, lo, hi = (rows[:, i] for i in range(4))
    offset = b * x
    static = a == 0
    divisor = xp.where(static, 1.0, a)
    left = (xp.where(a < 0, hi, lo) - offset) / divisor
    right = (xp.where(a < 0, lo, hi) - offset) / divisor
    lower = xp.where(static, -xp.inf, left).max()
    upper = xp.where(static, xp.inf, right).min()
    return (
        xp.isfinite(rows).all()
        & (lo <= hi).all()
        & (~static | ((lo <= offset) & (offset <= hi))).all()
        & (lower <= upper)
        & (lower < xp.inf)
        & (upper > -xp.inf)
    )


def _enclose_sides(grid, topology, body, kinds, start, end):
    from .dynamics import _finite_sides

    stops = [kind == "stop" for kind in kinds]
    caps = {0: Fraction(float(start) ** 2), len(grid) - 1: Fraction(float(end) ** 2)}
    _finite_sides(2 * np.diff(grid), topology, body, stops, caps=caps)


def _smooth(path, constraints, grid, start, end, mu, backend):
    from . import Problem
    from .constraints import _endpoint
    from .toppra.parametrizer import _tracing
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
    stages, sides, initial, terminal = [], [], [], []
    collocation = False
    for scheme, rows in _blocks(path, constraints, grid, jets, endpoints):
        if scheme == "node":
            initial.append(rows[0].reshape(-1))
        else:
            collocation |= scheme == DiscretizationType.Collocation
            terminal.append(rows[-1])
            stages.append(rows[:-1])
            sides.extend([False] * rows.shape[1])
        if scheme == "node" or scheme == DiscretizationType.Interpolation:
            stages.append(rows[1:])
            sides.extend([True] * rows.shape[1])
    interval = path.path_interval
    feasible = True
    if any(_tracing(v) for v in interval):
        feasible = (s[0] == interval[0]) & (s[-1] == interval[1])
    if collocation:
        feasible = feasible & _terminal_feasible(
            xp.concatenate(terminal, 0), endpoints[1][1] ** 2, xp
        )
    if not _tracing(feasible) and not bool(feasible):
        return s, None, False, "Infeasible", None
    prefix.extend(initial)
    topology = ((0, False),) * (sum(len(a) for a in initial) // 4)
    topology += tuple((i, right) for i in range(len(grid) - 1) for right in sides)
    spec = Problem(grid, kinds, topology, mu=mu, backend=solver)
    params = xp.concatenate((*prefix, xp.concatenate(stages, 1).reshape(-1)))
    if xp is np:
        dtype = np.float32 if backend in ("cuda32", "metal") else np.float64
        body = params[kinds.count("fixed") :].reshape(-1, 4)
        if not np.isfinite(body).all():
            if (
                dtype != np.float64
                or not np.isfinite(body[:, :2]).all()
                or np.isnan(body).any()
            ):
                raise ValueError(
                    "one-sided barrier constraints require finite FP64 coefficients"
                )
            _enclose_sides(grid, topology, body, kinds, start, end)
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
    if _tracing(feasible):
        packed = xp.where(feasible, packed, xp.nan)
    return s, packed, valid & feasible, "", (spec, params)


def _result(path, s, packed, parametrizer, diagnostics, data):
    from .toppra.parametrizer import ParametrizeConstAccel, ParametrizeSpline, _tracing

    x, u = packed[: len(s)], packed[len(s) : -1]
    sd = clock._speeds(_namespace(x), x)
    profile = Profile(s, x, u, packed[-1], sd, u)
    cls = ParametrizeConstAccel if parametrizer == "const_accel" else ParametrizeSpline
    curve = cls(path, s, sd, packed=packed)
    status = RetimeStatus.Traced if _tracing(packed) else RetimeStatus.Ok
    return RetimeResult(status, curve, profile, diagnostics, data)


def _cpu_rows(paths, constraints, grid):
    from .toppra.constraint import (
        DiscretizationType, JointAccelerationConstraint, JointVelocityConstraint,
    )
    from .toppra.constraint.linear_constraint import _canonical_override

    if all(type(c) in (JointVelocityConstraint, JointAccelerationConstraint)
           and _canonical_override(c) is None for c in constraints):
        jets = trajectory._batch_jets(paths, grid)
        if jets is not None:
            blocks = []
            for scheme, block in _blocks(paths[0], constraints, grid, jets):
                blocks.append(block)
                if scheme == DiscretizationType.Interpolation:
                    right = np.empty_like(block)
                    right[:, :-1] = block[:, 1:]
                    right[:, :-1, :, 0] += (2 * np.diff(grid))[:, None] * block[:, 1:, :, 1]
                    right[:, -1] = [0, 0, -1, 1]
                    blocks.append(right)
            return np.ascontiguousarray(np.concatenate(blocks, axis=2), dtype=float)
    lanes = [_node_rows(path, constraints, grid) for path in paths]
    width = max(1, max(lane.shape[1] for lane in lanes))
    if all(lane.shape[1] == width for lane in lanes):
        return np.stack(lanes)
    rows = np.zeros((len(paths), len(grid), width, 4))
    for i, lane in enumerate(lanes):
        rows[i, :, :lane.shape[1]] = lane
    return rows


def _packed(grid, rows, start, end):
    buffer, flags = _native.packed_reachability(
        np.ascontiguousarray(grid, dtype=float), rows, start, end
    )
    values = np.frombuffer(buffer, dtype=float).reshape(len(rows), -1)
    n = len(grid)
    return values[:, :2*n], values[:, 2*n:].reshape(-1, 3, n, 2), flags


def _raw(profile, sets, flags):
    status, ties, monotone, unresolved, stop, count = flags
    return dict(
        status=status, active_ties=ties, monotone_successor=monotone,
        unresolved_predicates=unresolved, greedy_stop_stage=stop,
        x=profile[:count].tolist(), u=profile[count:count+max(0, count-1)].tolist(),
        seconds=float(profile[-1]) if status == "Ok" else None,
        **{key: [None if np.isnan(a) else (float(a), float(b)) for a, b in values]
           for key, values in zip(("feasible", "controllable", "reachable"), sets)},
    )


def _cpu_exact(paths, constraints, grid, start, end, parametrizer, return_data, margin):
    from .toppra.parametrizer import ParametrizeConstAccel

    rows = _cpu_rows(paths, constraints, grid)
    profiles, sets, flags = _packed(grid, rows, start.x, end.x)
    n = len(grid)
    if parametrizer == "const_accel":
        speeds, times, valid = ParametrizeConstAccel._prefixes(grid, profiles)
    results = []
    for i, (path, packed, ranges, info) in enumerate(zip(paths, profiles, sets, flags)):
        status, ties, monotone, unresolved, stop, _ = info
        diagnostics = Diagnostics(
            0.0, "cpu", *ranges, ties, monotone, unresolved, stop, safety_margin=margin
        )
        data = _raw(packed, ranges, info) if return_data else None
        if status != "Ok":
            result = RetimeResult(RetimeStatus(status), None, None, diagnostics, data)
        elif parametrizer == "spline":
            result = _result(path, grid, packed, parametrizer, diagnostics, data)
        elif not valid[i]:
            result = RetimeResult(
                RetimeStatus.InvalidInput, None, None, diagnostics, data
            )
        else:
            curve = ParametrizeConstAccel._from_prefix(path, grid, packed, times[i])
            u = packed[n:-1]
            profile = Profile(grid, packed[:n], u, packed[-1], speeds[i], u)
            result = RetimeResult(RetimeStatus.Ok, curve, profile, diagnostics, data)
        results.append(result)
    return results


def _exact(
    paths, constraints, grid, start, end, backend, parametrizer, return_data, margin
):
    if backend == "cpu":
        return _cpu_exact(
            paths, constraints, grid, start, end, parametrizer, return_data, margin
        )
    lanes = [(_stages(path, constraints, grid), start.x, end.x) for path in paths]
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
            safety_margin=margin,
        )
        data = raw if return_data else None
        if status != RetimeStatus.Ok:
            result = RetimeResult(status, None, None, diagnostics, data)
        else:
            packed = np.r_[raw["x"], raw["u"], raw["seconds"]]
            result = _result(path, grid, packed, parametrizer, diagnostics, data)
        results.append(result)
    return results


def _conic(path, constraints, grid, start, end, mu, backend, parametrizer, return_data):
    from .cone import solve_cone_barrier, solve_cone_reachability
    from .toppra.constraint._cone import cone_rows
    from .toppra.constraint._terminal import _certify_terminal_u

    solver = _exact_backend(backend)
    start_x, end_x = start.x[0], end.x[0]
    fixed = {0: start_x, len(grid) - 1: end_x} if mu else None

    def failure(status, message):
        return RetimeResult(
            status,
            None,
            None,
            Diagnostics(mu, backend, message=message, converged=False),
        )

    try:
        rows = cone_rows(
            path,
            constraints,
            grid,
            fixed=fixed,
            endpoint=end_x if end.is_point else None,
            dtype=np.float32 if backend == "cuda32" else float,
        )
    except ArithmeticError as error:
        return failure(RetimeStatus.UnresolvedPredicate, str(error))
    if rows is None:
        return failure(RetimeStatus.Infeasible, "Infeasible fixed endpoint")
    linear, cones, *terminal = rows
    args = (grid, linear, cones)
    if mu:
        try:
            raw = solve_cone_barrier(*args, start_x, end_x, mu=mu, backend=solver)
        except ValueError as error:
            if not str(error).startswith("cone: "):
                raise
            status = (
                RetimeStatus.Infeasible
                if "Infeasible" in str(error)
                else RetimeStatus.SolverFailure
            )
            return RetimeResult(
                status,
                None,
                None,
                Diagnostics(mu, backend, message=str(error), converged=False),
            )
        diagnostics = Diagnostics(mu, backend, message=raw.status, converged=True)
    else:
        raw = solve_cone_reachability(*args, start.x, end.x, backend=solver)
        diagnostics = Diagnostics(
            mu,
            backend,
            _sets(raw.feasible),
            _sets(raw.controllable),
            _sets(raw.reachable),
            message=raw.status,
        )
        if raw.status != "Ok":
            status = RetimeStatus._value2member_map_.get(
                raw.status, RetimeStatus.SolverFailure
            )
            return RetimeResult(
                status, None, None, diagnostics, raw if return_data else None
            )
    if not _certify_terminal_u(raw.x[-1], *terminal):
        return failure(RetimeStatus.UnresolvedPredicate, "Uncertified terminal speed")
    return _result(
        path,
        grid,
        np.r_[raw.x, raw.u, raw.seconds],
        parametrizer,
        diagnostics,
        raw if return_data else None,
    )


def retime(
    path,
    constraints,
    *,
    gridpoints=None,
    v_start: Speed = 0.0,
    v_end: Speed = 0.0,
    parametrizer="const_accel",
    mu=0.0,
    backend="cpu",
    return_data=False,
    certify: str | None = None,
    strict_enclose: bool = False,
    safety_margin: float = 0.0,
):
    """Solve a path or a list of exact paths sharing one grid and constraints.

    Endpoint path speeds are scalars, closed (lower, upper) pairs or "free".
    None as the upper bound means unbounded. The safety_margin option scales joint velocity
    and acceleration limits by 1 - safety_margin for the solve alone.
    Linear and torque constraints reject positive margins unless their
    margin_policy explicitly keeps them unchanged. For standalone xbound,
    "speed_cap" multiplies the upper side by (1 - safety_margin)**2 and
    preserves the lower side. Tensor caps require a matching FP64 path,
    positive mu and an explicit host grid.
    Certification checks the original limits, including the last executed u.
    With certify="enclose", strict_enclose raises EnclosureError after all
    available trajectories are checked. Inspect error.result for original
    statuses. Solver failures without a trajectory have no report.

    Positive mu uses the array backend of the path. Supply a fixed host
    grid for AD. During JAX tracing inspect diagnostics.converged at runtime.
    Exact cuda selects cuda64. Set return_data for raw solver data.
    One-sided host barrier rows require FP64 and finite implied opposite
    bounds. The added redundant sides also contribute to the barrier.
    A successful nonmonotone greedy profile need not minimize time.
    """
    from .validation import _validate_strict, _require_proof

    _validate_strict(strict_enclose, certify, "certify")
    batch = isinstance(path, (list, tuple))
    paths = [_geometry(p) for p in path] if batch else [_geometry(path)]
    if batch and not paths:
        raise ValueError("expected a nonempty path batch")
    if mu > 0 and backend == "mps":
        raise ValueError("smooth endpoints require FP64 CPU or CUDA")
    if backend not in ("cpu", "metal", "cuda", "cuda32", "cuda64"):
        raise NotImplementedError(f"unsupported backend {backend}")
    if parametrizer not in ("const_accel", "spline"):
        raise NotImplementedError(f"unsupported parametrizer {parametrizer}")
    margin = validate_margin(safety_margin, mu)
    constraints = tuple(constraints)

    from .enclosed import EnclosedPath
    from .toppra.constraint import JointTorqueConstraint, RobustLinearConstraint

    if any(isinstance(p, EnclosedPath) and p.frame != "joint" for p in paths):
        for constraint in constraints:
            if isinstance(constraint, RobustLinearConstraint):
                constraint = constraint.base_constraint
            if isinstance(constraint, JointTorqueConstraint):
                raise ValueError("joint torque requires a joint frame")

    def invalid(error):
        result = RetimeResult(
            RetimeStatus.InvalidInput,
            None,
            None,
            Diagnostics(mu, backend, message=str(error), safety_margin=margin),
        )
        return [result for _ in paths] if batch else result

    from ._endpoints import needs_smooth_bounds
    from ._smooth_v2 import bounds, validate_inputs
    from .toppra.constraint.constraint import _is_conic

    ref = _path_reference(path, None) if mu > 0 else None
    tensor_cap, cap_nodes = preflight(constraints, margin, ref, gridpoints)
    extended = mu > 0 and (
        margin
        or tensor_cap
        or any(map(needs_smooth_bounds, (v_start, v_end)))
        or (_namespace(ref) is not np and any(map(_is_conic, constraints)))
    )
    if extended:
        start, end = bounds(v_start), bounds(v_end)
        validate_inputs(path, constraints, backend, ref, start, end)
    else:
        try:
            start, end = parse_speed(v_start), parse_speed(v_end)
        except ValueError as error:
            return invalid(error)

    if certify is not None:
        from .validation import _physical_constraints, verify_between_nodes

        if certify not in ("sample", "enclose") or parametrizer != "const_accel":
            raise ValueError("expected sample or enclose with constant acceleration")
        _physical_constraints(constraints, enclose=certify == "enclose")

    try:
        result = _solve(
            paths,
            batch,
            constraints,
            gridpoints,
            start,
            end,
            parametrizer,
            mu,
            backend,
            return_data,
            margin,
            cap_nodes,
        )
    except MarginError:
        raise
    except (ValueError, OverflowError, FloatingPointError) as error:
        if extended and isinstance(error, ValueError):
            raise
        return invalid(error)

    if certify is not None:
        verification = constraints
        if margin:
            from copy import copy
            from .toppra.constraint import JointVelocityConstraintVarying

            verification = tuple(
                copy(c) if type(c) is JointVelocityConstraintVarying else c
                for c in constraints
            )

        def checked(r):
            if r.trajectory is None:
                return r
            report = verify_between_nodes(
                r.trajectory.path, r.trajectory, verification, method=certify
            )
            return replace(r, diagnostics=replace(r.diagnostics, internode=report))

        result = (
            [checked(r) for r in result]
            if isinstance(result, list)
            else checked(result)
        )
        if strict_enclose:
            lanes = result if batch else (result,)
            _require_proof(tuple(r.diagnostics.internode for r in lanes), result)

    return result


def _solve(
    paths,
    batch,
    constraints,
    gridpoints,
    start,
    end,
    parametrizer,
    mu,
    backend,
    return_data,
    margin,
    cap_nodes,
):
    from .toppra.parametrizer import _tracing
    from .toppra.constraint.constraint import _validate_constraints, _is_conic

    if not constraints or not np.isfinite(mu) or mu < 0:
        raise ValueError("expected constraints and finite nonnegative mu")
    if margin:
        constraints = tighten(constraints, margin)
    grid = _grid(paths[0], gridpoints)
    if cap_nodes is not None and cap_nodes != len(grid):
        raise MarginError("expected one xbound row per gridpoint")
    for other in paths[1:]:
        _grid(other, grid)
    _validate_constraints(constraints)
    if batch and mu:
        raise NotImplementedError("use a single path for positive mu")
    if mu and isinstance(start, tuple):
        from ._smooth_v2 import facade

        return facade(
            paths[0],
            constraints,
            grid,
            start,
            end,
            mu,
            backend,
            parametrizer,
            return_data,
            margin,
        )
    if any(map(_is_conic, constraints)):
        results = [
            _conic(
                p,
                constraints,
                grid,
                start,
                end,
                mu,
                backend,
                parametrizer,
                return_data,
            )
            for p in paths
        ]
        return results if batch else results[0]
    if mu == 0:
        results = _exact(
            paths,
            constraints,
            grid,
            start,
            end,
            backend,
            parametrizer,
            return_data,
            margin,
        )
        return results if batch else results[0]
    s, packed, valid, message, raw = _smooth(
        paths[0], constraints, grid, start.lo, end.lo, mu, backend
    )
    diagnostics = Diagnostics(mu, backend, message=message, converged=valid)
    data = raw if return_data else None
    if not _tracing(valid) and not bool(valid):
        status = (
            RetimeStatus.Infeasible
            if message in ("Infeasible", "Phase(Infeasible)")
            else RetimeStatus.SolverFailure
        )
        return RetimeResult(status, None, None, diagnostics, data)
    return _result(paths[0], s, packed, parametrizer, diagnostics, data)
