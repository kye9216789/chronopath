"""Sampled host refinement for raw path constraints."""

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np

from ._endpoints import parse_speed
from ._smooth_v2 import solve
from .grid import _bisect, _mesh


@dataclass(frozen=True)
class RowViolation:
    """Largest sampled excess on a stage, in the original row's units."""

    stage: int
    position: float
    family: str
    row: int
    value: float
    bound: float
    excess: float


@dataclass(frozen=True)
class GridCheck:
    """One grid solve. Violations are empty on solver failure too."""

    grid: np.ndarray
    discretization: str
    solver_status: str
    violations: tuple[RowViolation, ...]


@dataclass(frozen=True)
class RefinementResult:
    """Only sampled success carries a profile. Checks start with collocation."""

    status: str
    profile: np.ndarray | None
    checks: tuple[GridCheck, ...]

    @property
    def grid(self):
        return self.checks[-1].grid


def _budget(value, minimum):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError("expected integer budget")
    value = int(value)
    if not minimum <= value <= np.iinfo(np.intp).max:
        raise ValueError(f"expected representable integer budget >= {minimum}")
    return value


def _rows(evaluate, positions, expected=None):
    fields = evaluate(positions.copy())
    if (
        not isinstance(fields, dict)
        or not fields
        or fields.keys() - {"linear", "velocity"}
    ):
        raise ValueError("expected a dict with linear and/or velocity rows")
    result = {}
    for name, values in fields.items():
        count = 5 if name == "linear" else 3
        if not isinstance(values, tuple) or len(values) != count:
            raise ValueError(f"expected {count} arrays for {name}")
        first = values[0]
        if (
            not isinstance(first, np.ndarray)
            or first.ndim != 2
            or first.shape[0] != positions.size
            or not first.shape[1]
        ):
            raise ValueError(f"expected (positions, rows) for {name}")
        for a in values:
            if np.ma.is_masked(a):
                raise ValueError(f"masked entries in {name} rows")
            if (
                not isinstance(a, np.ndarray)
                or a.dtype != np.float64
                or a.shape != first.shape
                or not np.isfinite(a).all()
            ):
                raise ValueError(
                    f"expected matching finite NumPy FP64 arrays for {name}"
                )
        if np.any(values[-2] > values[-1]):
            raise ValueError(f"reversed {name} bounds")
        result[name] = tuple(np.asarray(a) for a in values)
    if expected is not None and (
        result.keys() != expected.keys()
        or any(v[0].shape[1] != expected[k][0].shape[1] for k, v in result.items())
    ):
        raise ValueError("constraint families and row counts must remain constant")
    return result


def _check(grid, profile, evaluate, fields, samples, atol):
    n = len(grid)
    x, u = profile[:n], profile[n:-1]
    width = max(values[0].shape[1] for values in fields.values())
    if (n - 1) * (samples + 2) * width * x.itemsize > np.iinfo(np.intp).max:
        raise ValueError("sample array exceeds addressable size")
    positions = np.linspace(grid[:-1], grid[1:], samples + 2, axis=1)
    if not np.all(np.diff(positions) > 0):
        raise ValueError("insufficient resolution for interior samples")
    points, indices = np.unique(positions.ravel(), return_inverse=True)
    rows = _rows(evaluate, points, fields)
    speed2 = x[:-1, None] + 2 * u[:, None] * (positions - grid[:-1, None])
    speed2[:, -1] = x[1:]
    if not np.isfinite(speed2).all() or np.any(speed2 < 0):
        raise FloatingPointError("invalid squared speed")
    worst = {}
    for name, arrays in rows.items():
        *coeff, lo, hi = (v[indices] for v in arrays)
        if name == "velocity":
            values = coeff[0] * np.sqrt(speed2.reshape(-1, 1))
        else:
            a, b, c = coeff
            values = (
                a * np.repeat(u, samples + 2)[:, None] + b * speed2.reshape(-1, 1) + c
            )
        excess = np.maximum(lo - values, values - hi)
        if not np.isfinite(excess).all():
            raise FloatingPointError("nonfinite constraint residual")
        stages = excess.reshape(n - 1, -1)
        for i in np.flatnonzero(stages.max(axis=1) > atol):
            j, k = divmod(int(stages[i].argmax()), values.shape[1])
            p = i * (samples + 2) + j
            bound = lo[p, k] if values[p, k] < lo[p, k] else hi[p, k]
            if i not in worst or worst[i].excess < excess[p, k]:
                worst[i] = RowViolation(
                    int(i),
                    float(positions[i, j]),
                    name,
                    k,
                    float(values[p, k]),
                    float(bound),
                    float(excess[p, k]),
                )
    return tuple(sorted(worst.values(), key=lambda v: -v.excess))


def _candidate(grid, fields, start, end, mu, mode):
    from .constraints import compile_constraints

    spec, packed = compile_constraints(
        grid,
        **fields,
        start=start,
        end=end,
        mu=float(mu),
        xp=np,
        backend="cpu",
        discretization=mode,
    )
    profile, code = solve(spec, packed)
    status = (
        "ok",
        "invalid_input",
        "grid_infeasible",
        "boundary_only",
        "unbounded",
        "unresolved",
        "nonconverged",
        "numerical_failure",
    )[int(code)]
    if status == "ok" and not np.isfinite(profile).all():
        status = "numerical_failure"
    return profile, status


def refine_constraints(
    grid,
    evaluate,
    *,
    start,
    mu,
    end="free",
    interior_samples=31,
    max_rounds=6,
    max_nodes=129,
    atol=1e-8,
):
    """Solve and sample-check one FP64 CPU profile, without gradients.

    Pass a deterministic callable of sorted unique positions returning a dict
    of velocity=(q_s, lo, hi) and/or linear=(a, b, c, lo, hi). Bounds
    apply to q_s * sqrt(x) and a*u + b*x + c respectively. Every entry
    must be a finite NumPy float64 array of shape (positions, rows). Keep
    row counts fixed. Masked entries are invalid. Include known spline knots
    and jumps in the initial grid. Both adjacent accelerations use the same
    node rows. At jumps, supply rows covering both one-sided limits.
    Packed or node-only data cannot supply interior rows.

    >>> import numpy as np
    >>> from chronopath import refine_constraints
    >>> def rows(s):
    ...     one = np.ones((len(s), 1))
    ...     return dict(velocity=(one, -2*one, 2*one),
    ...                 linear=(one, 0*one, 0*one, -one, one))
    >>> result = refine_constraints([0., .5, 1.], rows, start=1., mu=.003)
    >>> result.status
    'sampled'

    The start is a nonnegative speed, the end is free and mu is positive.
    Check the left-node solve first. On violations try interpolation, then
    bisect offending stages up to max_rounds times. Without a candidate,
    retry grid infeasibility or boundary-only results by subdivision.
    A grid failure does not establish physical infeasibility.

    Allow up to max_rounds + 2 solves. Each successful solve checks
    (nodes - 1) * (interior_samples + 1) + 1 distinct positions. Temporary
    row storage scales with positions times rows. Both computation time and
    trajectory duration can increase.

    Only 'sampled' returns [x, u, T]. It checks both endpoints and equally
    spaced interiors per stage to absolute atol in each row's own units.
    Narrow peaks and jumps can be missed. This is no continuous proof.
    On 'node_limit', 'round_limit' or 'solver_failure', inspect checks for
    solver outcomes and prior witnesses. Invalid inputs raise ValueError.
    """
    if not callable(evaluate):
        raise ValueError("expected a callable constraint evaluator")
    if not isinstance(end, str) or end != "free" or not isinstance(start, Real):
        raise ValueError("expected a fixed start speed and free end")
    start = parse_speed(start).lo
    for value in (mu, atol):
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not np.isfinite(value)
        ):
            raise ValueError("expected finite mu and atol")
    if mu <= 0 or atol < 0:
        raise ValueError("expected positive mu and nonnegative atol")
    if np.ma.is_masked(grid) or (
        isinstance(grid, (list, tuple)) and any(np.ma.is_masked(s) for s in grid)
    ):
        raise ValueError("masked gridpoints are invalid")
    if np.iscomplexobj(grid):
        raise ValueError("expected real gridpoints")
    grid = _mesh(grid).copy()
    interior_samples = _budget(interior_samples, 1)
    max_rounds = _budget(max_rounds, 0)
    max_nodes = _budget(max_nodes, len(grid))
    checks = []
    mode = "collocation"
    initial = fields = _rows(evaluate, grid)
    rounds = 0
    while True:
        profile, status = _candidate(grid, fields, start, end, mu, mode)
        violations = ()
        if status == "ok":
            violations = _check(grid, profile, evaluate, fields, interior_samples, atol)
        checks.append(GridCheck(grid, mode, status, violations))
        if status == "ok" and not violations:
            return RefinementResult("sampled", profile, tuple(checks))
        if mode == "collocation":
            mode = "interpolation"
            continue
        if status not in ("ok", "grid_infeasible", "boundary_only"):
            return RefinementResult("solver_failure", None, tuple(checks))
        if rounds == max_rounds:
            return RefinementResult("round_limit", None, tuple(checks))
        room = max_nodes - len(grid)
        if not room:
            return RefinementResult("node_limit", None, tuple(checks))
        targets = violations or (checks[0].violations if rounds == 0 else ())
        stages = [v.stage for v in targets] if targets else np.argsort(-np.diff(grid))
        mids = [_bisect(grid[i], grid[i + 1]) for i in stages[:room]]
        grid = np.sort(np.concatenate((grid, mids)))
        fields = _rows(evaluate, grid, initial)
        rounds += 1
