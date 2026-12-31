import itertools
import math
from dataclasses import dataclass
from fractions import Fraction
from numbers import Integral, Real

import numpy as np


def _mesh(values):
    points = np.asarray(values, dtype=np.float64)
    if (
        points.ndim != 1
        or points.size < 2
        or not np.isfinite(points).all()
        or not np.all(points[1:] > points[:-1])
    ):
        raise ValueError("expected finite strictly increasing gridpoints")
    return points


def _midpoint(left, right):
    midpoint = 0.5 * (float(left) + float(right))
    return midpoint if np.isfinite(midpoint) else 0.5 * left + 0.5 * right


def _bisect(left, right):
    midpoint = _midpoint(left, right)
    if not left < midpoint < right:
        raise ValueError("no representable interior gridpoint")
    return midpoint


def propose_gridpoints(
    path,
    max_err_threshold=1e-4,
    max_iteration=100,
    max_seg_length=0.05,
    min_nb_points=100,
    gridpoints=None,
):
    for value in (max_err_threshold, max_seg_length):
        if (
            not isinstance(value, Real)
            or isinstance(value, bool)
            or not np.isfinite(value)
            or value <= 0
        ):
            raise ValueError("expected positive finite error and length limits")
    for value, minimum in ((max_iteration, 1), (min_nb_points, 2)):
        if (
            not isinstance(value, Integral)
            or isinstance(value, bool)
            or value < minimum
        ):
            raise ValueError("expected max_iteration >= 1 and min_nb_points >= 2")
    knots = _mesh(path.x if hasattr(path, "x") else path.path_interval)
    points = knots.copy() if gridpoints is None else _mesh(gridpoints).copy()
    if points[0] != knots[0] or points[-1] != knots[-1]:
        raise ValueError("gridpoints must span the path interval")

    for iteration in range(max_iteration):
        additions = []
        for left, right in itertools.pairwise(points):
            length = right - left
            if length > max_seg_length:
                additions.append(_bisect(left, right))
                continue
            midpoint = _midpoint(left, right)
            curvature = np.asarray(path(midpoint, 2), dtype=np.float64)
            error = np.max(np.abs(0.5 * curvature * length**2))
            if not np.isfinite(error):
                raise ValueError("nonfinite midpoint curvature error")
            if error > max_err_threshold:
                additions.append(_bisect(left, right))
        if not additions:
            break
        points = np.sort(np.concatenate((points, additions)))
    if iteration == max_iteration - 1:
        raise ValueError("grid refinement exceeded max_iteration")

    while points.size < min_nb_points:
        additions = [_bisect(a, b) for a, b in itertools.pairwise(points)]
        points = np.sort(np.concatenate((points, additions)))
    return points


@dataclass(frozen=True)
class VelocityGridRound:
    points: int
    probes: int
    interval_calls: int
    max_score: float
    unresolved: int


@dataclass(frozen=True, eq=False)
class VelocityGridResult:
    """Refinement evidence only. No grid status certifies a trajectory."""

    grid: np.ndarray
    history: tuple[VelocityGridRound, ...]
    status: str
    stop_reason: str
    xbound: np.ndarray | None

    @property
    def probes(self):
        return self.history[-1].probes

    def cap_constraint(self, *, v_start, v_end, safety_margin=0.0):
        """Build a solve-only row for this grid, or None if every tangent vanishes.

        Pass the same endpoints and margin to retime. Zero cell caps force
        adjacent stops and preclude finite traversal. A positive margin uses
        the solver's speed_cap policy, which requires finite node bounds.
        """
        from ._endpoints import parse_speed
        from ._margin import validate_margin
        from .toppra.constraint import LinearConstraint

        if self.xbound is None:
            raise ValueError("no resolved caps available")
        upper = self.xbound[:, 1]
        if np.isinf(upper).all():
            return None
        margin = validate_margin(safety_margin, 0)
        if margin and not np.isfinite(upper).all():
            raise ValueError("positive safety_margin requires finite node caps")
        scaled = upper * (1 - margin) ** 2
        if np.any((upper > 0) & (scaled == 0)):
            raise ValueError("squared velocity cap underflow after safety_margin")
        if any(parse_speed(v).x[0] > scaled[i] for i, v in ((0, v_start), (-1, v_end))):
            raise ValueError("endpoint speed conflicts with velocity cap")
        if np.any(scaled == 0):
            raise ValueError("forced stops prevent finite traversal of a capped cell")
        return LinearConstraint(xbound=self.xbound, margin_policy="speed_cap")


def _spread(lo, hi):
    with np.errstate(over="ignore"):
        return float(np.max(np.subtract(hi, lo, out=np.zeros_like(lo), where=lo != hi)))


def _secant_score(a, m, b, samples):
    left, mid, right = samples

    def change(x, y):
        return _spread(np.minimum(x, y), np.maximum(x, y))

    width = Fraction(b) - Fraction(a)
    offset = Fraction(m) - Fraction(a)
    return max(
        change(left, mid) * float(width / offset),
        change(mid, right) * float(width / (width - offset)),
    )


def _squared_cap(band, slopes):
    lo, hi = band
    if np.any(lo > 0) or np.any(hi < 0):
        raise ValueError("caps require velocity bands containing zero")
    ratios = [Fraction(h) / Fraction(d) for h, d in zip(hi, slopes[1]) if d > 0]
    ratios.extend(
        Fraction(lower) / Fraction(d) for lower, d in zip(lo, slopes[0]) if d < 0
    )
    if not ratios:
        return math.inf
    exact = min(ratios) ** 2
    if exact > Fraction(float(np.finfo(float).max)):
        raise ValueError("squared velocity cap overflow")
    value = float(exact)
    if Fraction(value) > exact:
        value = math.nextafter(value, 0)
    if exact and not value:
        raise ValueError("squared velocity cap underflow")
    return value


def _velocity_caps(path, grid, bands):
    from ._enclosure import tangent
    from .enclosed import EnclosedPath, _require_binary64
    from .validation import _pieces, _polynomial

    _require_binary64()
    pieces = _pieces(path)
    if pieces is not None and pieces[1].dtype != np.float64:
        raise ValueError("caps require host float64 polynomial data")
    poly = _polynomial(pieces)
    if poly is None and type(path) is not EnclosedPath:
        raise ValueError("caps require certified tangent bounds")
    upper = np.full(len(grid), np.inf)
    for i, (a, b) in enumerate(itertools.pairwise(grid)):
        if poly is None:
            query = np.array([a, _midpoint(a, b), b])
            slopes, _ = path._boxes(a, b, path.jets(query, 2)[1:])
        else:
            with np.errstate(over="raise", invalid="raise", under="ignore"):
                slopes = tangent(poly, a, b)
                knots, coefficients = poly
                j = np.searchsorted(knots, a)
                if j and knots[j] == a:
                    incoming = tangent(
                        (knots[j - 1 : j + 1], coefficients[j - 1 : j]), a, a
                    )
                    slopes = (
                        np.minimum(slopes[0], incoming[0]),
                        np.maximum(slopes[1], incoming[1]),
                    )
        cap = _squared_cap(bands[a, b], slopes)
        upper[i : i + 2] = np.minimum(upper[i : i + 2], cap)
    return np.column_stack((np.zeros_like(upper), upper))


def _velocity_mesh(path, gridpoints, events, max_points):
    from ._continuous import array
    from .enclosed import EnclosedPath

    grid = _mesh(array(gridpoints))
    domain = array(path.path_interval)
    if not np.array_equal(grid[[0, -1]], domain):
        raise ValueError("gridpoints must span the path interval")
    mandatory = [grid]
    for values in (
        events,
        getattr(path, "breaks", ()),
        getattr(path, "x", ()),
        getattr(path, "knots", ()),
    ):
        extra = array(values)
        if extra.ndim != 1 or not np.all((extra >= domain[0]) & (extra <= domain[1])):
            raise ValueError("expected finite events and knots inside path interval")
        mandatory.append(extra)
    source = path.path if isinstance(path, EnclosedPath) else path
    for spline in getattr(source, "splines", ()):
        get_knots = getattr(spline, "get_knots", None)
        if callable(get_knots):
            knots = array(get_knots())
            if knots.ndim != 1 or not np.isfinite(knots).all():
                raise ValueError("expected finite fitted knots")
            mandatory.append(knots[(knots >= domain[0]) & (knots <= domain[1])])
    grid = np.unique(np.concatenate(mandatory))
    if len(grid) > max_points:
        raise ValueError("mandatory grid exceeds max_points")
    dof = getattr(path, "dof", None)
    if dof is None:
        dof = array(path(grid[0], 1)).size
    return grid, dof


def _velocity_box(provider, a, b, samples, parent, caps):
    from ._continuous import array

    pair = provider(a, b)
    if (
        not isinstance(pair, (tuple, list, np.ndarray))
        or (isinstance(pair, np.ndarray) and pair.ndim == 0)
        or len(pair) != 2
    ):
        raise ValueError("expected lower and upper envelope")
    low, high = map(array, pair)
    if (
        low.shape != samples[0].shape
        or high.shape != low.shape
        or not np.all(low <= high)
    ):
        raise ValueError("invalid envelope shape or order")
    if caps and not np.isfinite([low, high]).all():
        raise ValueError("caps require finite envelopes")
    if parent is not None:
        low = np.maximum(low, parent[0])
        high = np.minimum(high, parent[1])
    observed = np.stack(samples)
    if not np.all((low <= observed) & (observed <= high)):
        raise ValueError("envelope inconsistent with point samples")
    return (low.copy(), high.copy()) if parent is None else (low, high)


def refine_velocity_grid(
    path,
    constraint,
    *,
    gridpoints,
    events=(),
    max_points,
    max_rounds,
    atol,
    mode="sample",
    caps=False,
):
    """Refine a full-domain host FP64 mesh using a tolerance in velocity units.

    Sample mode ranks width times the largest absolute half-cell secant.
    Even a zero score can miss a narrow dip. Interval mode trusts closed
    vlim_interval boxes including jump limits, prioritizing empty common
    bands before column widths. Such cells are unresolved, not infeasible.
    Jumps can exhaust either budget. Each history entry describes the mesh
    before a split or at termination. Probes count distinct point queries.

    Optional interval caps bound nominal affine squared speed only. They
    can slow or prevent a solve. Rebuild after every grid change and verify
    the returned trajectory against the original rows without the caps
    using verify_between_nodes(method="enclose", strict_enclose=True).
    """
    from ._continuous import array
    from .toppra.constraint import JointVelocityConstraintVarying
    from .toppra.constraint.linear_constraint import _limits

    if type(constraint) is not JointVelocityConstraintVarying:
        raise TypeError("expected JointVelocityConstraintVarying")
    if (
        not isinstance(mode, str)
        or mode not in ("sample", "interval")
        or type(caps) is not bool
    ):
        raise ValueError("expected sample or interval mode and boolean caps")
    interval = mode == "interval"
    if caps and not interval:
        raise ValueError("caps require interval mode")
    if interval and not callable(constraint.vlim_interval):
        raise ValueError("interval mode requires vlim_interval")
    for budget in (max_points, max_rounds):
        if (
            not isinstance(budget, Integral)
            or isinstance(budget, (bool, np.timedelta64))
            or budget < 0
        ):
            raise ValueError("expected nonnegative integral budgets")
    if (
        not isinstance(atol, Real)
        or isinstance(atol, (bool, np.timedelta64))
        or not 0 < atol < math.inf
    ):
        raise ValueError("expected positive finite atol")
    grid, dof = _velocity_mesh(path, gridpoints, events, max_points)
    probes = {}
    boxes = {}
    inherited = {}
    bands = {}
    history = []

    def probe(s):
        if s not in probes:
            value = _limits(array(constraint._sample_limit(s)), one_sided=True)
            if len(value) != dof:
                raise ValueError("varying velocity limit dimension mismatch")
            probes[s] = value.copy()
        return probes[s]

    for step in range(int(max_rounds) + 1):
        candidates = []
        unresolved = 0
        maximum = 0.0
        blocked = False
        for a, b in itertools.pairwise(grid):
            try:
                m = _bisect(a, b)
            except ValueError:
                m = None
            samples = (
                [probe(a), probe(b)] if m is None else [probe(a), probe(m), probe(b)]
            )
            empty = False
            if interval:
                if (a, b) not in boxes:
                    low, high = _velocity_box(
                        constraint.vlim_interval,
                        a,
                        b,
                        samples,
                        inherited.pop((a, b), None),
                        caps,
                    )
                    boxes[a, b] = low, high
                    bands[a, b] = high[:, 0], low[:, 1]
                lo, hi = bands[a, b]
                empty = bool(np.any(lo > hi))
                unresolved += empty
                score = _spread(*boxes[a, b])
            else:
                score = math.inf if m is None else _secant_score(a, m, b, samples)
            maximum = max(maximum, score)
            if empty or score > atol:
                if m is None:
                    blocked = True
                else:
                    candidates.append((not empty, -score, a, b, m))
        history.append(
            VelocityGridRound(len(grid), len(probes), len(boxes), maximum, unresolved)
        )
        if not candidates:
            reason = "no_interior" if blocked else "tolerance"
        elif len(grid) == max_points:
            reason = "max_points"
        elif step == max_rounds:
            reason = "max_rounds"
        else:
            chosen = sorted(candidates)[: int(max_points) - len(grid)]
            if interval:
                for _, _, a, b, m in chosen:
                    inherited[a, m] = inherited[m, b] = boxes[a, b]
            grid = np.sort(np.concatenate((grid, [item[-1] for item in chosen])))
            continue
        break
    status = "sampled" if not interval else "unresolved" if unresolved else "interval"
    bounds = _velocity_caps(path, grid, bands) if caps and not unresolved else None
    return VelocityGridResult(grid, tuple(history), status, reason, bounds)
