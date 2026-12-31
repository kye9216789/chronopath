"""Physical checks for profiles with piecewise constant path acceleration."""

from dataclasses import dataclass
from fractions import Fraction
from math import inf, isfinite, nextafter

import numpy as np

from . import _native
from .clock import _stage_data
from .grid import _mesh
from .enclosed import EnclosedPath, _finite, _require_binary64
from .paths import PiecewisePolynomial, _namespace
from .retime import Profile, _host, _path_reference


@dataclass(frozen=True)
class StageIssue:
    """Original zero-based constraint identity or a shared path, clock or native blocker.

    Row identifies a joint or canonical inequality. For a side bound it is
    (field, side), with u/x and lower/upper each numbered from zero.
    """

    index: int | None
    constraint_type: str | None
    kind: str
    code: str
    detail: str
    row: int | tuple[int, int] | None = None


@dataclass(frozen=True)
class UnprovenConstraint(StageIssue):
    stages: tuple[int, ...] = ()


@dataclass(frozen=True)
class StageReport:
    stage: int
    verdict: str
    sampled_margin: float
    witness: float | None
    exact_witness: Fraction | None
    reasons: tuple[str, ...] = ()
    witness_row: str | None = None
    issues: tuple[StageIssue, ...] = ()


@dataclass(frozen=True)
class InterNodeReport:
    stages: tuple[StageReport, ...]

    @property
    def verdict(self):
        return (
            "violated"
            if self.violated_stages
            else "sampled"
            if self.sampled_stages
            else "proven"
        )

    @property
    def witness(self):
        return next((r.witness for r in self.stages if r.witness is not None), None)

    @property
    def worst_sampled_margin(self):
        return min(r.sampled_margin for r in self.stages)

    def _count(self, verdict):
        return sum(r.verdict == verdict for r in self.stages)

    proven_stages = property(lambda self: self._count("proven"))
    sampled_stages = property(lambda self: self._count("sampled"))
    violated_stages = property(lambda self: self._count("violated"))
    proven_count = proven_stages
    sampled_count = sampled_stages
    violated_count = violated_stages

    @property
    def unproven_constraints(self) -> tuple[UnprovenConstraint, ...]:
        """Group identical issues across stages. Absence alone does not imply proof."""
        groups = {}
        for stage in self.stages:
            for issue in stage.issues:
                groups.setdefault(issue, []).append(stage.stage)
        return tuple(
            UnprovenConstraint(**vars(issue), stages=tuple(indices))
            for issue, indices in groups.items()
        )


class EnclosureError(RuntimeError):
    """Proof failed on available reports. Batch reports retain None for failed solves."""

    def __init__(self, reports, result=None):
        self.result = result
        self.reports = reports
        batch = isinstance(result, list)
        self.report = None if batch else reports[0]
        failures = {
            i: report
            for i, report in enumerate(reports)
            if report is not None and report.verdict != "proven"
        }
        self.failing_indices = tuple(failures) if batch else ()
        self.unproven_constraints = tuple(
            issue
            for report in failures.values()
            for issue in report.unproven_constraints
        )
        descriptions = [
            (f"lane {i} " if batch else "")
            + ("violated" if report.verdict == "violated" else "sampled (unresolved)")
            for i, report in failures.items()
        ]
        super().__init__("Enclosure failed: " + ", ".join(descriptions))

    def __reduce__(self):
        return type(self), (self.reports, self.result)


def _validate_strict(strict, mode, option):
    if not isinstance(strict, bool):
        raise TypeError("strict_enclose must be a bool")
    if strict and mode != "enclose":
        raise ValueError(f"strict_enclose requires {option}='enclose'")


def _require_proof(reports, result=None):
    if any(r is not None and r.verdict != "proven" for r in reports):
        raise EnclosureError(reports, result)


@dataclass(frozen=True)
class RefinementRound:
    nodes: int
    inequalities: int
    mu: float
    warm: bool
    status: str
    budget: str
    gap: dict
    violations: int
    unresolved: int


@dataclass(frozen=True)
class RefinementResult:
    termination: str
    history: tuple[RefinementRound, ...]
    gridpoints: np.ndarray | None
    profile: Profile | None
    report: InterNodeReport | None

    @property
    def budget(self):
        return self.history[-1].budget if self.history else None


def _rounding_interval(value, dtype):
    value = float(value)
    center = Fraction(value)
    lower, upper = nextafter(value, -inf), nextafter(value, inf)
    if dtype == np.float32:
        lower, upper = map(
            float, np.nextafter(np.float32(value), np.array([-inf, inf], np.float32))
        )
    left = value - lower if isfinite(lower) else upper - value
    right = upper - value if isfinite(upper) else value - lower
    return center - Fraction(left) / 2, center + Fraction(right) / 2


def _consistent_exports(spans, x, u, x_dtype, u_dtype):
    if np.array_equal(u, (np.diff(x) / spans).astype(u_dtype)):
        return True
    lo = hi = Fraction(x[0])
    for i, (span, accel) in enumerate(zip(spans, u)):
        a, b = _rounding_interval(accel, u_dtype)
        lo += a * Fraction(span)
        hi += b * Fraction(span)
        if i + 2 == len(x) or x[i + 1] == 0:
            if not lo < Fraction(x[i + 1]) < hi:
                return False
            lo = hi = Fraction(x[i + 1])
        else:
            left, right = _rounding_interval(x[i + 1], x_dtype)
            lo, hi = max(lo, left), min(hi, right)
            if lo >= hi:
                return False
    return True


def _device_acceleration(s, x, u, total):
    nodes = s.astype(np.float32)
    lower = (s + np.nextafter(nodes, -inf).astype(float)) / 2
    upper = (s + np.nextafter(nodes, inf).astype(float)) / 2
    narrow = (2 * (lower[1:] - upper[:-1])).astype(np.float32)
    wide = (2 * (upper[1:] - lower[:-1])).astype(np.float32)
    delta = np.diff(x.astype(np.float32))
    moving = delta != 0
    if (u[~moving] != 0).any():
        return False
    resolved = moving & (narrow > 0) & np.isfinite(wide)
    direct = (np.diff(x) / (2 * np.diff(s))).astype(np.float32)
    a = delta[resolved] / narrow[resolved]
    b = delta[resolved] / wide[resolved]
    speed = np.sqrt(x)
    implied_dt = np.diff(speed)[resolved] / u[resolved]
    dt = np.diff(s) / ((speed[:-1] + speed[1:]) * 0.5)
    return (
        (np.abs(implied_dt - dt[resolved]) <= _clock_tolerance(total, len(s))).all()
        and np.array_equal(u[~resolved], direct[~resolved])
        and np.isfinite(a).all()
        and (np.minimum(a, b) <= u[resolved]).all()
        and (u[resolved] <= np.maximum(a, b)).all()
    )


def _clock_tolerance(total, nodes):
    return 2 * nodes * float(np.finfo(np.float32).eps) * total


def _check_clock(s, x, total, value, single):
    speed = np.sqrt(x)
    dt = np.diff(s) / ((speed[:-1] + speed[1:]) * 0.5)
    ends = np.cumsum(dt)
    if (
        not np.isfinite(ends).all()
        or not (dt > 0).all()
        or not (np.diff(ends) > 0).all()
    ):
        raise ValueError("invalid stage duration")
    valid = total == ends[-1]
    if single:
        valid = abs(total - ends[-1]) <= _clock_tolerance(ends[-1], len(s))
    xp = _namespace(value.s)
    if xp is np and (
        _host(value.s).dtype != np.float32 or not (single or hasattr(value, "times"))
    ):
        prefix = ends
        v = speed
    else:
        grid = value.s
        v = xp.sqrt(value.x if hasattr(value, "x") else value.packed[: len(s)])
        durations = (grid[1:] - grid[:-1]) / ((v[:-1] + v[1:]) * 0.5)
        prefix = _host(xp.cumsum(durations, -1))
        if xp.__name__ == "jax.numpy" and not single:
            valid |= total == prefix[-1]
    if hasattr(value, "times"):
        times = _host(value.times)
        if (
            times.shape != s.shape
            or times[0] != 0
            or times[-1] != total
            or not (times[1:] > times[:-1]).all()
            or not np.array_equal(times[1:-1], prefix[:-1])
        ):
            raise ValueError("inconsistent packed trajectory timing")
    if not valid:
        raise ValueError("inconsistent packed profile timing")
    times = np.r_[0.0, prefix[:-1].astype(float), total]
    if not (np.diff(times) > 0).all():
        raise ValueError("invalid stage duration")
    return _host(v).astype(float), times, prefix.dtype == np.float32


def _outward(value, direction):
    rounded = float(value)
    if (direction > 0 and rounded < value) or (direction < 0 and rounded > value):
        return nextafter(rounded, direction)
    return rounded


def _clock_errors(origin, speed, rate, elapsed, dtype):
    """Propagate round-to-nearest errors at the same representable offset.

    Bound each operation by unit roundoff times its input magnitude plus
    the smallest normal, using rational arithmetic throughout. Keep the
    displacement error separate for checking the final addition's bin.
    """
    info = np.finfo(dtype)
    unit = Fraction(float(info.eps)) / 2
    tiny = Fraction(float(info.tiny))

    def rounded(magnitude, error=0):
        if magnitude + error > float(info.max):
            raise OverflowError
        return error + unit * (magnitude + error) + tiny

    change = rate * elapsed
    dw = rounded(max(speed, abs(speed + change)), rounded(abs(change)))
    half_error = tiny if abs(rate) < 2 * tiny else 0
    product = rounded(abs(change) / 2, half_error * elapsed)
    mean = rounded(max(speed, speed + change / 2), product)
    if rate < 0 and speed + change / 2 < mean:
        return None
    peak = min(elapsed, speed / -rate) if rate < 0 else elapsed
    distance = (speed + rate * peak / 2) * peak
    displacement = rounded(distance, mean * elapsed)
    ds = rounded(abs(origin) + distance, displacement)
    if rate >= 0:
        intermediates = rate / 2, change / 2, speed + change / 2, distance
        if all(float(dtype(float(x))) == x for x in intermediates):
            displacement = 0
    return distance + displacement, ds, dw


def _execution_bounds(grid, start, stop, rate, times, dtype, final):
    """Enclose position and the error in w² - 2u(s - s0) for a whole stage.

    The forward displacement is nonnegative once the rounded mean speed
    is bounded below by zero. At a terminal stop, the reverse displacement
    must stay inside this same stage, or the proof is withheld. The terminal
    time itself uses the knot directly, so forward offsets exclude it.
    """
    left, knot = map(Fraction, grid)
    dt = Fraction(times[1]) - Fraction(times[0])
    last = times[1] if dtype == np.float32 else nextafter(times[1], times[0])
    if final and dtype == np.float32 and float(dtype(times[1])) == times[1]:
        last = np.nextafter(dtype(times[1]), dtype(times[0]))
    elapsed = Fraction(float(dtype(last) - dtype(times[0])))
    errors = _clock_errors(left, start, rate, elapsed, dtype)
    if errors is None:
        return None
    distance, ds, dw = errors
    end = start + rate * elapsed
    maximum = max(start, abs(end), stop)
    rounded_end = dtype(float(start)) + dtype(float(rate)) * dtype(float(elapsed))
    if rate < 0 and min(end, float(rounded_end)) <= dw:
        if final:
            if stop:
                return None
            info = np.finfo(dtype)
            time_error = Fraction(float(info.eps)) * dt + Fraction(float(info.tiny))
            earliest = (start - dw) / -rate
            reverse = max(0, dt - earliest + 2 * time_error)
            _, back_s, back_w = _clock_errors(knot, stop, -rate, reverse, dtype)
            if knot + rate * reverse**2 / 2 - back_s < left:
                return None
            ds, dw = max(ds, back_s), max(dw, back_w)
            maximum = max(maximum, -rate * reverse)
        elif end < 0 or rounded_end < 0:
            return None
    error = 2 * abs(rate) * ds + (2 * maximum + dw) * dw
    reached = left + distance
    if reached > float(np.finfo(dtype).max):
        return None
    right = dtype(float(reached))
    if float(right) < reached:
        _, midpoint = _rounding_interval(right, dtype)
        if reached >= midpoint:
            right = np.nextafter(right, dtype(inf))
    if -np.finfo(dtype).tiny < right < 0:
        right = 0
    origins = start**2, stop**2 - 2 * rate * (knot - left)
    return max(float(right), grid[1]), min(origins) - error, max(origins) + error


def _at_rest(poly, limits, left, right, rate):
    """Bound acceleration at zero speed by the cubic tangent's Bernstein hull."""
    if poly is None:
        return False
    if "vlim" in limits:
        lo, hi = limits["vlim"].T
        if (lo > 0).any() or (hi < 0).any():
            return False
    if "alim" not in limits:
        return True
    knots, coefficients = poly
    for i, row in enumerate(coefficients):
        if knots[i] > right or knots[i + 1] <= left:
            continue
        a = Fraction(max(left, knots[i])) - Fraction(knots[i])
        b = Fraction(min(right, knots[i + 1])) - Fraction(knots[i])
        for coeff, (lo, hi) in zip(row, limits["alim"]):
            for t, h in ((a, b - a), (b, a - b)):
                tangent, curvature = _segment_jets(coeff, t)
                for value in (tangent, tangent + h * curvature / 3):
                    if not float(lo) <= rate * value <= float(hi):
                        return False
    return True


def _clock_stage(model, poly, limits, left, rate, execution, need_lower, depth):
    right, lower, upper = execution
    if right > model[0][-1] or not isfinite(2 * (right - left)):
        return False
    delta = 2 * rate * (Fraction(right) - Fraction(left))
    for origin, direction in ((upper, inf), (lower, -inf)):
        if direction < 0 and not need_lower:
            continue
        endpoint = origin + delta
        if direction < 0 and min(origin, endpoint) <= 0:
            return _at_rest(poly, limits, left, right, rate)
        states = (origin, max(0, endpoint))
        if max(states) > np.finfo(float).max:
            return False
        bounds = [_outward(state, direction) for state in states]
        if not any(bounds):
            return False
        checks = _native.check_stages(
            model, [left, right], bounds, [float(rate)], depth
        )
        if any(verdict != "proven" for _, verdict, _ in checks):
            return False
    return True


def _clock_proof(poly, limits, clock, s, x, u, model, depth, *, pieces):
    v, times, single = clock
    dtype = np.float32 if single else np.float64
    tiny = float(np.finfo(dtype).tiny)
    if any(0 < abs(knot) < tiny for knots in (s, model[0]) for knot in knots):
        return np.zeros(len(u), dtype=bool)
    curved = poly is not None and np.any(poly[1][:, :, 1:])
    constant = poly is not None and not curved and not np.any(np.diff(poly[1], axis=0))
    bounds = limits.get("vlim")
    need_lower = (
        (bounds is not None and ((bounds[:, 0] > 0) | (bounds[:, 1] < 0)).any())
        or ("alim" in limits and (curved or poly is None))
        or "tau_lim" in limits
    )
    safe = np.empty(len(u), dtype=bool)
    for i, rate in enumerate(u):
        start, stop = Fraction(v[i]), Fraction(v[i + 1])
        rate = Fraction(rate)
        if not constant and (poly is None or single):
            dt = Fraction(times[i + 1]) - Fraction(times[i])
            end = start + rate * dt
            safe[i] = (
                start**2 == Fraction(x[i])
                and end == stop
                and end**2 == Fraction(x[i + 1])
                and (start + end) * dt == 2 * (Fraction(s[i + 1]) - Fraction(s[i]))
            )
            if not safe[i]:
                continue
        try:
            grid = s[i : i + 2]
            execution = _execution_bounds(
                grid, start, stop, rate, times[i : i + 2], dtype, i == len(u) - 1
            )
            if execution is None:
                safe[i] = False
                continue
            right = execution[0]
            if (
                pieces is not None
                and right > grid[1]
                and any(_join_checks(pieces, (grid[1], right), None, limits))
            ):
                safe[i] = False
                continue
            if constant:
                safe[i] = right <= model[0][-1]
                continue
            safe[i] = _clock_stage(
                model, poly, limits, grid[0], rate, execution, need_lower, depth
            )
        except OverflowError:
            safe[i] = False
    if not constant:
        return safe
    return safe & _constant_speed_proof(poly, limits, v, times, u, single)


def _fused_bound(speed, rate, start, stop, dtype):
    """Round the fused speed outward in the direction of the speed change."""
    elapsed = Fraction(float(dtype(stop) - dtype(start)))
    exact = Fraction(speed) + Fraction(rate) * elapsed
    direction = inf if rate >= 0 else -inf
    if dtype == np.float64:
        return _outward(exact, direction)
    rounded = dtype(float(exact))
    if (rate >= 0 and float(rounded) < exact) or (rate < 0 and float(rounded) > exact):
        rounded = np.nextafter(rounded, dtype(direction))
    return float(rounded)


def _constant_speed_proof(poly, limits, v, times, u, single):
    dtype = np.float32 if single else np.float64
    last = times[1:] if single else np.nextafter(times[1:], times[:-1])
    dt = last - times[:-1]
    end = v[:-1] + u * dt
    if single:
        rounded = v[:-1].astype(np.float32) + u.astype(np.float32) * dt.astype(
            np.float32
        )
        end = np.where(u >= 0, np.maximum(end, rounded), np.minimum(end, rounded))
    low = np.minimum(v[:-1], end)
    high = np.maximum(v[:-1], end)
    if u[-1] < 0 and end[-1] <= 0:
        low[-1] = 0
        width = times[-1] - times[-2]
        reverse = v[-1] - u[-1] * width
        if single:
            reverse = max(
                reverse, np.float32(v[-1]) - np.float32(u[-1]) * np.float32(width)
            )
        high[-1] = max(high[-1], reverse)
    safe = (low >= 0) & np.isfinite(high)
    if "vlim" in limits:
        minimum, maximum = 0, inf
        for slope, (lo, hi) in zip(poly[1][0, :, 0], limits["vlim"]):
            if slope == 0:
                continue
            a = Fraction(float(lo)) / Fraction(slope)
            b = Fraction(float(hi)) / Fraction(slope)
            minimum, maximum = max(minimum, min(a, b)), min(maximum, max(a, b))
        for i in np.flatnonzero(safe):
            width = Fraction(last[i]) - Fraction(times[i])
            exact = Fraction(v[i]) + Fraction(u[i]) * width
            speeds = [Fraction(low[i]), Fraction(high[i]), Fraction(v[i + 1])]
            fused = _fused_bound(v[i], u[i], times[i], last[i], dtype)
            if i == len(u) - 1 and u[i] < 0 and min(exact, end[i], fused) <= 0:
                speeds.append(_fused_bound(v[-1], -u[i], times[i], times[-1], dtype))
                full = Fraction(times[-1]) - Fraction(times[-2])
                speeds.extend((0, Fraction(v[-1]) - Fraction(u[i]) * full))
            else:
                speeds.extend((exact, fused))
            safe[i] = minimum <= min(speeds) and max(speeds) <= maximum
    return safe


def _profile(value):
    from .toppra.parametrizer import ParametrizeConstAccel, ParametrizeSpline

    if hasattr(value, "trajectory"):
        value = value.trajectory
    if isinstance(value, ParametrizeSpline):
        raise ValueError("verification requires constant acceleration")
    u = None
    total = None
    if isinstance(value, ParametrizeConstAccel):
        s = value.s
        p = _host(value.packed)
        if p.shape not in ((len(s),), (2 * len(s),)):
            raise ValueError("expected a single packed trajectory")
        x = p[: len(s)]
        if len(p) == 2 * len(s):
            total = p[-1]
            u = p[len(s) : -1]
    elif hasattr(value, "s") and hasattr(value, "x"):
        s, x = value.s, value.x
        u = getattr(value, "u", None)
        total = getattr(value, "T", None)
    elif isinstance(value, tuple) and len(value) == 2:
        s, x = value
    else:
        raise ValueError(
            "expected a trajectory, profile or (gridpoints, squared speeds)"
        )
    source = _host(s)
    s = _mesh(source)
    raw_x = _host(x)
    x = np.asarray(raw_x, dtype=float)
    if (
        x.shape != s.shape
        or not np.isfinite(x).all()
        or (x < 0).any()
        or ((x[:-1] == 0) & (x[1:] == 0)).any()
    ):
        raise ValueError(
            "expected finite nonnegative squared speeds and no adjacent stops"
        )
    with np.errstate(over="ignore"):
        spans = 2 * np.diff(s)
    if not np.isfinite(spans).all():
        raise ValueError("nonfinite doubled span")
    if isinstance(value, ParametrizeConstAccel) and u is None:
        xp = _namespace(value.s)
        ok, speed, prefix, rates = _stage_data(xp, value.s, value.packed)
        times = _host(prefix)
        if not bool(ok) or not np.array_equal(times, _host(value.times)):
            raise ValueError("inconsistent packed trajectory timing")
        clock = (
            _host(speed).astype(float),
            times.astype(float),
            times.dtype == np.float32,
        )
        return s, x, _host(rates).astype(float), clock
    if isinstance(value, Profile) and (u is None or total is None):
        raise ValueError("missing profile acceleration or timing")
    if total is not None:
        total = _host(total)
        if total.shape != () or not np.isfinite(total) or total <= 0:
            raise ValueError("invalid packed profile timing")
        total = float(total)
    single = False
    clock = None
    if u is not None:
        raw = _host(u)
        u = np.asarray(raw, dtype=float)
        if u.shape != spans.shape or not np.isfinite(u).all():
            raise ValueError("invalid packed path acceleration")
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            single = (
                total is not None
                and total == float(np.float32(total))
                and np.array_equal(x, x.astype(np.float32))
                and np.array_equal(u, u.astype(np.float32))
            )
            x_dtype = np.float32 if raw_x.dtype == np.float32 else np.float64
            u_dtype = np.float32 if raw.dtype == np.float32 else np.float64
            consistent = _consistent_exports(spans, x, u, x_dtype, u_dtype)
            if single and np.any((np.diff(x) == 0) & (u != 0)):
                consistent = False
            elif not consistent and single:
                if source.dtype == np.float32:
                    consistent = _device_acceleration(s, x, u, total)
                else:
                    consistent = np.array_equal(
                        u, (np.diff(x) / spans).astype(np.float32)
                    )
    if total is not None:
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            clock = _check_clock(s, x, total, value, single)
    if u is not None and not consistent:
        raise ValueError("inconsistent packed path acceleration")
    return s, x, u, clock


def _is_polynomial_path(path):
    if isinstance(path, PiecewisePolynomial):
        return True
    if any(
        cls.__module__.startswith("scipy.interpolate") for cls in type(path).__mro__
    ):
        from scipy.interpolate import PPoly

        return isinstance(path, PPoly)
    return False


def _pieces(path):
    overrides = getattr(path, "__dict__", {})
    if (
        getattr(path, "extrapolate", None) == "periodic"
        or "jets" in overrides
        or "__call__" in overrides
    ):
        return None
    module = type(path).__module__
    if not _is_polynomial_path(path) or not (
        module == PiecewisePolynomial.__module__
        or module.startswith("scipy.interpolate")
    ):
        return None
    c = _host(path.c)
    if np.iscomplexobj(c):
        return None
    knots = _host(path.x)
    if len(knots) < 2 or not (np.diff(knots) > 0).all():
        return None
    if not np.isfinite(c).all():
        raise ValueError("expected finite polynomial coefficients")
    return _mesh(knots), c


def _polynomial(pieces):
    if pieces is None or len(pieces[1]) > 5:
        return None
    knots, c = pieces
    p = np.zeros((len(knots) - 1, int(np.prod(c.shape[2:])), 4))
    p[:, :, : len(c) - 1] = (
        c[:-1][::-1].reshape(len(c) - 1, len(knots) - 1, p.shape[1]).transpose(1, 2, 0)
    )
    return knots, p


def _join_residual(left, right, span, check_tangent):
    """Evaluate both jets and their absolute term sums by exact Horner recurrences."""
    value = tangent = scale = slope_scale = Fraction(0)
    for coefficient in left:
        coefficient = Fraction(float(coefficient))
        tangent = tangent * span + value
        slope_scale = slope_scale * span + scale
        value = value * span + coefficient
        scale = scale * span + abs(coefficient)
    position = Fraction(float(right[-1]))
    yield abs(value - position), scale + abs(position)
    if check_tangent and len(right) > 1:
        slope = Fraction(float(right[-2]))
        yield abs(tangent - slope), slope_scale + abs(slope)


def _join_checks(pieces, s, x, limits):
    """Only exact equality certifies continuity. Use a local rounding scale
    to distinguish ambiguous construction residuals from clear witnesses.
    The gamma_n estimate counts one multiply and add per coefficient in
    each Horner recurrence, with a normal-range floor for subnormal ulps.
    Validated affine squared speed is positive inside every stage because
    consecutive stops are disallowed. For clock excursions beyond the nominal
    stage, x is absent and no stop can be assumed at an extra knot.
    """
    knots, c = pieces
    first, end = np.searchsorted(knots[1:-1], [s[0], s[-1]], side="right") + 1
    if first == end:
        return
    rows = c.reshape(len(c), len(knots) - 1, -1).transpose(1, 2, 0)
    precision = np.finfo(c.dtype)
    unit = Fraction(float(precision.eps)) / 2
    tiny = Fraction(float(precision.tiny))
    operations = 4 * len(c)
    rounding = operations * unit / (1 - operations * unit)
    second_order = (
        "alim" in limits
        or "tau_lim" in limits
        or any(row.second_order for row in limits.get("rows", ()))
    )
    for k in range(first, end):
        knot = knots[k]
        stage = int(np.searchsorted(s[1:-1], knot, side="right"))
        span = Fraction(knot) - Fraction(knots[k - 1])
        moving = x is None or not (
            (knot == s[stage] and x[stage] == 0)
            or (knot == s[stage + 1] and x[stage + 1] == 0)
        )
        for left, right in zip(rows[k - 1], rows[k]):
            for gap, scale in _join_residual(
                left, right, span, second_order and moving
            ):
                if gap > rounding * max(scale, tiny):
                    yield stage, ("violated", Fraction(knot))
                elif gap:
                    yield stage, ("sampled", None)


def _validate_providers(constraint):
    from .toppra.constraint import RobustLinearConstraint

    for name in ("continuous_bounds", "continuous_params", "vlim_interval"):
        provider = getattr(constraint, name, None)
        if provider is not None and not callable(provider):
            raise TypeError(f"{name} must be callable")
    if isinstance(constraint, RobustLinearConstraint):
        _validate_providers(constraint.base_constraint)


def _physical_constraints(values, *, strict=False, enclose=False):
    from ._continuous import UNSUPPORTED, Checker, checker, strict_params
    from .toppra.constraint.constraint import _validate_constraints

    from .toppra.constraint import (
        JointAccelerationConstraint,
        JointTorqueConstraint,
        JointVelocityConstraint,
        JointVelocityConstraintVarying,
    )
    from .toppra.constraint.linear_constraint import _canonical_override

    values = tuple(values)
    _validate_constraints(values)
    limits = {}
    indices = {}
    rows = []
    for index, c in enumerate(values):
        if enclose:
            _validate_providers(c)
        kind = {
            JointAccelerationConstraint: "alim",
            JointVelocityConstraint: "vlim",
            JointTorqueConstraint: "tau_lim",
            JointVelocityConstraintVarying: "varying",
        }.get(type(c))
        if kind is None:
            rows.append(checker(c, index, strict=strict))
            continue
        if (
            _canonical_override(c) is not None
            or kind in limits
            or any(name in vars(c) for name in ("limits", "blocks", "_raw_params"))
        ):
            raise ValueError(UNSUPPORTED)
        limits[kind] = c
        indices[kind] = index
    if strict and "tau_lim" in limits:
        torque = limits.pop("tau_lim")
        rows.append(
            Checker(
                "joint torque",
                strict_params(torque),
                getattr(torque, "continuous_bounds", None),
                False,
                False,
                second_order=True,
                strict=True,
                index=indices.pop("tau_lim"),
            )
        )
    if rows:
        limits["rows"] = rows
    if not limits:
        raise ValueError("expected physical constraints")
    return limits, indices


def _constraints(values, *, strict=False, with_indices=False, enclose=False):
    limits, indices = _physical_constraints(values, strict=strict, enclose=enclose)
    physical = {
        kind: c if kind in ("tau_lim", "varying", "rows") else _host(getattr(c, kind))
        for kind, c in limits.items()
    }
    return (physical, indices) if with_indices else physical


def _model(poly, s, limits, dof, rem):
    v, a, torque = (limits.get(k) for k in ("vlim", "alim", "tau_lim"))
    if torque is not None and (rem is None or "effort" not in rem):
        return None
    if rem is not None:
        poly = None
    if poly is None and rem is None:
        return None
    if rem is not None and set(rem) - {
        "coefficients",
        "tangent",
        "curvature",
        "effort",
        "effort_coefficients",
    }:
        raise ValueError("unknown remainder field")
    knots, p = poly if poly is not None else (s, None)
    if s[0] < knots[0] or s[-1] > knots[-1]:
        return None
    shape = (len(knots) - 1, dof)

    def field(key, tail, default=None):
        value = rem.get(key, default)
        if value is None:
            raise ValueError(f"missing certified {key} enclosure")
        return np.broadcast_to(np.asarray(value, float), shape + tail)

    if p is None:
        p = field("coefficients", (4,), 0)
        if v is not None or a is not None:
            rt = field("tangent", (2,))
            rc = field("curvature", (2,), 0 if a is None else None)
        if torque is not None:
            effort = field("effort_coefficients", (3, 3), 0)
            er = field("effort", (3, 2))
    if p.shape[:2] != shape:
        raise ValueError("polynomial dimension mismatch")
    segments = []
    for i, row in enumerate(p):
        axes = []
        efforts = []
        for j, coeff in enumerate(row):
            if v is not None or a is not None:
                r = (
                    [[0.0, 0.0]] * 2
                    if poly is not None
                    else [rt[i, j].tolist(), rc[i, j].tolist()]
                )
                axes.append(
                    (
                        coeff.tolist(),
                        None if v is None else v[j].tolist(),
                        None if a is None else a[j].tolist(),
                        r,
                    )
                )
            if torque is not None:
                efforts.append(
                    (
                        effort[i, j].tolist(),
                        torque.tau_lim[j].tolist(),
                        er[i, j].tolist(),
                    )
                )
        segments.append((axes, efforts))
    return knots.tolist(), poly is not None, segments


def _exact_jets(poly, point, axis):
    knots, coefficients = poly
    segment = np.searchsorted(knots[1:-1], point, side="right")
    t = Fraction(point) - Fraction(knots[segment])
    return _segment_jets(coefficients[segment, axis], t)


def _segment_jets(coeff, t):
    a, b, c, d = map(Fraction, coeff)
    tangent = a + t * (2 * b + t * (3 * c + t * 4 * d))
    curvature = 2 * b + t * (6 * c + t * 12 * d)
    return tangent, curvature


def _exact_state(s, x, u, stage, point):
    left, right = map(Fraction, s[stage : stage + 2])
    start, end = map(Fraction, x[stage : stage + 2])
    ratio = (Fraction(point) - left) / (right - left)
    rate = Fraction(u[stage]) if u is not None else (end - start) / (2 * (right - left))
    return rate, start + ratio * (end - start)


def _sample(path, poly, s, x, u, limits, samples, indices):
    from ._continuous import Checker, sample_rows
    from .toppra.constraint import _like

    if (
        poly is not None
        and isinstance(path, PiecewisePolynomial)
        and path._xp is not np
    ):
        path = PiecewisePolynomial(
            poly[0], _host(path.c).astype(float, copy=False), axis=path.axis
        )
    ref = _path_reference(path, s)
    if ref is s and hasattr(path, "path_interval"):
        start = path.path_interval[0]
        if _namespace(start) is not np:
            ref = start
    if _namespace(ref) is not np:
        nodes = _host(_like(s, ref))
        if not (nodes[1:] > nodes[:-1]).all():
            raise ValueError("grid collapsed in path precision")
    else:
        nodes = s
    z = np.linspace(nodes[:-1], nodes[1:], samples + 2, axis=1)
    z[:-1] = np.minimum(z[:-1], np.nextafter(nodes[1:-1], nodes[:-2])[:, None])
    z = z.astype(float, copy=False)
    fraction = np.clip((z - s[:-1, None]) / np.diff(s)[:, None], 0, 1)
    state = (1 - fraction) * x[:-1, None] + fraction * x[1:, None]
    grid = z.ravel()
    speed = np.sqrt(state.reshape(-1, 1))
    accel = np.repeat(np.diff(x) / (2 * np.diff(s)) if u is None else u, z.shape[1])[
        :, None
    ]

    query = _like(grid, ref) if _namespace(ref) is not np else grid

    def jet(order):
        values = _host(path(query, order))
        if isinstance(path, PiecewisePolynomial) or type(path).__module__.startswith(
            "scipy.interpolate"
        ):
            values = np.moveaxis(values, getattr(path, "axis", 0), 0)
        return values.reshape(len(grid), -1)

    enclosed = isinstance(path, EnclosedPath)
    if enclosed:
        _, tangent, curvature = path.jets(query)
    else:
        tangent = np.asarray(jet(1), dtype=float)
    margin = np.full(len(grid), np.inf)

    extended = []
    labels = np.full(len(grid), None, dtype=object)
    violations = [[] for _ in s[:-1]]

    def compare(y, b, *, velocity=False, acceleration=False, varying=False):
        if b.shape[-2:] != (tangent.shape[1], 2):
            raise ValueError("joint limit dimension mismatch")
        b = np.asarray(_host(b), dtype=float)
        if (not varying and not np.isfinite(b).all()) or not np.isfinite(y).all():
            raise ValueError("nonfinite physical sample or joint limits")
        with np.errstate(over="ignore"):
            gaps = np.minimum(y - b[..., 0], b[..., 1] - y)
        if velocity or (acceleration and (enclosed or poly is not None)):
            bounds = np.broadcast_to(b, y.shape + (2,))
            candidates = gaps < 0
            if poly is None and not enclosed:
                candidates &= -gaps <= 4 * np.abs(np.spacing(y))
            for i, j in zip(*np.nonzero(candidates)):
                lo, hi = (Fraction(v) if np.isfinite(v) else v for v in bounds[i, j])
                stage = i // z.shape[1]
                if enclosed:
                    rate, squared_speed = _exact_state(s, x, u, stage, grid[i])
                else:
                    left, right = map(Fraction, s[stage : stage + 2])
                    start, end = map(Fraction, x[stage : stage + 2])
                    ratio = (Fraction(grid[i]) - left) / (right - left)
                    ratio = min(max(ratio, Fraction(0)), Fraction(1))
                    squared_speed = start + ratio * (end - start)
                    if acceleration:
                        rate = (
                            Fraction(float(u[stage]))
                            if u is not None
                            else (end - start) / Fraction(2 * (s[stage + 1] - s[stage]))
                        )
                if poly is not None:
                    slope, bend = _exact_jets(poly, grid[i], j)
                else:
                    slope = Fraction(float(tangent[i, j]))
                    if acceleration:
                        bend = Fraction(float(curvature[i, j]))
                if velocity:
                    value = slope * abs(slope) * squared_speed
                    lo, hi = lo * abs(lo), hi * abs(hi)
                else:
                    value = slope * rate + bend * squared_speed
                if lo <= value <= hi:
                    gaps[i, j] = 0
        if varying:
            return gaps
        label = "velocity" if velocity else "acceleration" if acceleration else "torque"
        kind = "vlim" if velocity else "alim" if acceleration else "tau_lim"
        for stage, joint in zip(
            *np.nonzero((gaps < 0).reshape(*z.shape, -1).any(axis=1))
        ):
            violations[stage].append((indices[kind], int(joint), label))
        joints = gaps.argmin(axis=1)
        for i in np.flatnonzero(gaps.min(axis=1) < margin):
            labels[i] = f"joint {joints[i]} {label} ({label} units)"
        margin[:] = np.minimum(margin, gaps.min(axis=1))

    if "vlim" in limits:
        compare(tangent * speed, limits["vlim"], velocity=True)
    if "varying" in limits:
        if enclosed:
            from .toppra.constraint.linear_constraint import _limits

            varying = limits["varying"]
            band = np.stack(
                [
                    _limits(_finite(varying._sample_limit(k), "varying velocity"))
                    for k in grid
                ]
            )
            lo, hi = band[..., 0], band[..., 1]
        else:
            _, lo, hi = limits["varying"].limits(grid, tangent, one_sided=True)

        band = np.stack([lo, hi], -1)
        gaps = compare(tangent * speed, band, velocity=True, varying=True)
        varying = Checker(
            "varying velocity",
            None,
            limits["varying"].vlim_interval,
            False,
            None,
            index=indices["varying"],
        )
        extended.append(
            (
                varying,
                band,
                [
                    (f"varying velocity joint {j} (joint units/s)", v, j)
                    for j, v in enumerate(gaps.T)
                ],
            )
        )
    if not enclosed and ("alim" in limits or "tau_lim" in limits):
        curvature = jet(2)
    if "alim" in limits:
        compare(
            tangent * accel + curvature * state.reshape(-1, 1),
            limits["alim"],
            acceleration=True,
        )
    if "tau_lim" in limits:
        c = limits["tau_lim"]
        jets = (jet(0), tangent, curvature)

        def normalized(points, order):
            if points is grid:
                return jets[order]
            return _host(path(_like(points, query), order)).reshape(-1)

        a, b, bias, *_ = c._raw_params(normalized, grid)
        compare(a * accel + b * state.reshape(-1, 1) + bias, c.tau_lim)
    if (
        any(k in limits for k in ("vlim", "alim", "tau_lim"))
        and not np.isfinite(margin).all()
    ):
        raise ValueError("nonfinite physical sample")

    for row in limits.get("rows", ()):
        extended.append(
            (row, *sample_rows(row, path, grid, accel[:, 0], state.ravel()))
        )
    return (
        z,
        margin.reshape(z.shape),
        tangent.shape[1],
        labels.reshape(z.shape),
        extended,
        accel.reshape(z.shape)[:, 0],
        (tangent, curvature) if enclosed else None,
        violations,
    )


def _clock_range(s, i, rate, clock):
    v, times, single = clock
    dtype = np.float32 if single else np.float64
    grid = s[i : i + 2]
    try:
        with np.errstate(over="raise", invalid="raise"):
            result = _execution_bounds(
                grid,
                Fraction(v[i]),
                Fraction(v[i + 1]),
                Fraction(rate),
                times[i : i + 2],
                dtype,
                i == len(s) - 2,
            )
        if result is None:
            return None, None, "missing clock enclosure"
        right, lo, hi = result
        execution = _outward(lo, -inf), _outward(hi, inf)
    except (OverflowError, FloatingPointError):
        return None, None, "uncertain clock enclosure"
    if right > s[-1]:
        return None, None, "clock outside profile domain"
    return right, execution, None


def _row_domain(poly, pieces, limits, s, clock, i, rate, issue):
    grid = s[i : i + 2]
    right = grid[1]
    execution = None
    coverage = None
    if poly is None or grid[0] < poly[0][0] or right > poly[0][-1]:
        coverage = "missing certified path coverage"
        issue("path", "missing_path_coverage", coverage)
    if clock is not None:
        dtype = np.float32 if clock[2] else np.float64
        if poly is not None and any(
            0 < abs(k) < np.finfo(dtype).tiny
            for knots in (grid, poly[0])
            for k in knots
        ):
            reason = "uncertain clock precision"
        else:
            right, execution, reason = _clock_range(s, i, rate, clock)
        if not reason and not coverage:
            if right > poly[0][-1]:
                reason = "clock outside path domain"
            elif right > grid[1] and any(
                _join_checks(pieces, (grid[1], right), None, limits)
            ):
                reason = "uncertain clock join"
        if reason:
            issue("clock", "clock_uncertain", reason)
            coverage = coverage or reason
    return right, execution, coverage


def _enclosed_inputs(path, value, constraints):
    from .toppra.constraint import JointTorqueConstraint, RobustLinearConstraint

    value = getattr(value, "trajectory", value)
    if getattr(value, "path", path) is not path:
        raise ValueError("trajectory path does not match enclosed path")
    if isinstance(value, tuple) and len(value) == 2:
        for v in value:
            _finite(v, "profile")
    else:
        for key in ("s", "x", "u", "T", "packed", "times", "_speeds", "sd", "sdd"):
            v = getattr(value, key, None)
            if v is not None:
                _finite(v, key)

    def validate(c):
        if getattr(c, "_fp64_inputs", True) is not True:
            raise ValueError("expected float64 constraint inputs")
        if isinstance(c, RobustLinearConstraint):
            axes = _finite(c.ellipsoid_axes_lengths, "axes", (3,))
            if (axes < 0).any():
                raise ValueError("expected nonnegative axes")
            validate(c.base_constraint)
        if isinstance(c, JointTorqueConstraint):
            if path.frame != "joint":
                raise ValueError("joint torque requires a joint frame")
            _finite(c.fs_coef, "friction")
        for key in ("vlim", "alim", "tau_lim"):
            if hasattr(c, key):
                band = _finite(getattr(c, key), key, (path.dof, 2))
                if np.any(band[:, 0] > band[:, 1]):
                    raise ValueError("reversed joint limits")
        for param in getattr(c, "params", ()):
            if param is not None and not callable(param):
                _finite(param, "canonical parameters")

    for c in constraints:
        validate(c)
    return value


def _isolated_stop(s, node, rates, clock):
    speeds, times, single = clock
    if single or speeds[node] != 0:
        return False
    knot = s[node]
    t = times[node]
    elapsed = Fraction(nextafter(t, -inf) - times[node - 1])
    origin = Fraction(s[node - 1])
    start = Fraction(speeds[node - 1])
    rate = Fraction(rates[node - 1])
    try:
        errors = _clock_errors(origin, start, rate, elapsed, np.float64)
        if errors is None or start + rate * elapsed <= errors[2]:
            return False
        if origin + errors[0] >= _rounding_interval(knot, np.float64)[0]:
            return False
    except OverflowError:
        return False
    if node == len(s) - 1:
        return True
    first = nextafter(t, inf)
    if first == times[node + 1] and node + 1 == len(s) - 1:
        return True
    offset = first - t
    return rates[node] > 0 and knot + (0.5 * rates[node] * offset) * offset > knot


class _StageIssues:
    def __init__(self, constraints):
        self.constraints = constraints
        self.items = {}

    def __call__(self, source, code, detail, row=None):
        if isinstance(source, str):
            issue = StageIssue(None, None, source, code, detail, row)
        else:
            name = type(self.constraints[source]).__name__
            issue = StageIssue(source, name, "constraint", code, detail, row)
        self.items[issue] = None

    def summary(self):
        violated = {
            item.index
            for item in self.items
            if item.code == "violated" and item.index is not None
        }
        return tuple(
            item
            for item in self.items
            if item.code != "loose_bounds" or item.index not in violated
        )

    def join(self, verdict):
        code = "violated" if verdict == "violated" else "path_join_unknown"
        self("path", code, "path join")

    def blocked(self, indices, detail):
        known = {issue.index for issue in self.items}
        for index in indices:
            if index not in known:
                self(index, "unassessed", detail)


def _enclosed_joins(path, s, x, second_order, evidence, rates, clock, issues):
    for knot, (position, tangent) in zip(path.breaks[1:-1], path.joins):
        if not s[0] < knot <= s[-1]:
            continue
        node = s.searchsorted(knot)
        stage = min(s.searchsorted(knot, side="right") - 1, len(s) - 2)
        moving = s[node] != knot or x[node] != 0
        required = (position, tangent) if second_order and moving else (position,)
        if (
            second_order
            and not moving
            and tangent is not True
            and clock is not None
            and not _isolated_stop(s, node, rates, clock)
        ):
            for i in {stage, node - 1}:
                evidence[i].append(("sampled", None))
                issues[i]("clock", "clock_uncertain", "uncertain stop at path join")
        if False in required:
            evidence[stage].append(("violated", Fraction(knot)))
            issues[stage].join("violated")
        elif None in required:
            issues[stage].join("sampled")
            evidence[stage].append(("sampled", None))


def _enclosed_stage(
    path,
    s,
    x,
    rate,
    clock,
    i,
    z,
    jets,
    limits,
    extended,
    depth,
    second_order,
    issue,
    indices,
    missing,
):
    from ._enclosure import prove_enclosed

    grid = s[i : i + 2]
    right = grid[1]
    execution = None
    if clock is not None:
        if clock[2]:
            return "uncertain clock precision"
        right, execution, reason = _clock_range(s, i, rate, clock)
        if reason:
            return reason
        if right > grid[1]:
            for knot, (position, tangent) in zip(path.breaks[1:-1], path.joins):
                if grid[1] <= knot <= right and (
                    not position or second_order and not tangent
                ):
                    return "uncertain clock join"
    if missing:
        return f"missing {missing[0][1]}"
    failed = prove_enclosed(
        path,
        grid,
        x[i : i + 2],
        rate,
        execution,
        right,
        z,
        jets,
        limits,
        extended,
        depth,
    )
    if failed == ():
        return None
    if failed is None:
        issue("path", "arithmetic_uncertain", "inconclusive path enclosure")
    else:
        for key in failed:
            issue(indices.get(key, key), "loose_bounds", "inconclusive path enclosure")
    return "inconclusive path enclosure"


def verify_between_nodes(
    path,
    traj_or_profile,
    constraints,
    *,
    samples=65,
    remainders=None,
    method="enclose",
    depth=6,
    strict_enclose: bool = False,
):
    """Check a trajectory, Profile or (s,x) pair, with samples interior points per stage.

    Verification is offline for one profile. Interior times replay the native
    scan. T uses serial FP64 or the JAX scan, with the native GPU audit bound
    of 2 * nodes * eps32 relative for FP32 exports, including widened results.
    Certified remainders are absolute additive intervals broadcast to
    (stages,dof,2) under tangent and curvature. Optional coefficients are
    ascending local tangent powers (stages,dof,4), default zero. Curvature
    is their derivative divided by the span plus its own remainder.
    For torque, effort encloses errors in a,b,c with shape (stages,dof,3,2)
    around effort_coefficients (stages,dof,3,3), ascending powers, default zero.
    The caller guarantees these intervals over each stage, including its one-sided limits.
    Trajectory and profile clocks also require coverage of rounded positions and speeds.
    A reachable switch is checked with the active acceleration. Uncovered
    clock ranges leave the stage sampled.

    Raw linear callbacks and unpaired conic collocation callbacks must be
    pointwise and independent of query grid. Custom discretizations supply
    continuous_params(path, s) matching the original seven linear or six
    conic fields. continuous_bounds(path, a, b) supplies one (lower, upper)
    pair per present field without node axis, None for absent fields. The
    caller guarantees coverage of the original rows including both limits
    throughout each closed interval. Witness margins use the named row's
    units and are not distances across families.
    With strict_enclose=True, raise EnclosureError carrying the completed
    report for a violation or an unresolved enclosure.
    """
    _validate_strict(strict_enclose, method, "method")
    if (
        method not in ("sample", "enclose")
        or isinstance(samples, bool)
        or not isinstance(samples, int)
        or isinstance(depth, bool)
        or not isinstance(depth, int)
        or samples < 1
        or not 0 <= depth <= 12
    ):
        raise ValueError("expected sample or enclose, positive samples and depth 0..12")
    constraints = tuple(constraints)
    enclosed = isinstance(path, EnclosedPath)
    mismatch = False
    if enclosed:
        _require_binary64()
        if remainders is not None:
            raise ValueError("cannot combine EnclosedPath with remainders")
        value = _enclosed_inputs(path, traj_or_profile, constraints)
    s, x, u, clock = _profile(traj_or_profile)
    if enclosed:
        if s[0] < path.breaks[0] or s[-1] > path.breaks[-1]:
            raise ValueError("profile outside path domain")
        override = getattr(value, "_speeds", None)
        mismatch = override is not None and not np.array_equal(override, np.sqrt(x))
        if isinstance(value, Profile):
            mismatch |= not np.array_equal(value.sd, np.sqrt(x)) or not np.array_equal(
                value.sdd, u
            )
    limits, indices = _constraints(
        constraints, strict=enclosed, with_indices=True, enclose=method == "enclose"
    )
    pieces = _pieces(path)
    poly = _polynomial(pieces)
    if "varying" in limits or "rows" in limits:
        domain = (
            pieces[0] if pieces is not None else getattr(path, "path_interval", None)
        )
        if domain is not None and (s[0] < domain[0] or s[-1] > domain[-1]):
            raise ValueError("continuous checks require gridpoints inside path domain")
    z, margin, dof, labels, extended, rates, jets, violations = _sample(
        path, poly, s, x, u, limits, samples, indices
    )
    native = not enclosed and any(k in limits for k in ("vlim", "alim", "tau_lim"))
    model = (
        _model(poly, s, limits, dof, remainders)
        if native and method == "enclose"
        else None
    )
    evidence = [[] for _ in s[:-1]]
    issues = [_StageIssues(constraints) for _ in evidence]
    native_indices = [idx for key, idx in indices.items() if key != "varying"]
    missing = [
        (row.index, row.missing_contract)
        for row, _, _ in extended
        if method == "enclose" and row.missing_contract
    ]
    if enclosed:
        second_order = any(k in limits for k in ("alim", "tau_lim", "rows"))
        _enclosed_joins(path, s, x, second_order, evidence, rates, clock, issues)
    elif pieces is None:
        if model is not None and _is_polynomial_path(path):
            model = None
    else:
        if s[0] < pieces[0][0] or s[-1] > pieces[0][-1]:
            model = None
        for stage, check in _join_checks(pieces, s, x, limits):
            evidence[stage].append(check)
            issues[stage].join(check[0])
    if model is not None:
        for i, v, w in _native.check_stages(
            model, s.tolist(), x.tolist(), None if u is None else u.tolist(), depth
        ):
            evidence[i].append((v, w))
            if v != "proven":
                issues[i](
                    "native",
                    "violated" if v == "violated" else "loose_bounds",
                    "joint native enclosure",
                )
    if model is not None and clock is not None:
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            safe = _clock_proof(
                poly if remainders is None else None,
                limits,
                clock,
                s,
                x,
                u,
                model,
                depth,
                pieces=pieces,
            )
        for i in np.flatnonzero(~safe):
            evidence[i].append(("sampled", None))
            issues[i]("clock", "clock_uncertain", "native clock enclosure")
    stages = []
    for i, checks in enumerate(evidence):
        issue = issues[i]
        for index, joint, family in violations[i]:
            issue(index, "violated", f"joint {joint} {family}", joint)
        j = margin[i].argmin()
        worst = float(margin[i, j])
        exact = next((Fraction(w) for _, w in checks if w is not None), None)
        reasons = []
        if native and (model is None or not checks) and method == "enclose":
            reasons.append("missing native enclosure")
            issue("native", "missing_native_enclosure", reasons[-1])
        if any(v != "proven" and w is None for v, w in checks):
            reasons.append("uncertain join, native enclosure or clock")
        for index, contract in missing:
            issue(index, f"missing_{contract}", f"missing {contract}")
        if enclosed and method == "enclose":
            if mismatch:
                reason = "inconsistent profile speeds or controls"
            else:
                reason = _enclosed_stage(
                    path,
                    s,
                    x,
                    rates[i],
                    clock,
                    i,
                    z.ravel(),
                    jets,
                    limits,
                    extended,
                    depth,
                    second_order,
                    issue,
                    indices,
                    missing,
                )
            if reason:
                if mismatch or "clock" in reason:
                    issue("clock", "clock_uncertain", reason)
                if missing and not mismatch:
                    reason = f"missing {missing[0][1]}"
                reasons.append(reason)
            else:
                checks.append(("proven", None))
        if extended and not enclosed and method == "enclose":
            from ._enclosure import prove

            right, execution, coverage = _row_domain(
                poly, pieces, limits, s, clock, i, rates[i], issue
            )
        label = labels[i, j]
        for row, fields, gaps in extended:
            selection = slice(i * z.shape[1], (i + 1) * z.shape[1])
            if not enclosed and method == "enclose":
                if row.missing_contract:
                    reasons.append(f"{row.name}: missing {row.missing_contract}")
                elif coverage:
                    reasons.append(f"{row.name}: {coverage}")
                    issue(row.index, "unassessed", coverage)
                elif not prove(
                    path,
                    poly,
                    s[i : i + 2],
                    x[i : i + 2],
                    rates[i],
                    execution,
                    right,
                    z.ravel(),
                    fields,
                    row,
                    depth,
                ):
                    reasons.append(f"{row.name}: inconclusive enclosure")
                    issue(row.index, "loose_bounds", "inconclusive enclosure")
            for name, values, component in gaps:
                local = values[selection]
                if np.isnan(local).any() or np.isneginf(local).any():
                    reasons.append(f"{name}: nonfinite evaluation")
                    issue(row.index, "nonfinite", name, component)
                valid = np.where(np.isnan(local), np.inf, local)
                k = valid.argmin()
                if valid[k] < 0 and row.strict:
                    from ._continuous import violates

                    for candidate in np.flatnonzero(valid < 0):
                        state = _exact_state(s, x, u, i, z[i, candidate])
                        if not violates(
                            row, fields, selection.start + candidate, component, *state
                        ):
                            valid[candidate] = 0.0
                    k = valid.argmin()
                if valid[k] < 0:
                    issue(row.index, "violated", name, component)
                if worst >= 0 and valid[k] < worst:
                    worst, j, label = float(valid[k]), k, name
        witness = None
        if exact is not None:
            verdict = "violated"
            label = "path join" if enclosed else "native polynomial or join"
            if float(exact) == exact:
                witness = float(exact)
        elif worst < 0:
            verdict, witness = "violated", float(z[i, j])
        elif (
            method == "enclose"
            and not reasons
            and (extended or checks)
            and all(v == "proven" for v, _ in checks)
        ):
            verdict = "proven"
        else:
            verdict = "sampled"
        if verdict != "proven":
            if method == "sample":
                issue.blocked(range(len(constraints)), "sampling only")
            elif enclosed:
                issue.blocked(range(len(constraints)), "joint enclosure unresolved")
            elif native and any(
                item.kind in ("native", "clock", "path") for item in issue.items
            ):
                issue.blocked(native_indices, "grouped native check")
        stages.append(
            StageReport(
                i,
                verdict,
                worst,
                witness,
                exact,
                tuple(reasons),
                label if verdict == "violated" else None,
                issue.summary(),
            )
        )
    report = InterNodeReport(tuple(stages))
    if strict_enclose:
        _require_proof((report,))
    return report


def refine_grid(
    path,
    constraints,
    *,
    gridpoints=None,
    scheme="collocation",
    mu=1e-3,
    budget=None,
    max_rounds=8,
    max_nodes=4096,
    depth=6,
    max_iterations=100,
    warm=True,
    v_start=0.0,
    v_end=0.0,
):
    """Refine a polynomial path with fixed endpoint speeds. max_rounds counts additional solves."""
    if isinstance(depth, bool) or not isinstance(depth, int) or not 0 <= depth <= 12:
        raise ValueError("expected integer depth 0..12")
    from .toppra.constraint import JointAccelerationConstraint, JointVelocityConstraint

    constraints = tuple(constraints)
    if any(
        type(row) not in (JointVelocityConstraint, JointAccelerationConstraint)
        for row in constraints
    ):
        raise ValueError(
            "expected one constraint per joint limit type and constant joint limits for refinement"
        )
    poly = _polynomial(_pieces(path))
    if poly is None or scheme not in ("collocation", "interpolation"):
        raise ValueError(
            "expected polynomial segments of degree <=4 and collocation or interpolation"
        )
    knots, p = poly
    s = (
        np.linspace(knots[0], knots[-1], 17)
        if gridpoints is None
        else _mesh(gridpoints)
    )
    if s[0] < knots[0] or s[-1] > knots[-1]:
        raise ValueError("gridpoints must lie within the polynomial domain")
    limits = _constraints(constraints)
    if any(
        v.shape != (p.shape[1], 2) for k, v in limits.items() if k in ("vlim", "alim")
    ):
        raise ValueError("joint limit dimension mismatch")
    model = _model(poly, s, limits, p.shape[1], None)
    if (
        model is None
        or not np.isfinite([v_start, v_end, mu]).all()
        or min(v_start, v_end) < 0
        or mu <= 0
        or (budget is not None and (not np.isfinite(budget) or budget <= 0))
    ):
        raise ValueError(
            "expected constant joint limits, nonnegative endpoint speeds and positive mu and budget"
        )
    if any(v > 0 and float(v) ** 2 == 0 for v in (v_start, v_end)):
        raise ValueError("squared endpoint speed underflow")
    fixed = [float(v_start) ** 2] + [None] * (len(s) - 2) + [float(v_end) ** 2]
    config = (
        scheme == "interpolation",
        mu,
        budget,
        max_rounds,
        max_nodes,
        depth,
        max_iterations,
        warm,
    )
    termination, history, last = _native.refine_stages(model, s.tolist(), fixed, config)
    history = tuple(RefinementRound(*row) for row in history)
    if last is None:
        return RefinementResult(termination, history, None, None, None)
    s, x, seconds = last
    s, x = np.asarray(s), np.asarray(x)
    u = np.diff(x) / (2 * np.diff(s))
    profile = Profile(s, x, u, seconds, np.sqrt(x), u)
    report = verify_between_nodes(path, profile, constraints, depth=depth)
    if termination == "Proven" and report.verdict != "proven":
        termination = "Precision"
    return RefinementResult(termination, history, s, profile, report)
