"""Physical checks for profiles with piecewise constant path acceleration."""

from dataclasses import dataclass
from fractions import Fraction
from math import inf, isfinite, nextafter, ulp

import numpy as np

from . import _native, clock
from .grid import _mesh
from .paths import PiecewisePolynomial
from .retime import Profile, _host


@dataclass(frozen=True)
class StageReport:
    stage: int
    verdict: str
    sampled_margin: float
    witness: float | None
    exact_witness: Fraction | None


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


def _rounding_interval(value):
    center = Fraction(float(value))
    lower, upper = nextafter(value, -inf), nextafter(value, inf)
    left = value - lower if isfinite(lower) else ulp(value)
    right = upper - value if isfinite(upper) else ulp(value)
    return center - Fraction(left) / 2, center + Fraction(right) / 2


def _consistent_exports(s, x, u):
    lo = hi = Fraction(x[0])
    for i, (span, accel) in enumerate(zip(2 * np.diff(s), u)):
        if not np.isfinite(span):
            return False
        a, b = _rounding_interval(float(accel))
        lo += a * Fraction(span)
        hi += b * Fraction(span)
        if i + 2 == len(x) or x[i + 1] == 0:
            if not lo < Fraction(x[i + 1]) < hi:
                return False
            lo = hi = Fraction(x[i + 1])
        else:
            left, right = _rounding_interval(x[i + 1])
            lo, hi = max(lo, left), min(hi, right)
            if lo >= hi:
                return False
    return True


def _profile(value):
    from .toppra.parametrizer import ParametrizeConstAccel, ParametrizeSpline

    if hasattr(value, "trajectory"):
        value = value.trajectory
    if isinstance(value, ParametrizeSpline):
        raise ValueError("verification requires constant acceleration")
    u = None
    packed = False
    if isinstance(value, ParametrizeConstAccel):
        s = value.s
        p = _host(value.packed)
        x = p[: len(s)]
        if len(p) == 2 * len(s):
            packed = True
            u = p[len(s) : -1]
    elif hasattr(value, "s") and hasattr(value, "x"):
        s, x = value.s, value.x
        u = getattr(value, "u", None)
    elif isinstance(value, tuple) and len(value) == 2:
        s, x = value
    else:
        raise ValueError(
            "expected a trajectory, profile or (gridpoints, squared speeds)"
        )
    s = _mesh(_host(s))
    x = np.asarray(_host(x), dtype=float)
    if (
        x.shape != s.shape
        or not np.isfinite(x).all()
        or (x < 0).any()
        or ((x[:-1] == 0) & (x[1:] == 0)).any()
    ):
        raise ValueError(
            "expected finite nonnegative squared speeds and no adjacent stops"
        )
    expected = np.diff(x) / (2 * np.diff(s))
    if packed:
        speed = np.sqrt(x)
        dt = np.diff(s) / ((speed[:-1] + speed[1:]) * 0.5)
        prefix = clock.evaluate(value.s, value.packed, value.s[:1] * 0).prefix
        if p[-1] != np.cumsum(dt)[-1] or not np.array_equal(
            _host(value.times), _host(prefix)
        ):
            raise ValueError("inconsistent packed trajectory timing")
        if not np.isfinite(u).all() or (
            not np.array_equal(u, expected) and not _consistent_exports(s, x, u)
        ):
            raise ValueError("inconsistent packed path acceleration")
    elif u is not None:
        u = np.asarray(_host(u), dtype=float)
        if (
            u.shape != expected.shape
            or not np.isfinite(u).all()
            or not np.allclose(u, expected, rtol=1e-12, atol=0)
        ):
            raise ValueError("inconsistent path acceleration")
    return s, x, u


def _polynomial(path):
    overrides = getattr(path, "__dict__", {})
    if (
        getattr(path, "extrapolate", None) == "periodic"
        or "jets" in overrides
        or "__call__" in overrides
    ):
        return None
    if isinstance(path, PiecewisePolynomial):
        if type(path).__module__ != PiecewisePolynomial.__module__:
            return None
    else:
        if not type(path).__module__.startswith("scipy.interpolate"):
            return None
        from scipy.interpolate import PPoly

        if not isinstance(path, PPoly):
            return None
    c = _host(path.c)
    if len(c) > 5 or np.iscomplexobj(c):
        return None
    knots = _host(path.x)
    if len(knots) < 2 or not (np.diff(knots) > 0).all():
        return None
    knots = _mesh(knots)
    p = np.zeros((len(knots) - 1, int(np.prod(c.shape[2:])), 4))
    p[:, :, : len(c) - 1] = (
        c[:-1][::-1].reshape(len(c) - 1, len(knots) - 1, p.shape[1]).transpose(1, 2, 0)
    )
    return knots, p


def _constraints(values):
    from .toppra.constraint import (
        JointAccelerationConstraint,
        JointVelocityConstraint,
        JointTorqueConstraint,
        JointVelocityConstraintVarying,
    )

    limits = {}
    for c in values:
        kind = {
            JointAccelerationConstraint: "alim",
            JointVelocityConstraint: "vlim",
            JointTorqueConstraint: "tau_lim",
            JointVelocityConstraintVarying: "varying",
        }.get(type(c))
        if kind is None or kind in limits:
            raise ValueError("expected one constraint per joint limit type")
        limits[kind] = c if kind in ("tau_lim", "varying") else _host(getattr(c, kind))
    if not limits:
        raise ValueError("expected physical constraints")
    return limits


def _model(poly, s, limits, dof, rem):
    if "varying" in limits:
        return None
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
    a, b, c, d = map(Fraction, coefficients[segment, axis])
    tangent = a + t * (2 * b + t * (3 * c + t * 4 * d))
    curvature = 2 * b + t * (6 * c + t * 12 * d)
    return tangent, curvature


def _sample(path, poly, s, x, u, limits, samples):
    if (
        poly is not None
        and isinstance(path, PiecewisePolynomial)
        and path._xp is not np
    ):
        path = PiecewisePolynomial(
            poly[0], _host(path.c).astype(float, copy=False), axis=path.axis
        )
    z = np.linspace(s[:-1], s[1:], samples + 2, axis=1)
    z[:-1] = np.minimum(z[:-1], np.nextafter(s[1:-1], s[:-2])[:, None])
    fraction = (z - s[:-1, None]) / np.diff(s)[:, None]
    state = (1 - fraction) * x[:-1, None] + fraction * x[1:, None]
    grid = z.ravel()
    speed = np.sqrt(state.reshape(-1, 1))
    accel = np.repeat(np.diff(x) / (2 * np.diff(s)) if u is None else u, z.shape[1])[
        :, None
    ]

    def jet(order):
        values = _host(path(grid, order))
        if isinstance(path, PiecewisePolynomial) or type(path).__module__.startswith(
            "scipy.interpolate"
        ):
            values = np.moveaxis(values, getattr(path, "axis", 0), 0)
        return values.reshape(len(grid), -1)

    tangent = jet(1)
    margin = np.full(len(grid), np.inf)

    def compare(y, b, *, velocity=False, acceleration=False):
        if b.shape[-2:] != (tangent.shape[1], 2):
            raise ValueError("joint limit dimension mismatch")
        b = np.asarray(_host(b), dtype=float)
        if not np.isfinite(b).all() or not np.isfinite(y).all():
            raise ValueError("nonfinite physical sample or joint limits")
        gaps = np.minimum(y - b[..., 0], b[..., 1] - y)
        if velocity or (acceleration and poly is not None):
            bounds = np.broadcast_to(b, y.shape + (2,))
            candidates = gaps < 0
            if poly is None:
                candidates &= -gaps <= 4 * np.abs(np.spacing(y))
            for i, j in zip(*np.nonzero(candidates)):
                lo, hi = map(Fraction, bounds[i, j])
                stage = i // z.shape[1]
                left, right = map(Fraction, s[stage : stage + 2])
                start, end = map(Fraction, x[stage : stage + 2])
                ratio = (Fraction(grid[i]) - left) / (right - left)
                squared_speed = start + ratio * (end - start)
                if poly is not None:
                    slope, bend = _exact_jets(poly, grid[i], j)
                else:
                    slope = Fraction(float(tangent[i, j]))
                if velocity:
                    value = slope * abs(slope) * squared_speed
                    lo, hi = lo * abs(lo), hi * abs(hi)
                else:
                    rate = (
                        Fraction(float(u[stage]))
                        if u is not None
                        else (end - start) / Fraction(2 * (s[stage + 1] - s[stage]))
                    )
                    value = slope * rate + bend * squared_speed
                if lo <= value <= hi:
                    gaps[i, j] = 0
        margin[:] = np.minimum(margin, gaps.min(axis=1))

    if "vlim" in limits:
        compare(tangent * speed, limits["vlim"], velocity=True)
    if "varying" in limits:
        _, lo, hi = limits["varying"].limits(grid, tangent)
        compare(tangent * speed, np.stack([lo, hi], -1), velocity=True)
    if "alim" in limits or "tau_lim" in limits:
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
            return _host(path(points, order)).reshape(-1)

        a, b, bias, *_ = c._raw_params(normalized, grid)
        compare(a * accel + b * state.reshape(-1, 1) + bias, c.tau_lim)
    if not np.isfinite(margin).all():
        raise ValueError("nonfinite physical sample")
    return z, margin.reshape(z.shape), tangent.shape[1]


def verify_between_nodes(
    path,
    traj_or_profile,
    constraints,
    *,
    samples=65,
    remainders=None,
    method="enclose",
    depth=6,
):
    """Check a trajectory, Profile or (s,x) pair, with samples interior points per stage.

    Certified remainders are absolute additive intervals broadcast to
    (stages,dof,2) under tangent and curvature. Optional coefficients are
    ascending local tangent powers (stages,dof,4), default zero. Curvature
    is their derivative divided by the span plus its own remainder.
    For torque, effort encloses errors in a,b,c with shape (stages,dof,3,2)
    around effort_coefficients (stages,dof,3,3), ascending powers, default zero.
    The caller guarantees these intervals over each stage, including its one-sided limits.
    """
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
    s, x, u = _profile(traj_or_profile)
    limits = _constraints(constraints)
    poly = _polynomial(path)
    z, margin, dof = _sample(path, poly, s, x, u, limits, samples)
    model = _model(poly, s, limits, dof, remainders) if method == "enclose" else None
    evidence = [[] for _ in s[:-1]]
    if model is not None:
        for i, v, w in _native.check_stages(
            model, s.tolist(), x.tolist(), None if u is None else u.tolist(), depth
        ):
            evidence[i].append((v, w))
    stages = []
    for i, checks in enumerate(evidence):
        j = margin[i].argmin()
        worst = float(margin[i, j])
        exact = next((Fraction(w) for _, w in checks if w is not None), None)
        witness = None
        if exact is not None:
            verdict = "violated"
            if float(exact) == exact:
                witness = float(exact)
        elif checks and all(v == "proven" for v, _ in checks):
            verdict = "proven"
            worst = max(0.0, worst)
        elif worst < 0:
            verdict, witness = "violated", float(z[i, j])
        else:
            verdict = "sampled"
        stages.append(StageReport(i, verdict, worst, witness, exact))
    return InterNodeReport(tuple(stages))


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
    poly = _polynomial(path)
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
    constraints = tuple(constraints)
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
