"""Float64 research oracle for a straight path with symmetric limits, SI units."""
from math import fsum, sqrt
from numbers import Integral, Real
from typing import NamedTuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, brentq, minimize
from scipy.special import expit


def scalar(v):
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, Real):
        raise ValueError("expected a real number")
    try:
        value = float(v)
    except OverflowError as exc:
        raise ValueError("outside float64 range") from exc
    if not np.isfinite(value):
        raise ValueError("expected finite input")
    return value


def positive(*values):
    values = tuple(map(scalar, values))
    if min(values) <= 0:
        raise ValueError("expected positive finite scalars")
    return values


def vector(values):
    items = np.asarray(values, dtype=object)
    if items.ndim != 1:
        raise ValueError("expected a vector")
    return np.array([scalar(v) for v in items])


def continuous(length, acceleration, speed):
    length, acceleration, speed = positive(length, acceleration, speed)
    if sqrt(length) * sqrt(acceleration) <= speed:
        t = 2 * sqrt(length) / sqrt(acceleration)
    else:
        t = length / speed + speed / acceleration
    if not np.isfinite(t) or t < np.finfo(float).tiny:
        raise ValueError("time outside normal float64 range")
    return t


def duration(x, h):
    """Exact stage times, extended to +inf at adjacent stops."""
    x, h = vector(x), vector(h)
    if not h.size or x.size != h.size+1 or min(x) < 0 or min(h) <= 0:
        raise ValueError("need n+1 nonnegative squared speeds and n positive lengths")
    v = np.sqrt(x)
    average = (v[:-1] + v[1:])/2
    if np.any(average == 0):
        return np.inf
    with np.errstate(over='ignore', under='ignore'):
        times = h/average
        total = times.sum()
    if not np.isfinite(total) or min(times) < np.finfo(float).tiny:
        raise ValueError("stage times outside normal float64 range")
    return total


def _trim_roundoff(x, limits):
    """Reduce only roundoff-sized violations, preserving fixed endpoints."""
    for indices in (range(1, len(x)-1), range(len(x)-2, 0, -1)):
        step = indices.step
        for i in indices:
            neighbor = x[i-step]
            limit = limits[min(i, i-step)]
            if x[i]-neighbor <= limit:
                continue
            candidate = neighbor+limit
            if candidate-neighbor > limit:
                candidate = np.nextafter(candidate, -np.inf)
            # Only adjust a few last bits of an existing optimizer result.
            if x[i]-candidate <= 32*np.spacing(x[i]):
                x[i] = candidate


def solve(grid, acceleration, speed, start=0., end=0., *, allow_fallback=True):
    """Minimize convex time with SLSQP. Return squared speeds and seconds.

    Set allow_fallback=False to test the time objective alone. Otherwise
    a failed validation triggers the scalar monotone objective.
    """
    acceleration, speed = positive(acceleration, speed)
    start, end = scalar(start), scalar(end)
    grid = vector(grid)
    if grid.size < 2 or not all(0 <= v <= speed for v in (start, end)):
        raise ValueError("invalid grid or boundary speeds")
    with np.errstate(over='ignore', under='ignore'):
        length = grid[-1]-grid[0]
        h = np.diff(grid)
        limits = acceleration*h*2
        budget = limits.sum()
    cap = speed*speed
    left, right = start*start, end*end
    tiny = np.finfo(float).tiny
    if (not np.isfinite(length) or not np.isfinite(budget) or min(limits) < tiny or
            any(v and not tiny <= v*v < np.inf for v in (start, end, speed))):
        raise ValueError("invalid grid or unsupported squared-speed scale")
    if abs(right-left) > budget:
        raise ValueError("unreachable boundary")
    fixed = np.zeros(grid.size)
    fixed[[0, -1]] = left, right
    if grid.size == 2:
        if start == end == 0:
            raise ValueError("adjacent stops")
        return fixed, duration(fixed, h)

    # Diagonal preconditioner from local travel distances. The factor four
    # keeps it distinct from the exact attainable profile.
    from_left = grid[1:-1]-grid[0]
    from_right = grid[-1]-grid[1:-1]
    distance = np.minimum(from_left, from_right)
    with np.errstate(over='raise'):
        try:
            scale = np.minimum(cap, np.minimum(left+4*(acceleration*from_left),
                                               right+4*(acceleration*from_right)))
            upper = cap/scale
        except FloatingPointError as exc:
            raise ValueError("unsupported node scale") from exc
    if not np.isfinite(scale).all() or min(scale) < tiny:
        raise ValueError("unsupported node scale")
    delta = np.diff(np.eye(grid.size), axis=0)[:, 1:-1]*scale
    shift = np.diff(fixed)
    row_scale = np.maximum(abs(delta).max(axis=1), limits)
    rows = LinearConstraint(delta/row_scale[:, None], (-limits-shift)/row_scale,
                            (limits-shift)/row_scale)
    # Lift the interpolant with a tent using half the remaining slope
    # budget. Clipping to a constant cap preserves its Lipschitz bound.
    base = np.interp(grid[1:-1], grid[[0, -1]], fixed[[0, -1]])
    reserve = budget - abs(right-left)
    lift = .5*reserve*(distance/length)
    initial = np.minimum(base+lift, cap)/scale
    unit = duration(np.r_[left, scale, right], h)

    def objective(z):
        v = np.sqrt(np.r_[left, z*scale, right])
        sums = v[:-1]+v[1:]
        terms = (h/unit)/(sums/2)
        weights = terms/sums
        grad = -(weights[:-1]+weights[1:])*(scale/v[1:-1])/2
        return terms.sum(), grad

    # The optimum has positive interior nodes. Exclude the singular
    # derivative at zero and independently reject any floor-induced bias.
    # Independent upper bounds from integrating each acceleration limit.
    # Their pointwise minimum is attainable for this scalar model.
    envelope = np.minimum(cap, np.minimum(left+2*(acceleration*(grid-grid[0])),
                                         right+2*(acceleration*(grid[-1]-grid))))

    def monotone_objective(z):
        # A greatest feasible vector exists here, so maximizing any strictly
        # positive weighted sum selects that same vector even on tiny stages.
        return -z.sum(), -np.ones_like(z)

    costs = (objective, monotone_objective) if allow_fallback else (objective,)
    for cost in costs:
        result = minimize(cost, initial, method="SLSQP", jac=True,
                          bounds=Bounds(np.finfo(float).eps, upper), constraints=[rows],
                          options={"ftol": 1e-14, "maxiter": 500})
        x = np.r_[left, result.x*scale, right]
        if np.any(abs(np.diff(x)) > limits*(1+1e-8)):
            _trim_roundoff(x, limits)
        error = np.max(abs(x[1:-1]/envelope[1:-1]-1))
        violation = max(np.max(abs(np.diff(x))/limits)-1, max(x)/cap-1, 0.)
        if (result.success and np.isfinite([error, violation, result.fun]).all()
                and error <= 1e-8 and violation <= 1e-8):
            return x, duration(x, h)
    raise RuntimeError(f"{result.message}, relative error {error}, violation {violation}")


class BarrierDetails(NamedTuple):
    z: float
    derivative: float
    residual: float
    curvature: float
    upper_slack: float
    residual_norm: float


def barrier_details(p, mu, copies=1):
    """Resolve the upper slack separately from rounded z.

    F, H and dz/dp use that retained slack. residual_norm sums the
    absolute terms of this same F. Recompute F from z for a bound on
    the exported float, whose reconstructed slack can differ materially.
    """
    p, mu = positive(p, mu)
    if isinstance(copies, bool) or not isinstance(copies, Integral) or copies < 1:
        raise ValueError("need at least one cap")
    copies = int(copies)
    upper = min(1., p)

    def evaluate(t):
        # t = log(z/(upper-z)). Preserve both tails without subtraction.
        z = upper*float(expit(t))
        slack = upper*float(expit(-t))
        cap = (p-upper)+slack
        acc = (1-upper)+slack
        terms = [-z**-1.5, -mu/z, mu*copies/cap, 2*mu/acc, -2*mu/(1+z)]
        return z, cap, acc, fsum(terms), fsum(map(abs, terms))

    def scaled(t):
        *_, residual, norm = evaluate(t)
        return residual/norm

    try:
        t = brentq(scaled, -40., 40., xtol=1e-15)
        z, cap, acc, r, norm = evaluate(t)
        numerator = mu*copies/cap/cap
        curvature = fsum([1.5*z**-2.5, mu/z/z, numerator,
                          2*mu/acc/acc, 2*mu/(1+z)**2])
        derivative = numerator/curvature
    except (ArithmeticError, ValueError) as exc:
        raise ValueError("unsupported barrier scale or unresolved bracket") from exc
    if (not 0 < z < upper or not np.isfinite([r, norm, curvature, derivative]).all()
            or abs(r)/norm > 1e-10 or derivative <= 0):
        raise ValueError("unresolved barrier optimum or sensitivity")
    return BarrierDetails(z, derivative, r, curvature, min(cap, acc), norm)


def barrier(p, mu, copies=1):
    """Return rounded z and retained-slack dz/dp, F and H.

    F is not a residual certificate at rounded z. See barrier_details
    for the retained slack and its matching residual normalization.
    """
    return barrier_details(p, mu, copies)[:4]
