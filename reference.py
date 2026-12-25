"""Float64 research oracle for a straight path with symmetric limits, SI units."""
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, brentq, minimize


def positive(*values):
    if not all(np.isfinite(v) and v > 0 for v in values):
        raise ValueError("expected positive finite scalars")


def continuous(length, acceleration, speed):
    positive(length, acceleration, speed)
    if length <= speed**2 / acceleration:
        return 2 * np.sqrt(length / acceleration)
    return length / speed + speed / acceleration


def duration(x, h):
    v = np.sqrt(x)
    total = v[:-1] + v[1:]
    if np.any(total == 0):
        return np.inf
    return np.sum(2 * h / total)


def solve(grid, acceleration, speed, start=0., end=0.):
    """Minimize convex time with SLSQP. Return squared speeds and seconds."""
    positive(acceleration, speed)
    grid = np.asarray(grid, dtype=float)
    if grid.ndim != 1 or grid.size < 2 or not np.isfinite(grid).all():
        raise ValueError("need a finite 1D grid")
    h = np.diff(grid)
    if np.any(h <= 0) or not all(0 <= v <= speed for v in (start, end)):
        raise ValueError("invalid grid or boundary speeds")
    fixed = np.zeros(grid.size)
    fixed[[0, -1]] = start**2, end**2
    limits = 2 * acceleration * h
    if abs(end**2 - start**2) > limits.sum():
        raise ValueError("unreachable boundary")
    if grid.size == 2:
        if start == end == 0:
            raise ValueError("adjacent stops")
        return fixed, duration(fixed, h)

    delta = np.diff(np.eye(grid.size), axis=0)[:, 1:-1]
    shift = np.diff(fixed)
    rows = LinearConstraint(delta, -limits - shift, limits - shift)
    initial = np.interp(grid[1:-1], grid[[0, -1]], fixed[[0, -1]])
    if start == end == 0:
        initial.fill(min(speed**2, limits.min()) / 2)

    def objective(z):
        return duration(np.r_[fixed[0], z, fixed[-1]], h)

    result = minimize(objective, initial, method="SLSQP",
                      bounds=Bounds(0., speed**2), constraints=[rows],
                      options={"ftol": 1e-12, "maxiter": 500})
    x = np.r_[fixed[0], result.x, fixed[-1]]
    violation = max(np.max(abs(np.diff(x)) - limits), x.max()-speed**2, -x.min())
    if not result.success or not np.isfinite(result.fun) or violation > 1e-10:
        raise RuntimeError(f"{result.message}, squared-speed violation {violation}")
    return x, result.fun


def barrier(p, mu, copies=1):
    """Two half-metre steps, unit acceleration. Return z, dz/dp, F, H."""
    positive(p, mu)
    if not isinstance(copies, int) or copies < 1:
        raise ValueError("need at least one cap")

    def residual(z):
        return -z**-1.5 + mu * (-1/z + copies/(p-z) + 2/(1-z) - 2/(1+z))

    upper = min(1., p)
    lo, hi = upper/2, np.nextafter(upper, 0.)
    # For mu>0 the positivity term may dominate at small z.
    while residual(lo) >= 0:
        lo /= 2
    z = brentq(residual, lo, hi, xtol=1e-15)
    curvature = 1.5*z**-2.5 + mu*(1/z**2 + copies/(p-z)**2
                                    + 2/(1-z)**2 + 2/(1+z)**2)
    return z, (mu*copies/(p-z)**2)/curvature, residual(z), curvature
