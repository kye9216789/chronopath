"""CP-28 / CP-39. Re-solve the two-free-node stationarity equations.

Run with the installed wheel using python -I validation/metal_span.py.
The CPU product is diagnostic. Only its primal initializes Decimal Newton.
"""

from dataclasses import replace
from decimal import Decimal as D, localcontext

import chronopath as cp
import numpy as np


def stationary(spans, mu, rows, initial):
    """Return x2 for stop/free/free/stop, with a right middle row."""
    x, y = initial
    s, t, u = spans
    for _ in range(20):
        a, b = x.sqrt(), y.sqrt()
        z = a + b
        # T = s/a + t/(a+b) + u/b. Include the two positivity barriers.
        gx = -(s / x + t / z**2) / (2 * a) - mu / x
        gy = -(u / y + t / z**2) / (2 * b) - mu / y
        xx = (3 * s / x + t / z**2) / (4 * a * x) + t / (2 * x * z**3) + mu / x**2
        yy = (3 * u / y + t / z**2) / (4 * b * y) + t / (2 * y * z**3) + mu / y**2
        xy = t / (2 * a * b * z**3)
        for i, (acc, vel, lo, hi) in enumerate(rows):
            rate = acc / spans[i]
            left, right = ((rate, 0), (-rate, rate + vel), (0, vel - rate))[i]
            value = left * x + right * y
            lower, h = value - lo, hi - value
            assert lower > 0 and h > 0
            slope = mu * (1 / h - 1 / lower)
            curvature = mu * (1 / h**2 + 1 / lower**2)
            gx += slope * left
            gy += slope * right
            xx += curvature * left**2
            xy += curvature * left * right
            yy += curvature * right**2
        det = xx * yy - xy**2
        assert xx > 0 and det > 0
        dx, dy = (xy * gy - yy * gx) / det, (xy * gx - xx * gy) / det
        if max(abs(dx / x), abs(dy / y)) < D("1e-180"):
            return y
        x, y = x + dx, y + dy
    raise ArithmeticError("Decimal Newton did not converge")


def replay(e, f):
    grid = (0, 0.1, 0.2, 0.3)
    mu = float(np.float32(0.02))
    cpu = cp.Problem(
        grid,
        ("stop", "free", "free", "stop"),
        ((0, False), (1, True), (2, False)),
        mu,
        "cpu",
        iterations=200,
        tolerance=1e-12,
    )
    a, b = 2.0**e, 2.0**f
    p = np.array([0.2, 0, -a, a, 1, -5, -20 * a, 20 * a, 0.2, 0, -b, b], "f")
    v = np.zeros_like(p)
    v[4:6] = (1, -5)
    x, direction = p.astype(float), v.astype(float)
    initial = list(map(D, cpu.solve(x).require()[1:3]))
    spans = [D(2 * (right - left)) for left, right in zip(grid, grid[1:])]

    def solve(step):
        row = [D(r) + step * D(d) for r, d in zip(x, direction)]
        return stationary(spans, D(mu), [row[i : i + 4] for i in (0, 4, 8)], initial)

    def cpu_fd(h):
        return (
            cpu.solve(x + h * direction).require()[2]
            - cpu.solve(x - h * direction).require()[2]
        ) / (2 * h)

    secants = [(solve(h) - solve(-h)) / (2 * h) for h in (D("1e-28"), D("1e-40"))]
    assert abs(secants[0] / secants[1] - 1) < D("1e-45")
    print(
        e,
        f,
        "Decimal",
        float(secants[1]),
        "CPU JVP",
        cpu.jvp(x, direction).require()[2],
        "CPU FD",
        [(k, cpu_fd(2.0**-k)) for k in (4, 6, 8, 10)],
    )
    if cp.has_metal():
        metal = replace(cpu, backend="metal", iterations=100, tolerance=1e-9)
        actual = metal.jvp(p, v).require()[2]
        print("Metal JVP", actual)
        np.testing.assert_allclose(
            float(actual), float(secants[1]), rtol=1e-5, atol=2**-149
        )


if __name__ == "__main__":
    with localcontext() as context:
        context.prec = 220
        for case in ((0, 10), (-6, 13), (-12, 15)):
            replay(*case)
