"""Isolated 1D jump-penalty experiment. No production solver changes."""

from math import sqrt
from statistics import median
from time import perf_counter_ns

import numpy as np
from chronopath import Problem

MU = 0.01
N = 12
H = 1 / N


def operators():
    # Interior squared speeds -> accelerations -> internal jumps.
    d = np.diff(np.eye(N + 1)[:, 1:-1], axis=0) / (2 * H)
    return d, np.diff(d, axis=0)


D, B = operators()


def system(x, a, weight):
    u = D @ x
    l, r = a + u, a - u
    if min(x.min(), l.min(), r.min()) <= 0:
        return None
    v = np.sqrt(np.r_[0, x, 0])
    z = v[1:] + v[:-1]
    times = 2 * H / z
    duration = times.sum()
    w = v[1:-1]
    g = -H * (z[:-1] ** -2 + z[1:] ** -2) / w
    diag = -g / (2 * x) + H * (z[:-1] ** -3 + z[1:] ** -3) / x
    off = H / (z[1:-1] ** 3 * w[1:] * w[:-1])
    h = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)
    grad = g + MU * (D.T @ (1 / r - 1 / l) - 1 / x) + weight * B.T @ (B @ x)
    h += MU * (D.T @ np.diag(r**-2 + l**-2) @ D + np.diag(x**-2)) + weight * B.T @ B
    f = (
        duration
        - MU * (np.log(x).sum() + np.log(l * r).sum())
        + 0.5 * weight * np.sum((B @ x) ** 2)
    )
    return f, grad, h, g, times


def solve(a, weight):
    x = 0.5 * a * np.minimum(np.arange(1, N), np.arange(N - 1, 0, -1)) * H
    for it in range(100):
        f, grad, h, g, times = system(x, a, weight)
        if np.max(abs(grad)) < 1e-9:
            break
        step = np.linalg.solve(h, -grad)
        for k in range(60):
            y = x + step * 2.0**-k
            trial = system(y, a, weight)
            if trial and trial[0] <= f + 1e-4 * grad @ (y - x) + 4 * np.spacing(f):
                x = y
                break
        else:
            raise ArithmeticError("line search")
    else:
        raise ArithmeticError("no convergence")
    u = D @ x
    rhs = MU * D.T @ ((a - u) ** -2 - (a + u) ** -2)
    dx = np.linalg.solve(h, rhs)
    assert np.max(abs(u)) < a and np.max(x) < 4
    jump = np.max(abs(B @ x))
    proxy = np.max(abs(B @ x) / (0.5 * (times[:-1] + times[1:])))
    return (
        np.r_[times.sum(), x],
        np.r_[g @ dx, dx],
        (max(abs(u)), jump, proxy, it, np.linalg.cond(h), max(abs(u[0]), abs(u[-1]))),
    )


def quintic(a, j):
    # q=10r³-15r⁴+6r⁵ with r=t/T, one metre.
    ta, tj, tv = sqrt(10 / sqrt(3) / a), (60 / j) ** (1 / 3), 1.875 / 2
    t = max(ta, tj, tv)
    if [ta, tj, tv].count(t) > 1:
        raise ValueError("active tie")
    return (
        np.array([t]),
        np.array([-0.5 * t / a if t == ta else 0.0]),
        (1.875 / t, 10 / sqrt(3) / t**2, 60 / t**3),
    )


def measure(fn):
    y, d, metrics = fn(1.0)
    errors = []
    for h in [1e-3, 1e-4, 1e-5]:
        fd = (fn(1 + h)[0] - fn(1 - h)[0]) / (2 * h)
        errors.append(np.max(abs(fd - d)))
    assert min(errors) < 1e-6
    samples = []
    for _ in range(21):
        start = perf_counter_ns()
        fn(1.0)
        samples.append((perf_counter_ns() - start) / 1000)
    print(
        "T,dT",
        float(y[0]),
        float(d[0]),
        "metrics",
        list(map(float, metrics)),
        "FD",
        list(map(float, errors)),
        "median_us",
        median(samples),
    )
    return y, d, metrics


def main():
    spec = Problem(
        tuple(np.linspace(0, 1, N + 1)),
        ("stop",) + ("free",) * (N - 1) + ("stop",),
        tuple((i, False) for i in range(N)),
        MU,
    )
    p = np.tile([1.0, 0.0, -1.0, 1.0], N)
    dp = np.tile([0.0, 0.0, -1.0, 1.0], N)

    def extract(v):
        return np.r_[v[-1], v[1:N]]

    baseline = extract(spec.solve(p).require())
    derivative = extract(spec.jvp(p, dp).require())
    previous = float("inf")
    for weight in [0.0, 0.1, 1.0]:
        print("jump weight", weight)
        y, d, metrics = measure(lambda a: solve(a, weight))
        assert 0 < metrics[1] < previous
        previous = metrics[1]
        if not weight:
            diffs = max(abs(y - baseline)), max(abs(d - derivative))
            print("Rust baseline max absolute errors", *diffs)
            assert max(diffs) < 1e-7
        print("jump over 1ms and 0.1ms", metrics[1] * 1000, metrics[1] * 10000)
    for j in [3.0, 6.0]:
        print("quintic J", j)
        _, _, (v, a, jerk) = measure(lambda a: quintic(a, j))
        assert v <= 2 and a <= 1 + 1e-14 and jerk <= j + 1e-14


if __name__ == "__main__":
    main()
