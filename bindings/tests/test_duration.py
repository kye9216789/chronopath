from decimal import Decimal as D, localcontext
from fractions import Fraction
from math import inf

import numpy as np
import pytest

import chronopath as cp
from chronopath.clock import evaluate
from chronopath.duration import solve_batch, solve_duration


BACKENDS = ["cpu"] + (["cuda64", "cuda32"] if cp.has_cuda() else [])
ZERO = (0., 0.)


def straight(n, cap=4., floor=0.):
    box = (0, 1, floor, cap)
    return np.linspace(0., 1., n + 1), [[box, (1, 0, -1, 1)]] * n + [[box]]


@pytest.mark.parametrize("backend", BACKENDS)
def test_topprasd(backend):
    nodes, rows = straight(128)
    lane = (rows, ZERO, ZERO)
    short, good, edge, adjacent = solve_batch(
        nodes, [lane] * 4, [1., 3., 2., np.nextafter(2., 0.)], backend=backend)
    assert short.status == adjacent.status == "BelowMinimumDuration"
    assert (short.t_min, short.t_max, short.dwell_limit) == (2., inf, True)
    assert short.seconds is None and short.x.size == 0
    assert edge.status == "Ok" and edge.alpha == 1. and edge.d_alpha_dt is None
    assert good.status == "Ok" and not good.escalated
    assert abs(good.seconds - 3) < (1e-5 if backend == "cuda32" else 1e-12)
    assert good.x[0] == good.x[-1] == 0
    for i, stage in enumerate(rows):
        for a, b, lo, hi in stage:
            u = good.u[i] if i < 128 else 0.
            assert lo <= a * Fraction(u) + b * Fraction(good.x[i]) <= hi
    clock = evaluate(nodes, good.x, np.array([0., 1.]))
    assert clock.valid.all()
    assert abs(clock.T - 3) < (1e-5 if backend == "cuda32" else 1e-12)
    with pytest.raises(ValueError):
        edge.jvp(edge.fast, edge.slow)
    with pytest.raises(ValueError):
        good.jvp(np.ones_like(good.x), good.slow)


@pytest.mark.parametrize("backend", BACKENDS)
def test_finite_bracket(backend):
    nodes, rows = straight(4, 1., .25)
    bounds = (.25, 1.)
    lane = (rows, bounds, bounds)
    results = solve_batch(nodes, [lane]*6 + [(rows, ZERO, ZERO)],
                          [.5, 1., 1.5, 2., np.nextafter(2., inf), np.nan, .5],
                          backend=backend)
    assert [r.status for r in results] == [
        "BelowMinimumDuration", "Ok", "Ok", "Ok", "AboveMaximumDuration",
        "InvalidInput", "Infeasible"]
    for r in results[:5]:
        assert (r.t_min, r.t_max, r.dwell_limit) == (1., 2., False)
    assert not results[2].escalated
    assert abs(results[2].seconds - 1.5) < (1e-5 if backend == "cuda32" else 1e-12)
    assert results[1].d_alpha_dt is results[3].d_alpha_dt is None


def decimal_solve(acc, speed, target):
    fast = [D(0), acc/2, speed**2, acc/2, D(0)]
    time = sum(D(".5") / (a.sqrt() + b.sqrt()) for a, b in zip(fast, fast[1:]))
    alpha = (time / target)**2
    x = [alpha * v for v in fast]
    return [alpha, *x, *(2*(b-a) for a, b in zip(x, x[1:]))]


@pytest.mark.parametrize("backend", BACKENDS)
def test_implicit_derivatives(backend):
    nodes, rows = straight(4, .875**2)
    r = solve_duration(nodes, rows, 3., backend=backend)
    assert r.status == "Ok" and not r.escalated
    with localcontext() as ctx:
        ctx.prec = 80
        h = D("1e-24")
        args = [D(1), D(".875"), D(3)]
        for j, direction in enumerate(([0, .5, 0, .5, 0], [0, 0, 1.75, 0, 0], [0]*5)):
            plus, minus = args.copy(), args.copy()
            plus[j] += h
            minus[j] -= h
            expected = [float((a-b)/(2*h)) for a, b in zip(
                decimal_solve(*plus), decimal_solve(*minus))]
            da, dx, du = r.jvp(direction, [0]*5, float(j == 2))
            tol = 1e-4 if backend == "cuda32" else 1e-10
            np.testing.assert_allclose(np.r_[da, dx, du], expected, atol=tol, rtol=0)
            if j == 2:
                np.testing.assert_allclose(np.r_[r.d_alpha_dt, r.dx_dt, r.du_dt],
                                           expected, atol=tol, rtol=0)


def test_dwell_and_fixed_stop():
    nodes, rows = straight(8)
    long = solve_duration(nodes, rows, 1e9)
    assert long.dwell_limit and long.status == "Ok"
    assert abs(long.seconds / 1e9 - 1.) < 1e-14
    saturated = solve_duration(nodes, rows, 1., saturate=True)
    assert saturated.status == "Ok" and saturated.seconds == 2.
    fixed = solve_duration([0, .5, 1], [[], [(0, 1, 1, 1)], []], 2.)
    assert fixed.status == "Ok" and not fixed.dwell_limit
    assert fixed.d_alpha_dt is None and fixed.t_max == fixed.t_min == 2.
    assert solve_duration([0, 1], [[], []], 2.).status == "UnresolvedPredicate"


@pytest.mark.parametrize("backend", BACKENDS)
def test_incompatible_coordinate_extrema(backend):
    lane = ([[(1, 2, 1, 1)], []], (0, 1), (0, 1))
    result = solve_batch([0, .5], [lane], [.75], backend=backend)[0]
    assert result.status == "UnresolvedPredicate"
    assert result.d_alpha_dt is None
