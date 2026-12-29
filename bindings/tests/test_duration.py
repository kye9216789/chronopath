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


@pytest.mark.parametrize("backend", BACKENDS)
def test_short_stage(backend):
    with localcontext() as ctx:
        ctx.prec = 80
        for k in range(14, 53):
            e = 2. ** -k
            r = solve_duration([0, e/2, 1], [[(1, 0, -2, 2)], [(0, 1, 0, 1+e)], []],
                               1.5, start=(0, 1), end=(0, 1), backend=backend)
            assert r.status == "Ok"
            if backend != "cuda32" or k <= 23:
                assert not r.escalated
            alpha = (2 / (1 + (1 + D(e)).sqrt()) / D("1.5"))**2
            da = float(-2 * alpha / D("1.5"))
            tol = 3e-6 if backend == "cuda32" and not r.escalated else 1e-14
            assert abs(r.u[0] - float(alpha)) < tol
            assert abs(r.du_dt[0] - da) < tol
            assert r.jvp([0]*3, [0]*3, 1)[2][0] == r.du_dt[0]
            d, _, du = r.jvp([1, 1+e, 1], [1]*3)
            assert abs(du[0] - (d + r.alpha)) < tol


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("n,v,a,b,irregular", [
    (100, 2., 1., 0., False), (128, 1.7, 1.3, 0., False),
    (64, 2., 1., .25, False), (128, 2., 1., 0., True)])
def test_projected_duration(backend, n, v, a, b, irregular):
    t = np.linspace(0, 1, n+1)
    if irregular:
        t = t * (.65 + .35*t)
    rows = [[(1, b, -a, a), (0, 1, 0, v*v)]] * n + [[]]
    r = solve_duration(t, rows, 3., backend=backend)
    assert r.status == "Ok" and not r.escalated
    assert abs(r.seconds - 3.) < (1e-5 if backend == "cuda32" else 1e-12)
    for i, h in enumerate(r.spans):
        x = Fraction(r.x[i])
        assert 0 <= x <= v*v
        for u in (Fraction(r.u[i]), (Fraction(r.x[i+1]) - x) / Fraction(h)):
            assert -a <= u + Fraction(b)*x <= a


def test_tangent_range():
    nodes, rows = straight(8)
    r = solve_duration(nodes, rows, 1e9)
    assert np.isfinite(r.jvp([0, 1e-300] + [0]*7, [0]*9)[2]).all()
    for value in (inf, -inf, np.nan):
        with pytest.raises(ValueError, match="nonfinite duration tangent"):
            r.jvp([0]*9, [0]*9, value)
        with pytest.raises(ValueError, match="nonfinite duration tangent"):
            r.jvp([value]*9, [0]*9)


@pytest.mark.parametrize("backend", BACKENDS)
def test_inward_saturation(backend):
    for box, target, direction in [((0, 5, 0, 1), 1., -inf), ((0, 3, 1, 3), 2., inf)]:
        rows = [[box, (1, 0, -1, 1)]] * 2 + [[box]]
        bounds = (0., 1.)
        r = solve_duration([0, .5, 1], rows, target, start=bounds, end=bounds,
                           backend=backend, saturate=True)
        assert r.status == "Ok" and r.d_alpha_dt is None
        for x in r.x:
            assert box[2] - 1e-14 <= box[1] * Fraction(x) <= box[3] + 1e-14
        if backend == "cpu":
            np.testing.assert_allclose(r.x, np.nextafter(1 / box[1], direction), atol=1e-15, rtol=0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_projected_stage_tangent(backend):
    with localcontext() as ctx:
        ctx.prec = 80
        for k, j in [(52, 52), (28, 52), (14, 23)]:
            h = 2.**-k
            length = 1. if k == 52 else h
            a = 2.**(k-j-1)
            for limit in (np.nextafter(a, 0.), a, np.nextafter(a, inf), 2.):
                b, cap = (3, 3+2.**(1-j)) if limit == 2 else (1, 2)
                rows = [[(1, 0, -2, limit)], [(0, b, 0, cap)], []]
                target = 1.5 * length
                r = solve_duration([0, h/2, length], rows, target, start=(0, 1),
                                   end=(0, 1), backend=backend)
                assert r.status == "Ok"
                slope = min(D(limit), (D(cap)-b)/(b*D(h)))
                alpha = (2/(1+(1+D(h)*slope).sqrt())/D("1.5"))**2
                u = alpha*slope
                np.testing.assert_allclose([r.u[0], r.du_dt[0]],
                                           [float(u), float(-2*u/D(target))], rtol=1e-14)
                assert r.jvp([0]*3, [0]*3, 1)[2].tobytes() == r.du_dt.tobytes()
                da, _, du = r.jvp([1]*3, [1]*3)
                assert du[0] == pytest.approx(da*float(slope), rel=1e-14, abs=0)
                for acc in (Fraction(r.u[0]), (Fraction(r.x[1])-Fraction(r.x[0]))/Fraction(h)):
                    assert -2 <= acc <= limit
                assert 0 <= b*Fraction(r.x[1]) <= cap
                with pytest.raises(ValueError, match="nonfinite duration tangent"):
                    r.jvp([0, 1e308, 0], [0]*3)
