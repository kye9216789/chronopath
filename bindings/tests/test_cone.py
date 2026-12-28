from fractions import Fraction

import numpy as np
import pytest
from chronopath import has_cuda
from chronopath.cone import (
    solve_cone_barrier,
    solve_cone_reachability,
    solve_cone_reachability_batch,
)

BACKENDS = ["cpu", "cuda64", "cuda32"] if has_cuda() else ["cpu"]
NODES = [0., .5, 1., 1.5]
ROW = [1., .1, -2., 2., .05, .15, 1.3, 1., .1, 0., 0., .4, .2,
       0., 0., .1, .1, 0., 0.]
PARAMS = np.array([.3, .4] + ROW * 3)


def problem(p):
    r = p[2:].reshape(3, -1)
    linear = [(i, "right", *v[:4]) for i, v in enumerate(r)]
    cones = [(i, "left", *v[4:7], v[7:].reshape(-1, 3)) for i, v in enumerate(r)]
    return linear, cones, *p[:2]


def profile(p):
    s = solve_cone_barrier(NODES, *problem(p), mu=.01, tolerance=1e-11)
    return np.r_[s.x, s.u, s.seconds]


@pytest.mark.parametrize("backend", BACKENDS)
def test_derivatives(backend):
    s = solve_cone_barrier(NODES, *problem(PARAMS), mu=.01, backend=backend)
    assert s.status == "Converged" and s.min_cone_margin > 0
    assert s.parameters == len(PARAMS)
    w = np.sin(np.arange(8))
    vjp = s.vjp(w)
    jac = np.array([s.jvp(d) for d in np.eye(s.parameters)])
    single = backend == "cuda32"
    np.testing.assert_allclose(jac @ w, vjp, atol=1e-5 if single else 1e-12, rtol=0)
    h = 1e-5
    fd = np.array([(profile(PARAMS + d) - profile(PARAMS - d)) / (2*h)
                   for d in np.eye(s.parameters)*h])
    np.testing.assert_allclose(jac, fd, atol=2e-4 if single else 1e-8, rtol=0)
    np.testing.assert_allclose(vjp, fd @ w, atol=2e-4 if single else 1e-8, rtol=0)
    with pytest.raises(ValueError):
        s.jvp([np.nan] * s.parameters)


@pytest.mark.parametrize("backend", BACKENDS)
def test_mixed(backend):
    lane = problem(PARAMS)
    cases = [([], [(i, "right", 0., 0., r, [[1., 0., 0.]])
                   for i in range(3)], .5, .5) for r in (-1., 0., 1.)]
    results = solve_cone_reachability_batch(NODES, [lane, *cases, lane], backend=backend)
    a, bad, boundary, bounded, b = results
    assert bad.status == "Infeasible" and not bad.x.size
    assert a.status == b.status == boundary.status == bounded.status == "Ok"
    np.testing.assert_array_equal(a.x, b.x)
    np.testing.assert_array_equal(boundary.x, [.5]*4)
    np.testing.assert_array_equal(bounded.x, [.5, 1.5, 1.5, .5])
    np.testing.assert_allclose(a.x, [.3, 1.41596305977438, 1.38425942903196, .4],
                               atol=2e-6, rtol=0)
    assert a.seconds == pytest.approx(1.55084328952121, abs=2e-6)
    with pytest.raises(ValueError):
        solve_cone_barrier(NODES, *cases[1], backend=backend)


def test_terminal_and_invalid():
    for p in ([], [[1., 0., 0.]], [[0., 0., np.nan]]):
        with pytest.raises(ValueError):
            solve_cone_reachability(NODES, [], [(3, "left", 0., 0., 1., p)], .5, .5)
    row = (3, "right", 0., 0., .4, [[0., 1., 0.]])
    assert solve_cone_reachability(NODES, [], [row], .5, .5).status == "Infeasible"
    with pytest.raises(ValueError, match="BoundaryOnly"):
        solve_cone_barrier(NODES, [], [row], .5, .4)


@pytest.mark.parametrize("backend", BACKENDS)
def test_large_bounded_projection(backend):
    scale = 2.0**80
    rows = [(i, "left", 1., 0., -scale, scale) for i in range(2)]
    r = solve_cone_reachability([0., .5, 1.], rows, [], 0., 0., backend=backend)
    assert r.status == "Ok"
    assert r.controllable == [[0., 2*scale], [0., scale], [0., 0.]]
    assert r.reachable == r.controllable[::-1]


@pytest.mark.parametrize("backend", BACKENDS)
def test_rank_one_projection(backend):
    for radius in (0., 1e-16, 1.):
        cones = [(i, "left", 0., 0., radius, [[1., 0., 0.]]*2) for i in range(2)]
        r = solve_cone_reachability(NODES[:3], [], cones, .5, .5, backend=backend)
        assert r.status == "Ok" and r.feasible == [[0., np.inf]]*3
        step = radius / np.sqrt(2.)
        expected = [[max(0., .5-j*step), .5+j*step] for j in (2, 1, 0)]
        tol = 2e-7 if backend == "cuda32" else 3e-16
        np.testing.assert_allclose(r.controllable, expected, rtol=0, atol=tol)
        np.testing.assert_allclose(r.reachable, expected[::-1], rtol=0, atol=tol)
        np.testing.assert_allclose(r.x, [.5, .5+step, .5], rtol=0, atol=tol)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("a,b,d", [(1, 0, 1), (3, 4, 5), (5, 12, 13),
                                    (7, 24, 25), (8, 15, 17), (20, 21, 29)])
def test_parabolic_singletons(backend, a, b, d):
    for z in (.25, .375, .5, .75, 1., 1.5, 2.):
        args = (NODES[:3], [(1, "left", 1., 0., -1., 1.)],
                [(0, "left", -d, -d, 0., [[a, a+b, -b*z], [b, b-a, a*z]])], z, .5)
        r = solve_cone_reachability(*args, backend=backend)
        assert r.status == "Ok" and r.feasible[0] == r.controllable[0] == [z, z]
        np.testing.assert_array_equal(r.x, [z, 1.5, .5])
        if backend == "cpu":
            with pytest.raises(ValueError, match="BoundaryOnly"):
                solve_cone_barrier(*args)


@pytest.mark.parametrize("backend", BACKENDS)
def test_interval_lookahead(backend):
    eps = np.finfo(np.float32 if backend == "cuda32" else float).eps
    for h, start in ((1., 2.), (1.+4*eps, 0.)):
        for curved in (False, True):
            linear = [(0, "left", 1., 0., -1., h)]
            cones = []
            if curved:
                cones.append((1, "left", 0., 0., 1., [[1., 0., 0.]]))
            else:
                linear.append((1, "left", 1., 0., -1., 1.))
            r = solve_cone_reachability(NODES[:3], linear, cones, start, (0., 4.), backend=backend)
            assert r.status == "Ok" and not r.escalated
            np.testing.assert_array_equal(r.x, [start, start+h, start+h+1.])


@pytest.mark.parametrize("backend", BACKENDS)
def test_scaled_cones(backend):
    for rhs, tail in ((2.**80, 0.), (2.**540, 0.), (1e155, 1e-155), (1e200, 1e-150)):
        p = [[rhs if tail else 1., 0., 0.], [tail, 0., 0.]]
        cones = [(i, "left", 0., 0., rhs, p) for i in range(2)]
        r = solve_cone_reachability(NODES[:3], [], cones, 0., 0., backend=backend)
        bound = 1. if tail else rhs
        assert r.status == "Ok"
        assert r.controllable == [[0., 2*bound], [0., bound], [0., 0.]]
        assert r.reachable == r.controllable[::-1]
        assert r.x[1] == (np.nextafter(1., 0.) if tail else bound)
        if rhs == 2.**80:
            assert not r.escalated


@pytest.mark.parametrize("backend", BACKENDS)
def test_narrow_cone_products(backend):
    for k, reference in ((5, .5000000745050455), (7, .5000001043066378)):
        cones = [(0, "left", a, -k*2.**-25, 0., [[0., 0., 0.]]) for a in (1., -1.)]
        s = solve_cone_barrier(NODES[:3], [(0, "right", 0., 1., 0., 1.0625)],
                               cones, 1., 1., mu=1/64, backend=backend)
        products = [s.jvp(np.eye(s.parameters)[8])[1], s.vjp(np.eye(6)[1])[8]]
        np.testing.assert_allclose(products, reference, rtol=0, atol=1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
def test_tiny_span(backend):
    cones = [(0, "left", 0., 0., 1., [[0., 1., 0.]])]
    r = solve_cone_reachability([0., 2.**-151], [], cones, 2.**-100, 2.**-100, backend=backend)
    assert r.status == "Ok" and r.seconds == 2.**-101
    assert r.escalated == (backend == "cuda32")


@pytest.mark.parametrize("backend", BACKENDS)
def test_parallel_fixed_neighbor(backend):
    for rhs in (0., 1e-16):
        cones = [(i, "left", 0., 0., rhs, [[3., 0., 0.], [4., 0., 0.]]) for i in range(2)]
        r = solve_cone_reachability(NODES[:3], [], cones, .7, .7, backend=backend)
        assert r.status == "Ok" and r.feasible == [[0., np.inf]]*3
        assert r.controllable == r.reachable == [[.7, .7]]*3
        np.testing.assert_array_equal(r.x, [.7]*3)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("direction", [(1, 1), (1, 2), (1, 2, 3)])
def test_tilted_parallel_projection(backend, direction):
    d = np.linalg.norm(direction)
    tol = 4*np.finfo(np.float32 if backend == "cuda32" else float).eps
    for a in (-.5, .5):
        for rhs in (0., 1e-16, 1.):
            cones = [(i, "left", a, 0., rhs, [[v, 0., 0.] for v in direction])
                     for i in range(2)]
            up, down = rhs/(d+a), rhs/(d-a)
            for end in (1., (0., 2.)):
                r = solve_cone_reachability(NODES[:3], [], cones, 1., end, backend=backend)
                assert r.status == "Ok" and r.feasible == [[0., np.inf]]*3
                lo, hi = (1., 1.) if end == 1. else end
                k = [[max(0., lo-j*up), hi+j*down] for j in (2, 1, 0)]
                reachable = [[max(0., 1.-j*down), 1.+j*up] for j in range(3)]
                np.testing.assert_allclose(r.controllable, k, rtol=tol, atol=tol)
                np.testing.assert_allclose(r.reachable, reachable, rtol=tol, atol=tol)
                if rhs == 0.:
                    assert r.reachable == [[1., 1.]]*3
                    assert r.controllable == k
                    np.testing.assert_array_equal(r.x, [1.]*3)


@pytest.mark.parametrize("backend", BACKENDS)
def test_redundant_overflowing_radius(backend):
    rows = [(i, "left", 1., 0., -1., 1.) for i in range(2)]
    for rhs, slope, offset in ((1e200, 1e-150, 0.), (1e150, 1e-200, 0.), (1., 1e-310, 0.),
                               (1e200, 1e-150, 1e160), (1e150, 1e-200, 1e110), (1., 1e-310, .5)):
        cones = [(0, "left", 0., 0., rhs, [[slope, 0., offset]])]
        r = solve_cone_reachability(NODES[:3], rows, cones, .5, .5, backend=backend)
        assert r.status == "Ok"
        assert r.controllable == [[0., 2.5], [0., 1.5], [.5, .5]]
        assert r.reachable == r.controllable[::-1]
        np.testing.assert_array_equal(r.x, [.5, 1.5, .5])


@pytest.mark.parametrize("backend", BACKENDS)
def test_shifted_parallel_singleton(backend):
    for start, direction in ((1.5+2.**-51, (1., 3.)), (.75, (.1, .3))):
        states = [start, start+1., start+2.]
        for a, e in [(0., 0.)] if start == .75 else [(0., 0.), (0., 2.**-54), (-.5, 0.), (-.5, 2.**-54)]:
            p = [[v, 0., -v] for v in direction]
            cones = [(i, "left", a, 0., a+e, p) for i in range(2)]
            r = solve_cone_reachability(NODES[:3], [], cones, start, start+2., backend=backend)
            assert r.status == "Ok"
            assert r.controllable == r.reachable == [[x, x] for x in states]
            np.testing.assert_array_equal(r.x, states)
            np.testing.assert_array_equal(r.u, [1., 1.])
        cones = [(0, "left", 0., 0., 0., [[1., 0., -1.], [3., 0., np.nextafter(-3., 0.)]])]
        r = solve_cone_reachability(NODES[:3], [], cones, start, start+2., backend=backend)
        assert r.status == "Infeasible"


@pytest.mark.parametrize("backend", BACKENDS)
def test_distant_vertex_optimum(backend):
    rows = [(1, "left", 1., 0., -1., 1.)]
    for k in (30, 40, 54, 60):
        v = 2.**-k
        cones = [(0, "left", 1., 0., 2., [[v, 0., 1.]])]
        r = solve_cone_reachability(NODES[:3], rows, cones, .5, .5, backend=backend)
        assert r.status == "Ok"
        peak = .5+1/(1+v)
        tol = 4*np.finfo(np.float32 if backend == "cuda32" else float).eps
        np.testing.assert_allclose(r.reachable[1], [0., peak], atol=0, rtol=tol)
        np.testing.assert_allclose(r.x, [.5, peak, .5], atol=0, rtol=tol)
        np.testing.assert_allclose(r.seconds, 2/(np.sqrt(.5)+np.sqrt(peak)), atol=0, rtol=tol)


@pytest.mark.parametrize("backend", BACKENDS)
def test_distant_vertex_lower_bound(backend):
    rows = [(i, "left", 1., 0., -1., 1.) for i in range(2)]
    for h, v in ((1., 1e-16), (1., 1e-17), (1., 1e-8), (1., 1e-7), (1e200, 1e-150)):
        cones = [(0, "left", -h, -h, 0., [[v, v, 1.]])]
        r = solve_cone_reachability(NODES[:3], rows, cones, .5, .5, backend=backend)
        assert r.status == "Ok"
        tol = 2*np.finfo(np.float32 if backend == "cuda32" else float).eps
        np.testing.assert_allclose(r.reachable[1], [1/(h-v), 1.5], atol=0, rtol=tol)
        np.testing.assert_array_equal(r.x, [.5, 1.5, .5])


@pytest.mark.parametrize("backend", BACKENDS)
def test_cancelling_affine_bound(backend):
    for k, start, seconds in ((52, .5, np.sqrt(2.)), (12, .6, 1.3203961049172612)):
        cones = [(0, "left", 1., 0., 1., [[-1.+2.**-k, 0., 1.]])]
        for h in (1., .25):
            rows = [(1, "left", 1., 0., -1., h)]
            r = solve_cone_reachability(NODES[:3], rows, cones, start, .5, backend=backend)
            assert r.status == "Ok"
            assert r.reachable[1] == [0., start]
            assert r.controllable[1] == [max(0., .5-h), 1.5]
            np.testing.assert_array_equal(r.x, [start, start, .5])
            np.testing.assert_allclose(r.seconds, seconds, rtol=1e-15)


@pytest.mark.parametrize("backend", BACKENDS)
def test_anchored_bounds(backend):
    delta = 2.**-50
    for sign, width, start, end in ((-1., 4400., 700., 5000.), (1., 4400., 5000., 700.),
                                    (1., 4900., 5000., (0., 5000.))):
        cones = [(0, "left", sign*(1.-delta), 0., width*delta, [[1., 0., 0.]])]
        r = solve_cone_reachability(NODES[:2], [], cones, start, end, backend=backend)
        assert r.status == "Ok"
        bounds = r.controllable[0] if sign < 0 else r.reachable[1]
        assert bounds == [5000.-width, 5000.+width*delta/(2.-delta)]
        np.testing.assert_array_equal(r.x, [start, 5000. if isinstance(end, tuple) else end])
    cones = [(0, "left", 1.+2.**-51, 2.**-52, .5, [[1., 1., -1.]])]
    fixed = solve_cone_reachability(NODES[:2], [], cones, .5, .2, backend=backend)
    assert fixed.status == "Ok" and fixed.reachable[1] == [0., .25]
    np.testing.assert_array_equal(fixed.x, [.5, .2])
    r = solve_cone_reachability(NODES[:2], [], cones, .5, (0., .25), backend=backend)
    assert r.status == "Ok" and r.reachable[1] == [0., .25]
    np.testing.assert_array_equal(r.x, [.5, .25])
    np.testing.assert_allclose(r.seconds, 1/(np.sqrt(.5)+.5), rtol=1e-15)


@pytest.mark.parametrize("backend", BACKENDS)
def test_irrational_deceleration(backend):
    for n, a, b in ((5, 1., 3.), (20, 1., 1.), (5, .3, .7), (10, .3, .7),
                    (20, .3, .7), (2, .3, .7)):
        cones = [(i, "left", 0., 0., 1., [[a, 0., 0.], [b, 0., 0.]]) for i in range(n)]
        start, end = (.7, (0., .5)) if n == 2 else (.5, .5)
        r = solve_cone_reachability(np.arange(n+1)*.5, [], cones, start, end, backend=backend)
        assert r.status == "Ok"
        if backend == "cuda64":
            assert not r.escalated
        steps = np.arange(n+1)
        limit = 1/np.hypot(a, b)
        expected = np.minimum(start+steps*limit, .5+(n-steps)*limit)
        np.testing.assert_allclose(r.x, expected, rtol=3e-6 if backend == "cuda32" else 1e-14)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("seed,scale,trials", [(0, .1, 50), (81, 1., 100)])
def test_interior_multistage_cones(backend, seed, scale, trials):
    rng = np.random.default_rng(seed)
    for _ in range(trials):
        cones = []
        for i in range(10):
            p = rng.normal(size=(2, 3))
            p[:, 1:] *= scale
            radius = 1.1+np.linalg.norm(p[:, 1]*.5+p[:, 2])
            cones.append((i, "left", 0., 0., radius, p))
        r = solve_cone_reachability(np.arange(11)*.5, [], cones, .5, .5, backend=backend)
        assert r.status == "Ok" and r.x[0] == r.x[-1] == .5
        for i, _, _, _, radius, p in cones:
            assert np.linalg.norm(p @ [r.u[i], r.x[i], 1.]) <= radius+4*np.spacing(radius)
            x = Fraction(r.x[i])
            for u in (Fraction(r.u[i]), Fraction(r.x[i+1])-x):
                square = sum((Fraction(a)*u + Fraction(b)*x + Fraction(c))**2 for a, b, c in p)
                assert square <= Fraction(radius)**2


@pytest.mark.parametrize("backend", BACKENDS)
def test_common_state_affine_bound(backend):
    cones = [(0, "left", 1., -2., 1., [[-1.+2.**-52, 2., 1.]])]
    for h in (1., .25):
        rows = [(1, "left", 1., 0., -1., h)]
        r = solve_cone_reachability(NODES[:3], rows, cones, .5, .5, backend=backend)
        assert r.status == "Ok"
        assert r.reachable[1] == [0., .5]
        np.testing.assert_array_equal(r.x, [.5]*3)
        assert r.seconds == pytest.approx(np.sqrt(2.), rel=1e-15)

@pytest.mark.parametrize("backend", BACKENDS)
def test_certified_lower_successor(backend):
    cones = [(1, "left", 0., 0., 4., [[0., 3., 0.], [1., 1., 0.]])]
    result = solve_cone_reachability(NODES, [], cones, .5, .5, backend=backend)
    assert result.status == "Ok"
    x, y = map(Fraction, result.x[1:3])
    assert 9*x*x + y*y <= 16
    assert not result.escalated
    assert float(x) == pytest.approx(4/3, rel=1e-6)


@pytest.mark.parametrize("backend", BACKENDS)
def test_multi_row_cancelling_affine_bound(backend):
    p = [-1. + 2.**-52, 2., 1.]
    cases = [
        (1., [[v / 2 for v in p]] * 4),
        (1., [p, [0., 1., -.5]]),
        (5., [[-3. + 2.**-50, 6., 3.], [-4. + 2.**-50, 8., 4.]]),
        (5., [[-3. * (1. - 2.**-51), 6., 3.], [-4. * (1. - 2.**-51), 8., 4.]]),
    ]
    rows = [(1, "left", 1., 0., -1., .25)]
    for a, matrix in cases:
        cones = [(0, "left", a, -2*a, a, matrix)]
        r = solve_cone_reachability(NODES[:3], rows, cones, .5, .5, backend=backend)
        assert r.status == "Ok"
        np.testing.assert_array_equal(r.x, [.5] * 3)
        np.testing.assert_array_equal(r.u, [0.] * 2)
        np.testing.assert_allclose(r.seconds, np.sqrt(2.), rtol=1e-15)


@pytest.mark.parametrize("backend", BACKENDS)
def test_rounded_slice_gap(backend):
    for start, end, d, c in (
        (2., 2., 1.25 * 2.**-52, 3.),
        (5., 5., 2.**-52, 6.),
        (17., 1., 2.**-54, 2. + 2.**-51),
        (8., 8., 1.5 * 2.**-52, 9.),
    ):
        for radius, p in (
            (1., [[d, -1., c]]),
            (1.25, [[d, -1., c], [0., 0., .75]]),
            (1., [[d / 2, -.5, c / 2]] * 4),
        ):
            r = solve_cone_reachability(
                [0., .5, 1.], [(1, "left", 1., 0., 0., 1.)],
                [(0, "right", 0., 0., radius, p)], start, end, backend=backend,
            )
            assert r.status == "Ok"
            assert r.x[0] == start and r.x[2] == end
            y = Fraction(r.x[1])
            assert 0 <= Fraction(end) - y <= 1
            for u in (Fraction(r.u[0]), y - Fraction(start)):
                assert sum((Fraction(a)*u + Fraction(b)*y + Fraction(k))**2
                           for a, b, k in p) <= Fraction(radius)**2


@pytest.mark.parametrize("backend", BACKENDS)
def test_signed_cone_contraction(backend):
    linear = [(1, "left", 1., 0., -1., 8.)]
    lanes = []
    for b in (2, 5):
        for scale in (2.**-52, 1., 2.**52):
            p = [[(-2.+2.**-48)*scale, b*scale, 0.]]
            lanes.append((linear, [(0, "right", 2*scale, -b*scale, 0., p)], .5, .5))
            reverse = [(1, "left", -2*scale, -b*scale, 0., [[-p[0][0], b*scale, 0.]])]
            lanes.append(([(0, "left", 1., 0., -8., 8.)], reverse, .5, .5))
    lanes.append((linear, [(0, "left", 0., 0., 1., [[1., 0., 0.]])], .5, .5))
    *signed, clean = solve_cone_reachability_batch([0., .0625, .125], lanes, backend=backend)
    for result in signed:
        assert result.status == "Ok" and result.escalated == (backend != "cpu")
        np.testing.assert_array_equal(result.x, [.5]*3)
    assert clean.status == "Ok" and not clean.escalated
    np.testing.assert_array_equal(clean.x, [.5, .625, .5])


@pytest.mark.parametrize("backend", BACKENDS)
def test_constant_norm_successor(backend):
    for a in (2.**-54, 2.**-25):
        for at, b in (("left", -a), ("right", -a/2)):
            for sign in (-1., 1.):
                r = solve_cone_reachability(
                    NODES[:3], [(1, "left", 1., 0., -8., 8.)],
                    [(0, at, a, b, 1., [[0., 0., sign]])], .25, .25, backend=backend,
                )
                assert r.status == "Ok" and r.reachable[1] == [0., .5]
                np.testing.assert_array_equal(r.x, [.25, .5, .25])
                assert r.seconds == pytest.approx(2/(.5+np.sqrt(.5)), rel=1e-15)


@pytest.mark.parametrize("backend", BACKENDS)
def test_repeated_cone_backward_bound(backend):
    p = [[.998046875, 0., 524288.]] * 4
    r = solve_cone_reachability(
        [0., .0625, .125], [(0, "left", 1., 0., -8., 8.)],
        [(1, "left", -2., 0., 1048576., p)], .5, .5, backend=backend,
    )
    assert r.status == "Ok" and r.controllable[1] == [0., .5]
    np.testing.assert_array_equal(r.x, [.5]*3)
    assert r.seconds == pytest.approx(.125/np.sqrt(.5), rel=1e-15)


@pytest.mark.parametrize("backend", BACKENDS)
def test_cancelled_domain_and_linear_bounds(backend):
    for b, r, e in ((5., 3., 50), (13., 5., 20)):
        k = -r/b
        a = (r+2.**-e)/k
        c = (2.-np.sqrt(1.-k*k)-.5*2.**-e)/k
        args = (NODES[:3], [(0, "left", 1., 0., -1., 1.)],
                [(1, "left", r, 0., 2., [[b, a+b, c], [0., 0., 1.]])], .25, (0., 10.))
        result = solve_cone_reachability(*args, backend=backend)
        assert result.status == "Ok"
        np.testing.assert_array_equal(result.x, solve_cone_reachability(*args).x)
    linear = [(0, "left", .3*2.**-50, 1/3, -10., .1+.5*2.**-50),
              (1, "left", 1., 0., -5., 5.)]
    result = solve_cone_reachability([0., .15, .65], linear, [], .3, (0., 5.), backend=backend)
    assert result.status == "Ok"
    np.testing.assert_array_equal(result.x, [.3, .8166666666666667, 5.])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("power,tail,slack,slope,backward", [
    (32, 16, .5, 2.**-22, False),
    (19, 10, 1., 2.**-6, False),
    (19, 10, 1., 2.-2.**-8, True),
])
def test_nonparallel_small_root(backend, power, tail, slack, slope, backward):
    i = int(backward)
    nodes = NODES[:3] if not backward else [0., .0625, .125]
    p = [[slope, 0., 2.**power], [0., 0., 2.**tail]]
    args = (nodes, [(1-i, "left", 1., 0., -8., 8.)],
            [(i, "left", -2.*i, 0., 2.**power+slack, p)], .5, .5)
    result = solve_cone_reachability(*args, backend=backend)
    bounds = result.controllable if backward else result.reachable
    assert result.status == "Ok" and bounds[1][1] >= result.x[1] > .5
    assert result.x[1] >= np.nextafter(bounds[1][1], 0.)
    np.testing.assert_array_equal(result.x, solve_cone_reachability(*args).x)


@pytest.mark.parametrize("backend", BACKENDS)
def test_small_variable_norm(backend):
    for a in (2.**-25, 2.**-54):
        p = [[0., 0., 1.], [a/2, a/2, 0.]]
        args = (NODES[:3], [(1, "left", 1., 0., -8., 8.)],
                [(0, "left", a, -a, 1., p)], .25, .25)
        r = solve_cone_reachability(*args, backend=backend)
        assert r.status == "Ok" and .49 < r.x[1] <= r.reachable[1][1] <= .5
        assert r.x[1] >= np.nextafter(r.reachable[1][1], 0.)
        np.testing.assert_array_equal(r.x, solve_cone_reachability(*args).x)


@pytest.mark.parametrize("backend", BACKENDS)
def test_linear_near_stop(backend):
    a = 2.**-9
    linear = [(0, "left", a, 3.+a-3*2.**-22, -8., 1.125-2.**-22),
              (1, "left", 1., 0., -8., 8.)]
    r = solve_cone_reachability(NODES[:3], linear, [], .375, 2.**-30, backend=backend)
    assert r.status == "Ok" and r.x[1] == 2.**-16
    assert r.seconds == pytest.approx(1/(np.sqrt(.375)+2.**-8)+1/(2.**-8+2.**-15), rel=1e-14)


@pytest.mark.parametrize("backend", BACKENDS)
def test_projected_nonzero_slope(backend):
    k, e = -8/17, 2.**-40
    p = [[17., 17+(8+e)/k, (2-np.sqrt(1-k*k)-e/2)/k], [0., 0., 1.], [0., e/2, 0.]]
    args = (NODES[:3], [(0, "left", 1., 0., -1., 1.)],
            [(1, "left", 8., 0., 2., p)], .25, (0., 10.))
    r = solve_cone_reachability(*args, backend=backend)
    assert r.status == "Ok" and r.controllable[1][1] == r.x[1] > .49
    np.testing.assert_array_equal(r.x, solve_cone_reachability(*args).x)
