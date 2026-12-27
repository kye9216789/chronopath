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
