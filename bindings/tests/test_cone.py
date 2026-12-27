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
