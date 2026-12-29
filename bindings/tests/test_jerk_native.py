import numpy as np
import pytest
import chronopath as cp
from chronopath import jerk, _native
from chronopath.paths import PolynomialPath, PiecewisePolynomial
from chronopath.nurbs import DynamicNurbsPath


def data(backend="cpu", dtype=np.float64):
    spec = jerk.Spec(np.linspace(0, 1, 13), 1, backend=backend)
    row = np.r_[2.0, 3.0, 20.0, 0.1, 0.1, np.ones(13), np.zeros(26)].astype(dtype)
    p = np.tile(row, (3, 1))
    p[1, 3] = 3
    return spec, p


def test_snapshot_products_and_reduction():
    s, p = data()
    before = _native.jerk_counts()
    batch = jerk._CPU(s, p)
    p.fill(np.nan)
    assert batch.status.tolist() == [0, 2, 0]
    np.testing.assert_array_equal(batch.y[1], 0.0)
    w = np.ones_like(batch.y)
    expected = batch.product("vjp", w)
    w[1] = np.nan
    np.testing.assert_array_equal(batch.product("vjp", w), expected)
    np.testing.assert_allclose(batch.product("batch_reduce", w)[0], expected.sum(0))
    w[0] = np.nan
    with pytest.raises(ValueError):
        batch.product("vjp", w)
    assert _native.jerk_counts()[0] == before[0] + 1
    bad = jerk._CPU(s, p)
    reduced = np.frombuffer(bad.native.batch_reduce(w))
    assert reduced.shape == (s.p,) and reduced.dtype == np.float64 and not reduced.any()
    with pytest.raises(ValueError):
        batch.native.jvp(p[:, ::-1])


@pytest.mark.parametrize("model", ["A", "B", "C->B"])
def test_endpoints_and_braking(model):
    path = PolynomialPath([0, 1])
    limits = cp.JerkConstraint(2, 3, 20)

    def run(a, b):
        return cp.retime_jerk(
            path, limits, gridpoints=[0, 0.5, 1], boundary=(a, 0, b, 0), model=model
        )

    r = run(0, 0)
    for i in (3, 5):
        v = np.eye(7)[i]

        def at(h):
            return run(v[3] * h, v[5] * h).duration

        h = 1e-5
        np.testing.assert_allclose(
            r.sensitivities.jvp(v)[0],
            (-3 * r.duration + 4 * at(h) - at(2 * h)) / (2 * h),
            atol=1e-8,
            rtol=0,
        )
    for a, b in ((1, 0), (0, 1)):
        if model == "B":
            limits = cp.JerkConstraint(2, 3, 0.25)
            assert run(a, b).x[1] == pytest.approx(0.5750297677216659, abs=1e-10)
        limits = cp.JerkConstraint(2, 1, 20)
        assert run(a * 1.8, b * 1.8).status is jerk.Status.Infeasible


def test_reasons():
    path = PolynomialPath([0, 1])

    def run(p=path, **opts):
        return cp.retime_jerk(
            p, cp.JerkConstraint(2, 3, 20), gridpoints=[0, 0.5, 1], **opts
        )

    for r, reason in [
        (run(stops=(1,)), "adjacent fixed nodes"),
        (run(boundary=(0, 0.1, 0, 0)), "endpoint acceleration"),
        (run(boundary=(2, 0, 0, 0)), "no strict endpoint velocity slack"),
        (
            run(
                PiecewisePolynomial([0, 0.31, 1], [[0.0, 1.0], [1.0, 1.0], [0.0, 0.31]])
            ),
            "path is not C2",
        ),
    ]:
        assert r.status is jerk.Status.Unresolved and r.diagnostics["reason"] == reason
        assert (
            r.duration == 0 and r.x is r.u is r.j is r.sample is r.sensitivities is None
        )
    with pytest.raises(ValueError):
        run(backend="metal")
    assert run(backward=False).sensitivities is None


@pytest.mark.parametrize("n", [13, 25, 49])
@pytest.mark.parametrize("power", [1.0, 1.6])
@pytest.mark.parametrize("d", [2, 3, 7])
@pytest.mark.parametrize("stop", [False, True])
def test_multistart(n, power, d, stop):
    grid = np.linspace(0, 1, n) ** power
    axis = np.linspace(0.1, 1.0, d)
    q = np.tile(axis, (n, 1))
    p = np.r_[np.repeat([2.0, 3.0, 20.0], d), 0.1, 0.1, q.ravel(), np.zeros(2 * n * d)]
    for model in ("A", "C->B"):

        def run(beta):
            return jerk.solve(
                jerk.Spec(grid, d, (n // 2,) if stop else (), model, beta=beta), p
            )

        a, b = run(0.05), run(0.3)
        assert a.feasible and b.feasible
        np.testing.assert_allclose(a.values, b.values, rtol=2e-6, atol=2e-7)


def test_nurbs_descent_and_permutation():
    knots = np.r_[np.zeros(4), 0.4, np.ones(4)]
    weights = np.array([1.0, 1.1, 0.9, 1.0, 1.0])
    controls = np.outer([0.0, 0.14, 0.5, 0.8, 1.0], np.linspace(0.1, 1.0, 7))

    def run(c):
        return cp.retime_jerk(
            DynamicNurbsPath(knots, 3, c, weights),
            cp.JerkConstraint(2, 3, 20),
            gridpoints=np.linspace(0, 1, 13),
        )

    r = run(controls)
    assert r.feasible
    np.testing.assert_allclose(
        r.sample, run(controls[:, ::-1]).sample[::-1], atol=1e-12
    )
    w = np.zeros(1 + r.x.size + r.u.size + r.j.size + 7)
    w[0] = 1.0
    g = r.sensitivities.vjp(w)[7:].reshape(controls.shape)
    g[[0, -1]] = 0
    assert run(controls - 1e-4 * g).duration < r.duration
    direction = np.r_[np.zeros(7), g.ravel()]
    h = 1e-6
    fd = (run(controls + h * g).sample - run(controls - h * g).sample) / (2 * h)
    np.testing.assert_allclose(r.sensitivities.jvp(direction)[-7:], fd, atol=1e-8)
