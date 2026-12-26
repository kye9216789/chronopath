from dataclasses import replace

import numpy as np
import pytest

import chronopath as cp


def chain(n, backend, mu=.02):
    spec = cp.Problem(
        np.linspace(0, 1, n + 1),
        ("stop",) + ("free",) * (n - 1) + ("stop",),
        tuple((i, False) for i in range(n)),
        mu,
        backend,
    )
    return spec, np.tile(np.array([1., 0., -1., 1.], spec.dtype), n)


metal = pytest.mark.skipif(not cp.has_metal(), reason="requires Metal")


@pytest.mark.parametrize("backend", ["cpu", pytest.param("metal", marks=metal)])
def test_target_is_opt_in(backend):
    spec, p = chain(16, backend)
    audited = spec.solve(p, budget=.04)
    assert audited.budget == ("BoundExceeded",)
    np.testing.assert_array_equal(audited.require(), spec.solve(p).require())
    assert audited.diagnostics[0]["mu_used"] == spec.mu
    for target in (.04, .01):
        r = spec.solve_budget(p, target=target)
        assert r.budget == ("Met",)
        diag = r.diagnostics[0]
        assert 0 < r.require()[-1] - 2 < diag["barrier"] <= diag["total"] <= target
        assert diag["mu_used"] == target / (2 * 47)
        fixed = replace(spec, mu=diag["mu_used"])
        np.testing.assert_array_equal(r.values, fixed.solve(p).require())
        d = np.tile(np.array([.1, .2, -.3, .4], spec.dtype), 16)
        w = np.zeros(spec.outputs, spec.dtype)
        w[-1] = 1
        cpu = replace(fixed, backend="cpu")
        h = 1e-4
        delta = h * d.astype(float)
        fd = (cpu.solve(p + delta).require() - cpu.solve(p - delta).require()) / (2 * h)
        np.testing.assert_allclose(fixed.jvp(p, d).require(), fd, atol=1e-6)
        np.testing.assert_allclose(fixed.vjp(p, w).require() @ d, fd[-1], atol=1e-6)
    for invalid in (None, -1., 0., np.nan, np.inf, True):
        with pytest.raises(ValueError):
            spec.solve_budget(p, target=invalid)


@metal
def test_precision_limit_and_budget_are_independent():
    spec, p = chain(512, "metal")
    for target, status in [(.04, "Met"), (.01, "BoundExceeded")]:
        r = spec.solve_budget(p, target=target)
        assert r.status == ("PrecisionLimit",)
        assert r.budget == (status,)
        assert 0 < r.values[-1] - 2 < target
        assert (r.diagnostics[0]["total"] <= target) == (status == "Met")
        fixed = replace(spec, mu=r.diagnostics[0]["mu_used"])
        assert fixed.jvp(p, p).status == ("PrecisionLimit",)
        assert fixed.vjp(p, np.ones(spec.outputs, 'f')).status == ("PrecisionLimit",)


@metal
def test_precision_limit_torch():
    torch = pytest.importorskip("torch")
    from chronopath.torch import solve, solve_with_status

    spec, p = chain(16, "metal", 1e-6)
    x = torch.tensor(p, requires_grad=True)
    with pytest.raises(RuntimeError, match="PrecisionLimit"):
        solve(spec, x)
    y, valid = solve_with_status(spec, x)
    assert not valid and y.isnan().all()
    with pytest.raises(RuntimeError, match="failed lane"):
        y[-1].backward()


@metal
def test_precision_limit_jax():
    jax = pytest.importorskip("jax")
    from chronopath.jax import solve, solve_with_status

    spec, p = chain(16, "metal", 1e-6)
    x = jax.numpy.asarray(p)
    y, valid = solve_with_status(spec, x)
    assert not valid and np.isnan(y).all()
    assert spec.solve(p).status == ("PrecisionLimit",)
    _, tangent = jax.jvp(lambda t: solve(spec, t), (x,), (x,))
    grad = jax.grad(lambda t: solve(spec, t)[-1])(x)
    assert np.isnan(tangent).all() and np.isnan(grad).all()


@pytest.mark.parametrize("backend,e,h,m", [
    pytest.param("metal", -79, 0, None, marks=metal),
    pytest.param("metal", -81, 0, None, marks=metal),
    pytest.param("metal", -56, -14, -25, marks=metal),
    pytest.param("metal", -58, -14, -26, marks=metal),
    ("cpu", -506, -10, -20),
])
def test_continuation_overflow(backend, e, h, m):
    span, hi = 2.**e, 2.**h
    optimum = 2 * np.sqrt(2 * span / hi)
    mu = 2.**m if m is not None else float(np.float32(.01 * optimum))
    spec = cp.Problem((0., span, 2 * span), ("stop", "free", "stop"),
                      ((0, False), (1, False)), mu, backend)
    p = np.tile(np.array([1., 0., -hi, hi], spec.dtype), 2)
    d = np.eye(8, dtype=spec.dtype)[3]
    target = 10 * mu if backend == "cpu" else (.05 if h else .02) * optimum
    for budget in (None, target, 2 * target):
        requested = mu if budget is None else budget / 10
        result = spec.solve(p) if budget is None else spec.solve_budget(p, target=budget)
        product = replace(spec, mu=requested).jvp(p, d)
        if e == -81 and budget == target:
            assert result.status == product.status == ("Numerical",)
            assert result.budget == ("Unverified",)
            assert np.isnan(product.values).all()
            continue
        assert result.diagnostics[0]["mu_used"] == requested
        if budget is not None:
            assert result.budget == ("Met",)
            assert result.diagnostics[0]["total"] <= budget
        y = float(result.require()[1]) / (2 * span * hi)
        assert 0 < y < 1
        curvature = (.75 * optimum / y**2.5 + requested / y**2
                     + 2 * requested * ((1-y)**-2 + (1+y)**-2))
        dx = 2 * span * requested / ((1-y)**2 * curvature)
        np.testing.assert_allclose(product.require()[1], dx, atol=0,
                                   rtol=1e-5 if backend == "metal" else 1e-12)
