"""Long-chain sensitivity checks against FP64 and forward re-solves."""

from dataclasses import replace

import numpy as np
import pytest

import chronopath as cp

pytestmark = pytest.mark.skipif(not cp.has_metal(), reason="requires Metal")


def chain(n, graded=False):
    t = np.arange(n + 1) / n
    nodes = t * (0.65 + 0.35 * t) if graded else t
    kinds = ("stop",) + ("free",) * (n - 1) + ("stop",)
    rows = tuple(
        (i, right) for i in range(n) for right in ([False, True] if graded else [False])
    )
    spec = cp.Problem(nodes, kinds, rows, 0.02, "metal")
    stage = [1, 0, -1, 1]
    if graded:
        stage.extend([0.4, 0.25, -1, 1])
    return spec, np.tile(stage, n).astype(np.float32)


@pytest.mark.parametrize("n", [15, 17, 31, 33, 63, 65, 129])
def test_odd_midpoint_products(n):
    spec, p = chain(n)
    cpu = replace(spec, backend="cpu")
    d = np.tile(np.array([0.1, 0.2, -0.3, 0.4], np.float32), n)
    w = np.zeros(spec.outputs, np.float32)
    w[-1] = 1
    j = spec.jvp(p, d).require()
    g = spec.vjp(p, w).require()
    x = p.astype(float)
    v = d.astype(float)
    np.testing.assert_allclose(j, cpu.jvp(x, v).require(), atol=3e-5)
    np.testing.assert_allclose(g, cpu.vjp(x, w.astype(float)).require(), atol=1e-5)
    h = 1e-4
    fd = (cpu.solve(x + h * v).require() - cpu.solve(x - h * v).require()) / (2 * h)
    np.testing.assert_allclose(j, fd, atol=3e-5)
    np.testing.assert_allclose(g @ v, w @ fd, atol=5e-5)


@pytest.mark.parametrize("n", [154, 192, 256, 512])
@pytest.mark.parametrize("graded", [False, True])
def test_long_products(n, graded):
    s, p = chain(n, graded)
    cpu = replace(s, backend="cpu")
    d = np.random.default_rng(30).uniform(-0.5, 0.5, p.size).astype(np.float32)
    w = np.zeros((3, s.outputs), np.float32)
    w[0, n // 2] = w[1, -1] = 1
    w[2] = np.random.default_rng(31).uniform(-0.5, 0.5, s.outputs)
    batch = np.tile(p, (len(w), 1))
    j = s.jvp(p, d).require()
    v = s.vjp(batch, w).require()
    np.testing.assert_allclose(
        j, cpu.jvp(p.astype(float), d.astype(float)).require(), atol=3e-5
    )
    np.testing.assert_allclose(
        v, cpu.vjp(batch.astype(float), w.astype(float)).require(), atol=1e-5
    )
    h = 1e-4
    delta = h * d.astype(float)
    fd = (cpu.solve(p + delta).require() - cpu.solve(p - delta).require()) / (2 * h)
    np.testing.assert_allclose(j, fd, atol=3e-5)
    np.testing.assert_allclose(v.astype(float) @ d, w @ fd, atol=5e-5)


@pytest.mark.parametrize("n,width", [(3, 0.001), (512, 0.1)])
def test_local_near_singularity_is_lane_local(n, width):
    s, p = chain(n)
    batch = np.tile(p, (3, 1))
    batch[1, 4 * (n // 2) + 2 : 4 * (n // 2) + 4] *= width
    assert s.solve(batch).status == ("Converged",) * 3
    for fn, seed in [(s.jvp, p), (s.vjp, np.ones(s.outputs, np.float32))]:
        result = fn(batch, np.tile(seed, (3, 1)))
        assert result.status == ("Ok", "IllConditioned", "Ok")
        assert np.isnan(result.values[1]).all()
        np.testing.assert_array_equal(
            result.values[[0, 2]], np.tile(fn(p, seed).require(), (2, 1))
        )


def test_long_torch_backward():
    torch = pytest.importorskip("torch")
    if not torch.backends.mps.is_available():
        pytest.skip("requires MPS")
    from chronopath.torch import solve

    s, p = chain(512, graded=True)
    param = torch.tensor(p, device="mps", requires_grad=True)
    solve(s, param)[-1].backward()
    w = np.zeros(s.outputs)
    w[-1] = 1
    ref = replace(s, backend="cpu").vjp(p.astype(float), w).require()
    np.testing.assert_allclose(param.grad.cpu().numpy(), ref, atol=2e-6)


def test_long_jax_products():
    jax = pytest.importorskip("jax")
    from chronopath.jax import solve

    s, p = chain(512)
    d = np.zeros_like(p)
    d[3::4] = 1
    w = np.zeros(s.outputs, np.float32)
    w[256] = 1
    cpu = replace(s, backend="cpu")
    param = jax.numpy.asarray(p)
    _, tangent = jax.jvp(lambda q: solve(s, q), (param,), (jax.numpy.asarray(d),))
    grad = jax.grad(lambda q: solve(s, q)[256])(param)
    ref = cpu.jvp(p.astype(float), d.astype(float)).require()
    np.testing.assert_allclose(tangent, ref, atol=2e-4)
    ref = cpu.vjp(p.astype(float), w.astype(float)).require()
    np.testing.assert_allclose(grad, ref, atol=1e-6)


@pytest.mark.parametrize("power", [1.25, 2.0])
def test_clustered_grid_polish(power):
    n = 512
    s, p = chain(n)
    s = replace(s, nodes=(np.arange(n + 1) / n) ** power)
    cpu = replace(s, backend="cpu")
    d = np.random.default_rng(30).uniform(-0.5, 0.5, p.size).astype(np.float32)
    w = np.random.default_rng(31).uniform(-0.5, 0.5, s.outputs).astype(np.float32)
    for mode, seed in [("jvp", d), ("vjp", w)]:
        actual = getattr(s, mode)(p, seed).require()
        ref = getattr(cpu, mode)(p.astype(float), seed.astype(float)).require()
        np.testing.assert_allclose(actual, ref, atol=3e-5)
