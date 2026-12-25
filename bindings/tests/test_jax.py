from dataclasses import replace
import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp
from chronopath.jax import solve, solve_with_status
import chronopath as cp
from test_binding import P, W, SPEC

jax.config.update("jax_enable_x64", True)
f = lambda p: solve(SPEC, p)


def test_compositions():
    p, w = jnp.array(P), jnp.array(W)
    v = jnp.arange(14, dtype=p.dtype) / 14
    jref = SPEC.jvp(P, np.array(v)).require()
    gref = SPEC.vjp(P, W).require()
    yref = SPEC.solve(P).require()
    loss = lambda p: f(p) @ w
    for fn in [f, jax.jit(f)]:
        y, j = jax.jvp(fn, (p,), (v,))
        np.testing.assert_array_equal(y, yref)
        np.testing.assert_array_equal(j, jref)
        _, back = jax.vjp(fn, p)
        np.testing.assert_array_equal(back(w)[0], gref)
    batch = jnp.stack([p, p + 0.0001 * v, p - 0.0002 * v])
    ref = np.stack([SPEC.vjp(np.asarray(a), W).require() for a in batch])
    for fn in [
        jax.jit(jax.vmap(jax.grad(loss))),
        jax.vmap(jax.jit(jax.grad(loss))),
        jax.jit(jax.grad(lambda x: (jax.vmap(f)(x) @ w).sum())),
    ]:
        np.testing.assert_array_equal(fn(batch), ref)
    jvp = lambda a: jax.jvp(f, (a,), (v,))[1]
    np.testing.assert_array_equal(
        jax.jit(jax.vmap(jvp))(batch),
        SPEC.jvp(np.asarray(batch), np.tile(v, (3, 1))).require(),
    )
    np.testing.assert_array_equal(
        jax.jit(jax.jacfwd(f))(p), SPEC.jvp(np.tile(P, (14, 1)), np.eye(14)).require().T
    )
    np.testing.assert_allclose(
        jax.jit(jax.jacrev(f))(p), jax.jacfwd(f)(p), rtol=1e-12, atol=1e-13
    )


def test_reference():
    rng = np.random.default_rng(2401)
    w = jnp.array(W)
    grad = jax.jit(jax.grad(lambda a: f(a) @ w))(jnp.array(P))
    directions = rng.normal(size=(5, len(P)))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    for h in [1e-3, 1e-4, 1e-5, 1e-6]:
        err = []
        for d in directions:
            plus, minus = (SPEC.solve(P + t * d).require() for t in (h, -h))
            y = jax.jvp(f, (jnp.array(P),), (jnp.array(d),))[1]
            err.append(
                [
                    np.max(abs((plus - minus) / (2 * h) - y)),
                    abs((plus @ W - minus @ W) / (2 * h) - grad @ d),
                ]
            )
        print("jax", h, np.max(err, axis=0))
        assert np.max(err) < 1e-5


def test_invalid():
    p = jnp.array(P)
    with pytest.raises(TypeError):
        f(p.astype(jnp.float32))
    with pytest.raises(ValueError):
        f(p[:-1])
    with pytest.raises(NotImplementedError, match="first-order"):
        jax.jit(jax.hessian(lambda a: f(a)[-1]))(p)
    batch = jnp.stack([p, p.at[3].set(jnp.nan), p])
    y, mask = jax.jit(lambda a: solve_with_status(SPEC, a))(batch)
    assert mask.tolist() == [True, False, True] and np.isnan(y[1]).all()
    g = jax.jit(jax.vmap(jax.grad(lambda a: f(a)[-1])))(batch)
    assert np.isnan(g[1]).all() and np.isfinite(g[0]).all()
    np.testing.assert_array_equal(g[0], g[2])
    assert np.isnan(solve(replace(SPEC, iterations=0), p)).all()
    loose = lambda a: solve(replace(SPEC, tolerance=0.2), a)
    assert (
        np.isfinite(loose(p)).all()
        and np.isnan(jax.grad(lambda a: loose(a)[-1])(p)).all()
    )


@pytest.mark.skipif(not cp.has_metal(), reason="CPU wheel")
def test_metal_callback():
    s = cp.Problem(
        (0.0, 0.5, 1.0),
        ("stop", "free", "stop"),
        ((0, False), (1, False)),
        0.02,
        "metal",
    )
    p = jnp.array([1.0, 0.0, -1.0, 1.0] * 2, dtype=jnp.float32)
    g = jax.jit(jax.grad(lambda a: solve(s, a)[-1]))(p)
    ref = (
        replace(s, backend="cpu").vjp(np.asarray(p, dtype="d"), np.eye(6)[-1]).require()
    )
    err = np.max(abs(ref - np.asarray(g)))
    print("jax metal", err)
    assert err < 1e-5


def test_independent_scalar_and_nested_batch():
    # Direct one-coordinate stationarity differentiation independent of Rust.
    spec = cp.Problem(
        (0.0, 0.5, 1.0), ("stop", "free", "stop"), ((0, True),), 0.05, tolerance=1e-12
    )
    p = jnp.array([0.0, 1.0, -1.0, 1.0])

    def scalar(a):
        return solve(spec, a)

    y, dx = jax.jit(lambda a: jax.jvp(scalar, (a,), (jnp.eye(4)[3],)))(p)
    z = float(y[1])
    h = 1.5 * z ** (-2.5) + 0.05 * (z ** (-2) + (1 - z) ** (-2) + (1 + z) ** (-2))
    expected = 0.05 / (1 - z) ** 2 / h
    dt = jax.jit(jax.grad(lambda a: scalar(a)[-1]))(p)[3]
    assert abs(float(dx[1]) - expected) < 1e-14
    assert abs(float(dt) + expected * z ** (-1.5)) < 1e-14
    outer = jnp.broadcast_to(p, (2, 3, 4))
    nested = jax.jit(jax.vmap(jax.vmap(scalar)))(outer)
    np.testing.assert_array_equal(nested, np.broadcast_to(y, (2, 3, 6)))


def test_mask_before_batch_reduction():
    p = jnp.asarray(P)
    batch = jnp.stack([p, p.at[3].set(jnp.nan), p])
    loss = lambda a: solve(SPEC, a)[-1]
    values, grads = jax.jit(jax.vmap(jax.value_and_grad(loss)))(batch)
    valid = jnp.isfinite(values) & jnp.isfinite(grads).all(axis=-1)
    assert valid.tolist() == [True, False, True]
    assert jnp.isnan(grads.sum(axis=0)).all()
    safe = jnp.where(valid[:, None], grads, 0).sum(axis=0)
    np.testing.assert_array_equal(safe, 2 * SPEC.vjp(P, np.eye(8)[-1]).require())
