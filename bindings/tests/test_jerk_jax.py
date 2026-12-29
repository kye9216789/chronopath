from importlib.util import find_spec
import os
import numpy as np
import pytest
from chronopath import jerk, _native
from chronopath.nurbs import DynamicNurbsPath
from test_jerk_native import data

jax = pytest.importorskip("jax")
jnp = jax.numpy
device = "cuda" if os.getenv("CP_JERK_BACKEND") == "jax-cuda" else "cpu"


def test_jit_transforms():
    if os.getenv("CP_JERK_BACKEND", "").startswith("jax"):
        assert find_spec("torch") is None
    with jax.enable_x64():
        spec, host = data(device)
        p = jnp.asarray(host)
        before = _native.jerk_counts()

        def fn(a):
            return jerk.solve(spec, a).values

        def run(a):
            y, back = jax.vjp(fn, a)
            weights = jnp.ones_like(y).at[1].set(jnp.nan)
            tangent = jnp.ones_like(a).at[1].set(jnp.nan)
            return y, back(weights)[0], jax.jvp(fn, (a,), (tangent,))[1]

        ir = jax.jit(run).lower(p).as_text()
        assert (
            "chronopath_jerk_" + device + "_v1" in ir and "callback" not in ir.lower()
        )
        y, g, d = jax.jit(run)(p)
        np.testing.assert_allclose(jax.jit(jax.vmap(fn))(p), y)
        np.testing.assert_allclose(jax.jit(jax.grad(lambda a: fn(a).sum()))(p), g)
        for a in (g, d, y):
            assert np.isfinite(a).all() and not np.asarray(a[1]).any()
        np.testing.assert_allclose(d[0].sum(), g[0].sum(), atol=1e-10)
        bad = jnp.tile(p[1], (3, 1))
        grad = jax.jit(run)(bad)[1]
        assert (
            grad.shape == bad.shape
            and grad.dtype == bad.dtype
            and not np.asarray(grad).any()
        )
        single = p.astype(jnp.float32)
        for a, b in zip(jax.jit(run)(single), jax.jit(run)(single.astype(jnp.float64))):
            assert a.dtype == jnp.float32
            np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)
        with pytest.raises(NotImplementedError):
            jax.grad(lambda a: jax.grad(lambda x: fn(x).sum())(a).sum())(p)
        if device == "cuda":
            assert (
                _native.jerk_counts()[0] == before[0]
                and _native.jerk_counts()[1] > before[1]
            )


def test_nurbs_sample():
    with jax.enable_x64():
        k = jnp.array([0.0] * 4 + [1.0] * 4)
        c = jnp.array([[0.0], [0.2], [0.7], [1.0]])

        def sample(a):
            return jerk.retime_jerk(
                DynamicNurbsPath(k, 3, a),
                jerk.JerkConstraint(2, 3, 20),
                gridpoints=np.linspace(0, 1, 13),
                backend=device,
            ).sample.sum()

        g = jax.jit(jax.grad(sample))(c)
        h = 1e-5
        np.testing.assert_allclose(
            (sample(c + h * g) - sample(c - h * g)) / (2 * h),
            (g * g).sum(),
            rtol=1e-6,
            atol=1e-8,
        )
