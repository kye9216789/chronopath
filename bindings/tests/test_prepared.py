"""Ownership, solve counts and first-order replay across host frameworks."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import gc
import sys

import numpy as np
import pytest

import chronopath as cp
from chronopath._native import stats

BACKENDS = [
    "cpu",
    pytest.param(
        "metal", marks=pytest.mark.skipif(not cp.has_metal(), reason="requires Metal")
    ),
]


@pytest.fixture(autouse=True)
def clean_handles():
    def clear():
        if "chronopath.jax" in sys.modules:
            sys.modules["chronopath.jax"]._prepared.cache_clear()
        gc.collect()
        assert stats()["live"] == 0

    clear()
    yield
    clear()


def case(backend, n=2):
    spec = cp.Problem(
        tuple(i / n for i in range(n + 1)),
        ("stop",) + ("free",) * (n - 1) + ("stop",),
        tuple((i, False) for i in range(n)),
        0.02,
        backend,
    )
    return spec, np.tile([1.0, 0.0, -1.0, 1.0], n).astype(spec.dtype)


def check_counts(start, backend, products, lanes=1):
    end = stats()
    if backend == "metal":
        assert end["metal_inits"] == 1
        assert end["metal_solves"] - start["metal_solves"] == 1
        assert end["metal_products"] - start["metal_products"] == products
    else:
        assert end["cpu_solves"] - start["cpu_solves"] == lanes
        assert end["cpu_linearizations"] - start["cpu_linearizations"] == (
            lanes if products else 0
        )


@pytest.mark.parametrize("backend", BACKENDS)
def test_concurrent_products(backend):
    spec, p = case(backend, 16)
    seeds = [
        np.random.default_rng(i)
        .normal(size=spec.outputs if i % 2 else spec.inputs)
        .astype(spec.dtype)
        for i in range(8)
    ]
    expected = [
        (spec.vjp if i % 2 else spec.jvp)(p, seed).require().tobytes()
        for i, seed in enumerate(seeds)
    ]
    start = stats()
    state = spec.prepare(p)
    p.fill(np.nan)
    check_counts(start, backend, 0)
    assert stats()["live"] == 1

    def product(i):
        return (state.vjp if i % 2 else state.jvp)(seeds[i]).require().tobytes()

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert list(pool.map(product, list(range(8)) * 8)) == expected * 8
    check_counts(start, backend, 64)
    with pytest.raises(ValueError):
        state.jvp(p[None, :])
    with pytest.raises(TypeError):
        state.vjp(np.zeros(spec.outputs, dtype=int))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("passes", [1, 2, 3])
def test_graph_lifetime_and_aliases(backend, passes):
    torch = pytest.importorskip("torch")
    from chronopath.torch import solve

    device = "mps" if backend == "metal" else "cpu"
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("requires MPS")
    spec, p = case(backend)
    backing = np.repeat(p, 2)
    param = torch.from_numpy(backing[::2]).to(device).requires_grad_()
    refs = [
        spec.vjp(p, np.eye(spec.outputs, dtype=spec.dtype)[i]).require()
        for i in (-1, 1, -1)
    ]
    start = stats()
    y = solve(spec, param, audit=True)
    ctx = y.grad_fn
    assert ctx.params.flags.owndata and not ctx.params.flags.writeable
    losses = [y[-1], y[1], y[-1]]
    for i in range(passes):
        backing.view()[6] += 1
        param.grad = None
        losses[i].backward(retain_graph=i + 1 < passes)
        np.testing.assert_array_equal(param.grad.cpu().numpy(), refs[i])
        check_counts(start, backend, i + 1)
    del losses, y, ctx
    gc.collect()
    assert stats()["live"] == 0
    y = solve(spec, torch.tensor(p, device=device, requires_grad=True))
    with torch.no_grad():
        y.grad_fn.saved_tensors[0][3] += 1
    with pytest.raises(RuntimeError, match="modified"):
        y[-1].backward()


@pytest.mark.parametrize(
    "status", ["InsufficientAccuracy", "PrecisionLimit", "Numerical", "IllConditioned"]
)
def test_lane_failure_replay(status):
    backend = "cpu" if status == "InsufficientAccuracy" else "metal"
    if backend == "metal" and not cp.has_metal():
        pytest.skip("requires Metal")
    spec, good = case(
        backend, {"IllConditioned": 3, "PrecisionLimit": 16}.get(status, 2)
    )
    bad = good.copy()
    if status == "InsufficientAccuracy":
        spec = replace(spec, tolerance=1e-8)
        bad.reshape(-1, 4)[:, 2:] *= 0.25
    elif status == "PrecisionLimit":
        spec = replace(spec, mu=1e-6)
        good.reshape(-1, 4)[:, 2:] *= 2**16
    elif status == "Numerical":
        spec = replace(spec, rows=((0, True), (1, False)))
        b = 1.9 * 2.0**127
        bad[:4] = [0.5, b, -b, 0.15 * b]
    else:
        bad[6:8] *= 0.001
    state = spec.prepare(np.stack([good, bad, good]))
    if status == "InsufficientAccuracy":
        state.result.require()
    for mode, seed in [
        ("jvp", good),
        ("vjp", np.ones(spec.outputs, dtype=spec.dtype)),
    ] * 2:
        result = getattr(state, mode)(np.tile(seed, (3, 1)))
        assert result.status == ("Ok", status, "Ok")
        assert np.isnan(result.values[1]).all()
        ref = getattr(spec, mode)(good, seed).require()
        np.testing.assert_array_equal(result.values[[0, 2]], np.stack([ref, ref]))


@pytest.mark.parametrize("backend", BACKENDS)
def test_jax_interleaving_and_eviction(backend):
    jax = pytest.importorskip("jax")
    from chronopath import jax as cj

    jax.config.update("jax_enable_x64", True)
    spec, p = case(backend)
    w = np.ones(spec.outputs, dtype=spec.dtype)

    def f(x):
        return cj.solve(spec, x)

    ref = spec.vjp(p, w).require()
    start = stats()
    y, pull = jax.vjp(f, jax.numpy.asarray(p))
    y.block_until_ready()
    for i in (1, 2):
        np.testing.assert_array_equal(pull(jax.numpy.asarray(w))[0], ref)
        check_counts(start, backend, i)
    others = []
    for i in range(1, 2 * cj._CAPACITY + 1):
        q = p.copy()
        q[3] += i / 128
        out, back = jax.vjp(f, jax.numpy.asarray(q))
        out.block_until_ready()
        others.append(back)
        assert stats()["live"] <= cj._CAPACITY
    assert stats()["live"] == cj._CAPACITY
    ref2 = spec.vjp(q, w).require()
    np.testing.assert_array_equal(others[-1](jax.numpy.asarray(w))[0], ref2)
    start = stats()
    np.testing.assert_array_equal(pull(jax.numpy.asarray(w))[0], ref)
    check_counts(start, backend, 1)
    np.testing.assert_array_equal(others[-1](jax.numpy.asarray(w))[0], ref2)
    batch = jax.numpy.asarray(np.stack([p, q]))
    start = stats()
    _, back = jax.vjp(jax.jit(jax.vmap(f)), batch)
    for i in (1, 2):
        np.testing.assert_array_equal(
            back(jax.numpy.asarray(np.stack([w, w])))[0], np.stack([ref, ref2])
        )
        check_counts(start, backend, i, lanes=2)


@pytest.mark.parametrize("backend", BACKENDS)
def test_jit_product_counts(backend):
    jax = pytest.importorskip("jax")
    from chronopath import jax as cj

    jax.config.update("jax_enable_x64", True)
    spec, p = case(backend)
    x = jax.numpy.asarray(p)

    def f(v):
        return cj.solve(spec, v)

    def loss(v):
        return f(v)[-1]

    def push(v):
        return jax.jvp(f, (v,), (v,))

    for fn, products in [
        (push, 1),
        (jax.value_and_grad(loss), 1),
        (jax.jacfwd(f), spec.inputs),
        (jax.jacrev(f), spec.outputs),
    ]:
        cj._prepared.cache_clear()
        start = stats()
        result = jax.block_until_ready(jax.jit(fn)(x))
        check_counts(start, backend, products)
        assert all(np.isfinite(a).all() for a in jax.tree.leaves(result))
    with pytest.raises(NotImplementedError, match="first-order"):
        jax.jit(jax.hessian(loss))(x)
