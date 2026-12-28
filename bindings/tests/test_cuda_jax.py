from dataclasses import replace
from importlib import import_module

import numpy as np
import pytest

import chronopath as cp
from test_cuda import chain, double_case

jax = pytest.importorskip("jax")
cj = import_module("chronopath.jax")
jnp = jax.numpy
pytestmark = pytest.mark.skipif(
    not (cp.has_cuda() and any(d.platform == "gpu" for d in jax.devices())),
    reason="requires CUDA PJRT and NVRTC",
)


@pytest.mark.parametrize(
    "n,k",
    [(1, 0), (2, 1), (3, 2), (15, 4), (17, 5), (4, 64), (64, 1), (256, 1), (512, 1)],
)
def test_parity(n, k):
    if k:
        spec, row = chain(n, k=k)
    else:
        spec = cp.Problem((0, 1), ("fixed", "stop"), (), 0.02, "cuda")
        row = np.ones(1, "f")
    rng = np.random.default_rng(30)
    d = rng.uniform(-0.5, 0.5, row.size).astype("f")
    w = rng.uniform(-0.5, 0.5, spec.outputs).astype("f")
    p = jnp.asarray(row)
    cpu = replace(spec, backend="cpu")
    x, direction = row.astype(float), d.astype(float)
    ref = cpu.prepare(x)
    h = 1e-4
    fd = (
        cpu.solve(x + h * direction).require() - cpu.solve(x - h * direction).require()
    ) / (2 * h)

    def f(a):
        return cj.solve(spec, a)

    y, j = jax.jit(lambda a, b: jax.jvp(f, (a,), (b,)))(p, jnp.asarray(d))
    value, g = jax.jit(jax.value_and_grad(lambda a: f(a) @ w))(p)
    assert all(t.devices() == p.devices() for t in (y, j, value, g))
    assert next(iter(p.devices())).platform == "gpu"
    np.testing.assert_array_equal(f(p), y)
    np.testing.assert_allclose(value, w @ y, rtol=1e-5, atol=1e-5)
    errors = [
        float(np.max(abs(np.asarray(a) - b)))
        for a, b in [
            (y, ref.result.require()),
            (j, ref.jvp(direction).require()),
            (g, ref.vjp(w.astype(float)).require()),
            (j, fd),
            (np.asarray(g) @ direction, w @ fd),
        ]
    ]
    print("parity", n, k, *errors)
    assert np.all(np.asarray(errors) <= [1e-4, 3e-5, 1e-5, 3e-5, 5e-5])


def test_scaling():
    spec, row = chain(2)
    scales = np.exp2(np.arange(-99, 81, dtype="f"))
    rows = np.tile(row, (len(scales), 1))
    rows[:, :4] *= scales[:, None]
    d = np.zeros_like(rows)
    d[:, 3] = scales
    w = np.zeros((len(rows), spec.outputs))
    w[:, -1] = 1
    cpu = replace(spec, backend="cpu", tolerance=1e-12)
    x, direction = rows.astype(float), d.astype(float)
    ref = cpu.prepare(x)
    h = 1e-4
    fd = (
        cpu.solve(x + h * direction).require()[:, -1]
        - cpu.solve(x - h * direction).require()[:, -1]
    ) / (2 * h)

    def f(p):
        return cj.solve(spec, p)

    p = jnp.asarray(rows)
    y, j = jax.jit(lambda a, b: jax.jvp(f, (a,), (b,)))(p, jnp.asarray(d))
    g = jax.jit(jax.grad(lambda a: f(a)[:, -1].sum()))(p)
    for a, b in [
        (y, ref.result.require()),
        (j, ref.jvp(direction).require()),
        (g, ref.vjp(w).require()),
        (j[:, -1], fd),
        (np.asarray(g)[:, 3] * scales, fd),
    ]:
        err = abs(np.asarray(a) - b)
        print("scaled", np.max(err), np.max(err / np.maximum(abs(b), 2**-149)))
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=2**-149)


def test_repeated_pullback_and_jacobian():
    spec, row = chain(5, graded=True)
    p = jnp.asarray(row)

    def f(a):
        return cj.solve(spec, a)

    _, back = jax.vjp(f, p)
    w = jnp.linspace(-1, 1, spec.outputs, dtype=p.dtype)
    for seed in (w, w[::-1], w, -w, w[::-1]):
        actual = back(seed)[0]
        fresh = jax.vjp(f, p)[1](seed)[0]
        assert np.asarray(actual).tobytes() == np.asarray(fresh).tobytes()
    jac = jax.jit(jax.jacrev(f))(p)
    ref = (
        replace(spec, backend="cpu")
        .vjp(np.tile(row.astype(float), (spec.outputs, 1)), np.eye(spec.outputs))
        .require()
    )
    np.testing.assert_allclose(jac, ref, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(jax.jit(jax.jacfwd(f))(p), ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("n", [2, 3, 16])
def test_lane_isolation(n):
    spec, row = chain(n)
    rows = np.tile(row, (3, 1))
    if n == 3:
        rows[1, 6:8] *= 0.001
    elif n == 16:
        spec = replace(spec, mu=1e-6)
        rows[::2].reshape(2, n, 4)[:, :, 2:] *= 2**16
    else:
        rows[1, 2] = 2
    if n != 2:
        status = "IllConditioned" if n == 3 else "PrecisionLimit"
        assert spec.vjp(rows, np.ones((3, spec.outputs), "f")).status[1] == status
    p = jnp.asarray(rows)

    def f(a):
        return cj.solve(spec, a)

    @jax.jit
    def run(a):
        y, state, mask = cj._cuda_forward.bind(a, spec=spec, mode=0)
        j = jax.jvp(f, (a,), (jnp.ones_like(a),))[1]
        g = jax.grad(lambda x: f(x).sum())(a)
        return y, state, mask, j, g

    y, state, mask, j, g = run(p)
    assert mask.tolist() == [True, n == 3, True]
    assert not np.asarray(state)[~np.asarray(mask)].view("i").any()
    assert np.isnan(np.asarray(y)[~np.asarray(mask)]).all()
    for a in (j, g):
        assert np.isnan(a[1]).all() and np.isfinite(a[0]).all()
        np.testing.assert_array_equal(a[0], a[2])
    zero_grad = jax.vjp(f, p)[1](jnp.zeros_like(y))[0]
    if n == 3:
        assert np.isnan(zero_grad[1]).all()
    else:
        assert not np.asarray(zero_grad[1]).view("i").any()
    baseline = [np.asarray(a).tobytes() for a in (y, state, mask, j, g)]
    for value in (np.nan, np.inf, -np.inf, 1e-5, 1e5):
        run(jnp.full_like(p, value))[0].block_until_ready()
        assert [np.asarray(a).tobytes() for a in run(p)] == baseline


def test_device_transforms(monkeypatch):
    spec, row = chain(4)
    p = jnp.asarray(row)

    def f(a):
        return cj.solve(spec, a)

    vg = jax.value_and_grad(lambda a: f(a)[-1])
    batch = jnp.tile(p, (6, 1)).at[:, 3].add(jnp.arange(6, dtype=p.dtype) / 128)
    for fn, arg in [
        (f, p),
        (vg, p),
        (lambda a: jax.jvp(f, (a,), (a,)), p),
        (jax.vmap(vg), batch),
    ]:
        ir = jax.jit(fn).lower(arg).as_text()
        assert "stablehlo.custom_call @" + cj._CUDA_TARGET in ir
        assert "callback" not in ir.lower()
    data = (
        jnp.zeros((6, 4, 3, 4), dtype=p.dtype)
        .at[:, :, 1, :]
        .set(batch.reshape(6, 4, 4))
    )
    values, grad = jax.jit(lambda a: jax.vmap(vg)(a[:, :, 1, :].reshape(6, -1)))(data)
    assert values.devices() == grad.devices() == p.devices()
    ref = replace(spec, backend="cpu").prepare(np.asarray(batch, dtype=float))
    np.testing.assert_allclose(values, ref.result.require()[:, -1], atol=1e-5)
    np.testing.assert_allclose(
        grad, ref.vjp(np.tile(np.eye(spec.outputs)[-1], (6, 1))).require(), atol=1e-5
    )
    with pytest.raises(TypeError):
        f(p.astype(jnp.float16))
    with pytest.raises(TypeError):
        f(jax.device_put(row, jax.devices("cpu")[0]))
    with pytest.raises(NotImplementedError, match="first-order"):
        jax.jit(jax.hessian(lambda a: f(a)[-1]))(p)
    monkeypatch.setattr(cj, "has_cuda", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA PJRT unavailable"):
        f(p)


@pytest.mark.parametrize("dtype", ["f", "d"])
@jax.enable_x64(True)
def test_device_loop(dtype):
    spec, row = chain(16)
    row = row.astype(dtype)

    @jax.jit
    def step(p):
        loss, grad = jax.value_and_grad(lambda a: cj.solve(spec, a)[-1])(p)
        return p - 1e-4 * grad, loss

    x = jnp.asarray(row)
    for _ in range(10):
        x, start = jax.block_until_ready(step(x))
    device = next(iter(x.devices()))
    before = device.memory_stats()["bytes_in_use"]
    stats = cp.stats()
    for _ in range(200):
        x, end = step(x)
    jax.block_until_ready((x, end))
    assert device.memory_stats()["bytes_in_use"] <= before + 4096
    assert stats == cp.stats()
    assert np.isfinite(end) and end < start


@pytest.mark.parametrize("mu", [0.004, 0.001, 1e-6])
@pytest.mark.parametrize("graded", [False, True])
@jax.enable_x64(True)
def test_double(mu, graded):
    spec, rows, d, w, ref = double_case(mu, graded)
    rows = np.vstack((rows, rows[0]))
    rows[-1, 4] = 2
    p, direction, seed = map(
        jnp.asarray, (rows, np.vstack((d, d[0])), np.vstack((w, w[0])))
    )

    def f(x):
        return cj.solve(spec, x)

    @jax.jit
    def run(x, tangent, loss):
        y, j = jax.jvp(f, (x,), (tangent,))
        v = jax.vjp(f, x)[1](loss)[0]
        return y, j, v

    ir = run.lower(p, direction, seed).as_text()
    assert "callback" not in ir.lower() and cj._CUDA_TARGET in ir
    for actual, expected in zip(run(p, direction, seed), ref):
        assert actual.dtype == np.float64 and actual.devices() == p.devices()
        assert np.isnan(actual[-1]).all()
        np.testing.assert_allclose(actual[:2], expected, atol=1e-8, rtol=1e-8)
    assert not np.asarray(run(p, direction, seed.at[-1].set(0))[2][-1]).any()
    assert jax.jit(lambda x: cj.solve_with_status(spec, x)[1])(p).tolist() == [
        True,
        True,
        False,
    ]
    if mu == 1e-6:
        _, j, v = run(p, direction, seed)
        for h in (1e-3, 1e-4, 1e-5):
            delta = h * direction[:2]
            fd = (f(p[:2] + delta) - f(p[:2] - delta)) / (2 * h)
            np.testing.assert_allclose(j[:2], fd, rtol=2e-6, atol=2e-7)
            np.testing.assert_allclose(
                (v[:2] * direction[:2]).sum(1),
                (fd * seed[:2]).sum(1),
                rtol=2e-6,
                atol=2e-7,
            )
    with pytest.raises(TypeError):
        run(p, direction.astype("f"), seed)


@jax.enable_x64(True)
def test_alternating_precision():
    spec, row = chain(8, graded=True)

    def loss(x):
        return cj.solve(spec, x)[-1]

    fn = jax.jit(jax.vmap(jax.value_and_grad(loss)))
    seen = {}
    for dtype in ("f", "d") * 3:
        p = jnp.asarray(np.tile(row.astype(dtype), (3, 1)))
        values = fn(p)
        assert all(a.dtype == p.dtype and a.devices() == p.devices() for a in values)
        bits = tuple(np.asarray(a).tobytes() for a in values)
        assert seen.setdefault(dtype, bits) == bits
        assert all(np.isfinite(a).all() for a in values)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@jax.enable_x64(True)
def test_trajectory_gradients(dtype):
    import test_trajectory_torch as cases

    def evaluate(backend, precision):
        def array(x):
            return jnp.asarray(x, dtype=precision)

        loss = cases.problem(jnp, array, cj.solve, backend)
        args = tuple(map(array, (cases.CONTROLS, cases.WEIGHTS, cases.TIMES)))
        fn = jax.jit(jax.value_and_grad(loss, (0, 1, 2)))
        if backend == "cuda":
            ir = fn.lower(*args).as_text()
            assert cj._CUDA_TARGET in ir and "callback" not in ir.lower()
        value, grads = fn(*args)
        return value, *grads

    actual = evaluate("cuda", dtype)
    with jax.default_device(jax.devices("cpu")[0]):
        reference = evaluate("cpu", jnp.float64)
    tol = 1e-5 if dtype == jnp.float32 else 1e-9
    for got, expected in zip(actual, reference):
        assert got.devices() == {jax.devices("gpu")[0]} and got.dtype == dtype
        assert np.isfinite(got).all()
        np.testing.assert_allclose(got, expected, atol=tol, rtol=tol)
