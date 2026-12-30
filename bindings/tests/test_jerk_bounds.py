from dataclasses import replace
from importlib.util import find_spec
import os

import numpy as np
from numpy.testing import assert_allclose
import pytest

from chronopath import _native, jerk
from chronopath.nurbs import DynamicNurbsPath
from chronopath.paths import PolynomialPath, PiecewisePolynomial
from chronopath.toppra.constraint import JointVelocityConstraintVarying


DEVICE = "cuda" if os.getenv("CP_JERK_BACKEND", "").endswith("-cuda") else "cpu"
GRID = np.linspace(0.0, 1.0, 13)
LINE = PolynomialPath([0.0, 1.0])
V = np.linspace(1.4, 2.0, 13)[:, None]
KINDS = ("fixed", "box", "lower", "free")
ENDS = (0.6, (0.28, 1.18), (0.25, None), "free")


def problem(flags, backend="cpu"):
    i, j = flags & 3, (flags >> 2) & 3
    layout = "node" if flags & 16 else "constant"
    spec = jerk.Spec(
        GRID,
        1,
        backend=backend,
        endpoint_kinds=(KINDS[i], KINDS[j]),
        velocity_layout=layout,
    )
    limits = jerk.JerkConstraint(V if flags & 16 else 2.0, 3.0, 20.0)
    jets = (np.ones_like(V), np.zeros_like(V), np.zeros_like(V))
    p = spec.pack(limits, ENDS[i], ENDS[j], jets)
    assert spec.flags == flags and p.shape == (spec.p,) and np.isfinite(p).all()
    return spec, p


@pytest.mark.parametrize("flags", range(32))
def test_layout(flags):
    spec, p = problem(flags)
    raw = jerk.solve(spec, p)
    assert raw.feasible
    i, j = flags & 3, flags >> 2 & 3
    limits = jerk.JerkConstraint(V if flags & 16 else 2.0, 3.0, 20.0)
    boundary = (ENDS[i], 0, ENDS[j], 0)
    g = jerk.Geometry(LINE, limits, GRID, boundary)
    batch = jerk.PathBatch(spec, [g, g])
    assert_allclose(batch.results[0].x, raw.x)
    w = np.ones(spec.y)
    grad = batch.results[0].sensitivities.vjp(w)
    assert_allclose(batch.reduce(np.stack([w, w])), 2 * grad)
    assert grad[g.offset + (1, 2, 1, 0)[i]] == grad[-1] == 0
    result = jerk.retime_jerk(LINE, limits, gridpoints=GRID, boundary=boundary)
    assert_allclose(result.duration, raw.duration)
    assert_allclose(
        result.sensitivities.jvp(np.ones(g.width)).sum(), grad.sum(), atol=1e-9
    )
    if flags:
        for dtype in (np.float16, np.float32, np.int64, np.bool_):
            with pytest.raises((ValueError, TypeError)):
                jerk.solve(spec, p.astype(dtype))
            with pytest.raises((ValueError, TypeError)):
                _native.jerk_prepare(
                    GRID,
                    [],
                    spec.settings,
                    p[None].astype(dtype),
                    True,
                    [0.0, 0.0],
                    flags,
                )


def test_host_nurbs_precision():
    path = DynamicNurbsPath(
        np.repeat([0.0, 1.0], 4).astype("f"),
        3,
        np.linspace(0.0, 1.0, 4).astype("f")[:, None],
    )
    limits = jerk.JerkConstraint(2.0, 3.0, 20.0)
    assert jerk.retime_jerk(path, limits, gridpoints=GRID).feasible
    with pytest.raises(TypeError, match="float64"):
        jerk.retime_jerk(path, limits, gridpoints=GRID, boundary=(0.6, 0, "free", 0))


def test_limits_and_status():
    def run(v, start=0.6, end="free", a=0, **kwargs):
        return jerk.retime_jerk(
            LINE,
            jerk.JerkConstraint(v, 3.0, 20.0),
            gridpoints=GRID,
            boundary=(start, a, end, 0),
            **kwargs,
        )

    calls = []

    def sample(s):
        calls.append(s)
        return [1.4 + 0.6 * s]

    assert_allclose(run(JointVelocityConstraintVarying(sample)).x, run(V).x)
    assert_allclose(calls, GRID)
    with pytest.raises(ValueError, match="symmetric"):
        run(JointVelocityConstraintVarying(lambda s: [[-1.0, 2.0]]))
    for bad in (V.astype("f"), V.astype(int), True):
        with pytest.raises((TypeError, ValueError), match="float64"):
            run(bad)
    assert run(V, -0.1).status == jerk.Status.Infeasible
    assert run(V, a=1).status == jerk.Status.Unresolved
    assert run(V, stops=(1,)).status == jerk.Status.Unresolved
    assert_allclose(run(V, (0.3, None)).x, run(V, (0.3, np.inf)).x)
    for start in ((0.5, 0.2), (-0.2, 0.5), (0.1, np.nan)):
        with pytest.raises(ValueError):
            run(V, start)
    for v, end in ((V, 0.6), (2.0, "free"), (2.0, (0.6, 0.6))):
        with pytest.raises(ValueError, match="model D"):
            run(v, end=end, model="D")
    for kwargs in (dict(velocity_layout="node"), dict(endpoint_kinds=("box", "free"))):
        with pytest.raises(ValueError, match="model D"):
            jerk.Spec(GRID, 1, model="D", **kwargs)
    spec, p = problem(16)
    with pytest.raises(ValueError):
        _native.jerk_prepare(GRID, [], spec.settings, p[None], True, [0.0, 0.0], 32)


def test_auto_and_unavailable():
    spec, p = problem(20)
    auto = replace(spec, mu="auto")
    batch = jerk._CPU(auto, p[None])
    assert batch.status[0] == 0
    for mode in ("jvp", "vjp", "batch_reduce"):
        with pytest.raises(ValueError, match="inference only"):
            batch.product(mode, p[None])
    limits = jerk.JerkConstraint(V, 3.0, 20.0)
    with pytest.raises(ValueError, match="inference only"):
        jerk.retime_jerk(
            LINE,
            limits,
            gridpoints=GRID,
            boundary=(0.6, 0, (0.28, 1.18), 0),
            mu="auto",
            backward=True,
        )
    tie = replace(spec, d=2)
    jets = np.ones((13, 2))
    x = tie.pack(
        jerk.JerkConstraint(2.0, 3.0, 20.0),
        0.6,
        (0.28, 1.18),
        (jets, 0 * jets, 0 * jets),
    )
    saved = jerk._CPU(tie, x[None])
    assert saved.status[0] == 0 and saved.diag[0, 15] == 1
    with pytest.raises(ValueError):
        saved.product("jvp", np.ones_like(x[None]))


def test_constant_reduction_and_tie():
    def products(v, start):
        result = jerk.retime_jerk(
            LINE,
            jerk.JerkConstraint(v, 3.0, 20.0),
            gridpoints=GRID,
            boundary=(start, 0, "free", 0),
        )
        return result.x, result.sensitivities.vjp(np.arange(38.0))

    x, g = products(2.0, 0.6)
    y, h = products(np.full_like(V, 2.0), (0.6, 0.6))
    assert_allclose(x, y)
    assert_allclose(h[:13].sum(), g[0])
    assert_allclose(h[13:15], g[1:3])
    assert_allclose(h[15:17], g[3] / 2)


@pytest.mark.parametrize("model", ["A", "B", "C->B"])
@pytest.mark.parametrize("end", ["free", (0.28, 1.18), (0.27, None)])
def test_dip_products(model, end):
    s = np.linspace(0.0, 1.0, 25)
    a = np.array([0.86, 0.22, -0.12, 0.24, -0.16, 0.11])
    b = np.array([0.19, -0.74, 0.14, -0.27, 0.25, 0.13])
    c = np.array([-0.27, 1.13, 0.36, 0.18, -0.22, -0.38])
    path = PolynomialPath(np.stack([np.zeros(6), a, b / 2, c / 6], axis=1))
    v = np.full((25, 6), 1.6)
    v[:, 0] = 1.48 - 0.78 * np.exp(-(((s - 0.5) / 0.112) ** 2))
    q = jerk.Geometry(
        path,
        jerk.JerkConstraint(v, 4.0 + np.arange(6), 40.0 + np.arange(6)),
        s,
        (0.6, 0, end, 0),
    )
    spec = jerk.Spec(
        s, 6, model=model, mu=0.002, endpoint_kinds=q.kinds, velocity_layout="node"
    )
    p = q.params
    batch = jerk._CPU(spec, p[None])
    assert batch.status[0] == 0
    if model == "B" and end == "free":
        assert_allclose(batch.y[0, 0], 0.909922413, atol=1e-9)
    rng = np.random.default_rng(117)
    w = rng.normal(size=spec.y)
    v = rng.normal(size=spec.p)
    v /= np.linalg.norm(v)
    push = batch.product("jvp", v[None])[0]
    pull = batch.product("vjp", w[None])[0]

    def f(h):
        r = jerk.solve(spec, p + h * v)
        assert r.feasible
        return r.values

    h = 0.001
    fd = (8 * (f(h) - f(-h)) - (f(2 * h) - f(-2 * h))) / (12 * h)
    assert_allclose(push, fd, atol=2e-8, rtol=2e-8)
    assert_allclose(w @ fd, v @ pull, atol=5e-8)
    assert_allclose(w @ push, v @ pull, atol=1e-10)


def reference(spec, p):
    batch = jerk._CPU(replace(spec, backend="cpu"), p)
    return (
        batch.y,
        batch.product("jvp", np.ones_like(p)),
        batch.product("vjp", np.ones_like(batch.y)),
    )


def compare(outputs, expected):
    for out, ref in zip(outputs, expected, strict=True):
        assert_allclose(out, ref, rtol=1e-7, atol=2e-8)


if find_spec("torch"):
    import torch

    def torch_products(spec, p):
        y = jerk.solve(spec, p).values
        grad = torch.autograd.grad(y.sum(), p)[0]
        ad = torch.autograd.forward_ad
        with ad.dual_level():
            dual = ad.make_dual(p, torch.ones_like(p))
            tangent = ad.unpack_dual(jerk.solve(spec, dual).values).tangent
        return y, tangent, grad

    @pytest.mark.parametrize("flags", range(32))
    def test_torch_layout(flags):
        spec, row = problem(flags, DEVICE)
        host = np.stack([row, row])
        host[1, 0] = -1.0
        p = torch.tensor(host, device=DEVICE, requires_grad=True)
        outs = torch_products(spec, p)
        compare([a.detach().cpu().numpy() for a in outs], reference(spec, host))
        torch.testing.assert_close(
            torch.vmap(lambda a: jerk.solve(spec, a).values)(p), outs[0]
        )
        if flags:
            for dtype in (
                torch.float32,
                torch.bfloat16,
                torch.float16,
                torch.int32,
                torch.bool,
            ):
                with pytest.raises(TypeError):
                    jerk.solve(spec, p.to(dtype))

    def test_torch_guards_and_broadcast():
        def tensor(a):
            return torch.tensor(a, dtype=torch.float64, device=DEVICE)

        path = DynamicNurbsPath(
            tensor(np.repeat([0.0, 1.0], 4)),
            3,
            tensor(np.tile(np.linspace(0.0, 1.0, 4)[None, :, None], (13, 1, 1))),
        )
        base = tensor(V)
        v = base.view_as(base)
        hi = tensor(1.18)

        def run(layout, mu=0.01):
            return jerk.retime_jerk(
                path,
                jerk.JerkConstraint(v, 3.0, 20.0, velocity_layout=layout),
                gridpoints=GRID,
                boundary=(0.6, 0, (0.28, hi), 0),
                backend=DEVICE,
                mu=mu,
            ).duration

        run("node", "auto")
        for value in (hi, base):
            value.requires_grad_()
            with pytest.raises(ValueError, match="inference only"):
                run("node", "auto")
            value.requires_grad_(False)
            ad = torch.autograd.forward_ad
            with ad.dual_level():
                value.copy_(ad.make_dual(value.clone(), torch.ones_like(value)))
                with pytest.raises(ValueError, match="inference only"):
                    run("node", "auto")
        v.requires_grad_()
        auto = run("auto")
        torch.testing.assert_close(auto, run("constant"))
        shared = run("node")
        assert not torch.allclose(auto, shared)
        torch.testing.assert_close(shared, shared[0].expand(13))
        g = torch.autograd.grad(shared.sum(), v, retain_graph=True)[0]
        torch.testing.assert_close(
            g, 13 * torch.autograd.grad(shared[0], v, retain_graph=True)[0]
        )
        with pytest.raises(NotImplementedError):
            torch.autograd.grad(shared.sum(), v, create_graph=True)

    if DEVICE == "cuda":

        def test_graph_replay_bounds():
            spec, row = problem(20, DEVICE)
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                p = torch.tensor(row[None], device=DEVICE, requires_grad=True)
                torch_products(spec, p)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    outputs = torch_products(spec, p)
                for upper, dip in ((0.28, 0.9), (1.18, 1.6)):
                    with torch.no_grad():
                        p[0, 17] = upper
                        p[0, 6] = dip
                    graph.replay()
                    compare(
                        [a.detach().cpu().numpy() for a in outputs],
                        reference(spec, p.detach().cpu().numpy()),
                    )


if find_spec("jax"):
    import jax
    import jax.numpy as jnp

    @pytest.mark.parametrize("flags", range(32))
    def test_jax_layout(flags):
        with jax.enable_x64():
            spec, row = problem(flags, DEVICE)
            host = np.stack([row, row])
            host[1, 0] = -1.0
            p = jnp.asarray(host)
            fn = jax.vmap(lambda a: jerk.solve(spec, a).values)

            def products(x):
                y, push = jax.jvp(fn, (x,), (jnp.ones_like(x),))
                return y, push, jax.grad(lambda a: fn(a).sum())(x)

            compare(jax.jit(products)(p), reference(spec, host))
            if flags:
                for dtype in (
                    jnp.float32,
                    jnp.bfloat16,
                    jnp.float16,
                    jnp.int32,
                    jnp.bool_,
                ):
                    with pytest.raises(TypeError):
                        jax.jit(fn)(p.astype(dtype))

    def test_jax_guards():
        with jax.enable_x64():
            path = PiecewisePolynomial(jnp.array([0.0, 1.0]), jnp.array([[1.0], [0.0]]))

            def run(v, hi, mu="auto"):
                return jerk.retime_jerk(
                    path,
                    jerk.JerkConstraint(v, 3.0, 20.0),
                    gridpoints=GRID,
                    boundary=(0.6, 0, (0.28, hi), 0),
                    mu=mu,
                    backend=DEVICE,
                ).duration

            v = jnp.asarray(V)
            hi = jnp.asarray(1.18)
            result = jax.jit(run)(v, hi)
            assert result > 0.0
            for i in (0, 1):
                with pytest.raises(ValueError, match="inference only"):
                    jax.grad(jax.jit(run), i)(v, hi)
                with pytest.raises(ValueError, match="inference only"):
                    jax.jit(jax.vmap(jax.grad(run, i)))(v[None], hi[None])
            with pytest.raises(NotImplementedError):
                jax.grad(jax.grad(lambda x: run(v, x, 0.01)))(hi)

    def test_ffi_config_and_cache():
        from chronopath._jerk_jax import _call, _target

        with jax.enable_x64(), jax.default_device(jax.devices("cpu")[0]):
            spec, row = problem(16)
            p = jnp.asarray(row[None])
            outputs = [
                jax.ShapeDtypeStruct((1, w), t)
                for w, t in (
                    (spec.y, jnp.float64),
                    (spec.p, jnp.float64),
                    (1, jnp.int32),
                    (16, jnp.float64),
                )
            ]
            call = jax.ffi.ffi_call(_target("cpu"), outputs)
            legacy = [0, spec.n, *spec.settings, *GRID]
            for config in (
                [-2, 1, 16, *legacy],
                [-2, 2, 32, *legacy],
                [-2, 2, 0.5, *legacy],
                [-2, 2, 16, *legacy, 0],
                [-2, 2, 16, *legacy, 2, 2],
                [-2, 2, 16, *legacy[:-1], 0.5],
                [-2, 2, 16, 3, *legacy[1:]],
            ):
                with pytest.raises((ValueError, RuntimeError)):
                    jax.block_until_ready(call(p, config=np.asarray(config, float)))
            alternate = replace(spec, endpoint_kinds=("lower", "fixed"))
            _, state, status, _ = _call(p, spec=spec, mode=0)
            for s in (alternate, spec):
                push = _call(jnp.ones_like(p), state, status, spec=s, mode=1)
                assert_allclose(push, reference(s, row[None])[1], atol=1e-9)
