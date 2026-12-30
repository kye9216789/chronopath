from collections import namedtuple
from dataclasses import replace
from importlib.util import find_spec
import os

import numpy as np
from numpy.testing import assert_allclose
import pytest

from chronopath import _native, jerk
from chronopath.nurbs import DynamicNurbsPath
from chronopath.paths import PiecewisePolynomial, PolynomialPath
from _jerk_oracle import (
    JerkProblem,
    Path,
    Poly,
    Sampled,
    bezier,
    independent_sampled,
    polynomial_jets,
)

MODELS = ("A", "B", "C->B")
LIMITS = ((3.0, 5.0, 4.0), (2.0, 1.0, 4.0), (0.5, 1.0, 4.0), (0.25, 3.0, 4.0))
DEVICE = "cuda" if os.getenv("CP_JERK_BACKEND", "").endswith("-cuda") else "cpu"
FRAMEWORKS = [name for name in ("torch", "jax") if find_spec(name)]
SHAPES = (
    (3, 1, 256),
    (13, 2, 32),
    (49, 2, 1),
    (193, 7, 1),
    (256, 1, 1),
    (257, 1, 1),
    (1024, 1, 1),
)


def line(n=13, d=1, limits=(2.0, 3.0, 20.0), scale=1.0):
    path = Path((0, 1), (tuple(Poly([0, scale / (i + 1)]) for i in range(d)),))
    return JerkProblem(path, np.linspace(0, 1, n), *limits)


def fixtures():
    for limits in LIMITS:
        yield line(49, limits=limits)
    yield replace(
        line(),
        path=bezier(np.array([[0.0, 0.0], [1 / 3, 0.22], [2 / 3, 0.51], [1.0, 1.0]])),
    )
    yield replace(line(), s=np.linspace(0, 1, 13) ** 1.2)
    yield replace(line(), boundary=(0.08, 0.0, 0.09, 0.0))
    yield replace(line(), stops=(6,))
    for k in (0.01, 100.0):
        yield line(scale=k)
        yield line(limits=np.array([2.0, 3.0, 20.0]) * k, scale=k)
        yield line(limits=np.array([2.0, 3.0, 20.0]) / k ** np.arange(1, 4))


def packed(p, model):
    spec = jerk.Spec(p.s, p.limits.shape[1], p.stops, model, "auto")
    jets = polynomial_jets(p.path, p.s)
    return spec, np.r_[p.limits.ravel(), p.boundary[::2], np.asarray(jets[1:]).ravel()]


def initial_mu(p, model, terms):
    w = np.zeros_like(p.s)
    fixed = [0, *p.stops, len(w) - 1]
    for left, right in zip(fixed, fixed[1:]):
        s = p.s[left:right]
        w[left:right] = 4 * (s - p.s[left]) * (p.s[right] - s)
    dt, u, j, _ = independent_sampled(p, w, model)
    _, q, r, _ = polynomial_jets(p.path, p.s)
    speed = np.sqrt(w)
    alpha = (abs(q) / p.v_lim).max(axis=1)
    tau = (alpha * speed).max()
    for side in (slice(None, -1), slice(1, None)):
        a = q[side] * u[:, None] + r[side] * w[side, None]
        tau = max(tau, np.sqrt(abs(a) / p.a_lim).max())
    ratios = abs(j) / p.j_lim
    if model == "A":
        free = w[1:-1] > 0
        scale = (alpha * speed)[1:-1][free, None]
        jerk_scale = np.sqrt(ratios[free] / scale)
    else:
        jerk_scale = np.cbrt(ratios)
    return max(tau, jerk_scale.max()) * dt.sum() / (8 * terms)


def replay(p, model, r):
    assert r.feasible and np.isfinite(r.values).all()
    diag = r.diagnostics
    assert diag.shape == (24,) and np.isfinite(diag).all()
    mu, steps, attempts, gap, change, margin, converged, stop = diag[16:]
    assert diag[15] == converged == 1 and stop == 0
    assert mu > 0 and 3 <= steps <= attempts <= 12 and 0 <= change <= 0.0025
    assert 0 < gap <= 0.0025 and margin > 0
    dt, u, j, rows = independent_sampled(p, r.x, model)
    assert rows.min() > 0
    assert_allclose(dt.sum(), r.duration, rtol=1e-12)
    assert_allclose(u, r.u, atol=1e-10)
    assert_allclose(j, r.j, atol=1e-8)
    _, q, a, _ = polynomial_jets(p.path, p.s)
    ratios = [np.abs(q) * np.sqrt(r.x[:, None]) / p.v_lim, np.abs(j) / p.j_lim]
    for side in (slice(None, -1), slice(1, None)):
        ratios.append(abs(q[side] * u[:, None] + a[side] * r.x[side, None]) / p.a_lim)
    assert_allclose(margin, 1 - max(v.max() for v in ratios), atol=1e-10)
    if len(p.s) <= 49:
        reference = Sampled(replace(p, mu=mu), model)
        z = r.x[reference.free]
        bound = len(rows) * mu
        if model == "A":
            g = reference.system(z)[1]
            bound += np.maximum(g * z, g * (z - reference.cap)).sum()
        assert gap >= len(rows) * mu / r.duration - 1e-15
        correction_limit = (
            diag[7] * sum(reference.cap) / r.duration if model == "A" else 0.0
        )
        assert gap <= len(rows) * mu / r.duration + correction_limit + 1e-15
        assert_allclose(gap, bound / r.duration, atol=5e-7 if model == "A" else 1e-15)
        assert attempts == steps
        assert_allclose(
            mu, initial_mu(p, model, len(rows)) / 4 ** (steps - 1), rtol=1e-12
        )
        assert_allclose(r.duration, tighter(reference, z), rtol=0.005)


def tighter(reference, z):
    for _ in range(3):
        reference.p = replace(reference.p, mu=reference.p.mu / 4)
        for _ in range(50):
            value, g, h = reference.system(z)
            np.linalg.cholesky(h)
            step = np.linalg.solve(h, -g)
            if np.max(abs(step / z)) < 1e-9:
                break
            for alpha in 0.5 ** np.arange(40):
                trial = reference.system(z + alpha * step)
                if trial is not None and trial[0] <= value + 1e-4 * alpha * (
                    g @ step
                ) + 32 * np.spacing(abs(value)):
                    z = z + alpha * step
                    break
            else:
                pytest.fail("reference line search stalled")
        else:
            pytest.fail("reference Newton iteration limit")
    x = reference.profile(z).x
    dt, _, _, slack = independent_sampled(reference.p, x, reference.model)
    assert slack.min() > 0
    return dt.sum()


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("problem", list(fixtures()))
def test_reference(problem, model):
    spec, row = packed(problem, model)
    result = jerk.solve(spec, row)
    replay(problem, model, result)
    assert result.diagnostics[17] == 5


@pytest.mark.parametrize("model", MODELS)
def test_units(model):
    base = jerk.solve(*packed(line(), model))
    for k in (0.01, 100.0):
        for length, time in ((k, 1.0), (1.0, k)):
            p = line(
                scale=length,
                limits=np.array([2.0, 3.0, 20.0]) * length / time ** np.arange(1, 4),
            )
            r = jerk.solve(*packed(p, model))
            assert_allclose(r.duration, base.duration * time, rtol=1e-9)
            assert_allclose(r.x, base.x / time**2, rtol=1e-9)
            assert_allclose(r.diagnostics[16], base.diagnostics[16] * time, rtol=1e-11)


def framework_solve(name, spec, rows):
    spec = replace(spec, backend=DEVICE)
    if name == "torch":
        import torch

        out = jerk.solve(spec, torch.tensor(rows, device=DEVICE))
        return tuple(a.cpu().numpy() for a in out[:3])
    import jax

    if DEVICE == "cuda":
        assert find_spec("torch") is None and jax.default_backend() == "gpu"
    with jax.enable_x64():
        out = jax.jit(jax.vmap(lambda a: jerk.solve(spec, a)))(jax.numpy.asarray(rows))
        return tuple(np.asarray(a) for a in out[:3])


@pytest.mark.parametrize("framework", FRAMEWORKS)
@pytest.mark.parametrize("model", MODELS)
def test_parity(framework, model):
    cases = [(line(n, d), b) for n, d, b in SHAPES] + [(p, 1) for p in fixtures()]
    for p, b in cases:
        spec, row = packed(p, model)
        expected = jerk.solve(spec, row)
        replay(p, model, expected)
        packed_batch = np.tile(row, (b, 1))
        host = jerk.solve(spec, packed_batch)
        assert (host.status == 0).all()
        assert_allclose(
            host.values, np.broadcast_to(expected.values, host.values.shape)
        )
        expected_steps = (
            4
            if len(p.s) == 193
            or (len(p.s) == 13 and spec.d == 2 and b == 32 and model == "A")
            else 5
        )
        assert expected.diagnostics[17] == expected_steps
        before = _native.jerk_counts()
        y, status, diag = framework_solve(framework, spec, packed_batch)
        if DEVICE == "cuda":
            assert _native.jerk_counts()[0] == before[0]
        assert np.all(status == 0) and np.isfinite(diag).all()
        assert y.dtype == np.float64 and diag.shape == (b, 24)
        assert np.max(abs(y - expected.values) / (1 + abs(expected.values))) <= 1e-8
        for i in (15, 17, 18, 22, 23):
            assert np.all(diag[:, i] == expected.diagnostics[i])
        for i in (16, 19, 20, 21):
            assert_allclose(diag[:, i], expected.diagnostics[i], atol=1e-8, rtol=1e-8)


@pytest.mark.parametrize("framework", ["numpy", *FRAMEWORKS])
def test_lane_isolation(framework):
    spec, row = packed(line(), "A")
    rows = np.tile(row, (3, 1))
    rows[1, 3] = 10.0
    y, status, diag = (
        jerk.solve(spec, rows)[:3]
        if framework == "numpy"
        else framework_solve(framework, spec, rows)
    )
    assert list(status) == [0, 2, 0]
    assert np.isfinite(diag).all() and diag[1, 23] == 7 and not y[1].any()
    assert_allclose(y[0], y[2])
    assert_allclose(y[0], jerk.solve(spec, row).values, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize(
    "mu",
    [
        0,
        -0.0,
        -1.0,
        True,
        False,
        np.bool_(True),
        np.nan,
        np.inf,
        -np.inf,
        "AUTO",
        "0.01",
    ],
)
def test_invalid(mu):
    with pytest.raises(ValueError, match="mu"):
        jerk.Spec(line().s, 1, mu=mu)


def test_host():
    spec, row = packed(line(), "A")
    path = PolynomialPath([0.0, 1.0])
    limits = jerk.JerkConstraint(2.0, 3.0, 20.0)
    result = jerk.retime_jerk(
        path, limits, gridpoints=spec.gridpoints, mu="auto", backend=DEVICE
    )
    assert result.feasible and result.sensitivities is None
    assert result.diagnostics["converged"] == result.diagnostics["withheld"] == 1
    assert result.diagnostics["stop_code"] == 0
    unsupported = jerk.retime_jerk(
        path,
        limits,
        gridpoints=spec.gridpoints,
        mu="auto",
        backend=DEVICE,
        boundary=(0.0, 1.0, 0.0, 0.0),
    )
    assert (
        unsupported.status == jerk.Status.Unresolved
        and not unsupported.diagnostics["converged"]
    )
    assert_allclose(
        [result.diagnostics[k] for k in jerk._AUTO_FIELDS[15:]],
        jerk.solve(spec, row).diagnostics[15:],
        atol=1e-8,
    )
    with pytest.raises(ValueError, match="positive fixed"):
        jerk.retime_jerk(
            path, limits, gridpoints=spec.gridpoints, mu="auto", backward=True
        )
    with pytest.raises(ValueError, match="float64"):
        jerk.solve(spec, row.astype("f"))
    batch = jerk.PathBatch(
        spec, [jerk.Geometry(path, limits, spec.gridpoints, (0.0,) * 4)]
    )
    with pytest.raises(ValueError, match="positive fixed"):
        batch.reduce(None)
    for mode in ("jvp", "vjp", "batch_reduce"):
        with pytest.raises(ValueError, match="positive fixed"):
            batch.batch.product(mode, row)


def leaf_cases(array):
    spec, row = packed(line(), "A")
    spec = replace(spec, backend=DEVICE)
    leaves = dict(
        controls=array([[0.0], [0.3], [0.7], [1.0]]),
        knots=array([0.0] * 4 + [1.0] * 4),
        weights=array([1.0] * 4),
        velocity=array(2.0),
        acceleration=array(3.0),
        jerk=array(20.0),
        speed=array(0.0),
        end_accel=array(0.0),
        coefficients=array([[1.0], [0.0]]),
        breaks=array([0.0, 1.0]),
        packed=array(row),
    )

    Boundary = namedtuple("Boundary", "speed accel final_speed final_accel")

    def run(name, value):
        args = {**leaves, name: value}
        if name == "packed":
            return jerk.solve(spec, value).duration
        if name in ("coefficients", "breaks"):
            path = PiecewisePolynomial(args["breaks"], args["coefficients"])
        else:
            path = DynamicNurbsPath(args["knots"], 3, args["controls"], args["weights"])
        limits = jerk.JerkConstraint(
            args["velocity"], args["acceleration"], args["jerk"]
        )
        result = jerk.retime_jerk(
            path,
            limits,
            gridpoints=spec.gridpoints,
            mu="auto",
            backend=DEVICE,
            boundary=Boundary(args["speed"], args["end_accel"], 0.0, 0.0),
            backward=False,
        )
        return result.sample.sum()

    return leaves, run


@pytest.mark.parametrize(
    "api,option",
    [
        ("spec", "fraction"),
        ("spec", "beta"),
        ("spec", "gridpoints"),
        ("host", "fraction"),
        ("host", "gridpoints"),
    ],
)
@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_static_guards(api, option, framework):
    grid = line().s
    value = grid if option == "gridpoints" else 0.37

    def run(x):
        kwargs = dict(gridpoints=grid, mu="auto", backend=DEVICE)
        kwargs[option] = x
        if api == "spec":
            return jerk.Spec(d=1, **kwargs).fraction
        return jerk.retime_jerk(
            PolynomialPath([0.0, 1.0]), jerk.JerkConstraint(2.0, 3.0, 20.0), **kwargs
        ).duration

    if framework == "torch":
        import torch
        from torch.autograd import forward_ad

        x = torch.tensor(value, device=DEVICE, dtype=torch.float64)
        with pytest.raises(ValueError, match="positive fixed"):
            run(x.clone().requires_grad_())
        with forward_ad.dual_level(), pytest.raises(ValueError, match="positive fixed"):
            run(forward_ad.make_dual(x, torch.ones_like(x)))
        with pytest.raises(ValueError, match="positive fixed"):
            torch.func.grad(run)(x)
    else:
        import jax

        with jax.enable_x64():
            x = jax.numpy.asarray(value)
            with pytest.raises(ValueError, match="positive fixed"):
                jax.jit(run)(x)
            with pytest.raises(ValueError, match="positive fixed"):
                jax.jvp(run, (x,), (jax.numpy.ones_like(x),))


if "torch" in FRAMEWORKS:

    @pytest.mark.parametrize("option", ["fraction", "beta"])
    @pytest.mark.parametrize("mode", ["reverse", "forward"])
    @pytest.mark.parametrize("subclass", [False, True])
    @pytest.mark.parametrize("framework", FRAMEWORKS)
    def test_torch_reused_auto_spec(option, mode, subclass, framework):
        import torch
        from torch.autograd import forward_ad

        spec, row = packed(line(), "A")
        option_device = DEVICE if framework == "torch" else "cpu"
        value = torch.tensor(
            getattr(spec, option), device=option_device, dtype=torch.float64
        )

        class Weight(torch.nn.Parameter):
            pass

        parameter = Weight if subclass else torch.nn.Parameter
        z = parameter(value.clone(), requires_grad=False)
        spec = replace(spec, backend=DEVICE, **{option: z})
        z.fill_(0.4)
        assert getattr(spec, option) is z
        assert float(getattr(spec, option)) == 0.4
        geom = jerk.Geometry(
            PolynomialPath([0.0, 1.0]),
            jerk.JerkConstraint(2.0, 3.0, 20.0),
            spec.gridpoints,
            (0.0,) * 4,
        )
        if framework == "jax":
            import jax.numpy as jnp
            from chronopath import _jerk_jax as backend

            params = jnp.asarray(row)
        else:
            from chronopath import _jerk_torch as backend

            params = torch.tensor(row, device=DEVICE)
        batch = jerk.PathBatch(spec, [geom], framework=framework)
        assert batch.results[0].feasible
        assert jerk.solve(spec, params).feasible

        with forward_ad.dual_level():
            if mode == "reverse":
                z.requires_grad_()
            else:
                z.copy_(forward_ad.make_dual(value, torch.ones_like(value)))
            with pytest.raises(ValueError, match="positive fixed mu"):
                _ = spec.settings
            with pytest.raises(ValueError, match="positive fixed mu"):
                jerk.solve(spec, params)

            with pytest.raises(ValueError, match="positive fixed mu"):
                jerk.PathBatch(spec, [geom], framework=framework)
            with pytest.raises(ValueError, match="positive fixed mu"):
                backend.apply(spec, params)
            if framework == "jax":
                with pytest.raises(ValueError, match="positive fixed mu"):
                    backend.Products(spec, row[None])

    def test_torch_fixed_mu_derivatives():
        import torch
        from torch.autograd import forward_ad

        spec, row = packed(line(), "A")
        spec = replace(spec, backend=DEVICE, mu=0.01)
        params = torch.tensor(row, device=DEVICE, requires_grad=True)
        duration = jerk.solve(spec, params).duration
        (grad,) = torch.autograd.grad(duration, params)
        with forward_ad.dual_level():
            dual = forward_ad.make_dual(params, torch.ones_like(params))
            tangent = forward_ad.unpack_dual(jerk.solve(spec, dual).duration).tangent
        assert grad.isfinite().all() and grad.any()
        torch.testing.assert_close(tangent, grad.sum())

    def test_torch_vmap_guards():
        import torch
        from torch.autograd import forward_ad

        leaves, run = leaf_cases(
            lambda v: torch.tensor(v, device=DEVICE, dtype=torch.float64)
        )
        spec = jerk.Spec(line().s, 1, mu="auto", backend=DEVICE)
        for key, x in leaves.items():
            if key == "breaks" and DEVICE == "cpu":
                continue

            def loss(a):
                if key == "packed":
                    return a[0] + jerk.solve(spec, a).diagnostics[16]
                return run(key, a)

            batch = torch.stack((x, x))
            mapped = torch.vmap(loss)
            torch.testing.assert_close(mapped(batch), loss(x).expand(2))
            with pytest.raises(ValueError, match="positive fixed"):
                mapped(batch.clone().requires_grad_()).sum()
            with forward_ad.dual_level(), pytest.raises(
                ValueError, match="positive fixed"
            ):
                mapped(forward_ad.make_dual(batch, torch.ones_like(batch)))
            with pytest.raises(ValueError, match="positive fixed"):
                torch.func.grad(lambda a: mapped(a).sum())(batch)

    def test_torch_guards():
        import torch
        from torch.autograd import forward_ad

        leaves, run = leaf_cases(
            lambda v: torch.tensor(v, device=DEVICE, dtype=torch.float64)
        )
        for key, x in leaves.items():
            assert torch.isfinite(run(key, x))
            with pytest.raises(ValueError, match="positive fixed"):
                run(key, x.clone().requires_grad_())
            with forward_ad.dual_level(), pytest.raises(
                ValueError, match="positive fixed"
            ):
                run(key, forward_ad.make_dual(x, torch.ones_like(x)))
            if key in ("packed", "velocity", "speed"):
                with pytest.raises(ValueError, match="float64"):
                    run(key, x.float())


if "jax" in FRAMEWORKS:

    def test_jax_guards():
        import jax
        import jax.numpy as jnp

        with jax.enable_x64():
            leaves, run = leaf_cases(jnp.asarray)
            for key, x in leaves.items():

                def fn(a):
                    return run(key, a)

                assert jnp.isfinite(jax.jit(fn)(x))
                with pytest.raises(ValueError, match="positive fixed"):
                    jax.jit(jax.grad(fn))(x)
                with pytest.raises(ValueError, match="positive fixed"):
                    jax.jvp(jax.vmap(fn), (x[None],), (jnp.ones_like(x)[None],))
            with pytest.raises(ValueError, match="float64"):
                run("packed", leaves["packed"].astype(jnp.float32))
        with jax.enable_x64(False), pytest.raises(ValueError, match="JAX_ENABLE_X64"):
            run("packed", jnp.asarray(leaves["packed"]))


if DEVICE == "cuda" and "torch" in FRAMEWORKS:

    @pytest.mark.parametrize("model", MODELS)
    def test_graph(model, tmp_path):
        import torch

        spec, row = packed(line(), model)
        spec = replace(spec, backend=DEVICE)
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            p = torch.tensor(row, device=DEVICE)
            first = jerk.solve(spec, p)
            graph = torch.cuda.CUDAGraph()
            graph.enable_debug_mode()
            before = _native.jerk_counts()
            with torch.cuda.graph(graph, stream=stream):
                out = jerk.solve(spec, p)
            assert _native.jerk_counts() == (before[0], before[1] + 1)
            trace = tmp_path / "graph.dot"
            graph.debug_dump(str(trace))
            assert trace.read_text().count("jerk_forward") == 1
            p[2].mul_(0.5)
            graph.replay()
            expected = jerk.solve(spec, p)
            assert not torch.equal(first.values, out.values)
            for a, b in zip(out, expected, strict=True):
                torch.testing.assert_close(a, b)
