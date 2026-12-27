from importlib.util import find_spec

import numpy as np
import pytest

import chronopath as cp
from chronopath import Problem
from chronopath.constraints import compile_constraints, velocity_rows
from chronopath.kinematics import joint_constraints

NODES = (0.0, 0.5, 1.0)
POINT = np.array([-1.1, 0.18, -1.45, -0.33, -2.3, 2.1, 0.5, 0.6])
MU = 0.04


def compile_joint(z, xp, backend):
    q, b, lo, hi, al, ah, start, end = (z[..., i] for i in range(8))
    one = xp.ones_like(q)

    def field(left, middle, right):
        return xp.stack((one * left, middle, one * right), -1)[..., None]

    return joint_constraints(
        NODES,
        field(-0.8, q, -0.9),
        field(-0.12, b, 0.08),
        field(-1.7, lo, -1.8),
        field(0, hi, 0),
        field(-2.4, al, -2.2),
        field(2.5, ah, 2.6),
        start=start,
        end=end,
        xp=xp,
        backend=backend,
        mu=MU,
    )


def physical_solution(z):
    q, b, lo, hi, al, ah, start, end = z
    spec = Problem(
        NODES,
        ("fixed", "free", "fixed"),
        ((0, False), (0, True), (0, True), (1, False), (1, True)),
        mu=MU,
        tolerance=1e-11,
    )
    p = np.array(
        [
            start**2,
            end**2,
            -0.8,
            -0.12,
            -2.4,
            2.5,
            q,
            b,
            al,
            ah,
            0,
            1,
            (hi / q) ** 2,
            (lo / q) ** 2,
            q,
            b,
            al,
            ah,
            -0.9,
            0.08,
            -2.2,
            2.6,
        ]
    )
    return spec.solve(p).require()


def stationarity(x, z):
    q, b, lo, hi, al, ah, start, end = z
    root = np.sqrt(x)
    dt = -sum(0.5 / root / (root + v) ** 2 for v in (start, end))
    left, right = x - start**2, end**2 - x
    strips = (
        (-0.8 * left - 0.12 * start**2, -0.8, -2.4, 2.5),
        (q * left + b * x, q + b, al, ah),
        (q * right + b * x, b - q, al, ah),
        (-0.9 * right + 0.08 * end**2, 0.9, -2.2, 2.6),
        (q * q * x, q * q, hi * hi, lo * lo),
    )
    barrier = (
        sum(d * (1 / (h - y) - 1 / (y - lower)) for y, d, lower, h in strips) - 1 / x
    )
    return dt + MU * barrier, dt


def implicit_time_gradient(x):
    step = 1e-24
    residual, dt = stationarity(x, POINT)
    assert abs(residual) < 1e-9
    curvature = stationarity(x + 1j * step, POINT)[0].imag / step
    mixed = np.array(
        [stationarity(x, POINT + v)[0].imag / step for v in np.eye(8) * 1j * step]
    )
    direct = np.zeros(8)
    direct[-2:] = -1 / (np.sqrt(x) + POINT[-2:]) ** 2
    return direct - dt * mixed / curvature


def check_solution(y, grad):
    expected = physical_solution(POINT)
    h = 1e-5
    fd = np.array(
        [
            (physical_solution(POINT + v)[-1] - physical_solution(POINT - v)[-1])
            / (2 * h)
            for v in np.eye(8) * h
        ]
    )
    analytic = implicit_time_gradient(expected[1])
    np.testing.assert_allclose(fd, analytic, atol=1e-8)
    print("analytic", analytic)
    print("profile", y, "gradient", grad, "FD", fd, "max", np.max(abs(grad - fd)))
    np.testing.assert_allclose(y, expected, atol=3e-6, rtol=3e-6)
    np.testing.assert_allclose(grad, fd, atol=4e-6, rtol=3e-5)
    np.testing.assert_allclose(
        y[-1], np.sum(1 / (np.sqrt(y[1:3]) + np.sqrt(y[:2]))), rtol=2e-6
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_velocity_physics(dtype):
    q, lo, hi, speed = np.meshgrid(
        [-2.0, 0.0, 2.0],
        [-3.0, -1.0, 0.0, 1.0],
        [-2.0, 0.0, 1.0, 3.0],
        [0.0, 0.25, 0.5, 1.0, 1.5, 2.0],
    )
    _, b, lower, upper = np.moveaxis(
        velocity_rows(q.astype(dtype), lo.astype(dtype), hi.astype(dtype), xp=np), -1, 0
    )
    x = speed.astype(dtype) ** 2
    margin = 3 * np.finfo(dtype).eps * np.abs(b * x)
    np.testing.assert_array_equal(
        (lower <= b * x + margin) & (b * x - margin <= upper),
        (lo <= q * speed) & (q * speed <= hi),
    )


@pytest.mark.parametrize("mode", ["collocation", "interpolation"])
def test_linear_physics(mode):
    nodes = (0.0, 0.125, 0.5, 1.0)
    rng = np.random.default_rng(57)
    a, b, c, lo, hi = rng.normal(size=(5, 4, 3))
    hi = lo + abs(hi)
    spec, p = compile_constraints(
        nodes, linear=(a, b, c, lo, hi), discretization=mode, xp=np, start="free", end=0
    )
    assert spec.kinds == ("free", "free", "free", "stop")
    assert len(spec.rows) == (9 if mode == "collocation" else 18)
    for r, ((i, right), (ucoef, xcoef, lower, upper)) in enumerate(
        zip(spec.rows, p.reshape(-1, 4))
    ):
        k, j = i + right, r % 3
        x, u = rng.normal(size=2)
        delta = 2 * (nodes[i + 1] - nodes[i]) * right
        value = ucoef * u + xcoef * (x + delta * u)
        physical = (a[k, j] + delta * b[k, j]) * u + b[k, j] * x + c[k, j]
        np.testing.assert_allclose(
            [value - lower, upper - value],
            [physical - lo[k, j], hi[k, j] - physical],
            atol=1e-14,
        )


def test_endpoint_contract():
    q = np.ones((3, 1))
    for start in ("stop", "free", 1.0, -1.0):
        spec, p = compile_constraints(NODES, velocity=(q, q * 0, q), start=start, xp=np)
        result = spec.solve(p)
        if start == -1.0:
            assert np.isnan(result.values).all()
        else:
            y = result.require()
            assert y[2] == 0 and 0 < y[1] < 1
            assert 0 < y[0] < 1 if start == "free" else y[0] == (start == 1.0)
    spec, p = compile_constraints(NODES, velocity=(q, q * 0.1, q), xp=np)
    assert np.isnan(spec.solve(p).values).all()
    with pytest.raises(ValueError):
        compile_constraints(NODES, velocity=(q, q, q), xp=np, discretization="right")
    with pytest.raises(ValueError):
        compile_constraints(NODES, velocity=(q[:2], q, q), xp=np)


def check_affine(a, xp, backend, solve, host):
    for mode in ("collocation", "interpolation"):
        spec, p = compile_constraints(
            NODES,
            linear=(a, 0.1, 0.25, -2.0, 2.0),
            discretization=mode,
            xp=xp,
            backend=backend,
            mu=MU,
        )
        rows = []
        coefficients = (1.0, -0.8, 0.7)
        for i in range(2):
            rows.append((i, coefficients[i]))
            if mode == "interpolation":
                rows.append((i, coefficients[i + 1] + 0.1))
        reference = Problem(
            NODES, ("stop", "free", "stop"), tuple((i, False) for i, _ in rows), mu=MU
        )
        parameters = np.ravel([(u, 0.1, -2.25, 1.75) for _, u in rows])
        np.testing.assert_allclose(
            host(solve(spec, p)), reference.solve(parameters).require(), atol=3e-6
        )


@pytest.mark.parametrize("e, f, g", [(-120, -47, 15), (-126, -52, 10), (-120, -50, 12)])
def test_opposite_bound_scale(e, f, g):
    q = np.array([2.0**e, -(2.0**e)], dtype="f")

    def rows(opposite):
        lo = np.array([-opposite, -(2.0**f)], dtype="f")
        return velocity_rows(q, lo, -lo[::-1], xp=np)

    result = rows(2.0**g)
    np.testing.assert_array_equal(result, rows(1.0))
    assert (result[:, 1] >= np.finfo("f").tiny).all()
    np.testing.assert_array_equal(
        result[:, 3].astype(float) / result[:, 1], 2.0 ** (2 * (f - e))
    )


def underflow_case(dtype, at_end):
    exponent, speed = (-90, 2.0**-60) if dtype == np.float32 else (-600, 2.0**-500)
    k = -1 if at_end else 0
    q = np.ones((6, 3, 1), dtype=dtype)
    q[:, k, 0] = np.array([-1, 1, -1, 1, 0, 0]) * 2.0**exponent
    lo = np.full_like(q, -5.0)
    hi = np.full_like(q, 5.0)
    lo[:, k, 0] = [0, -1, -1, 0, 0, -1]
    hi[:, k, 0] = [1, 0, 0, 1, 1, 0]
    return (q, lo, hi), {"end" if at_end else "start": speed}


@pytest.mark.parametrize("at_end", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_underflow_signed_endpoints(dtype, at_end):
    (q, lo, hi), options = underflow_case(dtype, at_end)
    spec, p = joint_constraints(
        NODES, q, np.zeros_like(q), lo, hi, -10.0, 10.0, xp=np, **options
    )
    result = spec.solve(p.astype(float))
    np.testing.assert_array_equal(
        np.isfinite(result.values[:, -1]), [False, False, True, True, True, True]
    )


@pytest.mark.parametrize("dtype, exponent", [(np.float32, -60), (np.float64, -500)])
def test_rounded_subnormal_product(dtype, exponent):
    speed = 2.0**exponent
    unit = float(np.finfo(dtype).smallest_subnormal)
    q = np.ones((4, 3, 1), dtype=dtype)
    q[:, 0, 0] = np.array([-1.25, -1.0, 1.0, 1.25]) * (unit / speed)
    hi = np.ones_like(q)
    hi[:, 0, 0] = unit
    spec, p = compile_constraints(NODES, velocity=(q, -hi, hi), start=speed, xp=np)
    result = spec.solve(p.astype(float))
    np.testing.assert_array_equal(
        np.isfinite(result.values[:, -1]), [False, True, True, False]
    )


def endpoint_cases(dtype, at_end):
    speed = 2.0 ** (-60 if dtype == np.float32 else -500)
    unit = float(np.finfo(dtype).smallest_subnormal)
    step = unit / speed
    cases = [
        (step, 2 * unit, 1.0, False),
        (-step, -1.0, -2 * unit, False),
        (step, 0.0, 1.0, True),
        (-step, -1.0, 0.0, True),
        (step, 0.0, 0.0, False),
        (0.0, 2 * unit, 1.0, False),
        (-0.0, -1.0, -2 * unit, False),
        (unit, -1.0, 0.0, False),
        (-unit, 0.0, 1.0, False),
        (1.0, -1.0, 1.0, True),
    ]
    for k in (1, 2, 3):
        cases.extend(
            [(2 * step, k * unit, 1.0, k <= 2), (-2 * step, -1.0, -k * unit, k <= 2)]
        )
    q = np.ones((len(cases), 3, 1), dtype=dtype)
    lo, hi = -5 * q, 5 * q
    i = -1 if at_end else 0
    q[:, i, 0], lo[:, i, 0], hi[:, i, 0], expected = zip(*cases)
    return (q, lo, hi), speed, expected


def endpoint_status(q, lo, hi, speed, at_end, xp, backend, solve):
    options = {"end" if at_end else "start": speed}
    spec, p = joint_constraints(
        NODES,
        q,
        xp.zeros_like(q),
        lo,
        hi,
        -10.0,
        10.0,
        backend=backend,
        xp=xp,
        **options,
    )
    rows = p[..., 1:].reshape((*q.shape[:-2], -1, 4))
    return rows[..., -1 if at_end else 0, :], xp.isfinite(solve(spec, p)[..., -1])


def check_endpoint_status(rows, ok, expected):
    expected_rows = np.zeros_like(rows)
    expected_rows[:, 2] = np.where(expected, -1, 1)
    expected_rows[:, 3] = 2
    np.testing.assert_array_equal(rows, expected_rows)
    np.testing.assert_array_equal(ok, expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_exact_endpoint_products(dtype):
    eps = float(np.finfo(dtype).eps)
    q = np.array(
        [1 + eps, 1 + eps, 1 + eps, -(1 + eps), np.inf, -np.inf, np.nan, 1.0, 1.0],
        dtype,
    )
    bound = 1 + 2 * eps
    lo = np.array([0.0, bound, 0.0, -bound, -1.0, -1.0, -1.0, -np.inf, 0.0], dtype)
    hi = np.array([bound, 2.0, bound + eps, 0.0, 1.0, 1.0, 1.0, 1.0, np.inf], dtype)
    _, p = compile_constraints(
        NODES,
        velocity=(
            np.broadcast_to(q[:, None, None], (len(q), 3, 1)),
            lo[:, None, None],
            hi[:, None, None],
        ),
        start=1 + eps,
        xp=np,
    )
    np.testing.assert_array_equal(
        p[:, 3] < 0, [False, True, True, False, False, False, False, False, False]
    )


def mixed_points():
    points = np.tile(POINT, (5, 1))
    points[1, 0] = 0
    points[2, 0] = 1
    points[3, 2:4] = [2, 1]
    points[4, 0] = np.nan
    return points


def tiny_inputs():
    return [
        [2.0**-120, -(2.0**-120), 0.0, 0.0, np.nan],
        [-1.0, -(2.0**-120), 0.0, 1.0, -1.0],
        [2.0**-120, -(2.0**-121), 0.0, 2.0, 1.0],
    ]


def check_tiny(rows, grad):
    assert np.isfinite(rows).all() and np.isfinite(grad).all()
    assert (rows[:2, 1] > 0).all()
    np.testing.assert_array_equal(
        rows[:2] / rows[:2, 1:2], [[0, 1, 0, 1], [0, 1, 0.25, 1]]
    )
    assert rows[2, 2] < 0 < rows[2, 3]
    assert (rows[3:, 2] > 0).all()
    np.testing.assert_array_equal(grad[:, 2:], 0)


if find_spec("torch"):
    import torch
    from chronopath.torch import solve as torch_solve, solve_with_status

    @pytest.mark.parametrize(
        "backend",
        ["cpu"]
        + (["metal"] if cp.has_metal() else [])
        + (["cuda"] if torch.cuda.is_available() else []),
    )
    @pytest.mark.parametrize("at_end", [False, True])
    def test_torch_endpoint_bits(backend, at_end):
        dtype = np.float64 if backend == "cpu" else np.float32
        fields, speed, expected = endpoint_cases(dtype, at_end)
        device = "mps" if backend == "metal" else backend
        args = [torch.tensor(x, device=device) for x in fields]
        rows, ok = endpoint_status(
            *args,
            speed,
            at_end,
            torch,
            backend,
            lambda s, p: solve_with_status(s, p)[0],
        )
        check_endpoint_status(rows.cpu().numpy(), ok.cpu().numpy(), expected)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_torch_isolation(dtype):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        z = torch.tensor(tiny_inputs(), device=device, dtype=dtype, requires_grad=True)
        rows = velocity_rows(*z, xp=torch)
        (grad,) = torch.autograd.grad(rows.sum(), z)
        check_tiny(rows.detach().cpu().numpy(), grad.cpu().numpy())

    @pytest.mark.parametrize("backend", ["cpu", "cuda"])
    def test_torch(backend):
        if backend == "cuda" and not torch.cuda.is_available():
            pytest.skip("requires CUDA")
        dtype = torch.float32 if backend == "cuda" else torch.float64
        z = torch.tensor(POINT, device=backend, dtype=dtype, requires_grad=True)
        check_affine(
            z.new_tensor([[1.0], [-0.8], [0.7]]),
            torch,
            backend,
            torch_solve,
            lambda a: a.cpu().numpy(),
        )
        y = torch_solve(*compile_joint(z, torch, backend))
        (grad,) = torch.autograd.grad(y[-1], z)
        assert y.device == grad.device == z.device
        check_solution(y.detach().cpu().numpy(), grad.cpu().numpy())
        mixed = torch.tensor(
            mixed_points(), device=backend, dtype=dtype, requires_grad=True
        )
        profiles, ok = solve_with_status(*compile_joint(mixed, torch, backend))
        assert ok.tolist() == [True, False, False, False, False]
        assert torch.isnan(profiles[1:]).all()
        (g,) = torch.autograd.grad(profiles[0, -1], mixed)
        torch.testing.assert_close(g[0], grad)
        assert (g[1:] == 0).all()
        if backend == "cuda":
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream), torch.no_grad():
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    captured = torch_solve(*compile_joint(z, torch, backend))
                z[6].add_(0.05)
                graph.replay()
                torch.testing.assert_close(
                    captured, torch_solve(*compile_joint(z, torch, backend))
                )
                assert not torch.equal(captured, y)


if find_spec("jax"):
    import jax
    import jax.numpy as jnp
    from chronopath.jax import solve as jax_solve

    @pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
    def test_jax_isolation(dtype):
        with jax.enable_x64(True):
            z = jnp.asarray(tiny_inputs(), dtype=dtype)

            def rows(x):
                return velocity_rows(*x, xp=jnp)

            grad = jax.jit(jax.grad(lambda x: rows(x).sum()))(z)
            check_tiny(np.asarray(jax.jit(rows)(z)), np.asarray(grad))

    def jax_backends():
        if jax.default_backend() == "gpu":
            return ["cuda"]
        return ["cpu", "metal"] if cp.has_metal() else ["cpu"]

    @pytest.mark.parametrize("backend", jax_backends())
    @pytest.mark.parametrize("at_end", [False, True])
    def test_jax_endpoint_bits(backend, at_end):
        with jax.enable_x64(True):
            dtype = np.float64 if backend == "cpu" else np.float32
            fields, speed, expected = endpoint_cases(dtype, at_end)

            def evaluate(q, lo, hi):
                return endpoint_status(
                    q, lo, hi, speed, at_end, jnp, backend, jax_solve
                )

            args = tuple(map(jnp.asarray, fields))
            for run in (evaluate, jax.jit(jax.vmap(evaluate))):
                rows, ok = run(*args)
                check_endpoint_status(np.asarray(rows), np.asarray(ok), expected)

    @pytest.mark.parametrize("backend", jax_backends())
    def test_failed_pullbacks(backend):
        with jax.enable_x64(True):
            dtype = jnp.float64 if backend == "cpu" else jnp.float32
            points = np.tile(POINT, (5, 1))
            points[1, 4:6] = [50.0, 60.0]
            points[2, 2:4] = [-10.0, -9.0]
            points[3, 2:4] = [-0.4, -0.4]
            points[4, 2:4] = [2.0, 1.0]
            x = jnp.asarray(points, dtype=dtype)
            spec, p = compile_joint(x, jnp, backend)
            y, pullback = jax.vjp(lambda a: jax_solve(spec, a), p)
            assert jnp.isfinite(y[0]).all() and jnp.isnan(y[1:]).all()
            seed = jnp.zeros_like(y).at[0, -1].set(1.0)
            (masked,) = pullback(seed)
            np.testing.assert_array_equal(masked[1:], 0.0)
            for weight in (1.0, np.nan):
                (unmasked,) = pullback(seed.at[1:, 0].set(weight))
                assert jnp.isnan(unmasked[1:]).all()
                np.testing.assert_array_equal(unmasked[0], masked[0])

            def times(z, shared):
                return jax_solve(*compile_joint(z + shared, jnp, backend))[..., -1]

            def loss(z, shared):
                t = times(z, shared)
                return jnp.where(jnp.isfinite(t), t, 0.0).sum()

            shared = jnp.zeros_like(x[0])
            grad = jax.jit(jax.grad(loss, (0, 1)))
            per_lane, total = grad(x, shared)
            _, expected = grad(x[:1], shared)
            np.testing.assert_array_equal(per_lane[1:], 0.0)
            np.testing.assert_allclose(total, expected, atol=2e-6)
            unmasked = jax.jit(jax.vmap(jax.grad(times)))(x, jnp.zeros_like(x))
            assert jnp.isnan(unmasked[1:, 0]).all()

    @pytest.mark.parametrize("backend", jax_backends())
    def test_conflicting_linear_rows(backend):
        with jax.enable_x64(True):
            dtype = jnp.float64 if backend == "cpu" else jnp.float32
            a = jnp.ones((2, 3, 2), dtype=dtype)
            lo = (-2.0 * a).at[1, 0, 0].set(1.0)
            hi = (2.0 * a).at[1, 0, 1].set(-1.0)

            def time(bound, count):
                spec, p = compile_constraints(
                    NODES,
                    linear=(a[:count], 0.0, 0.0, lo[:count], hi[:count] + bound),
                    discretization="collocation",
                    xp=jnp,
                    backend=backend,
                )
                return jax_solve(spec, p)[0, -1]

            shared = jnp.zeros((3, 2), dtype=dtype)
            single, mixed = (jax.value_and_grad(time)(shared, k) for k in (1, 2))
            for actual, expected in zip(mixed, single):
                np.testing.assert_allclose(actual, expected, atol=2e-6)
                assert jnp.isfinite(actual).all()

    @pytest.mark.parametrize("backend", jax_backends())
    def test_jax_velocity_extremes(backend):
        with jax.enable_x64(True):
            dtype = np.float64 if backend == "cpu" else np.float32
            for at_end in (False, True):
                fields, options = underflow_case(dtype, at_end)
                q, lo, hi = map(jnp.asarray, fields)
                y = jax_solve(
                    *joint_constraints(
                        NODES,
                        q,
                        jnp.zeros_like(q),
                        lo,
                        hi,
                        -10.0,
                        10.0,
                        backend=backend,
                        xp=jnp,
                        **options,
                    )
                )
                np.testing.assert_array_equal(
                    jnp.isfinite(y[:, -1]), [False, False, True, True, True, True]
                )
            t = jnp.array([[1.0, 2.0**-120]] * 3, dtype=dtype)
            lo = jnp.array([-2.0, -(2.0**15)], dtype=dtype)
            hi = jnp.array([2.0, 2.0**-47], dtype=dtype)
            y = jax_solve(
                *joint_constraints(
                    NODES,
                    t,
                    jnp.zeros_like(t),
                    lo,
                    hi,
                    -10.0,
                    10.0,
                    backend=backend,
                    xp=jnp,
                )
            )
            np.testing.assert_allclose(y[-1], 1.00099552, atol=2e-6)

    def test_jax():
        backend = "cuda" if jax.default_backend() == "gpu" else "cpu"
        with jax.enable_x64(True):
            z = jnp.asarray(
                POINT, dtype=jnp.float32 if backend == "cuda" else jnp.float64
            )

            check_affine(
                jnp.array([[1.0], [-0.8], [0.7]], dtype=z.dtype),
                jnp,
                backend,
                jax_solve,
                np.asarray,
            )

            def profile(x):
                return jax_solve(*compile_joint(x, jnp, backend))

            def time(x):
                return profile(x)[-1]

            f = jax.jit(jax.vmap(jax.value_and_grad(time)))
            batch = jnp.stack((z, z))
            ir = f.lower(batch).as_text()
            assert "callback" not in ir.lower() and "chronopath" in ir
            values, grads = f(batch)
            y = jax.jit(profile)(z)
            assert values.devices() == grads.devices() == y.devices() == z.devices()
            check_solution(np.asarray(y), np.asarray(grads[0]))
            mixed = jnp.asarray(mixed_points(), dtype=z.dtype)
            results = jax.jit(profile)(mixed)
            assert jnp.isnan(results[1:]).all()
            g = jax.jit(jax.grad(lambda a: profile(a)[0, -1]))(mixed)
            np.testing.assert_allclose(g[0], grads[0], atol=3e-6)
            np.testing.assert_array_equal(g[1:], 0)
            _, pullback = jax.vjp(time, z)
            np.testing.assert_allclose(
                pullback(jnp.ones_like(values[0]))[0], grads[0], atol=3e-6
            )
            _, tangent = jax.jvp(time, (z,), (jnp.ones_like(z),))
            np.testing.assert_allclose(tangent, grads[0].sum(), atol=3e-6)
