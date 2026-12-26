from importlib.util import find_spec

import numpy as np
import pytest

import chronopath as cp
from chronopath import clock


backends = ["numpy"]
if find_spec("torch"):
    backends.extend(["torch", "cuda"])
if find_spec("jax"):
    backends.append("jax")


@pytest.fixture(params=backends)
def backend(request):
    name = request.param
    if name == "numpy":
        yield np, np.asarray
    elif name == "jax":
        import jax

        with jax.enable_x64():
            yield jax.numpy, jax.numpy.asarray
    else:
        import torch

        if name == "cuda" and not torch.cuda.is_available():
            pytest.skip("requires CUDA")
        device = "cuda" if name == "cuda" else "cpu"
        yield torch, lambda a: torch.as_tensor(np.asarray(a), device=device)


def host(a):
    return a.detach().cpu().numpy() if hasattr(a, "detach") else np.asarray(a)


def test_analytic_and_switches(backend):
    xp, array = backend
    s = array([0.0, 1.0, 3.0, 4.0])
    x = array([0.0, 4.0, 4.0, 0.0])
    t = array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    y = clock.evaluate(s, x, t)
    np.testing.assert_array_equal(host(y.s), [0, 0.25, 1, 2, 3, 3.75, 4])
    np.testing.assert_array_equal(host(y.w), [0, 1, 2, 2, 2, 1, 0])
    np.testing.assert_array_equal(host(y.u), [2, 2, 0, 0, -2, -2, -2])
    np.testing.assert_array_equal(host(y.prefix), [0, 1, 2, 3])
    np.testing.assert_array_equal(host(y.nonsmooth), [1, 0, 1, 0, 1, 0, 1])
    assert host(y.T) == 3 and host(y.valid).all()
    s, x = array([0.0, 1.0, 2.0]), array([0.0, 4.0, 0.0])
    times = array([0.5, np.nextafter(1.0, 0.0), 1.0, np.nextafter(1.0, 2.0), 1.5, 2.0])
    z = clock.evaluate(s, x, times)
    np.testing.assert_array_equal(host(z.u), [2, 2, -2, -2, -2, -2])
    np.testing.assert_array_equal(host(z.nonsmooth), [0, 0, 1, 0, 0, 1])
    np.testing.assert_allclose(host(z.s), [0.25, 1, 1, 1, 1.75, 2], atol=1e-15, rtol=0)
    np.testing.assert_allclose(host(z.w), [1, 2, 2, 2, 1, 0], atol=1e-15, rtol=0)
    same = clock.evaluate(s, array([1.0, 1.0, 1.0]), array(1.0))
    assert not host(same.nonsmooth) and same.s.shape == ()
    if xp is np:
        return

    def descending(a):
        sample = clock.evaluate(s, a, array(1.5))
        return xp.stack(sample[:4])

    if xp.__name__ == "torch":
        jac = xp.autograd.functional.jacobian(descending, x)
    else:
        import jax

        jac = jax.jacrev(descending)(x)
    np.testing.assert_array_equal(host(jac)[:, [0, 2]], 0)
    np.testing.assert_array_equal(host(jac)[:, 1], [0.1875, -0.25, -0.5, -0.25])


def test_invalid_lanes_and_queries(backend):
    xp, array = backend
    grid = np.tile([0.0, 1.0, 2.0], (8, 1))
    grid[4, 1] = 0
    grid[5, 1] = np.inf
    x = np.array(
        [
            [0.0, 4.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, -1.0, 0.0],
            [0.0, np.nan, 1.0],
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1e-40, 4.0],
            [0.0, np.inf, 0.0],
        ]
    )
    t = array([0.5, -1.0, np.nextafter(2.0, 3.0), np.nan, np.inf])
    s = array(grid)

    def evaluate(a, b):
        return clock.evaluate(s, a, b)

    y = evaluate(array(x), t)
    np.testing.assert_array_equal(host(y.profile_valid), np.arange(8) == 0)
    expected = np.zeros((8, 5), bool)
    expected[0, 0] = True
    np.testing.assert_array_equal(host(y.valid), expected)
    np.testing.assert_array_equal(host(y.s), 0.25 * expected)
    assert not host(y.nonsmooth).any()
    for value in y[:5]:
        assert np.isfinite(host(value)).all()

    def loss(a, b):
        z = evaluate(a, b)
        return (z.s + z.w + z.u).sum() + z.T.sum()

    if xp is np:
        return
    if xp.__name__ == "torch":
        inputs = array(x).requires_grad_(), t.requires_grad_()
        dx, dt = xp.autograd.grad(loss(*inputs), inputs)
    else:
        import jax

        dx, dt = jax.jit(jax.grad(loss, (0, 1)))(array(x), t)
    assert np.isfinite(host(dx)).all()
    np.testing.assert_array_equal(host(dx)[1:], 0)
    np.testing.assert_array_equal(host(dx)[0, [0, 2]], 0)
    np.testing.assert_array_equal(host(dt), [3, 0, 0, 0, 0])


def gradients(xp, f, *args):
    if xp.__name__ == "torch":
        inputs = tuple(a.requires_grad_() for a in args)
        return xp.autograd.grad(f(*inputs), inputs)
    import jax

    return jax.jit(jax.grad(f, tuple(range(len(args)))))(*args)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_rejected_profile_gradients(backend, dtype):
    xp, array = backend
    if dtype == np.float32:
        tiny, normal, huge, slow, short, under = 1e-40, 1e-37, 1e30, 1e-30, 1e-37, 1e-42
    else:
        tiny, normal, huge, slow, short, under = (
            1e-310,
            1e-307,
            1e200,
            1e-250,
            1e-315,
            1e-312,
        )
    grid = np.array([1, 1, 10, huge, short, 1], dtype)[:, None] * np.arange(
        3, dtype=dtype
    )
    speeds = np.array(
        [
            [0, 4, 0],
            [0, tiny, 4],
            [0, normal, 4],
            [0, slow, 0],
            [0, 100, 0] if dtype == np.float32 else [1, 2, 1],
            [0, under, 0],
        ],
        dtype,
    )
    inputs = array(grid), array(speeds), array(np.array([0.5, -1.0], dtype))
    y = clock.evaluate(*inputs)
    np.testing.assert_array_equal(
        host(y.profile_valid), [True, False, False, False, False, False]
    )
    for a in y[:5]:
        np.testing.assert_array_equal(host(a)[1:], 0)
    if xp is np:
        return

    def loss(s, x, t):
        z = clock.evaluate(s, x, t)
        return (z.s + z.w + z.u).sum() + z.prefix.sum() + z.T.sum()

    ds, dx, dt = gradients(xp, loss, *inputs)
    for grad in (ds, dx):
        assert np.isfinite(host(grad)).all()
        np.testing.assert_array_equal(host(grad)[1:], 0)
    np.testing.assert_array_equal(host(dt), [3, 0])


@pytest.mark.parametrize(
    "dtype,small,large", [(np.float32, 1e-20, 1e30), (np.float64, 1e-200, 1e220)]
)
def test_shared_speed_overflow(backend, dtype, small, large):
    xp, array = backend
    s = array(np.array([[0, 1], [0, large]], dtype))
    x = array(np.array([small, small], dtype))
    t = array(np.array([0.25], dtype))
    y = clock.evaluate(s, x, t)
    np.testing.assert_array_equal(host(y.profile_valid), [True, False])
    if xp is np:
        return
    (dx,) = gradients(xp, lambda a: clock.evaluate(s, a, t).T.sum(), x)
    np.testing.assert_allclose(
        host(dx), -0.25 / small**1.5, rtol=5 * np.finfo(dtype).eps
    )


@pytest.mark.parametrize("dtype,small", [(np.float32, 1e-14), (np.float64, 4e-32)])
def test_terminal_stop_large_prefix(backend, dtype, small):
    xp, array = backend
    s = array(np.arange(4, dtype=dtype))
    x = array(np.array([0, small, 2.25, 0], dtype))
    evaluate = clock.evaluate
    if xp.__name__ == "jax.numpy":
        import jax

        evaluate = jax.jit(evaluate)
    end = 3
    zero = array(np.array(0, dtype))
    if not host(evaluate(s, x, zero).profile_valid):
        speed = xp.sqrt(x)
        ends = xp.cumsum(2 / (speed[:-1] + speed[1:]), -1)
        assert host(ends)[-1] == host(ends)[-2]
        end = 3.5
        s = array(np.array([0, 1, 2, end], dtype))
    acceleration = -1.125 / (end - 2)
    total = host(evaluate(s, x, zero).T)
    times = array(
        np.array(
            [np.nextafter(total, dtype(0)), total, np.nextafter(total, dtype(np.inf))],
            dtype,
        )
    )
    y = evaluate(s, x, times)
    np.testing.assert_array_equal(host(y.valid), [True, True, False])
    np.testing.assert_array_equal(host(y.nonsmooth), [True, True, False])
    np.testing.assert_array_equal(host(y.s), [2, end, 0])
    np.testing.assert_array_equal(host(y.w), [1.5, 0, 0])
    np.testing.assert_array_equal(host(y.u), [acceleration, acceleration, 0])
    if xp is np:
        return
    for field, expected in [("s", 0), ("w", acceleration)]:

        def loss(t):
            return getattr(evaluate(s, x, t), field).sum()

        (dt,) = gradients(xp, loss, array(total))
        assert host(dt) == expected


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_packed_terminal_neighbors(backend, dtype):
    xp, array = backend
    s = array(np.arange(3, dtype=dtype))
    p = np.tile(np.array([0, 4, 0, 2, -2, 2], dtype), (2, 1))
    p[:, -1] = np.nextafter(p[:, -1], np.array([0, 3], dtype))
    total = p[:, -1]
    times = np.stack(
        [np.nextafter(total, dtype(0)), total, np.nextafter(total, dtype(np.inf))], -1
    )
    y = clock.evaluate(s, array(p), array(times))
    np.testing.assert_array_equal(host(y.T), total)
    np.testing.assert_array_equal(host(y.prefix)[:, -1], total)
    np.testing.assert_array_equal(host(y.valid), [[1, 1, 0]] * 2)
    np.testing.assert_array_equal(host(y.nonsmooth), [[0, 1, 0]] * 2)
    np.testing.assert_array_equal(host(y.s)[:, 1], 2)
    np.testing.assert_array_equal(host(y.w)[:, 1], 0)
    np.testing.assert_array_equal(host(y.u)[:, 1], -2)
    assert (host(y.w) >= 0).all()
    if xp is np:
        return

    def loss(profile):
        y = clock.evaluate(s, profile, profile[..., -1:])
        return y.T.sum() + y.s.sum() + y.w.sum()

    (grad,) = gradients(xp, loss, array(p))
    np.testing.assert_array_equal(host(grad)[:, -1], 1)


def test_shapes_and_packed_validation():
    s = np.arange(3.0)
    p = np.array([0.0, 4.0, 0.0, 2.0, -2.0, 2.0])
    for i in range(p.size):
        bad = p.copy()
        bad[i] = np.nan
        assert not clock.evaluate(s, bad, np.array(0.1)).valid
    collapsed = p.copy()
    collapsed[-1] = 1.0
    assert not clock.evaluate(s, collapsed, np.array(0.5)).profile_valid
    y = clock.evaluate(s, np.broadcast_to(p, (2, 1, 6)), np.zeros((3, 4)))
    assert y.s.shape == (2, 3, 4) and y.valid.all()
    with pytest.raises(TypeError):
        clock.evaluate(s, p.astype("f"), s)
    with pytest.raises(ValueError):
        clock.evaluate(s, p[:-1], s)
    with pytest.raises(ValueError):
        clock.evaluate(s[:1], p, s)


def reference(grid, x, times):
    speed = np.sqrt(x)
    accel = np.diff(x) / (2 * np.diff(grid))
    knots = [0.0]
    for ds, left, right in zip(np.diff(grid), speed, speed[1:]):
        knots.append(knots[-1] + 2 * ds / (left + right))
    samples = []
    for t in times:
        i = next(j for j, end in enumerate(knots[1:]) if t < end)
        w = speed[i] + accel[i] * (t - knots[i])
        samples.append([grid[i] + (w**2 - x[i]) / (2 * accel[i]), w, accel[i]])
    return np.asarray(samples).T


def test_full_jacobians(backend):
    xp, array = backend
    grid = np.array([0.0, 0.3, 0.8, 2.0, 2.4])
    x = np.array([0.4, 1.4, 2.2, 0.8, 0.2])
    t = np.array([0.1, 0.5, 1.2, 2.0])
    s = array(grid)

    def samples(a, b):
        return xp.stack(clock.evaluate(s, a, b)[:3])

    ref = reference(grid, x, t)
    inputs = array(x), array(t)
    np.testing.assert_allclose(host(samples(*inputs)), ref, atol=2e-15, rtol=2e-15)
    if xp is np:
        return
    h = 1e-5
    fd = np.stack(
        [
            (reference(grid, x + d, t) - reference(grid, x - d, t)) / (2 * h)
            for d in h * np.eye(len(x))
        ],
        -1,
    )
    if xp.__name__ == "torch":
        dx, dt = xp.autograd.functional.jacobian(samples, inputs)
    else:
        import jax

        dx, dt = jax.jit(jax.jacrev(samples, (0, 1)))(*inputs)
        direction = array(np.linspace(-1.0, 1.0, len(x)))
        _, tangent = jax.jvp(lambda a: samples(a, inputs[1]), inputs[:1], (direction,))
        np.testing.assert_allclose(
            host(tangent), fd @ host(direction), atol=2e-9, rtol=0
        )
        _, pullback = jax.vjp(lambda a: samples(a, inputs[1]), inputs[0])
        np.testing.assert_allclose(
            host(pullback(array(np.ones_like(ref)))[0]),
            fd.sum((0, 1)),
            atol=2e-9,
            rtol=0,
        )
        batched = jax.jit(jax.vmap(samples))(
            array(np.stack([x, x])), array(np.stack([t, t]))
        )
        np.testing.assert_allclose(
            host(batched), np.stack([ref, ref]), atol=2e-15, rtol=2e-15
        )
    analytic = np.stack([np.diag(ref[1]), np.diag(ref[2]), np.zeros((4, 4))])
    print(
        "Jacobian max abs",
        xp.__name__,
        np.max(abs(host(dx) - fd), axis=(1, 2)),
        np.max(abs(host(dt) - analytic)),
    )
    np.testing.assert_allclose(host(dx), fd, atol=2e-9, rtol=0)
    np.testing.assert_allclose(host(dt), analytic, atol=2e-15, rtol=2e-15)


def problem(cuda):
    return cp.Problem(
        (0.0, 0.25, 0.5, 0.75, 1.0),
        ("stop", "free", "free", "free", "stop"),
        tuple((i, False) for i in range(4)),
        0.02,
        "cuda" if cuda else "cpu",
    )


def objective(s, profile, fractions):
    y = clock.evaluate(s, profile, fractions * profile[..., -1:])
    return (y.s + 0.3 * y.w + 0.1 * y.u).sum() + 0.2 * y.T.sum()


def solver(backend):
    xp, array = backend
    if xp is np:

        def solve(spec, p):
            return spec.solve(p).require()

        cuda = False
    elif xp.__name__ == "torch":
        from chronopath.torch import solve

        cuda = array(1.0).is_cuda
    else:
        import jax
        from chronopath.jax import solve

        cuda = jax.devices()[0].platform == "gpu"
    return solve, problem(cuda)


def test_solver_endpoints(backend):
    xp, array = backend
    solve, spec = solver(backend)
    params = np.tile(np.array([1, 0, -1, 1], spec.dtype), (256, 4))
    params[:, 3::4] = np.random.default_rng(54).uniform(0.75, 1.25, (256, 4))
    s = array(np.array(spec.nodes, spec.dtype))

    def endpoint(p):
        profile = solve(spec, p)
        return profile, clock.evaluate(s, profile, profile[..., -1:])

    if xp.__name__ == "jax.numpy":
        import jax

        endpoint = jax.jit(endpoint)
    profile, y = endpoint(array(params))
    assert host(y.valid).all() and host(y.nonsmooth).all()
    np.testing.assert_array_equal(host(y.T), host(profile)[:, -1])
    np.testing.assert_array_equal(host(y.s), 1)
    np.testing.assert_array_equal(host(y.w), 0)
    np.testing.assert_array_equal(host(y.u)[:, 0], host(profile)[:, -2])
    total = host(y.T)
    neighbors = np.stack([np.nextafter(total, 0), np.nextafter(total, np.inf)], -1)
    z = clock.evaluate(s, profile, array(neighbors))
    assert host(z.valid)[:, 0].all() and not host(z.valid)[:, 1].any()
    assert not host(z.nonsmooth).any() and (host(z.w) >= 0).all()


def test_solver_gradient(backend):
    xp, array = backend
    solve, spec = solver(backend)
    cuda = spec.backend == "cuda"
    cpu = problem(False)
    row = np.tile([1.0, 0.0, -1.0, 1.0], 4)
    fractions = np.array([0.13, 0.41, 0.62, 0.86])
    s, p, q = (
        array(np.asarray(a, dtype=spec.dtype)) for a in (spec.nodes, row, fractions)
    )

    def loss(params):
        return objective(s, solve(spec, params), q)

    def oracle(params):
        return objective(np.array(cpu.nodes), cpu.solve(params).require(), fractions)

    h = 1e-5
    fd = np.array(
        [(oracle(row + d) - oracle(row - d)) / (2 * h) for d in h * np.eye(row.size)]
    )
    if xp is np:
        np.testing.assert_allclose(loss(p), oracle(row))
        return
    if xp.__name__ == "torch":
        value = loss(p.requires_grad_())
        value.backward()
        grad = p.grad
    else:
        import jax

        compiled = jax.jit(jax.value_and_grad(loss))
        ir = str(compiled.lower(p).compiler_ir(dialect="stablehlo"))
        assert "callback" not in ir.lower()
        assert "chronopath" in ir
        value, grad = compiled(p)
        assert value.devices() == grad.devices() == p.devices()
        print("StableHLO callbacks", ir.lower().count("callback"), p.devices())
    print(
        "solve",
        xp.__name__,
        spec.backend,
        host(value),
        "max abs",
        np.max(abs(host(grad) - fd)),
    )
    tol = 5e-5 if cuda else 1e-8
    np.testing.assert_allclose(host(value), oracle(row), atol=tol, rtol=0)
    np.testing.assert_allclose(host(grad), fd, atol=tol, rtol=0)


if find_spec("torch"):

    def test_cuda_graph_and_residency(monkeypatch):
        import torch
        from chronopath.torch import solve

        if not torch.cuda.is_available():
            pytest.skip("requires CUDA")
        spec = problem(True)
        stream = torch.cuda.Stream()

        class DeviceOnly(torch.utils._python_dispatch.TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                kwargs = kwargs or {}
                assert func != torch.ops.aten._local_scalar_dense.default
                if func == torch.ops.aten.copy_.default:
                    assert args[0].device == args[1].device
                if func == torch.ops.aten._to_copy.default:
                    assert kwargs.get("device", args[0].device) == args[0].device
                return func(*args, **kwargs)

        def fail(*args, **kwargs):
            pytest.fail("host transfer or synchronization")

        with torch.cuda.stream(stream):
            s = torch.tensor(spec.nodes, device="cuda", dtype=torch.float32)
            p = (
                torch.tensor([1.0, 0.0, -1.0, 1.0] * 4, device="cuda", dtype=s.dtype)
                .repeat(32, 1)
                .requires_grad_()
            )
            q = torch.tensor(
                [0.13, 0.41, 0.62, 0.86],
                device="cuda",
                dtype=s.dtype,
                requires_grad=True,
            )

            def step():
                p.grad = q.grad = None
                value = objective(s, solve(spec, p), q)
                value.backward()
                return value, p.grad, q.grad

            for _ in range(5):
                step()
            stream.synchronize()
            before = torch.cuda.memory_allocated()
            with monkeypatch.context() as patch, DeviceOnly():
                for name in ("cpu", "item", "numpy", "tolist"):
                    patch.setattr(torch.Tensor, name, fail)
                patch.setattr(torch.cuda, "synchronize", fail)
                patch.setattr(torch.cuda.Stream, "synchronize", fail)
                for _ in range(100):
                    step()
            stream.synchronize()
            drift = torch.cuda.memory_allocated() - before
            print("100 warm steps, allocated byte drift", drift)
            assert drift == 0
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                captured = step()
            for scale in (0.95, 1.1):
                with torch.no_grad():
                    p[:, 3::4].mul_(scale)
                    q.add_(0.01)
                graph.replay()
                for got, ref in zip(captured, step()):
                    assert got.is_cuda and ref.isfinite().all() and ref.abs().sum() > 0
                    torch.testing.assert_close(got, ref)
