from dataclasses import replace
from importlib.util import find_spec

import chronopath as cp
import numpy as np
import pytest
from chronopath import _native, _torch_layout, resident
from chronopath.constraints import compile_constraints

DENSE = [(33, 2151), (33, 2500), (33, 4096), (65, 4295)]


def tensor_cuda_available():
    if not cp.has_cuda():
        return False
    if find_spec("torch"):
        import torch

        return torch.cuda.is_available()
    if find_spec("jax"):
        import jax

        return jax.default_backend() == "gpu"
    return False


CUDA = tensor_cuda_available()


def problem(n, m, *, skew=False, quadratic=False):
    rows = tuple((0 if skew else j * (n - 1) // m, False) for j in range(m))
    kinds = ("stop",) + ("free",) * (n - 2) + ("stop",)
    return cp.Problem(
        np.linspace(0, 1, n), kinds, rows, backend="cuda", quadratic=quadratic
    )


def workload(n, m):
    if m == 67 * n - 60:
        a = np.ones((n, 30))
        v = np.ones((n, 7))
        spec, p, terminal = compile_constraints(
            np.linspace(0, 1, n),
            velocity=(v, -v, v),
            linear=(a, a, 0 * a, -a, a),
            xp=np,
            check_terminal=True,
            backend="cuda",
            discretization="interpolation",
        )
        assert terminal
    else:
        spec = problem(n, m)
        p = np.tile([1.0, 0.125, -1.0, 1.0], m)
    assert len(spec.rows) == m
    return spec, p


def seeds(spec):
    rng = np.random.default_rng(2026)
    direction = np.zeros(spec.inputs)
    direction[3::4] = rng.uniform(-1, 1, len(spec.rows))
    weights = rng.uniform(-1, 1, spec.outputs)
    return direction, weights


def physical_violation(spec, p, y):
    n = len(spec.nodes)
    i, right = np.asarray(spec.rows).T
    a, b, lo, hi = p.reshape(-1, 4).T
    value = a * y[n + i] + b * y[i + right]
    x = y[:n]
    return max(
        0.0,
        -x.min(),
        abs(x[0]),
        abs(x[-1]),
        (value - hi).max(),
        (lo - value).max(),
        abs(np.diff(x) - 2 * np.diff(spec.nodes) * y[n:-1]).max(),
    )


@pytest.mark.parametrize("n,limit", [(17, 2048), (33, 4096), (65, 8192), (129, 8192)])
@pytest.mark.parametrize("delta", [-1, 0, 1])
def test_structural(n, limit, delta):
    spec = problem(n, limit + delta)
    result = resident.cuda_limits(spec, dtype=np.float64)
    assert result.max_supported_rows == result.max_rows_for_batch == limit
    assert result.supported == (delta <= 0)
    assert result.limiting_checks == (() if delta <= 0 else ("rows",))
    assert result.stage_cap is None
    assert resident.cuda_limits(spec, dtype=np.float32).max_supported_rows == 8192
    if delta > 0:
        with pytest.raises(
            ValueError,
            match=f"CUDA Shape FP64 tensor forward N={n} batch=1 actual_rows={limit + 1} max_supported_rows={limit}",
        ) as exc:
            _torch_layout.cuda_workspace(spec, True, 1, 0)
        assert "split" not in str(exc.value)
        assert "rule=min(8192,128*(N-1)) " in str(exc.value)


def test_route_row_cap():
    spec = problem(129, 8193)
    for tensor, mode, limit in [(True, 0, 8192), (False, 3, 8192), (False, 0, 16384)]:
        result = resident.cuda_limits(
            spec,
            dtype=float,
            route="tensor" if tensor else "host",
            mode="phase_one" if mode == 3 else "forward",
        )
        assert (result.max_supported_rows, result.stage_peak_rows) == (limit, 65)
        assert result.supported == (limit == 16384)
        layout = _torch_layout.cuda_dimensions(spec, True, 65537, mode, tensor)
        rule = "128*(N-1)" if limit == 16384 else "min(8192,128*(N-1))"
        assert f"rule={rule} " in layout["error"]


@pytest.mark.parametrize("batch", [2**64 - 1, 2**64, 2**100])
def test_oversized_batch(batch):
    result = resident.cuda_limits(problem(3, 2), dtype=float, batch=batch)
    assert not result.supported and result.limiting_checks == ("batch", "workspace")
    assert result.batch == batch and result.max_rows_for_batch == 0
    assert result.scratch_bytes == batch * (result.stride + result.io_words) * 8


def test_dtype_tokens():
    spec = problem(3, 2)
    for scalar, alias in [(np.float32, "f32"), (np.float64, "f64")]:
        for token in (scalar, np.dtype(scalar), scalar.__name__, alias):
            assert resident.cuda_limits(spec, dtype=token).dtype == scalar.__name__

    class Array:
        shape = (1,)
        dtype = np.dtype(float)

        def __str__(self):
            pytest.fail("formatted an array")

        def __array__(self, *args, **kwargs):
            pytest.fail("coerced an array")

    for invalid in (Array(), np.ones(1), np.float32(1), None, "torch.float32"):
        with pytest.raises(TypeError, match="^dtype must be float32 or float64$"):
            resident.cuda_limits(spec, dtype=invalid)


def check_framework_dtype(framework, array):
    spec = problem(3, 2)
    for token in (framework.float32, framework.float64):
        assert resident.cuda_limits(spec, dtype=token).supported
    with pytest.raises(TypeError, match="^dtype must be float32 or float64$"):
        resident.cuda_limits(spec, dtype=array)


if find_spec("torch"):

    def test_torch_dtype_guard():
        import torch

        check_framework_dtype(torch, torch.ones(1))
        if CUDA:
            array = torch.ones(1, device="cuda")
            previous = torch.cuda.get_sync_debug_mode()
            try:
                torch.cuda.set_sync_debug_mode("error")
                check_framework_dtype(torch, array)
            finally:
                torch.cuda.set_sync_debug_mode(previous)


if find_spec("jax"):

    def test_jax_dtype_guard():
        import jax
        from jax import numpy as jnp

        for platform in ("cpu", "gpu") if CUDA else ("cpu",):
            with jax.default_device(jax.devices(platform)[0]):
                array = jnp.arange(10, dtype=jnp.float32).block_until_ready()
            assert array.device.platform == platform
            with jax.transfer_guard_device_to_host("disallow"):
                check_framework_dtype(jnp, array)


@pytest.mark.parametrize("h", [63, 64, 65, 127, 128, 129, 2500])
def test_skew(h):
    spec = problem(33, h, skew=True)
    for mode in ("phase_one", "forward", "jvp", "vjp"):
        host = resident.cuda_limits(spec, dtype="float64", route="host", mode=mode)
        assert (host.stage_cap, host.stage_peak_rows, host.stage_peak_index) == (
            128,
            h,
            0,
        )
        assert host.limiting_checks == (() if h <= 128 else ("stage",))
        if mode == "phase_one":
            assert host.budget_words == 6 * 33 + 11 * h + 1
        else:
            assert resident.cuda_limits(spec, dtype="float64", mode=mode).supported
            assert resident.cuda_limits(
                spec, dtype="float32", route="host", mode=mode
            ).supported


@pytest.mark.parametrize("route", ["tensor", "host"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("mode", ["forward", "jvp", "vjp"])
@pytest.mark.parametrize("quadratic", [True, False])
def test_budget(route, dtype, mode, quadratic):
    n, m = 33, 2151
    spec = problem(n, m, quadratic=quadratic)
    opts = {"dtype": dtype, "route": route, "mode": mode}
    s = resident.cuda_limits(spec, **opts)
    f64 = dtype == np.float64
    base = 2 + 18 * n + 11 * m if f64 else 2 + 12 * n + 8 * m
    stride = base + quadratic * (1 + (11 if f64 else 8) * n)
    wp = 1 + 3 * n + 4 * m
    cost = quadratic * (1 + 5 * (n - 1))
    width = wp + cost
    if mode == "forward":
        width = 68 if route == "tensor" else n + 4
    elif mode == "jvp" and not f64 and route == "tensor":
        width += 2 * m
    words = stride + width
    if route == "tensor":
        words = max(words, stride + wp + cost)
    elif f64:
        words = base + (wp if mode != "forward" else n + 4)
    assert (s.stride, s.io_words, s.budget_words) == (stride, width, words)
    assert s.max_batch == (1 << 28) // (words * np.dtype(dtype).itemsize)
    ok = resident.cuda_limits(spec, batch=s.max_batch, **opts)
    fail = resident.cuda_limits(spec, batch=s.max_batch + 1, **opts)
    assert ok.supported and ok.max_rows_for_batch >= m
    assert fail.limiting_checks == ("workspace",) and fail.max_rows_for_batch < m
    assert ok.scratch_bytes == s.max_batch * (stride + width) * np.dtype(dtype).itemsize
    if route == "tensor":
        with pytest.raises(ValueError, match="split the batch"):
            _torch_layout.cuda_workspace(
                spec, f64, s.max_batch + 1, ("forward", "jvp", "vjp").index(mode)
            )


def test_special_layouts():
    spec = replace(problem(33, 4096), nodes=tuple(np.linspace(0, 1.1, 33)))
    s = resident.cuda_limits(spec, dtype="float32", route="host", mode="jvp")
    assert s.io_words == 1 + 33 + 6 * 4096
    assert resident.cuda_limits(
        problem(513, 32768), route="host", dtype=float
    ).supported
    assert resident.cuda_limits(
        problem(33, 0, quadratic=True), dtype=float
    ).limiting_checks == ("inputs",)
    bad = problem(33, 4097)
    assert resident.cuda_limits(
        bad, route="host", dtype=float, batch=65537
    ).limiting_checks == ("batch", "rows", "stage", "workspace")
    with pytest.raises(ValueError, match="rows,workspace") as exc:
        _torch_layout.cuda_workspace(bad, True, 1000, 0)
    assert "split" not in str(exc.value)
    for key, value in [
        ("route", "unknown"),
        ("mode", "bad"),
        ("batch", True),
        ("batch", 0),
    ]:
        with pytest.raises(ValueError):
            resident.cuda_limits(spec, dtype=float, **{key: value})
    with pytest.raises(TypeError):
        resident.cuda_limits(spec, dtype=np.float16)


@pytest.mark.parametrize("mode", ["forward", "jvp", "vjp"])
def test_smooth_scratch(mode, monkeypatch):
    a = np.ones((3, 1))
    spec, _ = compile_constraints(
        (0.0, 0.5, 1.0), linear=(a, a, 0 * a, -a, a), start="free", xp=np, mu=0.01
    )
    monkeypatch.setattr(cp, "has_cuda", lambda: pytest.fail("device probe"))
    q = resident.cuda_limits(spec, dtype=float, batch=2, mode=mode)
    assert q.max_supported_rows is None and q.faces >= 2 * spec.m
    assert not resident.cuda_limits(spec, dtype="float32").supported
    if hasattr(_native, "smooth_v2_forward_scratch_bytes"):
        code = ("forward", "jvp", "vjp").index(mode)
        assert q.supported and q.scratch_bytes == spec.scratch(code, 2)
    else:
        assert (
            q.limiting_checks == ("native_scratch_unavailable",)
            and q.scratch_bytes is None
        )


@pytest.mark.parametrize("n,m", DENSE)
def test_dense(n, m):
    spec, p = workload(n, m)
    limits = resident.cuda_limits(spec, dtype=float)
    assert limits.supported and limits.inputs == 4 * m
    if m in (2151, 4295):
        assert (limits.stage_peak_rows, limits.stage_peak_index) == (74, 0)
    d, w = seeds(spec)
    cpu = replace(spec, backend="cpu")
    ref = cpu.prepare(p)
    y = ref.result.require()
    assert physical_violation(spec, p, y) < 1e-10
    h = 1e-4
    fd = (cpu.solve(p + h * d).require() - cpu.solve(p - h * d).require()) / (2 * h)
    j, g = ref.jvp(d).require(), ref.vjp(w).require()
    np.testing.assert_allclose(j, fd, atol=2e-7, rtol=2e-6)
    np.testing.assert_allclose(g @ d, w @ fd, atol=2e-7, rtol=2e-6)
    if CUDA:
        assert cp.has_cuda()
        host = spec.prepare(p)
        np.testing.assert_allclose(host.result.require(), y, atol=2e-8, rtol=2e-8)
        assert host.result.diagnostics[0]["scaled_residual"] <= 1e-9
        mixed = np.stack([p, p])
        mixed[1, 2] = np.nan
        assert spec.solve(mixed).status == ("Converged", "InvalidInput")
        if find_spec("torch"):
            out, mask, jvp, vjp = torch_products(spec, mixed, d, w)
        else:
            out, mask, jvp, vjp = jax_products(spec, mixed, d, w)
        assert mask.tolist() == [True, False] and np.isnan(out[1]).all()
        assert physical_violation(spec, p, out[0]) < 1e-10
        for actual, expected in ((out[0], y), (jvp, j), (vjp, g)):
            np.testing.assert_allclose(actual, expected, atol=2e-8, rtol=2e-8)
        np.testing.assert_allclose(jvp, fd, atol=2e-7, rtol=2e-6)
        np.testing.assert_allclose(vjp @ d, w @ fd, atol=2e-7, rtol=2e-6)


def torch_products(spec, mixed, d, w):
    import torch
    from torch.autograd import forward_ad as ad

    p, t, weight = [torch.tensor(x, device="cuda") for x in (mixed, d, w)]
    x = p[0].requires_grad_()
    with ad.dual_level():
        j = ad.unpack_dual(resident.solve(spec, ad.make_dual(x, t)).profile).tangent
    (g,) = torch.autograd.grad(resident.solve(spec, x).profile @ weight, x)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        resident.solve(spec, p)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            y, mask = resident.solve(spec, p)
        graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    return [v.detach().cpu().numpy() for v in (y, mask, j, g)]


def jax_products(spec, mixed, d, w):
    import jax
    from jax import numpy as jnp

    assert jax.default_backend() == "gpu" and jax.config.jax_enable_x64
    p, t, weight = map(jnp.asarray, (mixed, d, w))

    def f(a):
        return resident.solve(spec, a).profile

    y, mask = jax.jit(lambda a: resident.solve(spec, a))(p)
    _, j = jax.jit(lambda x, v: jax.jvp(f, (x,), (v,)))(p[0], t)
    g = jax.jit(jax.grad(lambda a: f(a) @ weight))(p[0])
    return [np.asarray(v) for v in (y, mask, j, g)]


if CUDA:

    def test_host_filtering_and_diagnostic():
        spec = problem(33, 129, skew=True)
        p = np.tile([1.0, 0.0, -1.0, 1.0], 129)
        bad = p.copy()
        bad[2] = np.nan
        assert spec.solve(bad).status == ("InvalidInput",)
        with pytest.raises(
            RuntimeError,
            match="FP64 host forward N=33 batch=1 .*H=129 stage=0 stage_cap=128",
        ):
            spec.solve(np.stack([p, bad]))


def test_framework_static_query(monkeypatch):
    spec = problem(33, 2151)
    if find_spec("torch"):
        import torch

        dtype = torch.float64
        monkeypatch.setattr(
            torch.cuda, "synchronize", lambda: pytest.fail("device sync")
        )
        monkeypatch.setattr(torch, "empty", lambda *a, **kw: pytest.fail("allocation"))
    elif find_spec("jax"):
        import jax

        dtype = jax.numpy.float64
        monkeypatch.setattr(jax, "devices", lambda: pytest.fail("device probe"))
    else:
        dtype = np.float64
    assert resident.cuda_limits(spec, dtype=dtype).max_batch == 1018


if CUDA:

    @pytest.mark.parametrize("skew", [True, False])
    def test_tensor_cost_and_skew(skew):
        spec = problem(33, 2151, quadratic=True)
        if skew:
            rows = ((0, False),) * 2120 + tuple((i, False) for i in range(1, 32))
            spec = replace(spec, rows=rows)
        p = np.concatenate((np.tile([1.0, 0.0, -1.0, 1.0], 2151), [1.0], np.zeros(160)))
        p[-160::5] = 0.001
        ref = replace(spec, backend="cpu").prepare(p)
        y = ref.result.require()
        if not skew:
            result = spec.solve(p)
            np.testing.assert_allclose(result.require(), y, atol=2e-8, rtol=2e-8)
            assert result.diagnostics[0]["objective"] == pytest.approx(
                ref.result.diagnostics[0]["objective"], abs=2e-8
            )
        d = np.zeros_like(p)
        d[3] = 1.0
        w = np.ones(spec.outputs)
        products = torch_products if find_spec("torch") else jax_products
        out, mask, j, g = products(spec, np.stack([p, p]), d, w)
        assert mask.all()
        for actual, expected in (
            (out[0], y),
            (j, ref.jvp(d).require()),
            (g, ref.vjp(w).require()),
        ):
            np.testing.assert_allclose(actual, expected, atol=2e-8, rtol=2e-8)

    @pytest.mark.parametrize(
        "n,m,limit,h", [(33, 4097, 4096, 129), (129, 8193, 8192, 65)]
    )
    def test_tensor_dispatch_diagnostic(n, m, limit, h):
        spec = problem(n, m)
        message = f"actual_rows={m} max_supported_rows={limit} H={h}"
        if find_spec("torch"):
            import torch

            p = torch.zeros(spec.inputs, device="cuda", dtype=torch.float64)
            with pytest.raises(ValueError, match=f"{message} stage=0") as exc:
                resident.solve(spec, p)
        else:
            import jax
            from chronopath import jax as cj
            from jax import numpy as jnp

            shapes = [jax.ShapeDtypeStruct((1, 1), np.float64)] * 3 + [
                jax.ShapeDtypeStruct((1,), np.bool_)
            ]
            call = jax.ffi.ffi_call(cj._CUDA_TARGET, shapes)
            with pytest.raises(jax.errors.JaxRuntimeError, match=message) as exc:
                jax.block_until_ready(
                    call(
                        jnp.zeros((1, 1), jnp.float64),
                        jnp.zeros((1,), jnp.float64),
                        settings=np.array([0, n, m, 0, h], np.uint32),
                    )
                )
        assert "rule=min(8192,128*(N-1)) " in str(exc.value)
