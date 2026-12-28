import ctypes
from dataclasses import replace
import weakref

import numpy as np
import pytest

import chronopath as cp
from test_cuda import chain, double_case

torch = pytest.importorskip("torch")
ct = pytest.importorskip("chronopath.torch")
pytestmark = pytest.mark.skipif(
    not (cp.has_cuda() and torch.cuda.is_available()),
    reason="requires PyTorch CUDA and NVRTC",
)


def parameter(data):
    return torch.tensor(data, device="cuda", requires_grad=True)


def fixed():
    return cp.Problem((0, 1), ("fixed", "stop"), (), 0.02, "cuda"), np.ones(1, "f")


@pytest.mark.parametrize(
    "n,k", [(1, 0), (2, 1), (15, 2), (17, 5), (4, 64), (64, 1), (256, 1), (512, 1)]
)
def test_parity(n, k):
    spec, row = chain(n, k=k) if k else fixed()
    rng = np.random.default_rng(30)
    direction = rng.uniform(-0.5, 0.5, row.size)
    seed = rng.uniform(-0.5, 0.5, spec.outputs).astype("f")
    p, w = parameter(row), parameter(seed).detach()
    y = ct.solve(spec, p)
    audit = ct.solve(spec, p, audit=True)
    cpu = replace(spec, backend="cpu")
    x = row.astype(float)
    ref = cpu.prepare(x)
    h = 1e-4
    fd = (
        cpu.solve(x + h * direction).require() - cpu.solve(x - h * direction).require()
    ) / (2 * h)

    def err(a, b):
        return float(np.max(abs(a.detach().cpu().numpy() - b)))

    (g,) = torch.autograd.grad(y, p, w, retain_graph=True)
    (ga,) = torch.autograd.grad(audit, p, w)
    errors = [
        err(y, ref.result.require()),
        err(g, ref.vjp(seed.astype(float)).require()),
        abs(float(g.cpu().numpy() @ direction - seed @ fd)),
        err(y, audit.detach().cpu().numpy()),
        err(g, ga.cpu().numpy()),
    ]
    print("torch-parity", n, k, *errors)
    assert np.all(np.array(errors) <= [1e-4, 1e-5, 5e-5, 1e-4, 1e-5])
    for cotangent in (w.flip(0), -w, w):
        p.grad = None
        y.backward(cotangent, retain_graph=True)
        (fresh,) = torch.autograd.grad(ct.solve(spec, p), p, cotangent)
        assert torch.equal(p.grad.view(torch.int32), fresh.view(torch.int32))


def test_scaled_rows():
    spec, row = chain(2)
    scales = np.exp2(np.arange(-99, 81, dtype="f"))
    rows = np.tile(row, (len(scales), 1))
    rows[:, :4] *= scales[:, None]
    cpu = replace(spec, backend="cpu", tolerance=1e-12)
    x = rows.astype(float)
    w = np.zeros((len(rows), spec.outputs))
    w[:, -1] = 1
    d = np.zeros_like(x)
    d[:, 3] = scales
    h = 1e-4
    fd = (
        cpu.solve(x + h * d).require()[:, -1] - cpu.solve(x - h * d).require()[:, -1]
    ) / (2 * h)
    ref = cpu.prepare(x)
    p = parameter(rows)
    for audit in (False, True):
        y = ct.solve(spec, p, audit=audit)
        (g,) = torch.autograd.grad(y[:, -1].sum(), p)
        for a, b in [
            (y.detach().cpu().numpy(), ref.result.require()),
            (g.cpu().numpy(), ref.vjp(w).require()),
            (g.cpu().numpy()[:, 3] * scales, fd),
        ]:
            print(
                "scale",
                audit,
                float(np.max(abs(a - b))),
                float(np.max(abs(a - b) / np.maximum(abs(b), 2**-149))),
            )
            np.testing.assert_allclose(a, b, rtol=1e-5, atol=2**-149)


@pytest.mark.parametrize(
    "n,k", [(1, 0), (2, 1), (3, 1), (16, 1), (17, 5), (4, 16), (2, 64), (512, 1)]
)
def test_recycled(n, k, monkeypatch):
    spec, row = chain(n, k=k) if k else fixed()
    rows = np.tile(row, (3, 1))
    if n == 3:
        rows[1, 6:8] *= 0.001
    elif n == 16:
        spec = replace(spec, mu=1e-6)
        rows[::2].reshape(2, n, 4)[:, :, 2:] *= 2**16
    elif k:
        rows[1, 2] = 2
    else:
        rows[1, 0] = -1
    p = parameter(rows)
    if n in (3, 16):
        status = "IllConditioned" if n == 3 else "PrecisionLimit"
        assert spec.vjp(rows, np.ones((3, spec.outputs), "f")).status[1] == status
        with pytest.raises(RuntimeError, match=status):
            ct.solve(spec, p, audit=True).sum().backward()

    if n == 16:
        with pytest.raises(RuntimeError, match="failed lane"):
            ct.solve_with_status(spec, p, audit=True)[0].sum().backward()

    def run():
        y, mask = ct.solve_with_status(spec, p)
        assert mask.tolist() == [True, n == 3, True]
        state = y.grad_fn.saved_tensors[2]
        assert not state[~mask].view(torch.int32).any()
        assert y[~mask].isnan().all()
        mask.fill_(True)
        results = [y, state]
        for seed in (torch.ones_like(y), torch.zeros_like(y), torch.ones_like(y)):
            (g,) = torch.autograd.grad(y, p, seed, retain_graph=True)
            assert g[::2].isfinite().all()
            if n == 3 or seed.any():
                assert g[1].isnan().all()
            else:
                assert not g[1].view(torch.int32).any()
            results.append(g)
        return [a.detach().cpu().numpy().tobytes() for a in results]

    baseline = run()
    new_empty = torch.Tensor.new_empty

    def poisoned(*args, **kwargs):
        buf = new_empty(*args, **kwargs)
        if buf.dtype == torch.bool:
            return buf.fill_(True)
        return buf.view(torch.int32).fill_(bits).view(torch.float32)

    monkeypatch.setattr(torch.Tensor, "new_empty", poisoned)
    for bits in [
        *np.array([np.nan, np.inf, -np.inf, 1e-5, 1e5], "f").view("i").tolist(),
        0xDEADBEEF - 2**32,
        0x55555555,
        0xAAAAAAAA - 2**32,
    ]:
        assert run() == baseline


def test_contract():
    spec, row = chain(2)
    p = parameter(row)
    for audit in (True, False):
        for s, bad in [
            (spec, p.half()),
            (spec, p.cpu()),
            (replace(spec, backend="cpu"), p),
            (replace(spec, backend="metal"), p),
        ]:
            with pytest.raises(TypeError):
                ct.solve(s, bad, audit=audit)
        y = ct.solve(spec, p, audit=audit)
        with pytest.raises(RuntimeError, match="first-order"):
            torch.autograd.grad(y.sum(), p, create_graph=True)
    for bad in (p[:-1], p.expand(0, -1), p[None, None]):
        with pytest.raises(ValueError):
            ct.solve(spec, bad)


def views(x):
    b, w = x.shape
    padded = x.repeat_interleave(2, dim=1)
    return (
        x.T.contiguous().T,
        x[:1].expand_as(x),
        x.flip(0),
        (-x)._neg_view(),
        padded.as_strided((b, w), (2 * w, 2), 1),
    )


@pytest.mark.parametrize("audit", [False, True])
def test_views(audit):
    spec, row = chain(12)
    raw = torch.empty((3, 7, 16, 3), device="cuda").permute(0, 2, 3, 1)
    assert raw.stride() == (336, 3, 1, 48)
    w = (
        torch.arange(3 * spec.outputs, device="cuda", dtype=torch.float32).reshape(
            3, -1
        )
        / 100
    )
    component_spec, component_row = chain(4)
    components = parameter(component_row).detach().view(1, 16, 1)
    for q in raw.unbind(2):
        assert q.stride() == (336, 3, 48)
        q.copy_(components)
        x = q[:, :, 3].detach().requires_grad_()
        torch.testing.assert_close(
            ct.solve(component_spec, x, audit=audit),
            ct.solve(component_spec, x, audit=True),
            atol=1e-5,
            rtol=1e-5,
        )
    raw.copy_(parameter(row).detach().reshape(1, 16, 3, 1))
    batch = raw[:, :, :, 2].view(3, -1)
    for x, seed in zip((batch, *views(batch)), (w, *views(w))):
        p = x.detach().requires_grad_()
        ref = p.detach().clone(memory_format=torch.contiguous_format).requires_grad_()
        expected = ct.solve(spec, ref, audit=True)
        (g,) = torch.autograd.grad(expected, ref, seed.resolve_neg().contiguous())
        y = ct.solve(spec, p, audit=audit)
        torch.testing.assert_close(y, expected, atol=1e-5, rtol=1e-5)
        storage_alias = torch.empty(0, device=p.device).set_(
            p.untyped_storage(), p.storage_offset(), p.size(), p.stride()
        )
        for alias in (p.data, storage_alias, torch.from_dlpack(storage_alias)):
            alias[0, 3].add_(0.25)
            (got,) = torch.autograd.grad(y, p, seed, retain_graph=True)
            torch.testing.assert_close(got, g, atol=1e-5, rtol=1e-5)
        with torch.no_grad():
            p[0, 3].add_(0.25)
        with pytest.raises(RuntimeError, match="modified"):
            y.sum().backward()


@pytest.mark.parametrize("dtype", ["f", "d"])
def test_stream_and_graph(dtype):
    spec, row = chain(16, k=5)
    row = row.astype(dtype)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        p = parameter(np.tile(row, (4, 1)))
        seed = p.new_ones((4, spec.outputs))

        def step():
            y = ct.solve(spec, p)
            return y, torch.autograd.grad(y, p, seed)[0]

        for _ in range(3):
            step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = step()
        for scale in (0.9, 1.2):
            p.data[:, 3::4].mul_(scale)
            seed.mul_(-0.5)
            graph.replay()
            for got, ref in zip(out, step()):
                assert ref.isfinite().all() and torch.equal(got, ref)


@pytest.mark.parametrize("dtype", ["f", "d"])
def test_device_loop(dtype, monkeypatch):
    spec, row = chain(16)
    row = row.astype(dtype)
    p = parameter(np.tile(row, (32, 1)))
    opt = torch.optim.SGD([p], lr=1e-4)
    initial = p.detach().clone()

    def step():
        with torch.inference_mode():
            ct.solve(spec, p)
        opt.zero_grad(set_to_none=True)
        ct.solve(spec, p)[:, -1].mean().backward()
        opt.step()

    for _ in range(5):
        step()
    torch.cuda.synchronize()
    before = cp.stats()
    mem = torch.cuda.memory_allocated()
    alloc = torch.cuda.memory_stats()["num_device_alloc"]

    class Guard(torch.utils._python_dispatch.TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if func == torch.ops.aten.copy_.default:
                assert args[0].device == args[1].device
            if func == torch.ops.aten._to_copy.default:
                assert kwargs.get("device", args[0].device) == args[0].device
            assert func != torch.ops.aten._local_scalar_dense.default
            return func(*args, **kwargs)

    def fail(*args, **kwargs):
        pytest.fail("host transfer or synchronization")

    with monkeypatch.context() as patch, Guard():
        for name in ("cpu", "item", "numpy", "tolist"):
            patch.setattr(torch.Tensor, name, fail)
        patch.setattr(torch.cuda, "synchronize", fail)
        patch.setattr(torch.cuda.Stream, "synchronize", fail)
        for _ in range(200):
            step()
    torch.cuda.synchronize()
    print(
        "drift",
        torch.cuda.memory_allocated() - mem,
        torch.cuda.memory_stats()["num_device_alloc"] - alloc,
    )
    assert torch.cuda.memory_allocated() == mem
    assert torch.cuda.memory_stats()["num_device_alloc"] == alloc
    assert cp.stats() == before
    assert p.grad.isfinite().all() and not torch.equal(p, initial)


def _hooks_available():
    return (
        hasattr(cp._native, "cuda_capture_info")
        and hasattr(torch.cuda.graphs, "register_graph_capture_start_hook")
        and hasattr(torch.cuda.graphs, "register_graph_capture_end_hook")
    )


@pytest.mark.parametrize("dtype", ["f", "d"])
def test_graph_layout_lifetime(dtype):
    spec, row = chain(8)
    row = row.astype(dtype)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream), torch.inference_mode():
        p = parameter(row)
        expected = ct.solve(spec, p)
        ref = weakref.ref(ct._cuda._layout(spec, p.device, p.dtype)[0])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = ct.solve(spec, p)
        assert not ct._cuda._active_graphs
        assert not ct._cuda._graph_capture_ids
        ct._cuda._layout.cache_clear()
        assert ref() is not None
        graph.replay()
        assert torch.equal(actual, expected)
        graph.reset()
        if _hooks_available():
            assert ref() is None


@pytest.mark.parametrize("dtype", ["f", "d"])
def test_graph_fork_join_layout_lifetime(dtype):
    spec_old, row_old = chain(6)
    spec_active, row_active = chain(10, k=3)
    s1 = torch.cuda.Stream()
    s2 = torch.cuda.Stream()
    ev_fork = torch.cuda.Event()
    ev_join = torch.cuda.Event()
    with torch.inference_mode():
        p_old = parameter(row_old.astype(dtype))
        p_active = parameter(np.tile(row_active.astype(dtype), (4, 1)))
        s2.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s2):
            ct.solve(spec_old, p_old)
            ct.solve(spec_active, p_active)
        s1.synchronize()
        s2.synchronize()
        g_old = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_old, stream=s2):
            ct.solve(spec_old, p_old)
        assert not ct._cuda._active_graphs
        assert not ct._cuda._graph_capture_ids
        ref = weakref.ref(
            ct._cuda._layout(spec_active, p_active.device, p_active.dtype)[0]
        )
        g_active = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_active, stream=s1):
            ev_fork.record(s1)
            s2.wait_event(ev_fork)
            with torch.cuda.stream(s2):
                actual = ct.solve(spec_active, p_active)
            ev_join.record(s2)
            s1.wait_event(ev_join)
        assert not ct._cuda._active_graphs
        assert not ct._cuda._graph_capture_ids
        ct._cuda._layout.cache_clear()
        g_old.reset()
        assert ref() is not None
        for scale in (0.9, 1.2, 1.05):
            p_active[:, 3::4].mul_(scale)
            g_active.replay()
            s1.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s1):
                expected = ct.solve(spec_active, p_active)
            s1.synchronize()
            assert actual.isfinite().all()
            assert torch.equal(actual, expected)
        g_active.reset()
        if _hooks_available():
            assert ref() is None


def test_graph_managed_then_next_and_unmanaged_capture():
    spec_old, row_old = chain(6)
    spec_new, row_new = chain(8)
    s2 = torch.cuda.Stream()
    with torch.cuda.stream(s2), torch.inference_mode():
        p_old = parameter(row_old)
        p_new = parameter(row_new)
        ct.solve(spec_old, p_old)
        expected = ct.solve(spec_new, p_new)
        s2.synchronize()
        g_old = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_old, stream=s2):
            ct.solve(spec_old, p_old)
        ref_new = weakref.ref(ct._cuda._layout(spec_new, p_new.device, p_new.dtype)[0])
        g_new = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_new, stream=s2):
            actual_new = ct.solve(spec_new, p_new)
        ct._cuda._layout.cache_clear()
        g_old.reset()
        assert ref_new() is not None
        g_new.replay()
        assert torch.equal(actual_new, expected)
        g_new.reset()
        if _hooks_available():
            assert ref_new() is None

        libcuda = ctypes.CDLL("libcuda.so.1")
        libcuda.cuStreamBeginCapture_v2.argtypes = [ctypes.c_void_p, ctypes.c_int]
        libcuda.cuStreamBeginCapture_v2.restype = ctypes.c_int
        libcuda.cuStreamEndCapture.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        libcuda.cuStreamEndCapture.restype = ctypes.c_int
        libcuda.cuGraphInstantiateWithFlags.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_ulonglong,
        ]
        libcuda.cuGraphInstantiateWithFlags.restype = ctypes.c_int
        libcuda.cuGraphLaunch.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        libcuda.cuGraphLaunch.restype = ctypes.c_int
        libcuda.cuGraphExecDestroy.argtypes = [ctypes.c_void_p]
        libcuda.cuGraphDestroy.argtypes = [ctypes.c_void_p]

        ct.solve(spec_old, p_old)
        ct.solve(spec_new, p_new)
        s2.synchronize()
        g_prev = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_prev, stream=s2):
            ct.solve(spec_old, p_old)
        layout_tensor = ct._cuda._layout(spec_new, p_new.device, p_new.dtype)[0]
        layout_ptr = layout_tensor.data_ptr()
        ref_unmanaged = weakref.ref(layout_tensor)
        del layout_tensor
        raw_graph = ctypes.c_void_p()
        raw_exec = ctypes.c_void_p()
        stream_ptr = ctypes.c_void_p(s2.cuda_stream)
        assert libcuda.cuStreamBeginCapture_v2(stream_ptr, 0) == 0
        try:
            actual_unmanaged = ct.solve(spec_new, p_new)
        finally:
            assert libcuda.cuStreamEndCapture(stream_ptr, ctypes.byref(raw_graph)) == 0
        try:
            assert (
                libcuda.cuGraphInstantiateWithFlags(
                    ctypes.byref(raw_exec), raw_graph, 0
                )
                == 0
            )
            ct._cuda._layout.cache_clear()
            g_prev.reset()
            assert ref_unmanaged() is not None
            assert layout_ptr in ct._cuda._unmanaged_layouts
            actual_unmanaged.zero_()
            assert libcuda.cuGraphLaunch(raw_exec, stream_ptr) == 0
            s2.synchronize()
            assert torch.equal(actual_unmanaged, expected)
        finally:
            s2.synchronize()
            if raw_exec.value:
                libcuda.cuGraphExecDestroy(raw_exec)
            if raw_graph.value:
                libcuda.cuGraphDestroy(raw_graph)
            ct._cuda._unmanaged_layouts.pop(layout_ptr, None)


def test_graph_exception_clears_active_hooks():
    s = torch.cuda.Stream()
    g = torch.cuda.CUDAGraph()
    with pytest.raises(RuntimeError, match="abort"), torch.cuda.graph(g, stream=s):
        raise RuntimeError("abort")
    assert not ct._cuda._active_graphs
    assert not ct._cuda._graph_capture_ids


def test_saved_tensors_hooks_noncontiguous_unpack():
    spec, row = chain(6, k=2)
    p = parameter(np.tile(row, (4, 1)))
    ref_p = p.detach().clone().requires_grad_()
    expected = ct.solve(spec, ref_p)
    seed = (
        torch.arange(expected.numel(), device="cuda", dtype=torch.float32).reshape(
            expected.shape
        )
        / 100
    )
    (expected_grad,) = torch.autograd.grad(expected, ref_p, seed)

    def pack(tensor):
        return tensor

    def unpack(tensor):
        if tensor.ndim == 2:
            return tensor.t().contiguous().t()
        return tensor.repeat_interleave(2)[::2]

    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        actual = ct.solve(spec, p)
        (actual_grad,) = torch.autograd.grad(actual, p, seed)
    assert torch.equal(actual, expected)
    assert torch.equal(actual_grad, expected_grad)


@pytest.mark.parametrize("dtype", ["f", "d"])
def test_buffer_contract(dtype, monkeypatch):
    spec, row = chain(2)
    row = row.astype(dtype)
    p = parameter(np.tile(row, (2, 1)))
    launch = cp._native.cuda_launch
    checked = []

    class FakeWrapper:
        def __init__(self, inner):
            self._inner = inner

        @property
        def __class__(self):
            return torch.Tensor

        def __getattr__(self, name):
            return getattr(self._inner, name)

    class Sub(torch.Tensor):
        @staticmethod
        def __new__(cls, tensor):
            return torch.Tensor._make_subclass(cls, tensor, tensor.requires_grad)

    def check(backward, dims, *tensors):
        checked.append(backward)
        for i, tensor in enumerate(tensors):
            args = list(tensors)
            args[i] = tensor.data_ptr()
            with pytest.raises(TypeError):
                launch(backward, dims, *args)
            args[i] = weakref.proxy(tensor)
            with pytest.raises(TypeError, match="exact torch.Tensor"):
                launch(backward, dims, *args)
            args[i] = FakeWrapper(tensor)
            with pytest.raises(TypeError, match="exact torch.Tensor"):
                launch(backward, dims, *args)
            args[i] = Sub(tensor)
            with pytest.raises(TypeError, match="exact torch.Tensor"):
                launch(backward, dims, *args)
            args[i] = tensor.cpu()
            with pytest.raises(TypeError):
                launch(backward, dims, *args)
            wrong_dtype = (
                torch.float64 if tensor.dtype == torch.float32 else torch.float32
            )
            args[i] = tensor.to(dtype=wrong_dtype)
            with pytest.raises(TypeError):
                launch(backward, dims, *args)
            args[i] = tensor.to(dtype=torch.int32)
            with pytest.raises(TypeError):
                launch(backward, dims, *args)
            if tensor.ndim >= 2:
                args[i] = tensor.t().contiguous().t()
            else:
                args[i] = tensor.repeat_interleave(2)[::2]
            assert not args[i].is_contiguous()
            with pytest.raises(ValueError, match="contiguous"):
                launch(backward, dims, *args)
            if i != 4:
                args[i] = (-tensor)._neg_view()
                with pytest.raises(ValueError, match="negated"):
                    launch(backward, dims, *args)
            args[i] = tensor.reshape(-1)[:-1].contiguous()
            with pytest.raises(ValueError, match="elements"):
                launch(backward, dims, *args)
            args[i] = torch.cat((tensor.reshape(-1), tensor.reshape(-1)[:1]))
            with pytest.raises(ValueError, match="elements"):
                launch(backward, dims, *args)
        shadowed = tensors[0].clone()
        shadowed.data_ptr = lambda: 0
        shadowed.numel = lambda: 0
        shadowed.is_contiguous = lambda: False
        launch(backward, dims, shadowed, *tensors[1:])
        return launch(backward, dims, *tensors)

    for bad in (Sub(p), FakeWrapper(p), weakref.proxy(p)):
        with pytest.raises(TypeError, match="exact torch.Tensor"):
            ct.solve(spec, bad)
    monkeypatch.setattr(cp._native, "cuda_launch", check)
    ct.solve(spec, p).sum().backward()
    assert checked == [False, True]
    assert p.grad.isfinite().all()
    with torch.no_grad():
        actual = ct.solve(spec, p)
        expected = ct.solve(spec, p, audit=True)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    monkeypatch.setattr(cp._native, "cuda_launch", launch)
    param = torch.nn.Parameter(p.detach().clone())
    param_y = ct.solve(spec, param)
    param_y.sum().backward()
    torch.testing.assert_close(param_y, actual, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(param.grad, p.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("mu", [0.004, 0.001, 1e-6])
@pytest.mark.parametrize("graded", [False, True])
def test_double(mu, graded):
    spec, rows, d, w, ref = double_case(mu, graded)
    rows = np.vstack((rows, rows[0]))
    rows[-1, 4] = 2
    p = parameter(rows)
    seed = p.new_tensor(np.vstack((w, w[0])))
    y, mask = ct.solve_with_status(spec, p)
    assert mask.tolist() == [True, True, False]
    v = torch.autograd.grad(y, p, seed, retain_graph=True)[0]
    seed[-1].zero_()
    assert not torch.autograd.grad(y, p, seed)[0][-1].any()
    ad = torch.autograd.forward_ad
    with ad.dual_level():
        dual = ad.make_dual(p.detach(), p.new_tensor(np.vstack((d, d[0]))))
        j = ad.unpack_dual(ct.solve(spec, dual)).tangent
    for actual, expected in zip((y, j, v), ref):
        assert actual.dtype == torch.float64 and actual[-1].isnan().all()
        np.testing.assert_allclose(
            actual[:2].detach().cpu(), expected, atol=1e-8, rtol=1e-8
        )

    if mu == 1e-6:
        tangent = p.new_tensor(d)
        for h in (1e-3, 1e-4, 1e-5):
            plus = ct.solve(spec, p[:2].detach() + h * tangent)
            minus = ct.solve(spec, p[:2].detach() - h * tangent)
            fd = (plus - minus) / (2 * h)
            torch.testing.assert_close(j[:2], fd, rtol=2e-6, atol=2e-7)
            torch.testing.assert_close(
                (v[:2] * tangent).sum(1), (fd * seed[:2]).sum(1), rtol=2e-6, atol=2e-7
            )


def test_alternating_precision():
    spec, row = chain(8, graded=True)
    seen = {}
    for dtype in ("f", "d") * 3:
        p = parameter(row.astype(dtype))
        y = ct.solve(spec, p)
        g = torch.autograd.grad(y[-1], p)[0]
        assert y.dtype == g.dtype == p.dtype
        assert y.isfinite().all() and g.isfinite().all()
        bits = tuple(a.detach().cpu().numpy().tobytes() for a in (y, g))
        assert seen.setdefault(dtype, bits) == bits


@pytest.mark.parametrize("dtype", ["f", "d"])
def test_jvp_is_first_order_only(dtype):
    spec, rows, direction, _, ref = double_case(0.001, True)
    p, t = (parameter(x.astype(dtype)) for x in (rows, direction))
    ad = torch.autograd.forward_ad
    with ad.dual_level():
        j = ad.unpack_dual(ct.solve(spec, ad.make_dual(p, t))).tangent
    with pytest.raises(RuntimeError, match="first-order"):
        torch.autograd.grad(j.sum(), t)
    with pytest.raises(RuntimeError, match="first-order"):
        torch.autograd.grad(j.sum() + p.sum(), p)
    tol = 1e-5 if dtype == "f" else 1e-9
    np.testing.assert_allclose(j.detach().cpu(), ref[1], atol=tol, rtol=tol)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_trajectory_gradients(dtype):
    import test_trajectory_torch as cases

    def evaluate(device, precision):
        array = cases.factory(device, precision == torch.float32)
        loss = cases.problem(torch, array, ct.solve, device)
        args = [
            array(a).requires_grad_()
            for a in (cases.CONTROLS, cases.WEIGHTS, cases.TIMES)
        ]
        value = loss(*args)
        return value, *torch.autograd.grad(value, args)

    actual = evaluate("cuda", dtype)
    reference = evaluate("cpu", torch.float64)
    tol = 1e-5 if dtype == torch.float32 else 1e-9
    for got, expected in zip(actual, reference):
        assert got.is_cuda and got.dtype == dtype and got.isfinite().all()
        torch.testing.assert_close(got.double().cpu(), expected, rtol=tol, atol=tol)
