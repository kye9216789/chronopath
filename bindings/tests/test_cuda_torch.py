from dataclasses import replace
import weakref

import numpy as np
import pytest

import chronopath as cp
from test_cuda import chain

torch = pytest.importorskip("torch")
ct = pytest.importorskip("chronopath.torch")
pytestmark = pytest.mark.skipif(
    not (cp.has_cuda() and torch.cuda.is_available()),
    reason="requires PyTorch CUDA and NVRTC",
)


def parameter(data):
    return torch.tensor(data, dtype=torch.float32, device="cuda", requires_grad=True)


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
            (spec, p.double()),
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


def test_stream_and_graph():
    spec, row = chain(16, k=5)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        p = parameter(np.tile(row, (4, 1)))
        seed = torch.ones((4, spec.outputs), device="cuda")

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


def test_device_loop(monkeypatch):
    spec, row = chain(16)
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


def test_graph_layout_lifetime():
    spec, row = chain(8)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream), torch.inference_mode():
        p = parameter(row)
        expected = ct.solve(spec, p)
        ref = weakref.ref(ct._cuda._layout(spec, p.device)[0])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = ct.solve(spec, p)
        ct._cuda._layout.cache_clear()
        assert ref() is not None
        graph.replay()
        assert torch.equal(actual, expected)
        graph.reset()
        if hasattr(torch.cuda.graphs, "register_graph_capture_start_hook"):
            assert ref() is None


def test_buffer_contract(monkeypatch):
    spec, row = chain(2)
    p = parameter(row)
    launch = cp._native.cuda_launch

    def check(backward, dims, buffers, stream, ordinal):
        assert stream == torch.cuda.current_stream().cuda_stream
        for address, size in [
            (0, buffers[0][1]),
            (buffers[0][0] + 1, buffers[0][1]),
            (buffers[0][0], buffers[0][1] - 1),
        ]:
            with pytest.raises(ValueError, match="buffer"):
                launch(backward, dims, [(address, size), *buffers[1:]], stream, ordinal)
        with pytest.raises(ValueError, match="device"):
            launch(backward, dims, buffers, stream, ordinal + 1)
        launch(backward, dims, buffers, stream, ordinal)

    monkeypatch.setattr(cp._native, "cuda_launch", check)
    ct.solve(spec, p).sum().backward()
    assert p.grad.isfinite().all()
