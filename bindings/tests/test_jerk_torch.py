import os
import numpy as np
import pytest
from chronopath import jerk, _native
from chronopath.nurbs import DynamicNurbsPath
from test_jerk_native import data

torch = pytest.importorskip("torch")
device = "cuda" if os.getenv("CP_JERK_BACKEND") == "torch-cuda" else "cpu"


def products(spec, p, w, v):
    y = jerk.solve(spec, p).values
    grad = torch.autograd.grad(y, p, w)[0]
    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(p, v)
        push = torch.autograd.forward_ad.unpack_dual(
            jerk.solve(spec, dual).values
        ).tangent
    return y, grad, push


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_transforms(dtype):
    spec, host = data(device, dtype)
    p = torch.tensor(host, device=device, requires_grad=True)
    w = torch.ones((3, spec.y), device=device, dtype=p.dtype)
    v = torch.ones_like(p)
    w[1] = v[1] = torch.nan
    before = _native.jerk_counts()
    y, g, d = products(spec, p, w, v)
    mapped = torch.vmap(lambda a: jerk.solve(spec, a).values)(p)
    torch.testing.assert_close(mapped, y)
    assert g.dtype == d.dtype == p.dtype and g.shape == p.shape
    for out in (y, g, d):
        assert out.isfinite().all() and not out[1].any()
    torch.testing.assert_close(d[0].sum(), g[0].sum())
    bad = p[1:2].expand(2, -1)
    grad = torch.autograd.grad(jerk.solve(spec, bad).values, bad, w[:2])[0]
    assert grad.shape == bad.shape and grad.dtype == p.dtype and not grad.any()
    if device == "cuda":
        assert (
            _native.jerk_counts()[0] == before[0]
            and _native.jerk_counts()[1] > before[1]
        )
    ref = jerk._CPU(data()[0], host)
    for out, expected in [
        (y, ref.y),
        (g, ref.product("vjp", w.cpu().numpy())),
        (d, ref.product("jvp", v.cpu().numpy())),
    ]:
        np.testing.assert_allclose(
            out.detach().cpu().numpy(),
            expected,
            rtol=1e-5 if dtype == np.float32 else 1e-9,
            atol=1e-6 if dtype == np.float32 else 1e-9,
        )


def test_reverse_over_forward():
    spec, host = data(device)
    p = torch.tensor(host[:1], device=device, requires_grad=True)
    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(p, torch.ones_like(p))
        dy = torch.autograd.forward_ad.unpack_dual(jerk.solve(spec, dual).values).tangent
    with pytest.raises(NotImplementedError, match="first-order"):
        torch.autograd.grad(dy.sum() + p.sum(), p)


def test_product_errors():
    spec, host = data(device)
    p = torch.tensor(host, device=device, requires_grad=True)
    with pytest.raises(NotImplementedError):
        torch.autograd.grad(jerk.solve(spec, p).duration.sum(), p, create_graph=True)
    with pytest.raises(ValueError):
        torch.autograd.grad(
            jerk.solve(spec, p).duration, p, torch.full_like(p[:, 0], torch.nan)
        )


def test_nurbs_sample():
    c = torch.tensor(
        [[0.0], [0.2], [0.7], [1.0]],
        dtype=torch.float64,
        device=device,
        requires_grad=True,
    )
    k = torch.tensor([0.0] * 4 + [1.0] * 4, dtype=c.dtype, device=device)

    def sample(a):
        path = DynamicNurbsPath(k, 3, a)
        return jerk.retime_jerk(
            path,
            jerk.JerkConstraint(2, 3, 20),
            gridpoints=np.linspace(0, 1, 13),
            backend=device,
        ).sample.sum()

    g = torch.autograd.grad(sample(c), c)[0]
    h = 1e-5
    torch.testing.assert_close(
        (sample(c + h * g) - sample(c - h * g)) / (2 * h),
        g.square().sum(),
        rtol=1e-6,
        atol=1e-8,
    )


if device == "cuda":

    def test_graph_replay():
        spec, host = data(device)
        stream = torch.cuda.Stream()
        before = _native.jerk_counts()
        with torch.cuda.stream(stream):
            p = torch.tensor(host, device=device, requires_grad=True)
            w = torch.ones((3, spec.y), dtype=p.dtype, device=device)
            v = torch.ones_like(p)
            first = products(spec, p, w, v)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                saved = products(spec, p, w, v)
            with torch.no_grad():
                p[:, 2].add_(2)
                w.mul_(2)
                v.mul_(-0.5)
            graph.replay()
            expected = products(spec, p, w, v)
            for old, out, ref in zip(first, saved, expected):
                assert not torch.equal(old, out)
                torch.testing.assert_close(out, ref)
        assert _native.jerk_counts()[0] == before[0]

    @pytest.fixture
    def deterministic_reductions():
        previous = torch.get_deterministic_debug_mode()
        torch.use_deterministic_algorithms(True)
        try:
            yield
        finally:
            torch.set_deterministic_debug_mode(previous)

    def test_nurbs_graph_replay(deterministic_reductions):
        stream = torch.cuda.Stream()
        grid = np.linspace(0, 1, 13)
        with torch.cuda.stream(stream):
            c = torch.tensor(
                [[0.0], [0.2], [0.7], [1.0]],
                dtype=torch.float64,
                device=device,
                requires_grad=True,
            )
            k = torch.tensor([0.0] * 4 + [1.0] * 4, dtype=c.dtype, device=device)
            w = torch.ones(2, dtype=c.dtype, device=device)

            def run():
                r = jerk.retime_jerk(
                    DynamicNurbsPath(k, 3, c),
                    jerk.JerkConstraint(2.0, 3.0, 20.0),
                    gridpoints=grid,
                    backend=device,
                )
                loss = w[0] * r.duration + w[1] * r.sample.sum()
                return r.duration, r.sample, torch.autograd.grad(loss, c)[0]

            first = run()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                saved = run()
            with torch.no_grad():
                c[1].add_(0.04)
                w[0].mul_(2)
                w[1].neg_()
            graph.replay()
            for old, out, ref in zip(first, saved, run()):
                assert not torch.equal(old, out)
                torch.testing.assert_close(out, ref, rtol=0, atol=0)
