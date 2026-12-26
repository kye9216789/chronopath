"""Asynchronous Metal dispatch, feasibility and retained first-order products."""

from dataclasses import replace

import numpy as np
import pytest

import chronopath as cp
from test_metal_long import chain

torch = pytest.importorskip("torch")
ct = pytest.importorskip("chronopath.torch")
solve, solve_with_status = ct.solve, ct.solve_with_status

pytestmark = pytest.mark.skipif(
    not cp.has_metal()
    or not torch.backends.mps.is_available()
    or not hasattr(torch.mps, "compile_shader"),
    reason="requires MPS shader support",
)


def parameter(data):
    return torch.tensor(data, device="mps", dtype=torch.float32, requires_grad=True)


def test_device_loop(monkeypatch):
    spec, row = chain(16)
    p = parameter(np.tile(row, (32, 1)))
    opt = torch.optim.SGD([p], lr=1e-5)
    initial = p.detach().clone()
    solve(spec, p)[:, -1].mean().backward()
    start = cp._native.stats()
    to = torch.Tensor.to

    def same_device(x, *args, **kwargs):
        result = to(x, *args, **kwargs)
        assert result.device == x.device
        return result

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected host transfer or synchronization")

    with monkeypatch.context() as hooks:
        hooks.setattr(torch.Tensor, "to", same_device)
        for name in ("cpu", "numpy", "tolist", "item"):
            hooks.setattr(torch.Tensor, name, forbidden)
        hooks.setattr(torch, "from_numpy", forbidden)
        hooks.setattr(torch.mps, "synchronize", forbidden)
        for _ in range(3):
            with torch.inference_mode():
                y = solve(spec, p)
            opt.zero_grad(set_to_none=True)
            solve(spec, p)[:, -1].mean().backward()
            opt.step()
    assert cp._native.stats() == start
    assert (
        y.isfinite().all() and p.grad.isfinite().all() and not torch.equal(initial, p)
    )


@pytest.mark.parametrize(
    "n,graded", [(16, False), (152, True), (256, False), (512, True)]
)
def test_retained_products(n, graded):
    spec, row = chain(n, graded)
    p = parameter(row)
    y, ok = solve_with_status(spec, p)
    ref = solve(spec, p, audit=True)
    assert ok
    torch.testing.assert_close(y, ref, atol=2e-5, rtol=0)
    cpu = replace(spec, backend="cpu").prepare(row.astype(float))
    for index in (-1, n // 2, -1):
        (g,) = torch.autograd.grad(y[index], p, retain_graph=True)
        (other,) = torch.autograd.grad(ref[index], p, retain_graph=True)
        torch.testing.assert_close(g, other, atol=2e-6, rtol=0)
        seed = np.zeros(spec.outputs)
        seed[index] = 1
        np.testing.assert_allclose(g.cpu().numpy(), cpu.vjp(seed).require(), atol=2e-6)


def test_views_and_multiloss():
    spec, row = chain(16)
    batch = parameter(np.stack([row, row])).detach()
    views = [
        batch.flatten()[len(row) :],
        batch.T.contiguous().T,
        batch[:1].expand(3, -1),
        batch.repeat_interleave(2, dim=1)[:, 1::2],
    ]
    for view in views:
        p = view.requires_grad_()
        y = solve(spec, p)
        ref = solve(spec, p, audit=True)
        p.data[(0,) * p.ndim] = 2
        for out in (y, ref):
            loss = (out[..., -1] + out[..., 8] * 0.5).sum()
            loss.backward()
            if out is y:
                first = p.grad
                p.grad = None
        torch.testing.assert_close(first, p.grad, atol=1e-6, rtol=0)


@pytest.mark.parametrize("target", [0.01, 0.04])
def test_budget_mu_and_finite_difference(target):
    spec, row = chain(16)
    result = spec.solve_budget(row, target=target)
    fixed = replace(spec, mu=result.diagnostics[0]["mu_used"])
    p = parameter(row)
    y = solve(fixed, p)
    torch.testing.assert_close(y, solve(fixed, p, audit=True), atol=1e-6, rtol=0)
    y[-1].backward()
    cpu = replace(fixed, backend="cpu")
    direction = np.tile([0.1, 0.2, -0.3, 0.4], 16)
    h = 1e-4
    a, b = [cpu.solve(row + t * direction).require()[-1] for t in (h, -h)]
    assert abs(p.grad.cpu().numpy() @ direction - (a - b) / (2 * h)) < 1e-6


@pytest.mark.parametrize("right", [False, True])
def test_span_cancellation_and_binary_units(right):
    spec, _ = chain(3)
    spec = replace(
        spec, nodes=(0, 0.1, 0.2, 0.3), rows=((0, False), (1, right), (2, False))
    )
    small, large = 2.0**-12, 2.0**15
    a, b = (small, large) if right else (large, small)
    rows = np.tile(
        [0.2, 0, -a, a, 1, -5 if right else 5, -20 * small, 20 * small, 0.2, 0, -b, b],
        (3, 1),
    )
    rows[:, 4:8] *= np.exp2([-99.0, 0.0, 80.0])[:, None]
    p = parameter(rows)
    y = solve(spec, p)
    ref = solve(spec, p, audit=True)
    torch.testing.assert_close(y, ref, atol=1e-6, rtol=1e-5)
    (g,) = torch.autograd.grad(y[:, -1].sum(), p)
    (other,) = torch.autograd.grad(ref[:, -1].sum(), p)
    torch.testing.assert_close(g, other, atol=2**-149, rtol=1e-5)


def test_infeasible_and_boundary_lanes():
    spec, good = chain(2)
    rows = np.tile(good, (8, 1))
    rows[1, 0] = np.inf
    rows[2, 1] = np.nan
    rows[3, 2] = 1
    rows[4, 2] = 2
    rows[5, 3] = -0.5
    rows[6, 3] = 0
    p = parameter(rows)
    y, valid = solve_with_status(spec, p)
    assert valid.tolist() == [True] + [False] * 6 + [True]
    assert y[1:-1].isnan().all()
    y[:, -1].sum().backward(retain_graph=True)
    assert p.grad[1:-1].isnan().all() and p.grad[[0, -1]].isfinite().all()
    p.grad = None
    y[[0, -1], -1].sum().backward()
    assert not p.grad[1:-1].any()


@pytest.mark.parametrize("n", [3, 16, 512])
def test_lane_local_failures(n):
    spec, row = chain(n)
    batch = np.tile(row, (3, 1))
    if n == 3:
        batch[1, 6:8] *= 0.001
    else:
        mu = (
            1e-6
            if n == 16
            else spec.solve_budget(row, target=0.01).diagnostics[0]["mu_used"]
        )
        spec = replace(spec, mu=mu)
        batch[::2].reshape(2, n, 4)[:, :, 2:] *= 2 ** (14 if n == 512 else 16)
        if n == 512:
            numerical = row.copy()
            numerical.reshape(n, 4)[:, 2:] *= 2**16
            batch = np.vstack((batch, numerical))
            assert spec.vjp(batch, np.ones((4, spec.outputs), "f")).status == (
                "Ok",
                "PrecisionLimit",
                "Ok",
                "Numerical",
            )
    p = parameter(batch)
    y, mask = solve_with_status(spec, p)
    ref, expected = solve_with_status(spec, p, audit=True)
    assert mask.tolist() == expected.tolist()
    assert mask[1].item() == (n == 3)
    if n != 3:
        assert y[1].isnan().all()
        with pytest.raises(RuntimeError, match="PrecisionLimit"):
            solve(spec, p[1], audit=True)
    torch.testing.assert_close(y, ref, equal_nan=True)
    y.sum().backward()
    assert p.grad[1::2].isnan().all() and p.grad[::2].isfinite().all()


def test_fixed_and_overflowing_products():
    spec = cp.Problem((0, 1), ("fixed", "stop"), (), 0.02, "metal")
    p = parameter([[1], [0], [-1], [2.0**-126], [1]])
    y, ok = solve_with_status(spec, p)
    assert ok.tolist() == [True, False, False, True, True]
    with pytest.raises(RuntimeError, match="Numerical"):
        solve(spec, p[3], audit=True)[-1].backward()
    y[:, -1].sum().backward()
    assert p.grad[1:4].isnan().all() and p.grad[::4].isfinite().all()


def test_unsupported():
    spec, row = chain(2)
    p = parameter(row)
    with pytest.raises(ValueError, match="one parameter"):
        solve(replace(spec, rows=()), p[:0])
    with pytest.raises(TypeError, match="dtype"):
        solve(spec, p.half())
    with pytest.raises(TypeError, match="metal"):
        solve(replace(spec, backend="cpu"), p)
    for options in (dict(tolerance=1e-8), dict(iterations=99)):
        with pytest.raises(ValueError, match="fixed convergence"):
            replace(spec, **options)
    with pytest.raises(ValueError, match="expected"):
        solve(spec, p[:-1])
    with pytest.raises(RuntimeError, match="first-order"):
        torch.autograd.grad(solve(spec, p).sum(), p, create_graph=True)


def test_tight_bounds_and_invalid_seeds():
    spec, row = chain(16)
    row.reshape(16, 4)[:, 2:] *= 0.001
    p = parameter(np.tile(row, (3, 1)))
    y = solve(spec, p)
    torch.testing.assert_close(y, solve(spec, p, audit=True))
    loss = torch.ones_like(y)
    loss[1, -1] = torch.inf
    y.backward(loss)
    assert p.grad[1].isnan().all()
    seed = np.ones(spec.outputs)
    cpu = replace(spec, backend="cpu")
    ref = cpu.vjp(row.astype(float), seed).require()
    np.testing.assert_allclose(p.grad[0].cpu().numpy(), ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(p.grad[0], p.grad[2])


def test_parallel_strips_force_boundary():
    spec, _ = chain(3)
    spec = replace(spec, rows=((0, False), (1, False), (1, False), (2, False)))
    p = parameter(
        [[1, 0, -1, 1, 1, 0, -1, 0, 1, 0, lo, 1, 1, 0, -1, 1] for lo in (-0.5, 0, 0.5)]
    )
    y, valid = solve_with_status(spec, p)
    assert valid.tolist() == [True, False, False]
    assert y[1:].isnan().all()


@pytest.mark.parametrize("n,batch", [(16, 32), (64, 16)])
def test_recycled_mps_buffers(monkeypatch, n, batch):
    spec, row = chain(n)
    p = parameter(np.tile(row, (batch, 1)))
    seed = torch.ones((batch, spec.outputs), device="mps")
    allocate = torch.Tensor.new_empty

    def run(sentinel, failed):
        def recycle(tensor, *args, **kwargs):
            previous = allocate(tensor, *args, **kwargs)
            value = bool(sentinel) if previous.dtype == torch.bool else sentinel
            previous.fill_(value)
            address = previous.data_ptr()
            del previous
            buffer = allocate(tensor, *args, **kwargs)
            if buffer.data_ptr() != address:
                buffer.fill_(value)
            return buffer

        with monkeypatch.context() as hooks:
            hooks.setattr(torch.Tensor, "new_empty", recycle)
            y, mask = solve_with_status(spec, p)
            state = y.grad_fn.saved_tensors[2]
            (g,) = torch.autograd.grad(y, p, seed, retain_graph=True)
            (again,) = torch.autograd.grad(y, p, seed)
        assert (state[:, 0] > 0).sum().item() == batch - failed
        assert mask.sum().item() == batch - failed
        assert y[failed:].isfinite().all() and g[failed:].isfinite().all()
        if failed:
            assert y[0].isnan().all() and g[0].isnan().all()
            assert not state[0].any()
        assert torch.equal(g.view(torch.int32), again.view(torch.int32))
        return (
            y.detach().view(torch.int32),
            g.view(torch.int32),
            mask,
            state.view(torch.int32),
        )

    for failed in (0, 1):
        if failed:
            with torch.no_grad():
                p[0, 0] = torch.nan
        expected = run(0.0, failed)
        for sentinel in (torch.nan, torch.inf, 1e-5, 1e5):
            actual = run(sentinel, failed)
            for a, b in zip(actual, expected):
                assert torch.equal(a, b)


@pytest.mark.parametrize("k", [5, 18, 21, 32, 64, 129])
def test_multi_joint_hull_and_row_order(k):
    spec, _ = chain(3)
    spec = replace(spec, mu=0.04, rows=((0, False),) + ((1, False),) * k + ((2, False),))
    stage = [[1, 0, -1, 1], [1, 3, -1, 1]]
    stage.extend([1, (i % 9) / 4, -2, 2] for i in range(k - 2))
    rows = np.asarray([[1, 0, -4, 4], *stage, [1, 0, -4, 4]], dtype=np.float32)
    invalid = rows.copy()
    invalid[2] = [1, 0, 1, 2]
    data = parameter(np.stack([rows, invalid, rows]).reshape(3, -1))
    y, valid = solve_with_status(spec, data)
    assert valid.tolist() == [True, False, True]
    assert y[1].isnan().all()
    (grad,) = torch.autograd.grad(y[[0, 2], -1].sum(), data)
    assert torch.equal(grad[0], grad[2])
    cpu = replace(spec, backend="cpu")
    p = rows.ravel().astype(float)
    w = np.zeros(spec.outputs)
    w[-1] = 1
    np.testing.assert_allclose(y[0].detach().cpu(), cpu.solve(p).require(), atol=3e-5)
    np.testing.assert_allclose(grad[0].cpu(), cpu.vjp(p, w).require(), atol=1e-5)
