from dataclasses import replace

import numpy as np
import pytest
torch = pytest.importorskip("torch")
from chronopath.torch import solve, solve_with_status
import chronopath as cp
from test_binding import P, W, SPEC


def test_gradcheck():
    p = torch.tensor(P, requires_grad=True)
    assert torch.autograd.gradcheck(lambda v: solve(SPEC,v), (p,), eps=1e-5,
                                    atol=1e-8, rtol=1e-6)
    w = torch.tensor(W)
    g, = torch.autograd.grad(solve(SPEC,p) @ w,p)
    rng = np.random.default_rng(2301)
    for h in (1e-3, 1e-4, 1e-5, 1e-6):
        errs = []
        for d in rng.normal(size=(4,len(P))):
            d /= np.linalg.norm(d)
            a,b = (SPEC.solve(P+t*d).require() @ W for t in (h,-h))
            errs.append(abs((a-b)/(2*h)-g.numpy()@d))
        print("torch",h,max(errs))
        assert max(errs) < 1e-5
    with pytest.raises(RuntimeError,match="first-order"):
        torch.autograd.grad(solve(SPEC,p).sum(),p,create_graph=True)


def test_mask_and_mutation():
    p = torch.tensor(np.tile(P,(3,1)).T.copy()).T
    p[1,4] = torch.nan
    p.requires_grad_()
    with pytest.raises(RuntimeError):
        solve(SPEC,p)
    y, valid = solve_with_status(SPEC,p)
    assert valid.tolist() == [True,False,True] and torch.isnan(y[1]).all()
    y[valid].sum().backward()
    assert torch.equal(p.grad[0],p.grad[2]) and not p.grad[1].any()
    with pytest.raises(RuntimeError,match="failed lane"):
        solve_with_status(SPEC,p)[0].sum().backward()
    z = torch.tensor(P,requires_grad=True)
    y = solve(SPEC,z)
    with torch.no_grad():
        z[0] += .1
    with pytest.raises(RuntimeError,match="modified"):
        y.sum().backward()
    with pytest.raises(TypeError):
        solve(SPEC,z.float())
    with pytest.raises(TypeError):
        solve(SPEC,torch.empty(14,device="meta"))
    with pytest.raises(RuntimeError,match="InsufficientAccuracy"):
        solve(replace(SPEC,tolerance=.2),z).sum().backward()


@pytest.mark.parametrize("device",["cpu","mps"])
def test_metal(device):
    if not cp.has_metal() or (device == "mps" and not torch.backends.mps.is_available()):
        pytest.skip("Metal or MPS unavailable")
    s=cp.Problem((0.,.5,1.),("stop","free","stop"),((0,False),(1,False)),.02,"metal")
    p=torch.tensor([1.,0.,-1.,1.]*2,device=device,requires_grad=True)
    y=solve(s,p)
    y[-1].backward()
    ref=replace(s,backend="cpu").vjp(p.detach().cpu().double().numpy(),np.eye(6)[-1]).require()
    err=np.max(abs(ref-p.grad.cpu().numpy()))
    print("torch", device, err)
    assert err<1e-5 and y.device == p.device


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_mask_dtype(device):
    if not cp.has_metal() or (device == "mps" and not torch.backends.mps.is_available()):
        pytest.skip("Metal or MPS unavailable")
    spec = cp.Problem((0., .5, 1.), ("stop", "free", "stop"),
                      ((0, False), (1, False)), .02, "metal")
    p = np.tile(np.array([1., 0., -1., 1.] * 2, dtype="f"), (3, 1))
    p[1, 2] = np.nan
    result = spec.solve(p)
    valid = np.array([True, False, True])
    masked = np.where(valid[:, None], result.values, np.nan)
    loss = np.zeros((3, 6), dtype="f")
    loss[valid, -1] = 1
    pull = spec.vjp(p, loss)
    grad = np.where(valid[:, None], pull.values, 0.)
    x = torch.tensor(p, device=device, requires_grad=True)
    y, mask = solve_with_status(spec, x)
    y[mask, -1].sum().backward()
    print(np.__version__, device, result.values.dtype, masked.dtype, pull.values.dtype,
          grad.dtype, y.dtype, x.grad.dtype)
    assert all(v.dtype == np.float32 for v in (result.values, masked, pull.values, grad))
    assert y.dtype == x.grad.dtype == torch.float32
    assert mask.tolist() == valid.tolist()
    np.testing.assert_array_equal(y.detach().cpu().numpy(), masked)
    np.testing.assert_array_equal(x.grad.cpu().numpy(), grad)
    assert np.isfinite(grad).all() and not grad[1].any() and grad[0].any()


def _central_diff(spec, point, output_index, step=1e-6):
    cpu_spec = replace(spec, backend="cpu")
    base = np.asarray(point, dtype=np.float64)
    grad = np.zeros_like(base)
    for i in range(len(base)):
        delta = np.zeros_like(base)
        delta[i] = step
        plus = cpu_spec.solve(base + delta).require()[output_index]
        minus = cpu_spec.solve(base - delta).require()[output_index]
        grad[i] = (plus - minus) / (2.0 * step)
    return grad


def _require_backend(backend, device):
    if backend == "metal" and (
        not cp.has_metal() or (device == "mps" and not torch.backends.mps.is_available())
    ):
        pytest.skip("Metal or MPS unavailable")


def _to_device(backing, device):
    tensor = torch.from_numpy(backing)
    return (tensor if device == "cpu" else tensor.to(device)).requires_grad_(True)


def _metal_stop_spec():
    return cp.Problem(
        (0.0, 0.5, 1.0), ("stop", "free", "stop"), ((0, False), (1, False)), 0.02, "metal"
    )


@pytest.mark.parametrize(
    ("backend", "device", "atol"),
    [("cpu", "cpu", 1e-8), ("metal", "cpu", 1e-5), ("metal", "mps", 1e-5)],
)
def test_external_numpy_mutation_preserves_forward_grad(backend, device, atol):
    _require_backend(backend, device)
    spec = replace(_metal_stop_spec(), backend=backend)
    orig = np.array([1.0, 0.0, -1.0, 1.0] * 2, dtype=spec.dtype)
    backing = orig.copy()
    p = _to_device(backing, device)
    y = solve(spec, p)
    backing[3] = 1.5
    if device == "mps":
        with torch.no_grad():
            p.data[3] = 1.5
    assert p._version == 0
    y[-1].backward()
    fd = _central_diff(spec, orig, -1)
    grad = p.grad.detach().cpu().numpy()
    np.testing.assert_allclose(grad, fd, atol=atol, rtol=atol)


@pytest.mark.parametrize(
    ("backend", "device", "atol"),
    [("cpu", "cpu", 1e-7), ("metal", "cpu", 1e-5), ("metal", "mps", 1e-5)],
)
def test_external_mutation_all_differentiable_inputs(backend, device, atol):
    _require_backend(backend, device)
    spec = replace(SPEC, backend=backend, tolerance=1e-9 if backend == "metal" else SPEC.tolerance)
    orig = P.astype(spec.dtype).copy()
    backing = orig.copy()
    p = _to_device(backing, device)
    y = solve(spec, p)
    deltas = np.linspace(0.03, 0.09, len(backing)).astype(spec.dtype)
    for i in range(len(backing)):
        backing[i] = orig[i] + deltas[i]
    if device == "mps":
        with torch.no_grad():
            p.data.copy_(torch.from_numpy(backing).to(device))
    assert p._version == 0
    output_index = -1
    y[output_index].backward()
    fd = _central_diff(spec, orig, output_index)
    grad = p.grad.detach().cpu().numpy()
    np.testing.assert_allclose(grad, fd, atol=atol, rtol=atol)


@pytest.mark.parametrize(
    ("backend", "device"),
    [("cpu", "cpu"), ("metal", "cpu"), ("metal", "mps")],
)
def test_direct_pytorch_inplace_still_raises(backend, device):
    _require_backend(backend, device)
    spec = replace(_metal_stop_spec(), backend=backend)
    base = np.array([1.0, 0.0, -1.0, 1.0] * 2, dtype=spec.dtype)

    for mutate in (
        lambda t, v: t.__setitem__(3, 1.5),
        lambda t, v: t.add_(0.1),
        lambda t, v: v.__setitem__(0, 1.5),
    ):
        backing = base.copy()
        p = _to_device(backing, device)
        view = p[3:4]
        y = solve(spec, p)
        with torch.no_grad():
            mutate(p, view)
        with pytest.raises(RuntimeError, match="modified"):
            y[-1].backward()


@pytest.mark.parametrize("view_kind", ["slice", "strided", "transpose", "alias", "expand"])
def test_external_mutation_views_and_storage_sharing(view_kind):
    spec = replace(_metal_stop_spec(), backend="cpu")
    orig = np.array([1.0, 0.0, -1.0, 1.0] * 2, dtype=np.float64)
    if view_kind == "slice":
        backing = np.concatenate([orig, np.zeros(4)])
        leaf = torch.from_numpy(backing).requires_grad_(True)
        p = leaf[:8]
        target = backing
        index = 3
        grad_slice = np.s_[:8]
    elif view_kind == "strided":
        backing = np.zeros(16, dtype=np.float64)
        backing[::2] = orig
        leaf = torch.from_numpy(backing).requires_grad_(True)
        p = leaf[::2]
        target = backing
        index = 6
        grad_slice = np.s_[::2]
    elif view_kind == "transpose":
        backing = np.tile(orig, (2, 1)).T.copy()
        leaf = torch.from_numpy(backing).requires_grad_(True)
        p = leaf.T
        assert not p.is_contiguous()
        target = backing
        index = (3, 0)
        grad_slice = np.s_[:]
    elif view_kind == "alias":
        backing = orig.copy()
        target = backing.view()
        leaf = torch.from_numpy(backing).requires_grad_(True)
        p = leaf
        index = 3
        grad_slice = np.s_[:]
    else:
        backing = orig.copy()
        leaf = torch.from_numpy(backing).requires_grad_(True)
        p = leaf.unsqueeze(0).expand(2, 8)
        assert not p.is_contiguous()
        target = backing
        index = 3
        grad_slice = np.s_[:]
    assert np.shares_memory(backing, p.detach().numpy())
    y = solve(spec, p)
    target[index] = 1.5
    assert leaf._version == 0 and p._version == 0
    y[..., -1].sum().backward()
    fd = _central_diff(spec, orig, -1)
    grad = leaf.grad.numpy()[grad_slice]
    if view_kind == "transpose":
        grad = grad.T
        expected = np.tile(fd, (2, 1))
    elif view_kind == "expand":
        expected = 2.0 * fd
    else:
        expected = fd
    np.testing.assert_allclose(grad, expected, atol=1e-8, rtol=1e-8)


@pytest.mark.parametrize(
    ("backend", "device", "atol"),
    [("cpu", "cpu", 1e-8), ("metal", "cpu", 1e-5), ("metal", "mps", 1e-5)],
)
def test_batched_external_mutation_and_failure_mask(backend, device, atol):
    _require_backend(backend, device)
    spec = replace(_metal_stop_spec(), backend=backend)
    row = np.array([1.0, 0.0, -1.0, 1.0] * 2, dtype=spec.dtype)
    orig = np.tile(row, (4, 1))
    orig[1, 2] = np.nan
    backing = orig.copy()
    p = _to_device(backing, device)
    y, valid = solve_with_status(spec, p)
    assert valid.tolist() == [True, False, True, True]
    assert torch.isnan(y[1]).all()

    backing[0, 3] = 1.5
    backing[1] = row
    backing[2, 3] = np.nan
    backing[3, 7] = 1.75
    if device == "mps":
        with torch.no_grad():
            p.data.copy_(torch.from_numpy(backing).to(device))
    assert p._version == 0
    y[valid, -1].sum().backward()

    fd = _central_diff(spec, row, -1)
    grad = p.grad.detach().cpu().numpy()
    assert not grad[1].any()
    for lane in (0, 2, 3):
        np.testing.assert_allclose(grad[lane], fd, atol=atol, rtol=atol)


@pytest.mark.parametrize(
    ("backend", "device", "atol"),
    [("cpu", "cpu", 1e-8), ("metal", "cpu", 1e-5), ("metal", "mps", 1e-5)],
)
def test_repeated_retain_graph_with_external_mutations(backend, device, atol):
    _require_backend(backend, device)
    spec = replace(_metal_stop_spec(), backend=backend)
    orig = np.array([1.0, 0.0, -1.0, 1.0] * 2, dtype=spec.dtype)
    backing = orig.copy()
    p = _to_device(backing, device)
    y = solve(spec, p)
    fd = _central_diff(spec, orig, -1)

    backing[3] = 1.5
    if device == "mps":
        with torch.no_grad():
            p.data[3] = 1.5
    assert p._version == 0
    y[-1].backward(retain_graph=True)
    g1 = p.grad.detach().cpu().numpy().copy()
    np.testing.assert_allclose(g1, fd, atol=atol, rtol=atol)

    p.grad = None
    backing[3] = 2.0
    backing[7] = 1.8
    if device == "mps":
        with torch.no_grad():
            p.data.copy_(torch.from_numpy(backing).to(device))
    assert p._version == 0
    y[-1].backward(retain_graph=True)
    g2 = p.grad.detach().cpu().numpy().copy()
    np.testing.assert_array_equal(g1, g2)

    with torch.no_grad():
        p[3] = 2.5
    with pytest.raises(RuntimeError, match="modified"):
        y[-1].backward()


def test_snapshot_is_immutable_and_skipped_without_grad():
    spec = replace(_metal_stop_spec(), backend="cpu")
    backing = np.array([1.0, 0.0, -1.0, 1.0] * 2, dtype=np.float64)
    p = torch.from_numpy(backing).requires_grad_(True)
    y = solve(spec, p)
    snapshot = y.grad_fn.params
    assert isinstance(snapshot, np.ndarray)
    assert snapshot.flags.owndata and not snapshot.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        snapshot[3] = 1.5
    y[-1].backward()

    no_grad_p = torch.from_numpy(backing.copy())
    out = solve(spec, no_grad_p)
    assert out.grad_fn is None and torch.isfinite(out).all()
