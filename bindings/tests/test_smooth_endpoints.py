from importlib.util import find_spec
import os

import numpy as np
import pytest

import chronopath as cp
from chronopath import _native, resident
from chronopath.nurbs import DynamicNurbsPath
from chronopath.toppra import constraint as c

GRID = (0.0, 0.27, 0.63, 1.0)
BASE = np.array([1.0, 1.6, 2.0, 0.04, 0.12, 0.65, 0.21, 0.72])
TARGET = os.environ.get("CP_JERK_BACKEND", "cpu")
CUDA = TARGET.endswith("-cuda")
DEVICE = "cuda" if CUDA else "cpu"
FAMILIES = ("linear", "soc", "mixed")


def objective(q, knots, xp, family, backend):
    path = DynamicNurbsPath(knots, 1, xp.stack((q[0] * 0, q[0])).reshape(2, 1))
    acceleration = c.JointAccelerationConstraint(q[1:2])
    rows = []
    if family != "soc":
        rows.extend([acceleration, c.JointVelocityConstraint(q[2:3])])
    if family != "linear":
        rows.append(c.RobustLinear(acceleration, xp.broadcast_to(q[3:4], (3,)), 1))
    result = cp.retime(
        path,
        rows,
        gridpoints=GRID,
        mu=0.01,
        backend=backend,
        v_start=(q[4], q[5]),
        v_end=(q[6], q[7]),
    )
    y = result.profile
    return y.T + 0.03 * y.u[0] + 0.02 * y.x[-1]


def reference(family):
    def f(q):
        return objective(q, np.array([0.0, 0.0, 1.0, 1.0]), np, family, "cpu")

    eps = 1e-5
    return f(BASE), np.array(
        [(f(BASE + v) - f(BASE - v)) / (2 * eps) for v in eps * np.eye(len(BASE))]
    )


def lanes(q, xp, backend):
    a = xp.ones_like(q[..., 0, None, None])
    a = xp.broadcast_to(a, (*q.shape[:-1], len(GRID), 1))
    return resident.retime(
        GRID,
        linear=(a, 0.0, 0.0, -1.0, 1.0),
        velocity=(a, -2.0, 2.0),
        start=(q[..., 0], q[..., 1]),
        end=(q[..., 2], q[..., 3]),
        mu=0.01,
        backend=backend,
    ).profile


DATA = np.array(
    [
        [0.2, 0.2, 0.1, 0.1],
        [0.1, 0.1, 0.2, 0.7],
        [0.1, 0.9, 0.0, 0.0],
        [0.0, np.inf, 0.1, np.inf],
        [-1.0, 1.0, 0.1, 0.3],
    ]
)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize(
    "start,end",
    [(0.0, (0.2, 0.2)), (0.2, "free"), ((0.1, None), 0.0), ((0.0, np.inf), (0.2, 0.6))],
)
def test_numpy(family, start, end):
    from chronopath.toppra import PolynomialPath

    acc = c.JointAccelerationConstraint([1.0])
    rows = [acc] if family == "linear" else [c.RobustLinear(acc, [0.02] * 3)]
    if family == "mixed":
        rows.append(c.JointVelocityConstraint([2.0]))
    result = cp.retime(
        PolynomialPath([0, 1]), rows, gridpoints=GRID, mu=0.01, v_start=start, v_end=end
    )
    assert result.status == "Ok"
    y = result.profile
    np.testing.assert_allclose(y.u, np.diff(y.x) / (2 * np.diff(GRID)))
    assert y.T == pytest.approx(np.sum(2 * np.diff(GRID) / (y.sd[:-1] + y.sd[1:])))


def test_malformed():
    args = [np.ones(1), np.zeros((1, 4), np.int32), np.ones((1, 8))]
    for s in [
        (1, 0, 1, 2, 1, 0, 0),
        (2, 3, 1, 2, 1, 0, 0),
        (2, 0, 2, 2, 1, 0, 0),
        (2, 0, 1, 2, 1, 0, 1),
    ]:
        with pytest.raises(ValueError):
            _native.chronopath_smooth_v2(s, (0.01, 1e-10, 100), args)
    for p in (args[2].astype("f"), args[2].T, np.ones((1, 16))[:, ::2]):
        with pytest.raises(ValueError):
            _native.chronopath_smooth_v2(
                (2, 0, 1, 2, 1, 0, 0), (0.01, 1e-10, 100), [*args[:2], p]
            )
    for dtype in (np.float16, np.float32):
        with pytest.raises(ValueError):
            lanes(DATA.astype(dtype), np, "cpu")


if find_spec("torch") and not TARGET.startswith("jax"):
    import torch
    from torch.autograd import forward_ad as ad

    def tensor(x):
        return torch.tensor(x, device=DEVICE, dtype=torch.float64)

    def products(f, p, v, w):
        y = f(p)
        (g,) = torch.autograd.grad(y, p, w)
        with ad.dual_level():
            j = ad.unpack_dual(f(ad.make_dual(p, v))).tangent
        return y, g, j

    @pytest.mark.parametrize("family", FAMILIES)
    def test_torch_fd(family):
        q = tensor(BASE).requires_grad_()
        knots = tensor([0, 0, 1, 1])
        y, g, j = products(
            lambda p: objective(p, knots, torch, family, DEVICE),
            q,
            torch.ones_like(q),
            tensor(1.0),
        )
        value, grad = reference(family)
        assert abs(y.item() - value) < 1e-11
        np.testing.assert_allclose(g.cpu(), grad, rtol=0, atol=1e-6)
        assert abs(j.item() - grad.sum()) < 1e-6

    def test_torch_mask_and_levels():
        q = tensor(DATA).requires_grad_()

        def f(x):
            return lanes(x, torch, DEVICE)

        v = torch.ones_like(q)
        w = torch.ones_like(f(q))
        v[-1] = torch.inf
        w[-1] = torch.nan
        y, g, j = products(f, q, v, w)
        assert y[-1].isnan().all() and not g[-1].any() and not j[-1].any()
        assert g.isfinite().all() and j.isfinite().all()
        np.testing.assert_allclose(
            y.detach().cpu(), lanes(DATA, np, "cpu"), rtol=0, atol=1e-11
        )
        with pytest.raises(NotImplementedError):
            torch.autograd.grad(f(q), q, w, create_graph=True)
        with ad.dual_level():
            z = f(ad.make_dual(q, v))
            primal, tangent = ad.unpack_dual(z)
            with pytest.raises(NotImplementedError):
                torch.autograd.grad(tangent, q, w, retain_graph=True)
            with pytest.raises(NotImplementedError):
                torch.autograd.grad(primal, q, w, retain_graph=True)
        with ad.dual_level():
            torch.autograd.grad(primal, q, w, retain_graph=True)
            with pytest.raises(NotImplementedError):
                torch.autograd.grad(f(q), q, ad.make_dual(w, w))
        torch.autograd.grad(primal, q, w)

    if CUDA:

        def test_graph_replay():
            q = tensor(DATA).requires_grad_()
            v = torch.ones_like(q)
            w = tensor(np.ones((len(DATA), 8)))
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):

                def run():
                    return products(lambda p: lanes(p, torch, "cuda"), q, v, w)

                run()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    outputs = run()
                q.detach().copy_(tensor(np.roll(DATA, 1, axis=0)))
                graph.replay()
                for actual, expected in zip(outputs, run()):
                    torch.testing.assert_close(actual, expected, equal_nan=True)


if find_spec("jax") and not TARGET.startswith("torch"):
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)

    @pytest.mark.parametrize("family", FAMILIES)
    def test_jax_fd(family):
        def f(p):
            return objective(p, jnp.array([0.0, 0.0, 1.0, 1.0]), jnp, family, DEVICE)

        q = jnp.asarray(BASE)
        y, g = jax.jit(jax.value_and_grad(f))(q)
        j = jax.jit(lambda p: jax.jvp(f, (p,), (jnp.ones_like(p),))[1])(q)
        value, grad = reference(family)
        assert abs(y - value) < 1e-11
        np.testing.assert_allclose(g, grad, rtol=0, atol=1e-6)
        assert abs(j - grad.sum()) < 1e-6

    def test_jax_mask_and_levels():
        q = jnp.asarray(DATA)
        f = jax.vmap(lambda p: lanes(p, jnp, DEVICE))
        y, pull = jax.vjp(f, q)
        (g,) = pull(jnp.ones_like(y).at[-1].set(-jnp.inf))
        _, j = jax.jvp(f, (q,), (jnp.ones_like(q).at[-1].set(jnp.nan),))
        np.testing.assert_allclose(y, lanes(DATA, np, "cpu"), rtol=0, atol=1e-11)
        assert jnp.isnan(y[-1]).all() and not g[-1].any() and not j[-1].any()
        assert jnp.isfinite(g).all() and jnp.isfinite(j).all()
        with pytest.raises(NotImplementedError):
            jax.grad(lambda x: jax.grad(lambda z: f(z).sum())(x).sum())(q)


def test_margin_original_limits():
    from chronopath.toppra import PolynomialPath

    path = PolynomialPath([0, 1])
    acc = c.JointAccelerationConstraint([1.0])
    args = dict(gridpoints=GRID, mu=0.01, v_start=0.3, v_end="free")
    result = cp.retime(path, [acc], safety_margin=0.25, certify="sample", **args)
    direct = cp.retime(path, [c.JointAccelerationConstraint([0.75])], **args)
    assert result.diagnostics.safety_margin == 0.25
    assert result.profile.sd[0] == pytest.approx(0.3)
    np.testing.assert_array_equal(result.profile.x, direct.profile.x)
    assert result.diagnostics.internode.worst_sampled_margin == pytest.approx(
        1.0 - np.max(abs(result.profile.u))
    )
    np.testing.assert_array_equal(acc.alim, [[-1.0, 1.0]])
    with pytest.raises(ValueError, match="safety_margin"):
        cp.retime(path, [c.RobustLinear(acc, [0.01] * 3)], safety_margin=0.25, **args)


@pytest.mark.parametrize(
    "bad", [-1.0, np.inf, np.nan, (0.4, 0.3), (0.1, -1.0), (None, 0.1)]
)
def test_bad_speed(bad):
    from chronopath.toppra import PolynomialPath

    with pytest.raises(ValueError):
        cp.retime(
            PolynomialPath([0, 1]),
            [c.JointAccelerationConstraint([1.0])],
            gridpoints=GRID,
            mu=0.01,
            v_start=bad,
            v_end="free",
        )


def tied(value, xp, backend):
    a = xp.ones_like(value)
    a = xp.broadcast_to(a, (len(GRID), 1))
    return resident.retime(
        GRID,
        linear=(a, 0.0, 0.0, -1.0, 1.0),
        start=value,
        end=(0.1, 0.6),
        mu=0.01,
        backend=backend,
    ).duration


def right_reference():
    def f(v):
        return tied(np.asarray(v), np, "cpu")

    h = 1e-5
    return (-3 * f(0.0) + 4 * f(h) - f(2 * h)) / (2 * h)


if find_spec("torch") and not TARGET.startswith("jax"):

    def test_torch_stop():
        q = tensor(0.0).requires_grad_()
        _, g, j = products(
            lambda p: tied(p, torch, DEVICE), q, tensor(1.0), tensor(1.0)
        )
        assert abs(g.item() - right_reference()) < 1e-6
        assert abs(j.item() - g.item()) < 1e-11

    if CUDA:

        def test_graph_facade():
            q = tensor(BASE).requires_grad_()
            knots = tensor([0, 0, 1, 1])
            v = torch.ones_like(q)
            w = tensor(1.0)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):

                def run():
                    return products(
                        lambda p: objective(p, knots, torch, "mixed", DEVICE), q, v, w
                    )

                run()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    outputs = run()
                q.detach()[0].add_(0.1)
                graph.replay()
                for actual, expected in zip(outputs, run()):
                    torch.testing.assert_close(actual, expected)


if find_spec("jax") and not TARGET.startswith("torch"):

    def test_jax_stop():
        def f(p):
            return tied(p, jnp, DEVICE)

        q = jnp.array(0.0, jnp.float64)
        g = jax.grad(f)(q)
        _, j = jax.jvp(f, (q,), (jnp.ones_like(q),))
        assert abs(g - right_reference()) < 1e-6
        assert abs(j - g) < 1e-11
