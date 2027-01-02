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


def smooth_case(v, *, parametrizer="const_accel", rows=None, path=None, backend=DEVICE):
    from chronopath.toppra import PolynomialPath

    return cp.retime(
        PolynomialPath([0, 1]) if path is None else path,
        rows
        or [c.JointAccelerationConstraint([1.0]), c.JointVelocityConstraint([1.0])],
        gridpoints=GRID,
        mu=0.01,
        v_start=v,
        v_end=(0.1, 0.6),
        backend=backend,
        parametrizer=parametrizer,
    )


FRAMEWORKS = [name for name in ("torch", "jax") if name in globals()]


@pytest.fixture(params=FRAMEWORKS)
def arrays(request):
    if request.param == "torch":
        return torch, tensor
    return jnp, lambda x: jnp.asarray(x, dtype=jnp.float64)


def derivative(xp, f, v):
    if xp.__name__ == "torch":
        v = v.requires_grad_()
        return torch.autograd.grad(f(v), v)[0].item()
    return jax.grad(f)(v).item()


@pytest.mark.parametrize("v,status", [(-0.1, "InvalidInput"), (2.0, "Infeasible")])
def test_scalar_failure(arrays, v, status):
    _, a = arrays
    r = smooth_case(a(v))
    assert r.status == status and r.trajectory is None and not r.diagnostics.converged


@pytest.mark.parametrize("mode", ["const_accel", "spline"])
@pytest.mark.parametrize("component", ["sd", "velocity", "prefix"])
def test_stop_derivative(arrays, mode, component):
    xp, a = arrays

    from chronopath.paths import PiecewisePolynomial

    path = PiecewisePolynomial(a([0.0, 1.0]), a([[1.0], [0.0]]))

    def f(v):
        r = smooth_case(v, parametrizer=mode, path=path)
        if component == "sd":
            return r.profile.sd[0]
        if component == "prefix":
            return r.trajectory.times[1]
        return r.trajectory(a(0.1), 1)

    h = 1e-5
    fd = (-3 * f(a(0.0)) + 4 * f(a(h)) - f(a(2 * h))) / (2 * h)
    assert derivative(xp, f, a(0.0)) == pytest.approx(float(fd), abs=1e-6)


def test_host_path_midpoint(arrays):
    xp, a = arrays

    def f(v):
        r = smooth_case(v)
        return r.trajectory(r.profile.T / 2)

    h = 1e-5
    fd = (f(a(0.1 + h)) - f(a(0.1 - h))) / (2 * h)
    assert derivative(xp, f, a(0.1)) == pytest.approx(float(fd), abs=1e-6)


@pytest.mark.parametrize("kind", ["axes", "limit", "jet", "scalar", "bool", "mixed"])
def test_reject_mismatch(arrays, kind):
    from chronopath.paths import AbstractGeometricPath

    xp, a = arrays
    bad = xp.ones_like(a([1.0]), dtype=xp.float32)

    class Custom(AbstractGeometricPath):
        path_interval = (0.0, 1.0)
        dof = 1

        def __call__(self, s, order=0):
            return xp.broadcast_to(bad, s.shape)

    with pytest.raises(ValueError):
        if kind == "jet":
            smooth_case((0.1, 0.2), path=Custom(), backend="cpu")
        elif kind == "limit":
            smooth_case(a(0.1), rows=[c.JointAccelerationConstraint(bad)])
        elif kind == "axes":
            acc = c.JointAccelerationConstraint([1.0])
            smooth_case(a(0.1), rows=[c.RobustLinear(acc, xp.broadcast_to(bad, (3,)))])
        else:
            lo = dict(scalar=np.float32(0.1), bool=np.bool_(True), mixed=np.array(0.1))[
                kind
            ]
            smooth_case((lo, a(0.5)))


@pytest.mark.parametrize("container", ["object", "UserList", "deque"])
def test_nested_ad(arrays, container):
    import collections

    xp, a = arrays

    def wrap(items):
        if container != "object":
            return getattr(collections, container)(items)
        result = np.empty(len(items), object)
        for i, item in enumerate(items):
            result[i] = item
        return result

    def f(q):
        acc = c.JointAccelerationConstraint(wrap([q[0]]))
        robust = c.RobustLinear(acc, wrap([q[1], q[1], q[1]]))
        return smooth_case(a(0.1), rows=[robust]).profile.T

    q = a([1.0, 0.02])
    if xp.__name__ == "torch":
        q.requires_grad_()
        g = torch.autograd.grad(f(q), q)[0]
    else:
        g = jax.grad(f)(q)
    for i, delta in enumerate(np.eye(2) * 1e-5):
        fd = (f(q + a(delta)) - f(q - a(delta))) / 2e-5
        assert abs(float(g[i])) > 1e-4
        assert float(g[i]) == pytest.approx(
            float(fd.detach() if hasattr(fd, "detach") else fd), abs=1e-6
        )


@pytest.mark.parametrize(
    "case", ["default", "compile", "options", "fp32", "batch", "deque", "UserList"]
)
def test_resident_routing(arrays, case):
    import collections
    from chronopath.constraints import compile_constraints

    xp, a = arrays
    one = a(np.ones((len(GRID), 1)))
    start = a(0.0)
    opts = dict(backend=DEVICE, mu=0.01)
    if case == "default":
        del opts["mu"]
    if case == "options":
        opts.update(iterations=80, quadratic=False)
    if case == "fp32":
        one = xp.ones_like(one, dtype=xp.float32)
        start = one[0, 0] * 0.1
    if case == "batch":
        opts["velocity"] = (xp.broadcast_to(one, (2, len(GRID), 1)), -2.0, 2.0)
        start = (0.0, 0.1)
    opts.update(linear=(one, 0.0, 0.0, -1.0, 1.0), start=start, end=0.0)
    if case in ("deque", "UserList"):
        opts["start"] = getattr(collections, case)([0.1, 0.2])
        with pytest.raises(ValueError):
            resident.retime(GRID, **opts)
        return
    if case == "compile":
        result = resident.solve(*compile_constraints(GRID, xp=xp, **opts))
    else:
        result = resident.retime(GRID, **opts)
    assert result.feasible.all()
    if case == "batch":
        assert result.profile.shape == (2, 2 * len(GRID))
    if case == "fp32":
        assert result.profile.dtype == xp.float32


def test_host_cuda_rejected():
    with pytest.raises(ValueError):
        smooth_case("free", backend="cuda")


if "jax" in FRAMEWORKS:

    def test_jax_platform():
        v = jax.device_put(np.array(0.1), jax.devices("cpu")[0])
        with pytest.raises(ValueError):
            smooth_case(v, backend="cuda")
        with pytest.raises(ValueError):
            tied(v, jnp, "cuda")


def test_robust_override():
    base = c.JointAccelerationConstraint([2.0])
    actual = c.JointAccelerationConstraint([1.0], 0)
    base.compute_constraint_params = actual.compute_constraint_params
    r = smooth_case("free", rows=[c.RobustLinear(base, [0.02] * 3)], backend="cpu")
    expected = smooth_case(
        "free", rows=[c.RobustLinear(actual, [0.02] * 3)], backend="cpu"
    )
    assert r.status == "Ok"
    np.testing.assert_allclose(r.profile.x, expected.profile.x, atol=1e-10)


@pytest.mark.parametrize("bad", [np.float32(0.1), np.bool_(True)])
def test_resident_scalar_dtype(arrays, bad):
    xp, a = arrays
    one = a(np.ones((len(GRID), 1)))
    with pytest.raises(ValueError):
        resident.retime(
            GRID,
            linear=(one, 0.0, 0.0, -1.0, 1.0),
            start=(bad, a(0.5)),
            mu=0.01,
            backend=DEVICE,
        )


@pytest.mark.parametrize("axes", [False, True])
def test_numpy_constraint_precision(axes):
    single = np.ones(3 if axes else 1, np.float32)
    base = c.JointAccelerationConstraint([1.0] if axes else single)
    with pytest.raises(ValueError):
        smooth_case(
            "free", rows=[c.RobustLinear(base, single) if axes else base], backend="cpu"
        )


if CUDA:

    @pytest.mark.parametrize("axes", [False, True])
    def test_foreign_device(arrays, axes):
        xp, a = arrays
        data = np.ones(3 if axes else 1) * 0.1
        cpu = (
            torch.tensor(data)
            if xp.__name__ == "torch"
            else jax.device_put(data, jax.devices("cpu")[0])
        )
        base = c.JointAccelerationConstraint([1.0] if axes else cpu)
        with pytest.raises(ValueError):
            smooth_case(a(0.1), rows=[c.RobustLinear(base, cpu) if axes else base])


@pytest.mark.parametrize("at_end", [False, True])
@pytest.mark.parametrize("component", ["sd", "duration", "prefix", "velocity"])
def test_repeated_stop_index(arrays, at_end, component):
    from chronopath.toppra import PolynomialPath

    xp, a = arrays

    def f(z):
        tie = (z[0], z[0])
        other = (0.1, 0.55)
        r = cp.retime(
            PolynomialPath([0.0, 1.0]),
            [c.JointAccelerationConstraint([1.0])],
            gridpoints=(0.0, 0.24, 0.55, 0.82, 1.0),
            mu=0.01,
            backend=DEVICE,
            v_start=other if at_end else tie,
            v_end=tie if at_end else other,
        )
        if component == "sd":
            return r.profile.sd[-1 if at_end else 0]
        if component == "duration":
            return r.profile.T
        if component == "prefix":
            return r.trajectory.times[1]
        return r.trajectory(a(0.1), 1)

    h = 1e-5
    fd = (-3 * f(a([0.0])) + 4 * f(a([h])) - f(a([2 * h]))) / (2 * h)
    assert derivative(xp, f, a([0.0])) == pytest.approx(float(fd), abs=1e-6)


@pytest.mark.parametrize("robust", [False, True])
@pytest.mark.parametrize("free", [False, True])
def test_host_canonical_tensor_endpoint(arrays, robust, free):
    from chronopath.toppra import PolynomialPath

    xp, a = arrays
    row = c.LinearConstraint(ubound=[-1.0, 1.0])
    if robust:
        base = c.JointAccelerationConstraint([2.0])
        base.compute_constraint_params = c.JointAccelerationConstraint(
            [1.0], 0
        ).compute_constraint_params
        row = c.RobustLinear(base, [0.02] * 3)

    def f(v):
        r = cp.retime(
            PolynomialPath([0.0, 1.0]),
            [row],
            gridpoints=GRID,
            mu=0.01,
            backend=DEVICE,
            v_start="free" if free else v,
            v_end=(v, 0.55) if free else (0.1, 0.55),
        )
        return r.profile.T + r.trajectory(r.profile.T / 2)

    h = 1e-5
    fd = (f(a(0.1 + h)) - f(a(0.1 - h))) / (2 * h)
    assert derivative(xp, f, a(0.1)) == pytest.approx(float(fd), abs=1e-6)


def callback_case(value, kind, start, backend, mu=0.01):
    from chronopath.toppra import PolynomialPath

    if kind == "canonical":
        row = c.LinearConstraint(lambda p, g: (None,) * 5 + (value, None))
    else:
        row = c.JointVelocityConstraintVarying(lambda s: [value])
    return cp.retime(
        PolynomialPath([0.0, 1.0]),
        [c.JointAccelerationConstraint([1.0]), row],
        gridpoints=GRID,
        mu=mu,
        v_start=start,
        v_end=(0.1, 0.55),
        backend=backend,
        safety_margin=0.05 if kind == "margin" else 0.0,
    )


@pytest.mark.parametrize("kind", ["varying", "margin", "canonical"])
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.bool_])
def test_raw_callback_precision(arrays, kind, dtype):
    _, a = arrays
    value = np.array([-1, 1], dtype=dtype) if kind == "canonical" else dtype(0.5)
    with pytest.raises(ValueError, match="FP64"):
        callback_case(value, kind, a(0.1), DEVICE)


@pytest.mark.parametrize("kind", ["varying", "margin", "canonical"])
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.bool_])
def test_numpy_raw_callback_precision(kind, dtype):
    value = np.array([0, 1], dtype=dtype) if kind == "canonical" else dtype(0.5)
    with pytest.raises(ValueError, match="FP64"):
        callback_case(value, kind, "free", "cpu")
    assert callback_case(value, kind, "free", "cpu", mu=0.0).status == "Ok"


@pytest.mark.parametrize("kind", ["varying", "margin", "canonical"])
def test_tensor_callback_precision(arrays, kind):
    xp, a = arrays
    data = [-1.0, 1.0] if kind == "canonical" else 0.5
    bad = a(data)
    bad = bad.float() if xp.__name__ == "torch" else bad.astype(xp.float32)
    with pytest.raises(ValueError, match="FP64"):
        callback_case(bad, kind, a(0.1), DEVICE)
    if CUDA:
        cpu = (
            torch.tensor(data, dtype=torch.float64)
            if xp.__name__ == "torch"
            else jax.device_put(np.asarray(data), jax.devices("cpu")[0])
        )
        with pytest.raises(ValueError, match="device"):
            callback_case(cpu, kind, a(0.1), DEVICE)


def test_tied_lanes(arrays):
    xp, a = arrays

    def f(q):
        return smooth_case((q[:, 0], q[:, 1])).profile.sd[:, 0]

    q = a([[0.0, 0.0], [0.1, 0.55], [-0.1, -0.1]])
    if xp.__name__ == "torch":
        sd = f(q.requires_grad_())
        grad = torch.autograd.grad(sd[0], q)[0].cpu().numpy()
        sd = sd.detach().cpu().numpy()
    else:
        sd = np.asarray(jax.jit(f)(q))
        grad = np.asarray(jax.grad(lambda z: f(z)[0])(q))
    assert sd[0] == 0.0 and 0.1 < sd[1] < 0.55 and np.isnan(sd[2])
    np.testing.assert_allclose(grad, [[0.5, 0.5], [0.0, 0.0], [0.0, 0.0]])


@pytest.fixture(params=["numpy", *FRAMEWORKS])
def host_endpoint(request):
    if request.param == "numpy":
        return 0.1, "cpu"
    if request.param == "torch":
        return tensor(0.1), DEVICE
    return jnp.asarray(0.1, dtype=jnp.float64), DEVICE


def host_solve(row, endpoint, *, mu=0.01, margin=0.0, acceleration=True):
    from chronopath.toppra import PolynomialPath

    start, backend = endpoint
    rows = [c.JointAccelerationConstraint([1.0]), row] if acceleration else [row]
    return cp.retime(
        PolynomialPath([0.0, 1.0]),
        rows,
        gridpoints=GRID,
        v_start=start,
        v_end=(0.1, 0.6),
        backend=backend,
        mu=mu,
        safety_margin=margin,
        return_data=True,
    )


@pytest.mark.parametrize("scheme", list(c.DiscretizationType))
def test_robust_collocation_copy(host_endpoint, scheme):
    class Delegate(c.JointAccelerationConstraint):
        def compute_constraint_params(self, path, grid, *, scaling):
            assert scaling == -1
            assert self.discretization_type == c.DiscretizationType.Collocation
            return super().compute_constraint_params(path, grid, scaling)

    def solve(base):
        before = base.discretization_type
        row = c.RobustLinear(base, [0.02] * 3, scheme)
        r = host_solve(row, host_endpoint, acceleration=False)
        assert r.status == "Ok"
        assert base.discretization_type == before
        return r

    def host(value):
        return value.cpu().numpy() if hasattr(value, "detach") else np.asarray(value)

    ref = solve(c.JointAccelerationConstraint([1.0]))
    external = c.JointAccelerationConstraint([2.0])
    other = c.JointAccelerationConstraint([1.0], 0)
    external.compute_constraint_params = other.compute_constraint_params
    plain = c.JointAccelerationConstraint([3.0])

    def callback(path, grid, scaling, /):
        assert scaling == -1
        return other.compute_constraint_params(path, grid)

    plain.compute_constraint_params = callback
    bound = Delegate([1.0])
    bound.compute_constraint_params = bound.compute_constraint_params
    for base in (Delegate([1.0]), Delegate([1.0], 0), bound, external, plain):
        r = solve(base)
        assert len(r.data[0].rows) == len(ref.data[0].rows)
        for name in ("x", "T"):
            np.testing.assert_allclose(
                host(getattr(r.profile, name)),
                host(getattr(ref.profile, name)),
                atol=1e-10,
                rtol=0,
            )


CONE_FIELDS = ("a", "b", "d", "p", "ubound", "xbound")
SOURCES = (
    "varying",
    "linear",
    "robust",
    "base_output",
    "projected",
    "inv_dyn",
    "constraint_F",
    "constraint_g",
    "custom_term",
    "torque",
    "fs_coef",
    *CONE_FIELDS,
)


def callback_row(source, cast):
    def value(name, data):
        return cast(data) if name == source else np.asarray(data, dtype=float)

    class Varying(c.JointVelocityConstraintVarying):
        def compute_constraint_params(self, path, grid):
            return super().compute_constraint_params(path, grid)

    class Linear(c.LinearConstraint):
        def compute_constraint_params(self, path, grid):
            a, *rest = super().compute_constraint_params(path, grid)
            return value("base_output", a), *rest

    class Projected(c.RobustLinearConstraint):
        def compute_constraint_params(self, path, grid):
            a, *rest = super().compute_constraint_params(path, grid)
            return cast(a), *rest

    class Cone(c.ConicConstraint):
        def compute_constraint_params(self, path, grid):
            z = np.zeros((len(grid), 1))
            matrix = np.zeros((*z.shape, 3, 3))
            data = (z + 1, z, z if source == "d" else z - 2, matrix, [0, 2], [0, 2])
            return tuple(value(k, v) for k, v in zip(CONE_FIELDS, data))

    if source in CONE_FIELDS:
        return Cone()
    if source == "varying":
        return Varying(lambda s: cast([1.0]))
    if source == "projected":
        return Projected(c.JointAccelerationConstraint([1.0]), [0.02] * 3)
    if source in ("linear", "robust", "base_output"):

        def raw(path, grid):
            a = [1.0] if source == "base_output" else cast([1.0])
            return a, [0.0], [0.0], [[1.0]], [2.0]

        base = Linear(raw, discretization_scheme=1)
        return base if source == "linear" else c.RobustLinear(base, [0.01] * 3)
    if source in ("torque", "fs_coef"):
        return c.JointTorqueConstraint(
            lambda q, v, a: value("torque", a) if a.any() else a,
            [4.0],
            value("fs_coef", [0.0]),
        )
    return c.SecondOrderConstraint(
        lambda q, v, a: value("inv_dyn", a) if a.any() else a,
        lambda q: value("constraint_F", [[1.0]]),
        lambda q: value("constraint_g", [3.0]),
        1,
        lambda path, s: value("custom_term", [0.0]),
    )


@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.bool_])
def test_host_source_precision(host_endpoint, source, dtype):
    row = callback_row(source, lambda x: np.asarray(x, dtype=dtype))
    with pytest.raises(ValueError, match="FP64"):
        host_solve(row, host_endpoint)
    if host_endpoint[1] == "cpu" and type(host_endpoint[0]) is float:
        assert host_solve(row, host_endpoint, mu=0.0).status == "Ok"


@pytest.mark.parametrize("source", ["linear", "varying"])
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.bool_])
def test_margin_rejects_delegating_sources(host_endpoint, source, dtype):
    row = callback_row(source, lambda x: np.asarray(x, dtype=dtype))
    with pytest.raises(ValueError, match="safety_margin"):
        host_solve(row, host_endpoint, margin=0.05)


@pytest.mark.parametrize("source", [s for s in SOURCES if s != "fs_coef"])
def test_tensor_source_precision(arrays, source):
    xp, make = arrays

    def low(data):
        x = make(data)
        return x.float() if xp.__name__ == "torch" else x.astype(xp.float32)

    with pytest.raises(ValueError, match="FP64"):
        host_solve(callback_row(source, low), (make(0.1), DEVICE))
    if CUDA:

        def foreign(data):
            if xp.__name__ == "torch":
                return torch.tensor(data, dtype=torch.float64, device="cpu")
            return jax.device_put(np.asarray(data, dtype=float), jax.devices("cpu")[0])

        with pytest.raises(ValueError, match="device"):
            host_solve(callback_row(source, foreign), (make(0.1), DEVICE))


def ordered_problem(stages=3, left=2, right=1, **options):
    return cp.Problem(
        tuple(i / stages for i in range(stages + 1)),
        ("stop",) + ("free",) * (stages - 1) + ("stop",),
        tuple((i, j >= left) for i in range(stages) for j in range(left + right)),
        mu=1e-5,
        **options,
    )


def test_ordered_smooth_validation():
    from dataclasses import replace

    problem = ordered_problem()
    rows = np.tile([1.0, 0.1, -4.0, 4.0], (9, 1))
    result = resident.solve(*resident.pack_smooth_rows(problem, rows))
    np.testing.assert_allclose(result.profile, problem.solve(rows.ravel()).require())
    for invalid in (
        replace(problem, kinds=("fixed", "free", "free", "stop")),
        replace(problem, kinds=("stop", "stop", "free", "stop")),
        replace(problem, quadratic=True),
        replace(problem, iterations=0),
        replace(problem, backend="metal"),
        replace(problem, rows=((0, True), (0, False)) + problem.rows[2:]),
    ):
        with pytest.raises(ValueError):
            resident.pack_smooth_rows(invalid, rows)
    for invalid in (rows.ravel(), rows[:-1], rows.T, rows[None][:0], rows.astype("f")):
        with pytest.raises(ValueError):
            resident.pack_smooth_rows(problem, invalid)
    with pytest.raises(TypeError):
        resident.pack_smooth_rows(None, rows)
    for bad in (((3, False),), ((0, 1),), ((1, False), (0, True))):
        with pytest.raises(ValueError):
            replace(problem, rows=bad)


@pytest.mark.parametrize("column", range(4))
@pytest.mark.parametrize("hidden", [1.0, np.nan])
def test_ordered_smooth_masked_entry(column, hidden):
    problem = ordered_problem()
    rows = np.ma.array(np.tile([1.0, 0.1, -4.0, 4.0], (2, 18, 1)), mask=False)[:, ::2]
    rows[1, 8, column] = hidden
    rows[1, 8, column] = np.ma.masked
    with pytest.raises(ValueError, match="masked"):
        resident.pack_smooth_rows(problem, rows)


def test_ordered_smooth_inactive_mask():
    problem = ordered_problem()
    rows = np.tile([1.0, 0.1, -4.0, 4.0], (2, 9, 1))
    rows[1, 2, 3] = np.nan
    expected = resident.solve(*resident.pack_smooth_rows(problem, rows))
    np.testing.assert_array_equal(expected.feasible, [True, False])
    for mask in (np.ma.nomask, False):
        values = np.ma.array(rows, mask=mask)
        actual = resident.solve(*resident.pack_smooth_rows(problem, values))
        np.testing.assert_array_equal(actual.feasible, expected.feasible)
        np.testing.assert_array_equal(actual.profile, expected.profile)


if "torch" in globals():

    @pytest.mark.parametrize(
        "batch,stages,left,right",
        [(1, 3, 2, 1), (1, 128, 112, 7), (16, 128, 112, 7)],
    )
    def test_ordered_smooth_vjp(batch, stages, left, right):
        from dataclasses import replace

        problem = ordered_problem(stages, left, right)
        i, j = np.indices((stages, left + right))
        rows = np.empty((batch, stages, left + right, 4))
        rows[..., 0] = 1 + j / 128
        rows[..., 1] = 0.125
        rows[..., 2] = -4
        rows[..., 3] = 4 + (i + np.arange(batch)[:, None, None]) / 256
        rows = rows.reshape(batch, -1, 4)
        cot = np.random.default_rng(161).normal(size=(batch, problem.outputs))
        cot[:, stages + 1:-1] /= stages
        baseline = problem.prepare(rows.reshape(batch, -1))
        expected = baseline.result.require()
        grad = baseline.vjp(cot).require().reshape(rows.shape)
        values = tensor(rows.transpose(0, 2, 1).copy()).transpose(1, 2).requires_grad_()
        spec, params = resident.pack_smooth_rows(replace(problem, backend=DEVICE), values)
        assert params.device == values.device and params.dtype == torch.float64
        assert torch.equal(params[:, 4:], values.flatten(1))
        seed = torch.arange(params.numel(), dtype=params.dtype, device=DEVICE).view_as(params)
        (pullback,) = torch.autograd.grad(params, values, seed, retain_graph=True)
        assert torch.equal(pullback.flatten(1), seed[:, 4:])
        result = resident.solve(spec, params)
        assert result.feasible.all()
        (actual,) = torch.autograd.grad(result.profile, values, tensor(cot))
        profile = result.profile.detach().cpu().numpy()
        np.testing.assert_allclose(profile, expected, atol=1e-9, rtol=1e-9)
        x = profile[:, : stages + 1]
        u = (stages / 2) * np.diff(x, axis=1)
        speed = np.sqrt(x)
        duration = (2 / stages / (speed[:, 1:] + speed[:, :-1])).sum(axis=1)
        np.testing.assert_allclose(profile[:, stages + 1 : -1], u, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(profile[:, -1], duration, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(actual.cpu(), grad, atol=1e-10, rtol=1e-9)

    def test_ordered_smooth_bad_neighbors():
        problem = ordered_problem(backend=DEVICE)
        rows = np.tile([1.0, 0.1, -4.0, 4.0], (2, 2, 9, 1))
        rows[0, 1, 1, 3] = -5.0
        rows[1, 0, 2, 3] = np.inf
        rows[1, 1, 3, 0] = np.nan
        values = tensor(rows).requires_grad_()
        result = resident.solve(*resident.pack_smooth_rows(problem, values))
        (grad,) = torch.autograd.grad(result.duration.sum(), values)
        np.testing.assert_array_equal(result.feasible.cpu(), [[True, False], [False, False]])
        assert result.profile[~result.feasible].isnan().all()
        assert not grad[~result.feasible].any()
        assert grad[0, 0].isfinite().all() and grad[0, 0].any()
