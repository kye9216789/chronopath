from array import array
from collections import UserList, deque
from collections.abc import Sequence
from importlib.util import find_spec

import numpy as np
import pytest
from numpy.testing import assert_allclose

from chronopath import jerk, retime_jerk
from chronopath.nurbs import DynamicNurbsPath
from chronopath.paths import PolynomialPath, PiecewisePolynomial
from _jerk_oracle import (
    Path,
    Poly,
    bezier,
    cubic_spline,
    s_curve,
    verify_continuous_jerk,
)

GRID = np.linspace(0, 1, 13)
KNOTS = np.repeat([0.0, 1.0], 4)
CONTROLS = np.array([[0.0, 0.0], [1 / 3, 0.22], [2 / 3, 0.51], [1.0, 1.0]])
LIMITS = jerk.JerkConstraint(2.0, 3.0, 20.0)
LINE = PolynomialPath([0, 1])


def run(path=LINE, limits=LIMITS, **kwargs):
    return retime_jerk(path, limits, gridpoints=GRID, model="D", **kwargs)


def curve(c=CONTROLS, k=KNOTS):
    return DynamicNurbsPath(k, 3, c)


def values(r):
    return np.r_[r.duration, r.x, r.u, r.j.ravel(), r.sample]


@pytest.mark.parametrize(
    "limits", [(3.0, 5.0, 4.0), (2.0, 1.0, 4.0), (0.5, 1.0, 4.0), (0.25, 3.0, 4.0)]
)
def test_line(limits):
    r = run(LINE, jerk.JerkConstraint(*limits))
    optimum = s_curve(*limits)[0].knots_t[-1]
    assert r.feasible and optimum - 1e-6 <= r.duration <= 1.4 * optimum
    assert r.x.shape == r.u.shape == (14,) and r.j.shape == (14, 1)
    assert len(r.traj.sides) == 15
    verify_continuous_jerk(Path((0, 1), ((Poly([0, 1]),),)), r.traj, *limits, tol=1e-9)
    assert_allclose(r.traj(0.37 * r.duration), r.sample[0], atol=1e-12)
    assert_allclose(r.traj([0, r.duration]), [0, 1], atol=1e-12)


def test_control_products():
    r = run(curve())
    c = (
        np.array([[1, 0, 0, 0], [-3, 3, 0, 0], [3, -6, 3, 0], [-1, 3, -3, 1]])
        @ CONTROLS
    )
    p = run(PiecewisePolynomial([0, 1], c[::-1, None, :]))
    assert_allclose(values(r), values(p), atol=1e-9)
    direction = np.arange(8).reshape(4, 2) / 8
    v = np.r_[np.zeros(7), direction.ravel()]
    w = np.linspace(-0.7, 0.2, len(values(r)))
    push = r.sensitivities.jvp(v)
    pull = r.sensitivities.vjp(w)
    for h in (1e-5, 2e-6):
        fd = (
            values(run(curve(CONTROLS + h * direction)))
            - values(run(curve(CONTROLS - h * direction)))
        ) / (2 * h)
        assert_allclose(push, fd, rtol=2e-5, atol=2e-6)
        assert_allclose(pull @ v, w @ fd, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("breaks", [(0.0, 0.31, 0.64, 1.0), (0.0, 0.25, 0.5, 1.0)])
def test_robot_spline(breaks):
    k = np.r_[np.zeros(3), breaks, np.ones(3)]
    g = np.array([k[i + 1 : i + 4].mean() for i in range(6)])
    c = np.stack(
        [g, *[(0.3 + 0.08 * j) * g + 0.025 * np.sin((j + 1) * g) for j in range(6)]],
        axis=1,
    )
    r = run(curve(c, k), jerk.JerkConstraint(np.full(7, 2.0), 3.0, 20.0))
    assert r.feasible and r.j.shape == (14, 7)
    verify_continuous_jerk(cubic_spline(breaks, c), r.traj, 2.0, 3.0, 20.0, tol=1e-9)
    assert_allclose(r.sample, curve(c, k)(r.traj(0.37 * r.duration)), atol=1e-11)


def test_descent():
    c = CONTROLS.copy()
    times = []
    for _ in range(7):
        r = run(curve(c))
        verify_continuous_jerk(bezier(c), r.traj, 2.0, 3.0, 20.0, tol=1e-9)
        times.append(r.duration)
        w = np.zeros_like(values(r))
        w[0] = 1.0
        c[1:-1] -= 0.025 * r.sensitivities.vjp(w)[7:].reshape(c.shape)[1:-1]
    assert np.all(np.diff(times) < 0)


@pytest.mark.parametrize(
    "options",
    [
        {"mu": "auto"},
        {"mu": 0},
        {"torque_limits": (1.0,)},
        {"rnea": object()},
        *({"backend": b} for b in ("cuda", "cuda32", "cuda64", "metal")),
    ],
)
def test_options(options):
    with pytest.raises(ValueError):
        run(**options)


def test_paths():
    for path in (
        object(),
        PolynomialPath([0, 1, 0, 0, 1]),
        DynamicNurbsPath(KNOTS, 3, CONTROLS, np.arange(1.0, 5.0)),
        curve(CONTROLS.astype("f"), KNOTS.astype("f")),
    ):
        with pytest.raises(ValueError):
            run(path)
    assert run(stops=(6,)).status is jerk.Status.Unresolved
    assert run(backward=False).sensitivities is None


def test_reduction():
    def lane(v):
        return jerk.Geometry(curve(), LIMITS, GRID, (v, 0, 0, 0))

    spec = jerk.Spec(GRID, 2, model="D")
    for v in (0.0, 3.0):
        batch = jerk.PathBatch(spec, [lane(v), lane(3.0)])
        assert not batch.results[1].feasible
        expected = np.zeros(15)
        weights = np.ones((2, 59))
        if v == 0:
            expected = batch.results[0].sensitivities.vjp(weights[0])
        for weight in (np.nan, 17.0):
            weights[1] = weight
            result = batch.reduce(weights)
            assert result.shape == (15,)
            assert_allclose(result, expected)


def expected_products():
    r = run(curve())
    w = np.zeros_like(values(r))
    w[0] = 1
    w[-2:] = 1
    return w @ values(r), r.sensitivities.vjp(w)[7:].reshape(4, 2)


if find_spec("torch"):

    def test_torch():
        import torch
        from torch.autograd import forward_ad as ad

        t = torch.tensor(CONTROLS, requires_grad=True)

        def fn(c):
            r = run(curve(c, torch.tensor(KNOTS, dtype=c.dtype, device=c.device)))
            return r.duration + r.sample.sum()

        value, grad = expected_products()
        assert_allclose(torch.autograd.grad(fn(t), t)[0], grad, atol=1e-9)
        assert_allclose(torch.vmap(fn)(torch.stack([t, t])).detach(), [value, value])
        with ad.dual_level():
            dual = ad.make_dual(t, torch.ones_like(t))
            push = ad.unpack_dual(fn(dual)).tangent
        assert_allclose(push.detach(), grad.sum(), atol=1e-9)
        with pytest.raises(NotImplementedError):
            torch.autograd.grad(push, t)
        with pytest.raises(NotImplementedError):
            torch.autograd.grad(fn(t), t, create_graph=True)
        with pytest.raises(ValueError):
            fn(t.float())
        if torch.cuda.is_available():
            with pytest.raises(ValueError):
                fn(t.cuda())


if find_spec("jax"):

    def test_jax():
        import jax
        import jax.numpy as jnp

        def fn(c):
            r = run(curve(c, jnp.asarray(KNOTS, dtype=c.dtype)))
            return r.duration + r.sample.sum()

        with jax.default_device(jax.devices("cpu")[0]), jax.enable_x64():
            t = jnp.asarray(CONTROLS)
            value, grad = expected_products()
            assert_allclose(jax.jit(jax.grad(fn))(t), grad, atol=1e-9)
            assert_allclose(jax.jit(jax.vmap(fn))(jnp.stack([t, t])), [value, value])
            assert_allclose(
                jax.jit(lambda x: jax.jvp(fn, (x,), (jnp.ones_like(x),))[1])(t),
                grad.sum(),
                atol=1e-9,
            )
            with pytest.raises(NotImplementedError):
                jax.grad(lambda x: jax.jvp(fn, (x,), (jnp.ones_like(x),))[1])(t)
            with pytest.raises(NotImplementedError):
                jax.jacfwd(jax.grad(fn))(t)
            with pytest.raises(ValueError):
                fn(t.astype(jnp.float32))
            if jax.devices()[0].platform == "gpu":
                with pytest.raises(ValueError):
                    fn(jax.device_put(t, jax.devices()[0]))
        with jax.enable_x64(False), pytest.raises(ValueError):
            fn(jnp.asarray(CONTROLS))


def test_native_batch_products():
    spec = jerk.Spec(GRID, 2, model="D")
    lanes = [jerk.Geometry(curve(), LIMITS, GRID, (v, 0, 0, 0)) for v in (0.0, 3.0)]
    batch = jerk.PathBatch(spec, lanes).batch
    w = np.ones_like(batch.y)
    w[1] = np.nan
    pull = batch.product("vjp", w)
    assert np.all(pull[1] == 0.0)
    assert_allclose(batch.product("batch_reduce", w)[0], pull[0])
    v = np.ones_like(pull)
    v[1] = np.nan
    assert np.all(batch.product("jvp", v)[1] == 0.0)


def failed_pair(c, k, v):
    result = run(curve(c, k), boundary=(v, 0.0, 0.0, 0.0))
    return result.duration + result.sample.sum(-1)


if find_spec("torch"):

    def test_torch_nan_cotangent():
        import torch

        c = torch.tensor(np.stack([CONTROLS] * 2), requires_grad=True)
        y = failed_pair(c, torch.tensor(KNOTS), torch.tensor([0.0, 3.0], dtype=c.dtype))
        pull = torch.autograd.grad(
            y, c, torch.tensor([1.0, float("nan")], dtype=c.dtype)
        )[0]
        assert y[0] > 0 and y[1] == 0 and torch.all(pull[1] == 0)
        assert_allclose(pull[0], expected_products()[1], atol=1e-9)


if find_spec("jax"):

    def test_jax_nan_cotangent():
        import jax
        import jax.numpy as jnp

        with jax.default_device(jax.devices("cpu")[0]), jax.enable_x64():

            def fn(c):
                return failed_pair(c, jnp.asarray(KNOTS), jnp.asarray([0.0, 3.0]))

            c = jnp.stack([CONTROLS] * 2)
            ir = jax.jit(fn).lower(c).as_text()
            assert "chronopath_jerk_cpu_v1" in ir and "callback" not in ir.lower()
            y, back = jax.vjp(fn, c)
            pull = back(jnp.array([1.0, jnp.nan]))[0]
            assert y[0] > 0 and y[1] == 0 and jnp.all(pull[1] == 0)
            assert_allclose(pull[0], expected_products()[1], atol=1e-9)


class Vector(Sequence):
    def __init__(self, values):
        self.values = values

    def __len__(self):
        return len(self.values)

    def __getitem__(self, index):
        return self.values[index]


def object_vector(values):
    result = np.empty(len(values), dtype=object)
    for i, value in enumerate(values):
        result[i] = value
    return result


CONTAINERS = (UserList, deque, Vector, object_vector)


def check_rejected_limit(limit):
    from chronopath import _native

    before = _native.jerk_counts()
    with pytest.raises(ValueError, match="model D"):
        run(limits=jerk.JerkConstraint(2.0, 3.0, limit))
    assert _native.jerk_counts() == before


def test_array_protocols():
    class Array:
        def __array__(self, dtype=None, copy=None):
            return np.array([19.0], dtype=np.float32)

    class Interface:
        data = np.array([19.0], dtype=np.float32)
        __array_interface__ = data.__array_interface__

    class DeviceArray:
        device = "cuda"

        def __array__(self, dtype=None, copy=None):
            pytest.fail("unexpected host conversion")

    for value in (Array(), Interface(), DeviceArray()):
        check_rejected_limit(value)


def test_buffers():
    for dtype in (np.float16, np.float32):
        check_rejected_limit(memoryview(np.array([19], dtype=dtype)))
    check_rejected_limit(array("f", [19]))
    check_rejected_limit(object())
    for limit in (array("d", [19]), memoryview(np.array([19.0]))):
        assert (
            run(limits=jerk.JerkConstraint(2.0, 3.0, limit)).duration
            == run(limits=jerk.JerkConstraint(2.0, 3.0, [19.0])).duration
        )


def check_rejected_inputs(make):
    from chronopath import _native

    for container in CONTAINERS:
        check_rejected_limit(container([make(19.0)]))
    for options in (
        dict(fraction=make(0.37)),
        dict(limits=jerk.JerkConstraint([make(2.0)], 3.0, 20.0)),
        dict(limits=jerk.JerkConstraint(2.0, (make(3.0),), 20.0)),
        dict(limits=jerk.JerkConstraint(2.0, 3.0, [make(20.0)])),
        dict(boundary=(make(0.0), 0, 0, 0)),
    ):
        before = _native.jerk_counts()
        with pytest.raises(ValueError, match="model D"):
            run(**options)
        assert _native.jerk_counts() == before


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_numpy_inputs(dtype):
    check_rejected_inputs(dtype)
    check_rejected_inputs(lambda x: np.asarray(x, dtype=dtype))
    check_rejected_inputs(lambda x: np.asarray(dtype(x), dtype=object))
    with pytest.raises(ValueError, match="model D"):
        retime_jerk(LINE, LIMITS, gridpoints=GRID.astype(dtype), model="D")


if find_spec("torch"):

    def test_torch_container_grad():
        import torch

        path = PiecewisePolynomial(
            torch.tensor([0.0, 1.0], dtype=torch.float64),
            torch.tensor([[1.0], [0.0]], dtype=torch.float64, requires_grad=True),
        )
        x = torch.tensor(19.0, dtype=torch.float64, requires_grad=True)

        def grad(container):
            limits = jerk.JerkConstraint(2.0, 3.0, container([x]))
            return torch.autograd.grad(run(path, limits).duration, x)[0].item()

        expected = grad(list)
        assert_allclose(expected, -0.007937350841, rtol=1e-9)
        for container in CONTAINERS:
            assert grad(container) == expected

    def test_torch_inputs():
        import torch

        check_rejected_inputs(lambda x: torch.tensor(x, dtype=torch.float16))
        check_rejected_inputs(lambda x: torch.tensor(x, dtype=torch.float32))
        if torch.cuda.is_available():
            check_rejected_inputs(
                lambda x: torch.tensor(x, device="cuda", dtype=torch.float64)
            )
        if torch.backends.mps.is_available():
            check_rejected_inputs(
                lambda x: torch.tensor(x, device="mps", dtype=torch.float32)
            )
        with pytest.raises(ValueError, match="model D requires fixed fraction"):
            run(fraction=torch.tensor(0.37, dtype=torch.float64, requires_grad=True))
        with pytest.raises(ValueError, match="model D requires fixed gridpoints"):
            retime_jerk(
                LINE,
                LIMITS,
                gridpoints=torch.tensor(GRID, requires_grad=True),
                model="D",
            )
        with pytest.raises(ValueError, match="model D requires fixed knots"):
            run(curve(torch.tensor(CONTROLS), torch.tensor(KNOTS, requires_grad=True)))
        with pytest.raises(ValueError, match="model D requires fixed weights"):
            run(
                DynamicNurbsPath(
                    torch.tensor(KNOTS),
                    3,
                    torch.tensor(CONTROLS),
                    torch.ones(4, dtype=torch.float64, requires_grad=True),
                )
            )

    @pytest.mark.parametrize("model", ["A", "B", "C->B", "D"])
    def test_torch_dual_reverse(model):
        from chronopath import _native
        import torch

        check_dual_reverse(model, "cpu")
        if (
            model != "D"
            and hasattr(_native, "jerk_cuda_launch")
            and torch.cuda.is_available()
        ):
            check_dual_reverse(model, "cuda")

    def check_dual_reverse(model, device):
        import torch
        from torch.autograd import forward_ad as ad

        def duration(z):
            if model == "D":
                return run(limits=jerk.JerkConstraint(2.0, 3.0, [z])).duration
            p = torch.cat(
                (
                    z.new_tensor([2.0, 3.0]),
                    z[None],
                    z.new_tensor([0.1, 0.1]),
                    z.new_ones(13),
                    z.new_zeros(26),
                )
            )
            spec = jerk.Spec(GRID, 1, model=model, backend=device)
            return jerk.solve(spec, p).duration

        x = torch.tensor(20.0, dtype=torch.float64, device=device, requires_grad=True)
        one = torch.ones_like(x)
        with ad.dual_level():
            z = ad.make_dual(x, one)
            y = duration(z)
            push = ad.unpack_dual(y).tangent
            for loss in (y, z * y, y * (z**2).sum()):
                with pytest.raises(NotImplementedError, match="first-order"):
                    torch.autograd.grad(loss, z, retain_graph=True)
            with pytest.raises(NotImplementedError, match="first-order"):
                torch.autograd.grad(duration(x), x, grad_outputs=ad.make_dual(one, one))
        h = 1e-4
        fd = (duration(x + h) - duration(x - h)).detach() / (2 * h)
        reverse = torch.autograd.grad(y, x, retain_graph=True)[0]
        with ad.dual_level():
            assert ad.unpack_dual(y).tangent is None
            with pytest.raises(NotImplementedError, match="first-order"):
                torch.autograd.grad(
                    y, x, grad_outputs=ad.make_dual(one, one), retain_graph=True
                )
            reentered = torch.autograd.grad(y, x)[0]
        for actual in (
            push.detach(),
            reverse,
            reentered,
            torch.autograd.grad(duration(x), x)[0],
        ):
            torch.testing.assert_close(actual, fd, rtol=2e-5, atol=2e-7)

    def test_torch_curve_dual_reverse():
        import torch
        from torch.autograd import forward_ad as ad

        t = torch.tensor(CONTROLS, requires_grad=True)
        with ad.dual_level():
            d1 = ad.make_dual(t, torch.ones_like(t))
            r = run(curve(d1, torch.tensor(KNOTS)))
            with pytest.raises(NotImplementedError, match="first-order"):
                torch.autograd.grad(r.duration * (d1**2).sum(), d1)


if find_spec("jax"):

    def test_jax_container_grad():
        import jax

        def duration(x, container):
            return run(limits=jerk.JerkConstraint(2.0, 3.0, container([x]))).duration

        with jax.enable_x64(), jax.default_device(jax.devices("cpu")[0]):
            grad = jax.grad(duration)
            expected = grad(19.0, list)
            assert_allclose(expected, -0.007937350841, rtol=1e-9)
            for container in CONTAINERS:
                assert grad(19.0, container) == expected

    def test_jax_inputs():
        import jax
        import jax.numpy as jnp

        with jax.enable_x64(), jax.default_device(jax.devices("cpu")[0]):
            check_rejected_inputs(lambda x: jnp.asarray(x, jnp.float16))
            check_rejected_inputs(lambda x: jnp.asarray(x, jnp.float32))
            with pytest.raises(ValueError, match="model D requires fixed fraction"):
                jax.grad(lambda x: run(fraction=x).duration)(0.37)
            with pytest.raises(ValueError, match="model D requires fixed gridpoints"):
                jax.grad(
                    lambda x: retime_jerk(
                        LINE, LIMITS, gridpoints=x, model="D"
                    ).duration
                )(jnp.asarray(GRID))
        if jax.devices()[0].platform == "gpu":
            with jax.enable_x64(), jax.default_device(jax.devices()[0]):
                check_rejected_inputs(jnp.asarray)

    @pytest.mark.parametrize("spline", [False, True])
    def test_jax_fixed_breaks(spline):
        import jax
        import jax.numpy as jnp

        def duration(b, limit):
            if spline:
                k = jnp.concatenate((jnp.zeros(4), b[None], jnp.ones(4)))
                path = curve(jnp.linspace(0.0, 1.0, 5)[:, None], k)
            else:
                path = PiecewisePolynomial(
                    jnp.array([0.0, b, 1.0]), jnp.array([[1.0, 1.0], [0.0, b]])
                )
            return run(path, jerk.JerkConstraint(2.0, 3.0, limit)).duration

        with jax.enable_x64(), jax.default_device(jax.devices("cpu")[0]):
            b = jnp.asarray(0.4)
            with pytest.raises(ValueError, match="model D requires fixed knots/breaks"):
                jax.grad(duration)(b, 20.0)
            for tangent in (1.0, jnp.nan):
                with pytest.raises(
                    ValueError, match="model D requires fixed knots/breaks"
                ):
                    jax.jvp(lambda x: duration(x, 20.0), (b,), (jnp.asarray(tangent),))
            grad = jax.jit(jax.grad(duration, argnums=1))(b, 20.0)
            h = 1e-4
            fd = (duration(b, 20.0 + h) - duration(b, 20.0 - h)) / (2 * h)
            assert abs(fd) > 1e-6
            assert_allclose(grad, fd, rtol=2e-5, atol=2e-7)

    def test_jax_ffi_break_tangent():
        import jax
        import jax.numpy as jnp
        from chronopath._jerk_jax import _call

        with jax.enable_x64(), jax.default_device(jax.devices("cpu")[0]):
            spec = jerk.Spec(GRID, 1, model="D", degree=1, dynamic_breaks=2)
            p = jnp.array(
                [2.0, 3.0, 20.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
            )
            _, state, status, _ = _call(p, spec=spec, mode=0)
            assert status == 0
            for value in (1.0, jnp.nan, jnp.inf):
                seed = jnp.zeros_like(p).at[-1].set(value)
                with pytest.raises(
                    (RuntimeError, ValueError),
                    match="continuous breaks are not differentiable",
                ):
                    _call(seed, state, status, spec=spec, mode=1).block_until_ready()
