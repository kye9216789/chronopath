from dataclasses import replace
from importlib.util import find_spec

import numpy as np
import pytest

from chronopath import rnea
from chronopath.robot import Joint, Link, RobotModel


POINT = (0.2, 0.1, 0.3)
NAMES = ("root", "base", "arm", "slide", "tool", "side")
ROBOT = RobotModel(
    tuple(Link(name, 0, (0, 0, 0), np.zeros((3, 3))) for name in NAMES),
    (
        Joint("mount", "root", "base", "fixed"),
        Joint(
            "spin",
            "base",
            "arm",
            "revolute",
            (0.1, 0.2, 0),
            axis=(0, 0, 1),
            pivot=(0.2, 0.4, 0),
        ),
        Joint("extend", "arm", "slide", "prismatic", (0.2, 0.6, 0.9)),
        Joint("weld", "slide", "tool", "fixed", (0, 0.3, 0)),
        Joint("sibling", "root", "side", "revolute", axis=(0, 1, 0)),
    ),
)


def host(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def outputs(q, frames=None):
    (R, t), J = rnea.kinematics_and_jacobian(ROBOT, q, frames, p_local=POINT)
    return R, t, J


@pytest.mark.parametrize("frames", ["tool", ["side", "tool", "side"], None])
def test_one_pass(monkeypatch, frames):
    original = rnea._kinematics
    calls = 0

    def count(*args):
        nonlocal calls
        calls += 1
        return original(*args)

    monkeypatch.setattr(rnea, "_kinematics", count)
    outputs(np.zeros(3), frames)
    assert calls == 1


def test_screws():
    q = np.array([np.pi / 2, 0.3, 0.0])
    R, t, J = outputs(q)
    poses, origin = rnea.kinematics_and_jacobian(ROBOT, q)
    for value, expected in zip(poses, (R, t)):
        np.testing.assert_array_equal(value, expected)
    np.testing.assert_allclose(R[4], [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-15)
    np.testing.assert_allclose(
        t,
        [
            [0, 0, 0],
            [0, 0, 0],
            [0.7, 0.4, 0],
            [0.1, 0.9, 0.9],
            [-0.2, 0.9, 0.9],
            [0, 0, 0],
        ],
        atol=1e-15,
    )
    np.testing.assert_array_equal(J[:2], 0)
    np.testing.assert_array_equal(J[2:5, :, 2], 0)
    np.testing.assert_array_equal(J[5, :, :2], 0)
    np.testing.assert_allclose(J[5, :, 2], [0.3, 0, -0.2, 0, 1, 0])
    np.testing.assert_allclose(J[4, :, 1], [0, 1, 0, 0, 0, 0], atol=1e-15)
    np.testing.assert_allclose(J[4, :, 0], [-0.5, -0.6, 0, 0, 0, 1], atol=1e-15)
    np.testing.assert_allclose(origin[4, :, 0], [-0.3, -0.5, 0, 0, 0, 1], atol=1e-15)
    mount = replace(ROBOT.joints[0], translation=(1e18, -1e18, 0))
    far = replace(ROBOT, joints=(mount, *ROBOT.joints[1:]))
    np.testing.assert_array_equal(
        rnea.kinematics_and_jacobian(far, q, p_local=POINT)[1], J
    )


def check_parity(cast, dtype):
    tol = 16 * np.finfo(dtype).eps
    for batch in [(), (4,), (2, 2)]:
        values = np.random.default_rng(124).normal(size=batch + (3,)).astype(dtype)
        if batch:
            values.reshape(-1, 3)[1:3, 0] = np.nan, np.inf
        q = cast(values)
        valid = np.isfinite(values).all(-1)
        separate = {
            name: tuple(
                map(
                    host,
                    (
                        *rnea.forward_kinematics(ROBOT, q, name),
                        rnea.frame_jacobian(ROBOT, q, name, p_local=POINT),
                    ),
                )
            )
            for name in NAMES
        }
        for frames in [
            None,
            "root",
            "tool",
            ["arm"],
            ("tool",),
            ("tool", "base", "tool", "side"),
        ]:
            result = outputs(q, frames)
            for i, x in enumerate(result):
                if hasattr(q, "device"):
                    assert x.device == q.device
                actual = host(x)
                assert actual.dtype == dtype
                if isinstance(frames, str):
                    expected = separate[frames][i]
                else:
                    expected = np.stack(
                        [separate[name][i] for name in frames or NAMES], axis=len(batch)
                    )
                assert actual.shape == expected.shape
                assert np.isnan(actual[~valid]).all()
                assert np.isfinite(actual[valid]).all()
                np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol)
            rotations = host(result[0])[valid].reshape(-1, 3, 3)
            gram = rotations.swapaxes(-1, -2) @ rotations
            np.testing.assert_allclose(
                gram, np.broadcast_to(np.eye(3), gram.shape), atol=tol
            )
            np.testing.assert_allclose(np.linalg.det(rotations), 1, atol=tol)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_numpy(dtype):
    check_parity(np.asarray, dtype)
    q = np.zeros(3, dtype=dtype)
    np.testing.assert_array_equal(
        rnea.jacobian(ROBOT, q, "tool"),
        rnea.kinematics_and_jacobian(ROBOT, q, "tool")[1],
    )
    with pytest.raises(TypeError):
        rnea.rnea(ROBOT, q, q, q)


@pytest.mark.parametrize("frames", ["missing", [], ["tool", 1], b"arm", 1, {"tool"}])
def test_bad_frames(frames):
    with pytest.raises((ValueError, TypeError)):
        outputs(np.zeros(3), frames)


@pytest.mark.parametrize("point", [(1, 2), [[1, 2, 3]], (np.inf, 0, 1), (0, 0, np.nan)])
def test_bad_point(point):
    with pytest.raises(ValueError):
        rnea.kinematics_and_jacobian(ROBOT, np.zeros(3), p_local=point)


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize(
    "point",
    [
        np.array([complex(1, np.inf), 0, 0]),
        np.array([complex(1, np.nan), 0, 0]),
        np.array([complex(1, 2), 0, 0]),
        (True, False, True),
        ("1", "2", "3"),
        np.array([1, 2, 3], dtype=object),
    ],
)
def test_nonreal_point(point):
    for fn in (rnea.kinematics_and_jacobian, rnea.frame_jacobian, rnea.jacobian):
        with pytest.raises(TypeError):
            fn(ROBOT, np.zeros(3), "tool", p_local=point)


@pytest.mark.parametrize(
    "q",
    [
        np.zeros(4),
        np.array(1.0),
        np.ones(3, bool),
        np.ones(3, int),
        np.ones(3, object),
        np.ones(3, np.float16),
    ],
)
def test_bad_q(q):
    for fn in (rnea.forward_kinematics, rnea.jacobian, rnea.kinematics_and_jacobian):
        with pytest.raises((ValueError, TypeError)):
            fn(ROBOT, q, "tool")


def loss(q):
    R, t, J = outputs(q, ("tool", "side"))
    return ((t - 0.5) ** 2).sum() + ((R - 0.1) ** 2).sum() + ((J - 0.2) ** 2).sum()


def centered(q):
    h = 1e-5
    return np.array([(loss(q + d) - loss(q - d)) / (2 * h) for d in h * np.eye(3)])


if find_spec("torch") is not None:
    import torch

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_torch(dtype):
        check_parity(torch.as_tensor, dtype)
        if torch.cuda.is_available():
            check_parity(lambda x: torch.as_tensor(x, device="cuda"), dtype)
            q = torch.zeros((2, 3), device="cuda", dtype=getattr(torch, dtype.__name__))
            outputs(q)
            previous = torch.cuda.get_sync_debug_mode()
            try:
                torch.cuda.set_sync_debug_mode("error")
                outputs(q)
            finally:
                torch.cuda.set_sync_debug_mode(previous)
        if dtype == np.float32 and torch.backends.mps.is_available():
            check_parity(lambda x: torch.as_tensor(x, device="mps"), dtype)

    @pytest.mark.parametrize(
        "device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
    )
    @pytest.mark.parametrize("point", [None, POINT])
    def test_autograd_after_inference(device, point):
        q = torch.tensor([0.2, -0.3, 0.4], device=device, dtype=torch.float64)

        def evaluate():
            (R, t), J = rnea.kinematics_and_jacobian(ROBOT, q, p_local=point)
            return R.sum() + t.sum() + J.sum()

        rnea._torch_constant.cache_clear()
        if point is not None:
            rnea.kinematics_and_jacobian(ROBOT, q)
        with torch.inference_mode():
            evaluate()
        q.requires_grad_()
        evaluate().backward()
        assert torch.isfinite(q.grad).all()
        rnea._torch_constant.cache_clear()
        (expected,) = torch.autograd.grad(evaluate(), q)
        torch.testing.assert_close(q.grad, expected, rtol=0, atol=0)

    def test_gradcheck():
        q = torch.tensor([0.2, -0.3, 0.4], dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(outputs, (q,))
        (grad,) = torch.autograd.grad(loss(q), q)
        np.testing.assert_allclose(host(grad), centered(host(q)), rtol=1e-8, atol=1e-9)


if find_spec("jax") is not None:
    import jax
    import jax.numpy as jnp

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_jax(dtype):
        with jax.enable_x64():
            check_parity(jnp.asarray, dtype)
            q = jnp.zeros((2, 3), dtype=dtype)
            with jax.transfer_guard("disallow"):
                jax.block_until_ready(jax.jit(outputs)(q))

    def test_jax_transforms():
        with jax.enable_x64():
            q = jnp.array([0.2, -0.3, 0.4])
            batch = jnp.stack((q, -q))
            for mapped, direct in zip(
                jax.jit(jax.vmap(outputs))(batch), outputs(batch)
            ):
                np.testing.assert_allclose(mapped, direct, atol=1e-13)
            grad = jax.jit(jax.grad(loss))(q)
            np.testing.assert_allclose(grad, centered(host(q)), rtol=1e-8, atol=1e-9)
            v = jnp.array([0.1, -0.4, 0.3])
            _, tangent = jax.jvp(outputs, (q,), (v,))
            values, pullback = jax.vjp(outputs, q)
            weights = tuple(jnp.cos(x + 0.3) for x in values)
            left = sum(jnp.vdot(w, d) for w, d in zip(weights, tangent))
            np.testing.assert_allclose(
                left, jnp.vdot(v, pullback(weights)[0]), atol=1e-13
            )
