from functools import lru_cache

import numpy as np
import pytest

from chronopath import dynamics, rnea
from chronopath.robot import RobotModel, example_urdf


def numpy_vjp(robot, states, seed):
    step = 1e-5
    directions = np.eye(3 * robot.dof).reshape(-1, 3, 1, robot.dof)
    delta = step * directions.swapaxes(0, 1)
    plus = dynamics.rnea(robot, *(states[:, None] + delta))
    minus = dynamics.rnea(robot, *(states[:, None] - delta))
    fd = ((plus - minus) * seed).sum(-1) / (2 * step)
    return fd.reshape(3, robot.dof, len(seed)).swapaxes(1, 2)


def check_serial7(robot, evaluate):
    rng = np.random.default_rng(42)
    states = rng.uniform(-1, 1, (3, 3, robot.dof))
    seed = rng.uniform(-1, 1, states.shape[1:])
    tau, grads = evaluate(states, seed)
    np.testing.assert_allclose(
        tau, dynamics.rnea(robot, *states), atol=1e-12, rtol=1e-12
    )
    fd = numpy_vjp(robot, states, seed)
    assert np.max(np.abs(fd[0, :, 0])) > 0.1
    np.testing.assert_allclose(grads, fd, atol=1e-8, rtol=1e-8)

    q, qd, qdd = states
    bias = dynamics.rnea(robot, q, qd, np.zeros_like(qdd))
    unit = dynamics.rnea(robot, *np.broadcast_arrays(q, qd, np.eye(robot.dof)[:, None]))
    mt_seed = ((unit - bias) * seed).sum(-1).T
    np.testing.assert_allclose(grads[2], mt_seed, atol=1e-12, rtol=1e-12)

    for index in (1, [2, 0, 1]):
        value, grad = evaluate(states[:, index], seed[index])
        np.testing.assert_allclose(value, tau[index], atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(grad, grads[:, index], atol=1e-12, rtol=1e-12)

    unchanged = [0, 2]
    changed = states.copy()
    changed[:, 1] *= -1
    value, grad = evaluate(changed, seed)
    np.testing.assert_allclose(value[unchanged], tau[unchanged], atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(
        grad[:, unchanged], grads[:, unchanged], atol=1e-12, rtol=1e-12
    )

    mixed = np.tile(states, (1, 2, 1))
    mixed[0, 3, 0], mixed[1, 4, 1], mixed[2, 5, 2] = np.nan, np.inf, -np.inf
    value, grad = evaluate(mixed, np.tile(seed, (2, 1)), masked=True)
    assert np.isnan(value[3:]).all()
    np.testing.assert_allclose(value[:3], tau, atol=1e-12, rtol=1e-12)
    scale = 2 * (tau * seed).sum()
    np.testing.assert_allclose(grad[:, :3], scale * grads, atol=1e-11, rtol=1e-12)
    np.testing.assert_array_equal(grad[:, 3:], 0)


def torque_loss(xp, tau, seed, masked):
    if masked:
        clean = xp.where(xp.isfinite(tau), tau, 0.0)
        return (clean * seed).sum() ** 2
    return (tau * seed).sum()


@pytest.fixture
def serial7():
    return RobotModel.from_urdf_string(
        example_urdf("serial7"), gravity=(2.3, -1.7, -9.1)
    )


def test_torch_serial7_vjp(serial7, monkeypatch):
    torch = pytest.importorskip("torch")
    cold = lru_cache(**rnea._torch_constant.cache_parameters())(
        rnea._torch_constant.__wrapped__
    )
    monkeypatch.setattr(rnea, "_torch_constant", cold)
    with torch.inference_mode():
        zero = torch.zeros(7, dtype=torch.float64, device="cpu")
        rnea.rnea(serial7, zero, zero, zero)

    def evaluate(states, seed, masked=False):
        args = [torch.from_numpy(x).requires_grad_() for x in states]
        tau = rnea.rnea(serial7, *args)
        loss = torque_loss(torch, tau, torch.from_numpy(seed), masked)
        grads = torch.autograd.grad(loss, args)
        return tau.detach().numpy(), torch.stack(grads).numpy()

    check_serial7(serial7, evaluate)


def test_jax_serial7_vjp(serial7):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    def evaluate(states, seed, masked=False):
        def loss(q, qd, qdd):
            tau = rnea.rnea(serial7, q, qd, qdd)
            return torque_loss(jnp, tau, seed, masked), tau

        (_, tau), grads = jax.value_and_grad(loss, (0, 1, 2), has_aux=True)(*states)
        return np.asarray(tau), np.asarray(grads)

    with jax.enable_x64(), jax.default_device(jax.devices("cpu")[0]):
        check_serial7(serial7, evaluate)
