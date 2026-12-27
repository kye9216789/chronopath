import numpy as np
import pytest

from chronopath import dynamics, rnea, trajectory
from chronopath.nurbs import DynamicNurbsPath
from chronopath.robot import RobotModel, example_urdf


def model(name):
    return RobotModel.from_urdf_string(example_urdf(name))


def host(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def inputs(robot):
    controls = np.outer([0.0, 0.17, 0.43, 0.6], np.linspace(0.7, 1.2, robot.dof))
    return (
        controls,
        np.array([1.0, 1.1, 0.9, 1.0]),
        np.full(robot.dof, 30.0),
        np.array(0.8),
    )


def objective(robot, nodes, grid, knots, backend, xp):
    def loss(ctrl, weights, tau, speed):
        path = DynamicNurbsPath(knots, 3, ctrl, weights)
        jets = path.jets(grid, 2)
        rows = rnea.torque_rows(robot, *jets, -tau[..., None, :], tau[..., None, :])
        tool = rnea.frame_velocity_rows(
            robot,
            *jets[:2],
            robot.links[-1].name,
            speed[..., None, None],
            p_local=(0.3, 0, 0),
        )
        spec, p = dynamics.tensor_problem(nodes, rows, tool, backend=backend, mu=0.003)
        if backend == "cpu" and p.dtype == xp.float32:
            p = p.double() if xp.__name__ == "torch" else p.astype(xp.float64)
        y, ok = trajectory.solve_with_status(spec, p)
        if y.dtype != grid.dtype:
            y = y.float() if xp.__name__ == "torch" else y.astype(grid.dtype)
        T = xp.where(ok, y[..., -1], 0.0)
        state = trajectory.evaluate(path, grid, y, T[..., None] * 0.37)
        return T + 0.01 * (state.q_dot**2).sum(-1)[..., 0]

    return loss


def reference(robot, nodes, ctrl, weights, tau, speed):
    s = np.array(nodes)
    path = DynamicNurbsPath(np.repeat([0.0, 1.0], 4), 3, ctrl, weights)
    q, v, h = path.jets(s, 2)
    torque = dynamics.torque_rows(robot, q, v, h, -tau, tau)
    first = 0.8 * v[:, 0]
    second = 0.3 * v.sum(-1)
    b = first**2 + second**2 + 2 * first * second * np.cos(q[:, 1])
    zero = np.zeros_like(b)
    frame = np.stack((zero, b, zero, zero + speed**2), -1)
    spec, p = dynamics.torque_problem(
        nodes, np.concatenate((torque, frame[:, None]), 1), mu=0.003
    )
    y = spec.solve(p).require()
    state = trajectory.evaluate(path, s, y, np.array([0.37 * y[-1]]))
    assert state.valid.all() and not state.nonsmooth.any()
    return y[-1] + 0.01 * np.sum(state.q_dot**2)


def finite_difference(robot, nodes, args, step):
    for x in args:
        grad = np.empty_like(x)
        for i in np.ndindex(x.shape):
            old = x[i]
            x[i] = old + step
            plus = reference(robot, nodes, *args)
            x[i] = old - step
            minus = reference(robot, nodes, *args)
            x[i] = old
            grad[i] = (plus - minus) / (2 * step)
        yield grad


def check_gradient(xp, cast, backend, dtype):
    robot = model("planar2")
    nodes = tuple(np.linspace(0, 1, 9))
    loss = objective(
        robot, nodes, cast(nodes), cast(np.repeat([0.0, 1.0], 4)), backend, xp
    )
    args = inputs(robot)
    batch = [cast(np.stack((x, x))) for x in args]
    batch[1] = cast(np.stack((args[1], np.zeros(4))))
    if xp.__name__ == "torch":
        result = loss(*(x.requires_grad_() for x in batch))
        grads = xp.autograd.grad(result.sum(), batch)
    else:
        import jax

        def total(*xs):
            y = loss(*xs)
            return y.sum(), y

        (_, result), grads = jax.jit(jax.value_and_grad(total, range(4), has_aux=True))(
            *batch
        )
    assert host(result)[1] == 0
    tol = 2e-7 if dtype == "float64" else 2e-4
    np.testing.assert_allclose(
        host(result)[0], reference(robot, nodes, *args), atol=tol, rtol=0
    )
    for g, fd in zip(grads, finite_difference(robot, nodes, args, 1e-5)):
        np.testing.assert_array_equal(host(g)[1], 0.0)
        np.testing.assert_allclose(host(g)[0], fd, atol=tol, rtol=0)


def check_physics(xp, cast, dtype):
    tol = 1e-13 if dtype == "float64" else 1e-4
    for name in ("planar2", "spatial3", "serial7", "branched"):
        robot = model(name)
        z = np.random.default_rng(67).uniform(-1, 1, (3, 2, 5, robot.dof))
        z[1, 0, 2] = 0
        t = tuple(map(cast, z))
        expected = (dynamics.rnea(robot, *z), *dynamics.torque_coefficients(robot, *z))
        actual = (rnea.rnea(robot, *t), *rnea.torque_coefficients(robot, *t))
        for value, ref in zip(actual, expected):
            np.testing.assert_allclose(host(value), ref, atol=tol, rtol=0)
        for policy in ("tighten", "zero"):
            kwargs = dict(coulomb=0.2, reversal=policy)
            rows = rnea.torque_rows(robot, *t, -30, 30, **kwargs)
            np.testing.assert_allclose(
                host(rows),
                dynamics.torque_rows(robot, *z, -30, 30, **kwargs),
                atol=tol,
                rtol=0,
            )
    J = rnea.frame_jacobian(robot, t[0], "l2", p_local=(0.1, 0.2, 0.3))
    np.testing.assert_array_equal(host(J)[..., 2:], 0.0)
    metric = np.diag([1.0, 0.0, 2.0, 0.1, 0.2, 0.3])
    rows = rnea.frame_velocity_rows(
        robot, *t[:2], "l2", 2.0, p_local=(0.1, 0.2, 0.3), kind="spatial", S=metric
    )
    speed = (host(J) * z[1, ..., None, :]).sum(-1)
    b = np.einsum("...i,ij,...j->...", speed, metric, speed)
    row = host(rows)[..., 0, :]
    np.testing.assert_allclose(row[..., 1] / row[..., 3], b / 4, atol=tol, rtol=0)
    with pytest.raises(ValueError):
        rnea.frame_velocity_rows(robot, *t[:2], "l2", 2.0, S=-np.eye(3))
    small = 1e-25 if dtype == "float32" else 1e-170
    q = cast(np.zeros((2, 2)))
    v = cast([[small, 0.0], [0.0, 0.0]])
    rows = host(
        rnea.frame_velocity_rows(model("planar2"), q, v, "l0", small, kind="angular")
    )
    assert rows[0, 0, 1] > 0 and rows[0, 0, 1] == rows[0, 0, 3]
    assert rows[1, 0, 1] == 0 and rows[1, 0, 2] < 0


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_torch_graph(dtype):
    import chronopath

    torch = pytest.importorskip("torch")
    devices = ["cpu"]
    if torch.cuda.is_available() and chronopath.has_cuda():
        devices.append("cuda")
    if (
        dtype == "float32"
        and torch.backends.mps.is_available()
        and chronopath.has_metal()
    ):
        devices.append("mps")
    for device in devices:

        def cast(x):
            return torch.tensor(x, dtype=getattr(torch, dtype), device=device)

        check_physics(torch, cast, dtype)
        check_gradient(torch, cast, "metal" if device == "mps" else device, dtype)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_jax_graph(dtype):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    with jax.enable_x64():

        def cast(x):
            return jnp.asarray(x, dtype=dtype)

        check_physics(jnp, cast, dtype)
        check_gradient(
            jnp, cast, "cuda" if jax.devices()[0].platform == "gpu" else "cpu", dtype
        )


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_offset_pivot_and_zero_pullback(backend):
    from dataclasses import replace

    robot = model("planar2")
    robot = replace(
        robot, joints=(replace(robot.joints[0], pivot=(0.2, 0.0, 0.1)), robot.joints[1])
    )
    if backend == "torch":
        xp = pytest.importorskip("torch")
        q = xp.zeros((2, 2), requires_grad=True)
    else:
        jax = pytest.importorskip("jax")
        import jax.numpy as xp

        q = xp.zeros((2, 2), dtype=xp.float32)
    rotation, origin = rnea.forward_kinematics(robot, q, "l1")
    np.testing.assert_allclose(host(origin), [[0.8, 0.0, 0.0]] * 2)
    np.testing.assert_allclose(host(rotation)[0], np.eye(3))
    J = rnea.frame_jacobian(robot, q, "l1")
    np.testing.assert_allclose(host(J)[0, :3, 0], [0.1, 0.0, 0.6])

    def loss(v):
        rows = rnea.frame_velocity_rows(robot, q, v, "l1", 1.0)
        torque = rnea.torque_rows(robot, q, v, q, -30.0, 30.0, coulomb=0.3)
        return rows.sum() + torque[..., 2:].sum()

    if backend == "torch":
        v = q.detach().clone().requires_grad_()
        grad = xp.autograd.grad(loss(v), v)[0]
    else:
        grad = jax.jit(jax.grad(loss))(q)
    np.testing.assert_array_equal(host(grad), 0.0)
