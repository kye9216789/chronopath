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
    large = 1e20 if dtype == "float32" else 1e160
    batch = [cast(np.stack((x, x, x))) for x in args]
    batch[0] = cast(np.stack((args[0], args[0], args[0] * large)))
    batch[1] = cast(np.stack((args[1], np.zeros(4), args[1])))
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
    np.testing.assert_array_equal(host(result)[1:], 0.0)
    tol = 2e-7 if dtype == "float64" else 2e-4
    np.testing.assert_allclose(
        host(result)[0], reference(robot, nodes, *args), atol=tol, rtol=0
    )
    for g, fd in zip(grads, finite_difference(robot, nodes, args, 1e-5)):
        np.testing.assert_array_equal(host(g)[1:], 0.0)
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

        if device != "mps":
            check_frame_limits(torch, cast, device, dtype)
            check_torque_overflow(torch, cast, dtype)
            check_frame_overflow(torch, cast, device, dtype)
        check_physics(torch, cast, dtype)
        check_gradient(torch, cast, "metal" if device == "mps" else device, dtype)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_jax_graph(dtype):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    with jax.enable_x64():

        def cast(x):
            return jnp.asarray(x, dtype=dtype)

        check_frame_limits(
            jnp, cast, "cuda" if jax.devices()[0].platform == "gpu" else "cpu", dtype
        )
        check_torque_overflow(jnp, cast, dtype)
        check_frame_overflow(
            jnp, cast, "cuda" if jax.devices()[0].platform == "gpu" else "cpu", dtype
        )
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


def pullback(xp, loss, *args):
    if xp.__name__ == "torch":
        args = tuple(x.detach().requires_grad_() for x in args)
        return xp.autograd.grad(loss(*args), args)
    import jax

    return jax.jit(jax.grad(loss, tuple(range(len(args)))))(*args)


def check_frame_limits(xp, cast, backend, dtype):
    robot = model("planar2")
    e = 2.0 ** (-29 if dtype == "float32" else -58)
    angles = np.array([e / 2, e, 2 * e, -e])
    q = cast([[[0, 1], [0.5, a], [1, -1]] for a in angles])
    v = cast(np.broadcast_to([1, -2], q.shape))

    def frame(q, v):
        return rnea.frame_velocity_rows(robot, q, v, "l1", e / 8, p_local=(0.8, 0, 0))

    torque = rnea.torque_rows(robot, q, v, 0 * v, -30, 30)
    spec, p = dynamics.tensor_problem(
        (0.0, 0.5, 1.0), torque, frame(q, v), backend=backend, mu=0.003
    )
    if backend == "cpu" and dtype == "float32":
        p = p.double() if xp.__name__ == "torch" else p.astype(xp.float64)
    y, ok = trajectory.solve_with_status(spec, p)
    assert host(ok).all()
    ratio = 1.6 * np.abs(np.sin(angles / 2)) * np.sqrt(host(y)[:, 1]) / (e / 8)
    assert np.all((ratio > 0.99) & (ratio <= 1.0))
    q, v = cast([[0.5, 0]]), cast([[1, -2]])
    np.testing.assert_array_equal(host(frame(q, v))[0, 0], [0, 0, -1, 2])
    for g in pullback(xp, lambda a, b: frame(a, b).sum(), q, v):
        np.testing.assert_array_equal(host(g), 0)
    axial = rnea.frame_velocity_rows(
        robot, q, v, "l0", 1.0, p_local=robot.joints[0].axis
    )
    np.testing.assert_array_equal(host(axial)[0, 0], [0, 0, -1, 2])
    unbalanced = cast(
        [[1, np.nextafter(np.dtype(dtype).type(-2), np.dtype(dtype).type(0))]]
    )
    row = host(frame(q, unbalanced))[0, 0]
    assert row[1] > 0 and row[3] > 0
    assert np.sqrt(float(row[3]) / row[1]) * 0.8 * np.finfo(dtype).eps <= e / 8
    check_frame_cancellation(xp, cast, backend, dtype)

    def metric(S):
        return host(
            rnea.frame_velocity_rows(
                robot,
                cast([[0, 0]]),
                cast([[0, 1]]),
                "l1",
                2**-28,
                p_local=(1, 0, -1),
                S=S,
            )
        )[0, 0]

    S = np.array([[1.0, 0, -1], [0, 1, 0], [-1, 0, 1]])
    np.testing.assert_array_equal(metric(S), [0, 0, -1, 2])
    S[2, 2] += 2**-52
    row = metric(S)
    assert row[1] / row[3] == 16
    for invalid in (np.diag([1e20, -1, 1]), [[1e20, 0, 0], [0, 1, 2], [0, 2, 1]]):
        with pytest.raises(ValueError, match="positive semidefinite"):
            rnea.frame_velocity_rows(robot, q, v, "l1", 1, kind="angular", S=invalid)


def check_frame_cancellation(xp, cast, backend, dtype):
    from dataclasses import replace
    from chronopath.robot import Joint, Link

    def solve(robot, q, v, limit, **kwargs):
        q, v = cast(q), cast(v)
        frame = robot.links[-1].name
        rows = rnea.frame_velocity_rows(robot, q, v, frame, cast(limit), **kwargs)
        torque = rnea.torque_rows(robot, q, v, v * 0, -100, 100)
        spec, p = dynamics.tensor_problem(
            (0.0, 0.5, 1.0), torque, rows, backend=backend, mu=0.003
        )
        if backend == "cpu" and dtype == "float32":
            p = p.double() if xp.__name__ == "torch" else p.astype(xp.float64)
        y, ok = trajectory.solve_with_status(spec, p)
        assert host(ok).all()
        return np.sqrt(host(y)[..., 1].astype(float)), host(rows)[..., 1, 0, :]

    single = dtype == "float32"
    e = 2.0 ** (-29 if single else -58)
    robot = model("planar2")
    links = robot.links + tuple(
        replace(robot.links[-1], name=f"l{i}") for i in range(2, 5)
    )
    joints = tuple(
        Joint(f"j{i}", links[i].name, links[i + 1].name, "prismatic", axis=axis)
        for i, axis in enumerate(np.eye(3)[[0, 0, 1, 0, 2]])
    )
    slides = RobotModel(links, joints)
    nodes = np.array([[0.0], [0.5], [1.0]])
    v = np.tile([1, e, 1, -1, 0.5], (3, 1))
    for tail in (0.0, e**2 / 256):
        speed, _ = solve(slides, nodes * v, v, e / 8, S=np.diag([1, tail, tail]))
        assert speed * np.sqrt(e**2 + 1.25 * tail) <= e / 8

    def check_cap(robot, q, v, limit, ratio, **kwargs):
        rows = rnea.frame_velocity_rows(
            robot,
            cast(q),
            cast(v),
            robot.links[-1].name,
            cast(limit[:, None]),
            **kwargs,
        )
        row = host(rows)[:, 0].astype(float)
        assert (row[:, 1] > 0).all() and (row[:, 3] > 0).all()
        assert (np.sqrt(row[:, 3] / row[:, 1]) * ratio <= 1).all()

    step = 2.0 ** (-25 if single else -54)
    k = np.arange(-5, 31) + (2048 if single else 1000000)
    v = np.tile([1, step, 1, -1, 0.0], (len(k), 1))
    v[:, 4] = k * step
    direction = [1, 0, 1]
    for divisor in (8, 32) if single else (8192,):
        check_cap(
            slides,
            0.5 * v,
            v,
            k * step / divisor,
            divisor * (k + 1) / k,
            S=np.outer(direction, direction),
        )
    if single:
        delta = np.arange(24576, 25600) * float(np.finfo(dtype).eps)
        v = np.column_stack((np.ones_like(delta), -2 + delta))
        q = np.tile([0.5, 0], (len(delta), 1))
        check_cap(robot, q, v, delta / 1024, 0.8 * 1024, p_local=(0.8, 0, 0))
        a = 2.0**-90
        c = 2.0**-126 * (1 + 2.0**-25)
        for velocity, direction in (
            ([0, 0, 2.0**-59, 0, 1.25 * 2.0**-59], [1, a, -a]),
            ([-(2.0**-26), 0, 2.0**100, 0, 0], [1, c, 0]),
        ):
            row = rnea.frame_velocity_rows(
                slides,
                cast(np.zeros(5)),
                cast(velocity),
                "l4",
                0,
                S=np.outer(direction, direction),
            )
            np.testing.assert_array_equal(host(row)[0], [0, 0, 1, 2])

    v = np.tile([1, 0], (3, 1))
    for limit in (0, 1e-6):
        speed, row = solve(robot, nodes * v, v, limit, S=np.diag([0, 1, 0]))
        np.testing.assert_array_equal(row, [0, 0, -1, 2])
        np.testing.assert_allclose(speed**2, 40.14089, rtol=1e-5)

    metric = np.array([[1.0, 0, -1], [0, 1, 0], [-1, 0, 1]])
    for tail in (0.0, 2.0**-52):
        S = metric + np.diag([0, 0, tail])
        limit = 2.0**-28 if tail else e / 8
        speed, _ = solve(
            robot, np.zeros((3, 2)), [[e, 1]] * 3, limit, p_local=(1, 0, -1), S=S
        )
        assert speed * np.hypot(0.8 * e, np.sqrt(tail) * (1 + 1.8 * e)) <= limit
        h = 16 * e
        v = np.tile([1, h], (3, 1))
        limit = 0.8 * 2.0**-26 if tail else h / 8
        speed, row = solve(
            robot, (nodes - 0.5) * v, v, limit, p_local=(0, 0, -0.8), S=S
        )
        physical = 0.8 * np.hypot(h, np.sqrt(tail))
        assert speed * physical <= limit
        assert row[1] > 0 and np.sqrt(float(row[3]) / row[1]) * physical <= limit * (
            1 + 4 * np.finfo(dtype).eps
        )

    delta = np.arange(65, 257) * float(np.finfo(dtype).eps)
    q = np.tile([0.5, 0], (len(delta), 3, 1))
    v = np.ones_like(q)
    v[..., 1] = -2 + delta[:, None]
    speed, _ = solve(robot, q, v, delta[:, None, None] / 8, p_local=(0.8, 0, 0))
    assert (6.4 * speed <= 1).all()

    tool = Link("tool", 0, np.zeros(3), np.zeros((3, 3)))
    fixed = Joint("fix", "l1", "tool", "fixed")
    extended = RobotModel(robot.links + (tool,), robot.joints + (fixed,))
    v = np.tile([1, -1], (3, 1))
    _, row = solve(extended, nodes * v, v, 1.0, kind="angular")
    np.testing.assert_array_equal(row, [0, 0, -1, 2])
    for offset, rate in ((0.5, -2.6), (0.4, -3)):
        _, row = solve(
            robot,
            [[0.5, 0.1], [0.5, 0], [0.5, -0.1]],
            [[1, rate]] * 3,
            1.0,
            p_local=(offset, 0, 0),
        )
        assert row[1] < 1e-7 * row[3]
    scaled = [[4, 0, -2], [0, 1, 0], [-2, 0, 1]]
    solve(robot, np.zeros((3, 2)), [[0, 1]] * 3, 2.0**-27, p_local=(2, 0, -1), S=scaled)

    serial = model("serial7")
    q = np.array([0.3, -0.5, 0.4, -0.7, 0.2, 0.6, -0.3])
    point = (0.1, 0.2, 0.3)
    J = host(rnea.frame_jacobian(serial, cast(q), serial.links[-1].name, p_local=point))
    null = np.linalg.svd(J[:3])[2][-1]
    for limit in (1.0, 100.0):
        _, row = solve(
            serial, np.tile(q, (3, 1)), np.tile(null, (3, 1)), limit, p_local=point
        )
        assert row[1] < 1e-7 * row[3]

    angle = 2.0 ** (-95 if single else -600)
    rate = 2.0 ** (-120 if single else -1000)
    row = rnea.frame_velocity_rows(
        robot,
        cast([[0.5, angle]]),
        cast([[rate, -2 * rate]]),
        "l1",
        0.0,
        p_local=(0.8, 0, 0),
    )
    np.testing.assert_array_equal(host(row)[0, 0], [0, 0, 1, 2])
    if single:
        t = 2.0**-100
        row = rnea.frame_velocity_rows(
            robot,
            cast([[0, 0]]),
            cast([[0, 2.0**-60]]),
            "l1",
            0.0,
            kind="angular",
            S=[[1, t, 0], [t, t * t, 0], [0, 0, 1]],
        )
        np.testing.assert_array_equal(host(row)[0, 0], [0, 0, 1, 2])


def check_frame_overflow(xp, cast, backend, dtype):
    from chronopath.robot import Joint, Link

    robot = model("planar2")
    q = cast([[0.1, 0.2], [0.4, -0.3], [0.7, 0.1]])
    big = 2e38 if dtype == "float32" else 1e308
    v = cast([[[0.3, -0.2], [0.4, 0.1], [-0.2, 0.3]], [[big, big]] * 3])

    def frame_loss(q, v):
        return rnea.frame_velocity_rows(
            robot,
            xp.broadcast_to(q, v.shape),
            v,
            "l1",
            1.0,
            p_local=(0.8, 0, 0),
            S=np.eye(3),
        ).sum()

    shared, separate = pullback(xp, frame_loss, q, v)
    valid, _ = pullback(xp, frame_loss, q, v[:1])
    assert np.isfinite(host(valid)).all() and host(valid).any()
    np.testing.assert_array_equal(host(shared), host(valid))
    np.testing.assert_array_equal(host(separate)[1], 0)

    nodes = tuple(np.linspace(0, 1, 9))
    grid, knots = cast(nodes), cast(np.repeat([0.0, 1.0], 4))
    large = 1e20 if dtype == "float32" else 1e160
    robot = model("spatial3")
    for kind, axis, metric in (
        ("prismatic", [0, 0, 1], np.eye(3)),
        ("revolute", [0, 1, 0], None),
    ):
        link = Link(kind, 1.5, np.zeros(3), np.eye(3) * 0.05)
        joint = Joint(kind, robot.links[-1].name, kind, kind, axis=np.array(axis))
        robot = RobotModel(robot.links + (link,), robot.joints + (joint,))
        controls, weights, _, _ = inputs(robot)

        def loss(c, w):
            jets = DynamicNurbsPath(knots, 3, c, w).jets(grid, 2)
            torque = rnea.torque_rows(robot, *jets, -50, 50)
            frame = rnea.frame_velocity_rows(
                robot, *jets[:2], kind, 2.0, p_local=(0.3, 0, 0), S=metric
            )
            spec, p = dynamics.tensor_problem(
                nodes, torque, frame, backend=backend, mu=0.003
            )
            if backend == "cpu" and dtype == "float32":
                p = p.double() if xp.__name__ == "torch" else p.astype(xp.float64)
            y, ok = trajectory.solve_with_status(spec, p)
            return xp.where(ok, y[..., -1], 0.0).sum()

        grads = pullback(
            xp,
            loss,
            cast(np.stack([controls, controls * large])),
            cast(np.tile(weights, (2, 1))),
        )
        for grad in grads:
            assert np.isfinite(host(grad)[0]).all() and host(grad)[0].any()
            np.testing.assert_array_equal(host(grad)[1], 0)


def check_torque_overflow(xp, cast, dtype):
    robot = model("planar2")
    q = cast([[0.3, -0.4], [0.5, 0.2], [0.7, -0.1]])
    big = 1e20 if dtype == "float32" else 1e160
    maximum = float(np.finfo(dtype).max)
    v = cast([[[0.5, -0.2], [0.4, 0.3], [-0.2, 0.4]], [[big, big]] * 3, [[1, 1]] * 3])
    lo = cast([-30, -30, -0.7 * maximum])[:, None, None]
    fc = cast([0.1, 0.1, 0.5 * maximum])[:, None, None]

    def rows(q, v, h, lo, fc):
        return rnea.torque_rows(
            robot,
            xp.broadcast_to(q, v.shape),
            v,
            h,
            lo,
            30,
            coulomb=fc,
            reversal="zero",
            stops=cast([0, 0, 0]) != 0,
        )

    args = v, xp.zeros_like(v), lo, fc
    actual = host(rows(q, *args))
    assert np.isfinite(actual).all()
    np.testing.assert_array_equal(
        actual[1:], np.broadcast_to([0, 0, 1, 2], actual[1:].shape)
    )

    def loss(*xs):
        return rows(*xs).sum()

    shared, *separate = pullback(xp, loss, q, *args)
    expected, *valid = pullback(xp, loss, q, *(a[:1] for a in args))
    assert np.any(host(expected) != 0)
    np.testing.assert_allclose(host(shared), host(expected))
    for grad, ref in zip(separate, valid):
        np.testing.assert_allclose(host(grad)[:1], host(ref))
        np.testing.assert_array_equal(host(grad)[1:], 0)


def test_torch_stops_device():
    torch = pytest.importorskip("torch")
    q = torch.zeros((3, 2), device="cuda" if torch.cuda.is_available() else "cpu")
    stops = torch.zeros(3, dtype=torch.bool, device="cpu" if q.is_cuda else "meta")
    with pytest.raises(ValueError, match="expected stops on the same device"):
        rnea.torque_rows(model("planar2"), q, q, q, -30, 30, stops=stops)
