import os
from importlib.util import find_spec

import numpy as np
import pytest

import chronopath as cp
import chronopath.toppra as ta
from chronopath.nurbs import DynamicNurbsPath
from chronopath.robot import RobotModel, example_urdf
from chronopath.toppra import constraint as pc

GRID = np.array([0.0, 0.07, 0.2, 0.5, 0.85, 1.0])
LINE = ta.PiecewisePolynomialPath([0, 1], [[[1.0]], [[0.0]]])
LIMITS = [pc.JointVelocityConstraint([2]), pc.JointAccelerationConstraint([1])]
BACKENDS = ["cpu"] + (["cuda64", "cuda32"] if cp.has_cuda() else [])
FRAMEWORKS = [
    f for f in ("torch", "jax") if os.getenv("CP63_FRAMEWORK", f) == f and find_spec(f)
]


@pytest.mark.parametrize("backend", BACKENDS)
def test_batch_and_auto(backend):
    result = cp.retime(LINE, LIMITS, backend=backend, return_data=True)
    assert result.status == "Ok" and result.data["status"] == "Ok"
    np.testing.assert_array_equal(result.profile.s, np.linspace(0.0, 1.0, 129))
    assert result.trajectory.duration == pytest.approx(2.0, abs=2e-6)
    assert result.diagnostics.K.shape == (129, 2)
    paths = [LINE, ta.PolynomialPath([0, -1])]
    results = cp.retime(
        paths, LIMITS, backend=backend, gridpoints=GRID, v_start=0.2, v_end=0.4
    )
    for path, r in zip(paths, results):
        assert r.status == "Ok"
        ref = cp.retime(path, LIMITS, gridpoints=GRID, v_start=0.2, v_end=0.4)
        np.testing.assert_allclose(r.profile.x, ref.profile.x, atol=2e-6)
        np.testing.assert_allclose(r.profile.u, ref.profile.u, atol=2e-6)
        assert r.profile.T == pytest.approx(ref.profile.T, abs=2e-6)


def test_algorithm_and_failures():
    solver = ta.algorithm.TOPPRA(LIMITS, LINE, GRID)
    np.testing.assert_allclose(
        solver.compute_feasible_sets(), np.tile([0.0, 4.0], (len(GRID), 1))
    )
    np.testing.assert_allclose(
        solver.compute_controllable_sets(0.0, 0.4)[:, 1], 0.16 + 2 * (1 - GRID)
    )
    np.testing.assert_allclose(
        solver.compute_reachable_sets(0.0, 0.2)[:, 1], 0.04 + 2 * GRID
    )
    u, sd, aux, K = solver.compute_parameterization(0.2, 0.4, True)
    assert aux.shape == (5, 0) and K is solver.problem_data.K
    np.testing.assert_allclose(np.diff(sd**2), 2 * np.diff(GRID) * u, atol=1e-14)
    assert isinstance(solver.compute_trajectory(), ta.ParametrizeSpline)
    for start, end in [(0.0, 1.5), (1.5, 0.0)]:
        assert solver.compute_trajectory(start, end) is None
        assert (
            solver.problem_data.return_code
            == ta.ParametrizationReturnCode.FailUncontrollable
        )
        assert solver.problem_data.sd_vec is None
    assert cp.retime(LINE, LIMITS, v_start=-1).status == "InvalidInput"
    assert cp.retime(LINE, LIMITS, gridpoints=[0.0, 1.0]).status == "GreedyStop"
    with pytest.raises(NotImplementedError):
        ta.algorithm.TOPPRA(LIMITS, LINE, solver_wrapper="seidel")
    with pytest.raises(NotImplementedError):
        cp.retime(LINE, LIMITS, backend="metal")


def test_clock_and_spline():
    grid, speeds = [0, 0.5, 1], [0.0, 1.0, 0.0]
    times = np.array([np.nextafter(1.0, 0.0), 1.0, np.nextafter(1.0, 2.0), 2.0])
    const = ta.ParametrizeConstAccel(LINE, grid, speeds)
    np.testing.assert_array_equal(const.evaldd(times)[:, 0], [1.0, -1.0, -1.0, -1.0])
    np.testing.assert_allclose(const.ts_sample(0.5), const.ts_sample(5))
    spline = ta.ParametrizeSpline(LINE, grid, speeds)
    np.testing.assert_allclose(
        spline.evaldd(times)[:, 0], 1.5 - 1.5 * times, atol=2e-15
    )
    np.testing.assert_allclose(spline.evald([0.0, 2.0]), 0.0)
    check = spline.check([0.0, 0.5, 1.0], lambda q, v, a: abs(a) <= 1)
    assert check["path_deviation"].max() > 0.02 and not check["constraints"].all()


@pytest.mark.parametrize(
    "bc",
    [
        "not-a-knot",
        "natural",
        "periodic",
        "clamped",
        ((1, [1.0, 2.0]), (2, [0.0, 0.0])),
    ],
)
def test_geometry(bc):
    scipy = pytest.importorskip("scipy.interpolate")
    q = np.column_stack([GRID, GRID**2])
    q[-1] = q[0]
    path = ta.SplineInterpolator(GRID, q, bc)
    queries = np.linspace(0, 1, 25)
    restored = path.deserialize(path.serialize())
    assert isinstance(path, ta.AbstractGeometricPath) and path.dof == 2
    for k in range(3):
        np.testing.assert_allclose(
            restored(queries, k),
            scipy.CubicSpline(GRID, q, bc_type=bc)(queries, k),
            atol=1e-12,
        )
    np.testing.assert_allclose(ta.SimplePath(GRID, GRID).evald([0, 1]), 0.0, atol=1e-14)
    np.testing.assert_allclose(ta.UnivariateSpline(GRID, GRID).evald(GRID), 1.0)
    np.testing.assert_allclose(ta.PolynomialPath([1, 0, 2], 2, 3)(2.5), 13.5)


@pytest.mark.parametrize("scheme", list(pc.DiscretizationType))
def test_canonical_constraints(scheme):
    F = np.array([[1.0], [-1.0]])
    rows = pc.LinearConstraint(
        [1.0], [0.0], [0.25], F, [1.25, 0.75], [-2.0, 2.0], [0.0, 4.0], scheme
    )
    second = pc.SecondOrderConstraint(
        lambda q, v, a: a,
        lambda q: F,
        lambda q: [1.25, 0.75],
        1,
        lambda path, s: np.array([0.25]),
        scheme,
    )
    for constraint in (rows, second):
        result = cp.retime(LINE, [constraint], gridpoints=GRID)
        assert result.status == "Ok"
        np.testing.assert_allclose(result.profile.x, 2 * np.minimum(GRID, 1 - GRID))


@pytest.mark.parametrize("model", ["planar2", "serial7"])
def test_torque(model):
    robot = RobotModel.from_urdf_string(example_urdf(model))
    path = ta.PolynomialPath([[0.0, 1.0]] * robot.dof)
    torque = pc.JointTorqueConstraint(robot, [1000.0] * robot.dof)
    result = cp.retime(
        path,
        [torque, pc.JointAccelerationConstraint([1.0] * robot.dof)],
        gridpoints=GRID,
    )
    assert result.status == "Ok"
    assert result.profile.T == pytest.approx(2.0)


def test_nurbs_and_smooth():
    path = DynamicNurbsPath(np.array([0.0, 0.0, 1.0, 1.0]), 1, np.array([[0.0], [1.0]]))
    exact = cp.retime(path, LIMITS, gridpoints=GRID)
    smooth = cp.retime(path, LIMITS, gridpoints=GRID, mu=0.01)
    assert smooth.status == "Ok" and smooth.profile.T > exact.profile.T
    np.testing.assert_allclose(smooth.trajectory.eval(smooth.profile.T), [1.0])


@pytest.mark.parametrize("framework", FRAMEWORKS)
@pytest.mark.parametrize(
    "dtype", ["float64", "float32"] if cp.has_cuda() else ["float64"]
)
def test_gradient(framework, dtype):
    backend = "cuda" if cp.has_cuda() else "cpu"
    if framework == "torch":
        import torch as xp

        def array(x):
            return xp.tensor(x, dtype=getattr(xp, dtype), device=backend)
    else:
        import jax
        import jax.numpy as xp

        jax.config.update("jax_enable_x64", True)

        def array(x):
            return xp.asarray(x, dtype=dtype)

    def loss(scale):
        path = ta.PiecewisePolynomialPath(
            array([0.0, 1.0]), array([[[1.0]], [[0.0]]]) * scale
        )
        r = cp.retime(path, LIMITS, gridpoints=GRID, mu=0.01, backend=backend)
        assert r.status in ("Ok", "Traced"), r.diagnostics
        return r.profile.T + r.trajectory(0.37)[0]

    if framework == "torch":
        scale = array(1.0).requires_grad_()
        gradient = float(xp.autograd.grad(loss(scale), scale)[0])
    else:
        gradient = float(jax.grad(loss)(array(1.0)))
    step = 0.005 if dtype == "float32" else 1e-5
    fd = float((loss(array(1 + step)) - loss(array(1 - step))) / (2 * step))
    assert gradient == pytest.approx(fd, abs=0.002 if dtype == "float32" else 2e-6)


def test_one_sided_barrier_and_invalid_endpoint():
    rows = pc.LinearConstraint([1.0], [0.0], [0.0], [[1.0], [-1.0]], [1.0, 1.0])
    smooth = cp.retime(LINE, [rows], gridpoints=GRID, mu=0.01)
    assert smooth.status == "Ok" and np.max(abs(smooth.profile.u)) < 1.0
    assert (
        cp.retime(LINE, LIMITS, gridpoints=GRID, v_start=1e-300).status
        == "InvalidInput"
    )
    malformed = pc.LinearConstraint([1.0], [0.0], [0.0], [[1.0]], [np.nan])
    assert cp.retime(LINE, [malformed], gridpoints=GRID).status == "InvalidInput"


def test_canonical_interpolation_restricts_right_endpoint():
    nodes = np.array([0.0, 0.5, 1.0])
    bounds = np.array([[2.0, 2.0], [0.5, 2.0], [2.0, 2.0]])

    def solve(scheme):
        row = pc.LinearConstraint(
            [1.0], [0.0], [0.0], [[1.0], [-1.0]], bounds, discretization_scheme=scheme
        )
        return cp.retime(LINE, [row], gridpoints=nodes)

    assert solve(0).profile.x[1] == 2.0
    assert solve(1).profile.x[1] == 0.5


def test_terminal_projection_and_bias():
    row = pc.SecondOrderConstraint(
        lambda q, v, a: (1.0, 0.0, 0.0),
        lambda q: np.array([[1.0], [-1.0]]),
        lambda q: [1.0, 1.0],
        1,
        lambda path, s: 0.25,
        coefficients=True,
    )
    result = cp.retime(LINE, [row], gridpoints=[0.0, 0.5, 1.0])
    assert result.profile.x[1] == 0.75
    capped = pc.LinearConstraint(
        [1.0, -1.0], [1.0, 1.0], [0.0, 0.0], np.eye(2), [1.0, 1.0]
    )
    data = ta.algorithm.TOPPRA([capped], LINE, GRID).compute_feasible_sets()
    np.testing.assert_allclose(data[:, 1], 1.0)


def test_spline_nonzero_endpoints():
    path = ta.PolynomialPath([[0.0, 1.0], [1.0, 0.0, 2.0]])
    spline = ta.ParametrizeSpline(path, GRID, np.linspace(0.2, 0.4, len(GRID)))
    np.testing.assert_allclose(spline.evald(0.0), [0.2, 0.0], atol=1e-13)
    np.testing.assert_allclose(spline.evald(spline.duration), [0.4, 1.6], atol=1e-13)
    np.testing.assert_allclose(spline(spline.times), path(GRID), atol=1e-13)
    for t in spline.times[1:-1]:
        np.testing.assert_allclose(
            spline.evaldd(np.nextafter(t, 0.0)), spline.evaldd(t), atol=1e-12
        )


def test_fp32_nurbs_host_profile():
    path = DynamicNurbsPath(
        np.array([0.0, 0.0, 1.0, 1.0], np.float32),
        1,
        np.array([[0.0], [1.0]], np.float32),
    )
    result = cp.retime(path, LIMITS, gridpoints=GRID)
    np.testing.assert_allclose(result.trajectory(0.5), [0.125], atol=1e-14)


def test_discretized_speed_sign_and_infeasibility():
    reverse = ta.PolynomialPath([0.0, -1.0])
    bounds = [pc.JointVelocityConstraint([[-0.5, 2.0]]), LIMITS[1]]
    result = cp.retime(reverse, bounds, gridpoints=GRID)
    np.testing.assert_allclose(result.diagnostics.X[:, 1], 0.25)
    batch = cp.retime([LINE, reverse], bounds, gridpoints=GRID, v_start=0.6)
    assert batch[0].status == "Ok"
    assert batch[1].status == "Infeasible" and batch[1].trajectory is None


@pytest.mark.parametrize("backend", BACKENDS)
def test_smooth_terminal_collocation(backend):
    grid = np.linspace(0, 1, 5)
    acceleration = pc.JointAccelerationConstraint([2.0], 0)
    path = ta.PolynomialPath([0, 1] + [0] * 6 + [-0.125])
    cap = pc.LinearConstraint([0], [1], [0], [[1]], [4, 4, 4, 4, 0.25])
    for curve, constraints in ((path, [acceleration]), (LINE, [acceleration, cap])):
        result = cp.retime(
            curve, constraints, gridpoints=grid, mu=0.01, v_end=1, backend=backend
        )
        assert result.status == "Infeasible" and result.trajectory is None


def test_shared_free_terminal_acceleration():
    def solve(lower):
        bounds = np.tile([-2.0, 2.0], (len(GRID), 1))
        bounds[-1] = [lower, 4.0]
        return cp.retime(
            LINE,
            [
                pc.JointAccelerationConstraint([1.0], 0),
                pc.LinearConstraint(ubound=bounds),
            ],
            gridpoints=GRID,
            mu=0.01,
        )

    assert solve(1.01).status == "Infeasible"
    feasible = solve(1.0)
    assert feasible.status == "Ok" and feasible.profile.u[-1] < 0


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("degree", [1, 3])
def test_nurbs_grid_probes(dtype, degree):
    path = DynamicNurbsPath(
        np.repeat(np.array([0, 1], dtype), degree + 1),
        degree,
        np.array([0, 1] if degree == 1 else [0, 0.2, 0.7, 1], dtype)[:, None],
    )
    assert len(ta.propose_gridpoints(path)) >= 100
    for grid in (None, GRID):
        assert ta.algorithm.TOPPRA(LIMITS, path, grid).compute_trajectory() is not None
        for mu in (0, 0.01):
            result = cp.retime(path, LIMITS, gridpoints=grid, mu=mu)
            assert result.status == "Ok", result.diagnostics
            np.testing.assert_allclose(result.trajectory(result.profile.T), [1.0])


@pytest.mark.parametrize("mode", ["const_accel", "spline"])
def test_order_path(mode):
    class OrderPath:
        path_interval = (0, 1)

        def __call__(self, s, order):
            return (np.asarray(s) if order == 0 else np.full_like(s, 2 - order))[
                ..., None
            ]

    grid = np.linspace(0, 1, 5)
    path = OrderPath()
    expected = cp.retime(LINE, LIMITS, gridpoints=grid, parametrizer=mode).trajectory
    for curve in (
        cp.retime(path, LIMITS, gridpoints=grid, parametrizer=mode).trajectory,
        ta.algorithm.TOPPRA(LIMITS, path, grid, parametrizer=mode).compute_trajectory(),
    ):
        assert curve.dof == 1
        for t in (0.25, np.array([0, 0.25, 1.0, 2.0])):
            for order in range(3):
                np.testing.assert_allclose(curve(t, order), expected(t, order))
            if mode == "spline":
                np.testing.assert_allclose(
                    curve.check(t)["path_deviation"],
                    expected.check(t)["path_deviation"],
                )


def test_interpolation_export():
    path = ta.PolynomialPath([0, 1, 0, 0.5])
    for constraint in (
        pc.JointAccelerationConstraint([2.0]),
        pc.SecondOrderConstraint(
            lambda q, v, a: a + q,
            lambda q: np.array([[1 + q[0]], [-1.0]]),
            lambda q: np.array([2.0, 3.0 + q[0]]),
            1,
        ),
    ):
        constraint.set_discretization_type(0)
        a, b, c, F, g, *_ = constraint.compute_constraint_params(path, GRID)
        assert a.shape == b.shape == c.shape == (len(GRID), 1)
        constraint.set_discretization_type(1)
        A, B, C, H, h, *_ = constraint.compute_constraint_params(path, GRID)
        assert A.shape == B.shape == C.shape == (len(GRID), 2)
        assert H.shape == F.shape[:-2] + (4, 2)
        assert h.shape == g.shape[:-1] + (4,)
        for i in range(len(GRID)):
            j = min(i + 1, len(GRID) - 1)
            np.testing.assert_allclose(
                A[i], [a[i, 0], a[j, 0] + 2 * (GRID[j] - GRID[i]) * b[j, 0]]
            )
            for actual, raw in ((B, b), (C, c)):
                np.testing.assert_allclose(actual[i], raw[[i, j], 0])
            if F.ndim == 3:
                np.testing.assert_allclose(
                    H[i], [[F[i, 0, 0], 0], [-1, 0], [0, F[j, 0, 0]], [0, -1]]
                )
                np.testing.assert_allclose(h[i], np.r_[g[i], g[j]])
            else:
                np.testing.assert_allclose(H, np.kron(np.eye(2), F))
                np.testing.assert_allclose(h, np.tile(g, 2))


def test_phase_and_fixed_endpoints():
    for start, end, extra in [
        (1.5, 0, []),
        (0, 1.5, []),
        (0, 0, [pc.LinearConstraint(xbound=[1, 4])]),
    ]:
        result = cp.retime(
            LINE,
            LIMITS + extra,
            gridpoints=np.linspace(0, 1, 11),
            v_start=start,
            v_end=end,
            mu=0.01,
        )
        assert result.status == "Infeasible" and result.trajectory is None
    for row in (
        pc.LinearConstraint([1], [0], [0], [[1], [-1]], [1, 1]),
        pc.SecondOrderConstraint(
            lambda q, v, a: a, lambda q: np.array([[1], [-1]]), lambda q: [1, 1], 1
        ),
    ):
        result = cp.retime(
            LINE, [row], gridpoints=GRID, v_start=0.2, v_end=0.4, mu=0.01
        )
        assert result.status == "Ok", result.diagnostics
        np.testing.assert_allclose(result.profile.sd[[0, -1]], [0.2, 0.4])
        assert np.max(abs(result.profile.u)) < 1


def test_empty_and_underflow_intervals():
    limit = pc.JointVelocityConstraint([[0.5, 2]])
    reverse = ta.PolynomialPath([0, -1])
    bounds = limit.compute_constraint_params(reverse, GRID)[-1]
    assert np.isposinf(bounds[:, 0]).all() and np.isneginf(bounds[:, 1]).all()
    solver = ta.algorithm.TOPPRA(LIMITS, LINE, GRID)
    with pytest.raises(ValueError, match="underflow"):
        solver.compute_reachable_sets(1e-300, 1)
    with pytest.raises(ValueError, match="underflow"):
        solver.compute_controllable_sets(0, 1e-300)


@pytest.mark.parametrize("mode", ["const_accel", "spline"])
@pytest.mark.parametrize("dtype", [np.float32, np.int64])
@pytest.mark.parametrize("components", [None, 1, 2])
def test_host_order_path_precision(mode, dtype, components):
    class Line:
        path_interval = (0, 1)

        def __init__(self, output):
            self.output = output

        def __call__(self, s, order):
            s = np.asarray(s, dtype=dtype)
            value = s if order == 0 else np.full_like(s, 2 - order)
            if components:
                value = np.repeat(value[..., None], components, axis=-1)
            return value.astype(self.output)

    dof = components or 1
    limits = [
        pc.JointVelocityConstraint([2] * dof),
        pc.JointAccelerationConstraint([1] * dof),
    ]
    grid = np.linspace(0, 1, 11)
    expected = cp.retime(
        Line(float), limits, gridpoints=grid, parametrizer=mode
    ).trajectory
    path = Line(dtype)
    for curve in (
        cp.retime(path, limits, gridpoints=grid, parametrizer=mode).trajectory,
        ta.algorithm.TOPPRA(limits, path, grid, parametrizer=mode).compute_trajectory(),
    ):
        assert curve.dof == dof
        for t in (0.25, np.array([0.0, 0.25, 1.0])):
            for order in range(3):
                np.testing.assert_allclose(curve(t, order), expected(t, order))
            if mode == "spline":
                np.testing.assert_allclose(
                    curve.check(t)["path_deviation"],
                    expected.check(t)["path_deviation"],
                )
        assert curve.waypoints[1].dtype == np.float64
        np.testing.assert_array_equal(curve.waypoints[1], expected.waypoints[1])


def test_scalar_path_coefficient():
    class Line:
        path_interval = (0, 1)
        c = 1.0

        def __call__(self, s, order=0):
            s = np.asarray(s)
            return self.c * (s if order == 0 else np.full_like(s, 2 - order))[..., None]

    path = Line()
    np.testing.assert_array_equal(
        ta.propose_gridpoints(path), ta.propose_gridpoints(LINE)
    )
    for grid in (None, np.linspace(0, 1, 5)):
        result = cp.retime(path, LIMITS, gridpoints=grid)
        assert result.status == "Ok"
        curve = ta.algorithm.TOPPRA(LIMITS, path, grid).compute_trajectory()
        np.testing.assert_allclose([result.profile.T, curve.duration], 2.0)


@pytest.mark.parametrize("end", [0.4, 0.0])
def test_forward_enclosure_from_fixed_start(end):
    reversal = ta.PiecewisePolynomialPath([0, 1], [[[-1.0]], [[1.0]], [[0.0]]])
    linear = pc.LinearConstraint([1], [0], [0], [[1]], [1])
    acceleration = pc.SecondOrderConstraint(
        lambda q, v, a: a, lambda q: np.array([[1.0]]), lambda q: [1.0], 1
    )
    for path, row, n in (
        (LINE, linear, 5),
        (LINE, acceleration, 5),
        (reversal, acceleration, 9),
    ):
        grid = np.linspace(0, 1, n)
        result = cp.retime(
            path, [row], gridpoints=grid, v_start=0.2, v_end=end, mu=0.01
        )
        assert result.status == "Ok", result.diagnostics
        np.testing.assert_allclose(result.profile.sd[[0, -1]], [0.2, end])
        u, x = result.profile.u, result.profile.x
        qdd = path(grid[:-1], 1)[:, 0] * u + path(grid[:-1], 2)[:, 0] * x[:-1]
        assert np.max(qdd) <= 1.0


def test_bidirectional_enclosure_uses_tighter_node_caps():
    from chronopath.retime import _enclose_sides

    grid = np.linspace(0, 1, 5)
    body = np.tile([[1.0, 0, -np.inf, 1], [-1.0, 0, -np.inf, 1]], (4, 1))
    topology = [(i, False) for i in range(4) for _ in range(2)]
    _enclose_sides(grid, topology, body, ["fixed"] + ["free"] * 3 + ["fixed"], 0.2, 0.4)
    np.testing.assert_allclose(
        body[:, 2], [-1.08, -2.16, -2.16, -4.16, -4.16, -2.64, -2.64, -1.32]
    )


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_tensor_terminal_and_traced_grid(framework):
    backend = "cuda" if cp.has_cuda() else "cpu"
    if framework == "torch":
        import torch as xp

        def array(value):
            return xp.tensor(value, device=backend, dtype=xp.float64)
    else:
        import jax
        import jax.numpy as xp

        jax.config.update("jax_enable_x64", True)

        def array(value):
            return xp.asarray(value, dtype=xp.float64)

    def terminal(scale):
        coeff = array([-0.125] + [0.0] * 6 + [1.0, 0.0]).reshape(9, 1, 1)
        path = ta.PiecewisePolynomialPath(array([0.0, 1.0]), coeff * scale)
        return cp.retime(
            path,
            [pc.JointAccelerationConstraint([2.0], 0)],
            gridpoints=np.linspace(0, 1, 5),
            v_end=1.0,
            mu=0.01,
            backend=backend,
        )

    result = terminal(array(1.0))
    assert result.status == "Infeasible" and result.trajectory is None
    if framework != "jax":
        return

    def terminal_loss(scale):
        result = terminal(scale)
        return result.profile.T, result.diagnostics.converged

    gradient, valid = jax.jit(jax.grad(terminal_loss, has_aux=True))(1.0)
    assert not valid and gradient == 0

    for nurbs in (False, True):
        nodes = [0.0, 0.0, 1.0, 1.0] if nurbs else [0.0, 1.0]
        knots = array(nodes)
        for inside in (False, True):

            def loss(scale, span):
                x = array(nodes) * span if inside else knots
                if nurbs:
                    path = DynamicNurbsPath(x, 1, array([[0.0], [1.0]]) * scale)
                else:
                    path = ta.PiecewisePolynomialPath(
                        x, array([[[1.0]], [[0.0]]]) * scale
                    )
                result = cp.retime(
                    path,
                    LIMITS,
                    gridpoints=GRID,
                    mu=0.02,
                    backend=backend,
                    parametrizer="spline" if inside else "const_accel",
                )
                assert result.status in ("Traced", "Ok")
                return result.profile.T + result.trajectory(0.25)[
                    0
                ], result.diagnostics.converged

            differentiate = jax.jit(jax.grad(loss, has_aux=True))
            gradient, valid = differentiate(1.0, 1.0)
            h = 1e-5
            fd = (loss(1.0 + h, 1.0)[0] - loss(1.0 - h, 1.0)[0]) / (2 * h)
            assert valid and float(gradient) == pytest.approx(float(fd), abs=2e-6)
            if inside:
                for span in (0.9, 1.1):
                    gradient, valid = differentiate(1.0, span)
                    assert not valid and gradient == 0


class CubicPath(ta.AbstractGeometricPath):
    path_interval = (0.0, 1.0)
    dof = 1

    def __init__(self, name, dtype):
        setattr(self, name, np.array([1, 10], dtype=dtype))
        self.dtype = np.float32 if dtype == np.float32 else float

    def __call__(self, s, order=0):
        return np.asarray(
            (s + 10 * s**3, 1 + 30 * s**2, 60 * s)[order], dtype=self.dtype
        )[..., None]


@pytest.mark.parametrize("name", ["c", "ctrlpts"])
def test_integer_grid_metadata(name):
    grid = ta.propose_gridpoints(CubicPath(name, np.int64), max_err_threshold=1e-5)
    expected = ta.propose_gridpoints(CubicPath(name, float), max_err_threshold=1e-5)
    np.testing.assert_array_equal(grid, expected)
    assert np.max(15 * (grid[1:] + grid[:-1]) * np.diff(grid) ** 2) <= 1e-5


@pytest.mark.parametrize("backend", BACKENDS)
def test_custom_path_metadata(backend):
    class ScalarMetadata:
        path_interval = (0.0, 1.0)
        ctrlpts = 1.0
        __call__ = CubicPath.__call__
        dtype = float

    grid = np.linspace(0, 1, 9)
    for path in (
        ScalarMetadata(),
        CubicPath("ctrlpts", np.int64),
        CubicPath("c", np.float32),
    ):
        parametrized = ta.ParametrizeConstAccel(path, grid, np.ones_like(grid))
        assert parametrized.dof == 1
        assert parametrized(grid).dtype == np.float64
        limits = [
            pc.JointVelocityConstraint([40]),
            pc.JointAccelerationConstraint([100]),
        ]
        result = cp.retime(path, limits, gridpoints=grid, backend=backend)
        assert result.status == "Ok"
        for algorithm in (ta.algorithm.TOPPRA, ta.algorithm.TOPPRAsd):
            solver = algorithm(limits, path, grid, backend=backend)
            if algorithm is ta.algorithm.TOPPRAsd:
                solver.set_desired_duration(2 * result.trajectory.duration)
            assert solver.compute_trajectory().dof == 1
