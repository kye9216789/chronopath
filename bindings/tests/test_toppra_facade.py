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
