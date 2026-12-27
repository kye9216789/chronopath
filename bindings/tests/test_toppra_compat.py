import chronopath as cp
import chronopath.toppra as ta
import numpy as np
import pytest
from chronopath.cone import solve_cone_barrier, solve_cone_reachability
from chronopath.duration import solve_duration
from chronopath.retime import _stages
from chronopath.toppra import constraint as c
from chronopath.toppra.algorithm import TOPPRA, ReachabilityAlgorithm, TOPPRAsd
from chronopath.toppra.exceptions import BadInputVelocities, SolverNotFound

BACKENDS = ["cpu", "cuda64", "cuda32"] if cp.has_cuda() else ["cpu"]
GRID = np.linspace(0, 1, 9)
PATH = ta.PiecewisePolynomialPath([0, 1], [[[1.0]], [[0.0]]])
VEL = c.JointVelocityConstraint([2.0])
ACC = c.JointAccelerationConstraint([1.0])
AXES = [0.01, 0.02, 0.03]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "target,expected", [(0.5, 2 * (np.sqrt(2) - 1)), (1.1, 1.1), (10.0, 2.0)]
)
def test_desired_duration(backend, target, expected):
    solver = TOPPRAsd([VEL, ACC], PATH, GRID, backend=backend)
    assert isinstance(solver, ReachabilityAlgorithm)
    solver.set_desired_duration(target)
    curve = solver.compute_trajectory(1, 1)
    assert curve.duration == pytest.approx(expected, abs=2e-6)
    u, sd, v, k = solver.compute_parameterization(1, 1, True)
    raw = solve_duration(
        GRID,
        _stages(PATH, [VEL, ACC], GRID),
        target,
        start=(1.0, 1.0),
        end=(1.0, 1.0),
        backend=backend,
        saturate=True,
    )
    np.testing.assert_allclose(u, raw.u)
    np.testing.assert_allclose(sd, np.sqrt(raw.x))
    assert v.shape == (solver.N, 0) and k.shape == (len(GRID), 2)
    assert solver.problem_data.diagnostics.alpha == raw.alpha
    assert solver.problem_data.return_code == ta.ParameterizationReturnCode.Ok
    assert "N=8" in repr(solver.problem_data)


def test_duration_failure_contracts():
    solver = TOPPRAsd([ACC], PATH, GRID)
    with pytest.raises(ValueError):
        solver.compute_trajectory()
    for value in (0, -1, np.nan, np.inf):
        with pytest.raises(ValueError):
            solver.set_desired_duration(value)
    for algo in (TOPPRA, TOPPRAsd):
        for endpoints in ((-1, 0), (0, -1)):
            with pytest.raises(BadInputVelocities):
                algo([ACC], PATH, GRID).compute_parameterization(*endpoints)
    assert cp.retime(PATH, [ACC], v_end=-1).status == "InvalidInput"
    solver = TOPPRAsd([c.RobustLinear(ACC, AXES)], PATH, GRID)
    solver.set_desired_duration(3)
    with pytest.raises(NotImplementedError, match="TOPPRAsd with conic"):
        solver.compute_trajectory()


class Asymmetric(c.ConicConstraint):
    matrix = np.array([[0.05, 0.02, 0.03], [0.01, 0.03, 0.02], [0.25, 0.01, 0.12]])

    def compute_constraint_params(self, path, gridpoints):
        a = np.tile([1.0, -1.0], (len(gridpoints), 1))
        b = np.full_like(a, 0.1)
        rhs = np.ones_like(a)
        rhs[-1, 1] = 0.6
        return a, b, -rhs, np.broadcast_to(self.matrix, (*a.shape, 3, 3)), None, None


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("scheme", [0, 1])
@pytest.mark.parametrize("robust", [True, False])
def test_cone_against_direct_rows(backend, scheme, robust):
    constraint = c.RobustLinear(ACC, AXES, scheme) if robust else Asymmetric()
    constraint.set_discretization_type(scheme)
    solver = TOPPRA([constraint], PATH, GRID, backend=backend)
    rows = []
    for i in range(8):
        for side in ["left", "right"] if scheme or i == 7 else ["left"]:
            for a in (1.0, -1.0):
                rhs = (
                    0.6
                    if not robust and i == 7 and side == "right" and a == -1
                    else 1.0
                )
                matrix = np.diag(AXES) if robust else Asymmetric.matrix.T
                rows.append((i, side, a, 0.0 if robust else 0.1, rhs, matrix))
    ref = solve_cone_reachability(GRID, [], rows, 0.0, 0.0, backend=backend)
    u, sd, _ = solver.compute_parameterization(0, 0)
    np.testing.assert_allclose(sd**2, ref.x, atol=2e-6)
    np.testing.assert_allclose(u, ref.u, atol=2e-6)
    assert solver.compute_trajectory().duration == pytest.approx(ref.seconds, abs=2e-6)
    for values, key, start, end in [
        (solver.compute_feasible_sets(), "feasible", (0, np.inf), (0, np.inf)),
        (solver.compute_controllable_sets(0, 0), "controllable", (0, np.inf), 0.0),
        (solver.compute_reachable_sets(0, 0), "reachable", 0.0, (0, np.inf)),
    ]:
        direct = solve_cone_reachability(GRID, [], rows, start, end, backend=backend)
        np.testing.assert_allclose(values, getattr(direct, key), atol=2e-6)
    barrier = cp.retime(
        PATH, [constraint], gridpoints=GRID, mu=0.001, backend=backend, return_data=True
    )
    direct = solve_cone_barrier(GRID, [], rows, 0.0, 0.0, mu=0.001, backend=backend)
    np.testing.assert_allclose(barrier.profile.x, direct.x, atol=2e-6)
    assert barrier.data.status == "Converged"
    mixed = cp.retime(
        PATH, [VEL, constraint], gridpoints=GRID, mu=0.001, backend=backend
    )
    assert mixed.status == "Ok"


def test_terminal_speed_and_bounds():
    class Terminal(c.ConicConstraint):
        def compute_constraint_params(self, path, gridpoints):
            zeros = np.zeros((len(gridpoints), 1))
            rhs = np.ones_like(zeros)
            rhs[-1] = 0.5
            return (
                zeros,
                zeros + 1,
                -rhs,
                np.zeros((*zeros.shape, 3, 3)),
                [-2, 2],
                [0, 1],
            )

    solver = TOPPRA([Terminal()], PATH, GRID)
    assert solver.compute_feasible_sets()[-1, 1] == 0.5
    assert solver.compute_trajectory(0, 1) is None


def test_robust_projection():
    for bad in ([0, 0], [1, -1, 1], [0, 0, np.nan], [np.inf, 1, 1]):
        with pytest.raises(ValueError):
            c.RobustLinear(ACC, bad)
    with pytest.raises(ValueError):
        c.RobustLinear(Asymmetric(), AXES)
    f = np.arange(1.0, 10.0)[:, None, None]
    base = c.LinearConstraint([1.0], [2.0], [0.5], f, [3.0])
    for scheme in (0, 1):
        a, b, k, p, _, _ = c.RobustLinear(base, AXES, scheme).compute_constraint_params(
            PATH, GRID
        )
        np.testing.assert_allclose(a[:, 0], f[:, 0, 0])
        np.testing.assert_allclose(k[:, 0], 0.5 * f[:, 0, 0] - 3)
        np.testing.assert_array_equal(p[0, 0], np.diag(AXES))
        if scheme:
            np.testing.assert_allclose(a[:-1, 1], 1.5 * f[1:, 0, 0])
            np.testing.assert_allclose(b[:-1, 1], b[1:, 0])


def test_capabilities():
    for name, available in ta.solverwrapper.available_solvers(False):
        assert ta.solverwrapper.check_solver_availability(name) is available
        if available:
            assert TOPPRA([ACC], PATH, GRID, solver_wrapper=name).compute_trajectory()
        else:
            with pytest.raises(SolverNotFound):
                TOPPRA([ACC], PATH, GRID, solver_wrapper=name)

    class Extra(c.Constraint):
        n_extra_vars = 1

    with pytest.raises(NotImplementedError, match="auxiliary variables"):
        TOPPRA([Extra()], PATH, GRID)
    with pytest.raises(NotImplementedError, match="auxiliary variables"):
        cp.retime(PATH, [Extra()], gridpoints=GRID)
    assert not ta.cpp.bindings_loaded()
    if not ta.constants.FOUND_OPENRAVE:
        for f in (
            ta.RaveTrajectoryWrapper,
            ta.utils.inv_dyn,
            ta.utils.compute_jacobian_wrench,
            ta.create_rave_torque_path_constraint,
            ta.retime_active_joints_kinematics,
        ):
            with pytest.raises(ImportError, match="openravepy is required"):
                f(None, None)


def test_smooth_and_deprecated():
    solver = TOPPRA([ACC], PATH, [0, 0.1, 0.3, 0.7, 1])
    u, x, v = ta.smooth_singularities(
        solver, [1, -1, 1, -1], [0, 1, 0, 1, 2], np.ones((4, 1))
    )
    np.testing.assert_allclose(x, np.linspace(0, 2, 5))
    np.testing.assert_allclose(np.diff(x), 2 * np.diff(solver.ss) * u)
    assert v.shape == (4, 1)
    with pytest.warns(DeprecationWarning):
        assert PATH.get_duration() == 1
    path = ta.SplineInterpolator([2], [[1.0, 3.0]])
    np.testing.assert_array_equal(path([2, 2]), [[1, 3], [1, 3]])
    np.testing.assert_array_equal(path(2, 1), [0, 0])
    assert path.duration == 0


def test_nonmonotone_stopped_duration_certifies_interior_without_minimum():
    grid = np.linspace(0, 1, 5)
    coupled = c.LinearConstraint([0.5], [2.0], [0.0], [[1.0]], [1.5], xbound=[0.0, 1.0])
    rows = _stages(PATH, [coupled], grid)
    assert solve_duration(grid, rows, 3.0).status == "UnresolvedPredicate"
    solver = TOPPRAsd([coupled], PATH, grid)
    solver.set_desired_duration(3.0)
    assert solver.compute_trajectory().duration == pytest.approx(3.0)
    result = solver.problem_data.diagnostics
    assert result.t_min is None
    assert np.all(result.x[1:] + result.x[:-1] <= 1.5)


def test_python_planning():
    class Limits:
        def GetActiveDOFMaxVel(self):
            return [2.0]

        def GetActiveDOFMaxAccel(self):
            return [1.0]

    curve = ta.retime_active_joints_kinematics(PATH, Limits(), N=8)
    assert curve.duration == pytest.approx(2.0)
    if not ta.constants.FOUND_OPENRAVE:
        with pytest.raises(ImportError, match="openravepy is required"):
            curve.compute_rave_trajectory()
