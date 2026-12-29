from fractions import Fraction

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
UNEVEN = np.array([0, 0.07, 0.2, 0.5, 0.85, 1])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("mode", [ta.ParametrizeConstAccel, ta.ParametrizeSpline])
def test_duration_with_auxiliary_greedy_stop(backend, mode):
    constraint = c.LinearConstraint([0.5], [2], [0], [[1]], [1], xbound=[0, 1])
    solver = TOPPRAsd(
        [constraint],
        ta.PolynomialPath([0, 1]),
        np.linspace(0, 1, 5),
        parametrizer=mode,
        backend=backend,
    )
    solver.set_desired_duration(3)
    curve = solver.compute_trajectory()
    assert isinstance(curve, mode)
    assert curve.duration == pytest.approx(3)
    data = solver.problem_data
    assert data.return_code == ta.ParameterizationReturnCode.Ok
    assert data.controllable_status == "GreedyStop"
    assert data.controllable_unresolved_predicates == 0
    assert data.stopped_profile_status == "Ok"
    _, sd, _, k = solver.compute_parameterization(0, 0, True)
    np.testing.assert_allclose(sd**2, [0, 4 / 9, 0, 4 / 9, 0], rtol=2e-7)
    np.testing.assert_array_equal(k, [[0, 1]] * 4 + [[0, 0]])


@pytest.mark.parametrize("status", ["Ok", "GreedyStop"])
@pytest.mark.parametrize("count", [0, 1])
def test_duration_interval_status(monkeypatch, count, status):
    from chronopath.toppra.algorithm import algorithm

    solver = TOPPRAsd([VEL, ACC], PATH, GRID)
    solver.set_desired_duration(3)
    expected = solver.compute_controllable_sets(0, 0)
    raw = {"status": status, "unresolved_predicates": count, "controllable": expected}
    monkeypatch.setattr(algorithm, "_reach", lambda *args: (raw,))
    assert solver.compute_trajectory().duration == pytest.approx(3)
    data = solver.problem_data
    assert data.return_code == ta.ParameterizationReturnCode.Ok
    assert data.controllable_status == status
    assert data.controllable_unresolved_predicates == count
    np.testing.assert_array_equal(data.K, expected)
    np.testing.assert_array_equal(solver.compute_controllable_sets(0, 0), expected)

    raw["status"] = "UnresolvedPredicate"
    assert solver.compute_trajectory() is None
    assert data.diagnostics.status == "Ok"
    assert data.controllable_status == "UnresolvedPredicate"
    assert data.controllable_unresolved_predicates == count
    assert data.return_code == ta.ParameterizationReturnCode.ErrForwardPassFail
    assert solver.compute_parameterization(0, 0, True) == (None,) * 4
    with pytest.raises(ArithmeticError):
        solver.compute_controllable_sets(0, 0)
    raw["status"] = "Infeasible"
    assert solver.compute_trajectory() is None
    assert data.return_code == ta.ParameterizationReturnCode.FailUncontrollable


@pytest.mark.parametrize("status", ["Ok", "GreedyStop"])
@pytest.mark.parametrize("bad", [None, (0, np.inf), (np.nan, 1), (2, 1), (-1, 0)])
def test_duration_requires_valid_controllable_sets(monkeypatch, bad, status):
    from chronopath.toppra.algorithm import algorithm

    solver = TOPPRAsd([VEL, ACC], PATH, GRID)
    solver.set_desired_duration(3)
    bounds = solver.compute_controllable_sets(0, 0).tolist()
    bounds[1] = bad
    raw = {"status": status, "unresolved_predicates": 1, "controllable": bounds}
    monkeypatch.setattr(algorithm, "_reach", lambda *args: (raw,))
    assert solver.compute_parameterization(0, 0, True) == (None,) * 4
    assert (
        solver.problem_data.return_code
        == ta.ParameterizationReturnCode.ErrForwardPassFail
    )


def _duration_on_ray(fast, target):
    x = fast.copy()
    lo, hi = 0.0, 1.0
    for _ in range(np.finfo(float).nmant + 2):
        alpha = (lo + hi) / 2
        x[1:-1] = alpha * fast[1:-1]
        speeds = np.sqrt(x)
        duration = np.sum(2 * np.diff(UNEVEN) / (speeds[1:] + speeds[:-1]))
        if duration > target:
            lo = alpha
        else:
            hi = alpha
    return x, duration


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("mode", [ta.ParametrizeConstAccel, ta.ParametrizeSpline])
@pytest.mark.parametrize("start,end", [(0, 0), (0.25, 0.0625)])
@pytest.mark.parametrize(
    "cubic,target", [(True, 1), (True, 0.1), (False, 3), (False, 0.1)]
)
def test_nonuniform_duration(backend, mode, start, end, cubic, target):
    path, constraints = PATH, [VEL, ACC]
    if cubic:
        path = ta.PolynomialPath([0, 1, 0, 10])
        constraints = [
            c.JointVelocityConstraint([40]),
            c.JointAccelerationConstraint([100]),
        ]
    solver = TOPPRAsd(constraints, path, UNEVEN, parametrizer=mode, backend=backend)
    solver.set_desired_duration(target)
    curve = solver.compute_trajectory(start, end)
    data = solver.problem_data
    if cubic and backend == "cpu" and not start and target < 1:
        assert data.duration_status == data.diagnostics.status == "UnresolvedPredicate"
        assert data.controllable_status is None
        assert data.return_code == ta.ParameterizationReturnCode.ErrForwardPassFail
        assert curve is None and data.K is None
        return
    assert isinstance(curve, mode)
    assert data.return_code == ta.ParameterizationReturnCode.Ok
    assert data.controllable_status == data.diagnostics.status == "Ok"
    if cubic and backend == "cpu" and not start:
        assert data.duration_status == "UnresolvedPredicate"
        assert data.stopped_profile_status == "Ok"
    u, sd, _, k = solver.compute_parameterization(start, end, True)
    tol = 5e-6 if backend == "cuda32" else 1e-12
    cpu = TOPPRAsd(constraints, path, UNEVEN)
    np.testing.assert_allclose(
        k, cpu.compute_controllable_sets(end, end), atol=tol, rtol=tol
    )
    np.testing.assert_allclose(sd[[0, -1]], [start, end], atol=tol)
    np.testing.assert_allclose(
        u, np.diff(sd**2) / (2 * np.diff(UNEVEN)), atol=tol, rtol=tol
    )
    seconds = np.sum(2 * np.diff(UNEVEN) / (sd[1:] + sd[:-1]))
    assert curve.duration == pytest.approx(seconds, abs=tol)
    assert data.diagnostics.seconds == pytest.approx(seconds, abs=tol)
    if target >= 1:
        assert seconds == pytest.approx(target, abs=tol)
    else:
        assert seconds > target
        np.testing.assert_allclose(sd**2, data.diagnostics.fast, atol=tol, rtol=tol)
    if cubic:
        reference = cp.retime(
            path, constraints, gridpoints=UNEVEN, v_start=start, v_end=end
        )
        fast = reference.profile.x
    else:
        remaining = 2 * (1 - UNEVEN)
        np.testing.assert_allclose(k[:, 0], np.maximum(0, end**2 - remaining), atol=tol)
        np.testing.assert_allclose(k[:, 1], end**2 + remaining, atol=tol)
        fast = np.minimum(start**2 + 2 * UNEVEN, end**2 + remaining)
    np.testing.assert_allclose(data.diagnostics.fast, fast, atol=tol, rtol=tol)
    x, duration = _duration_on_ray(fast, target)
    np.testing.assert_allclose(
        u, np.diff(x) / (2 * np.diff(UNEVEN)), atol=tol, rtol=tol
    )
    assert seconds == pytest.approx(duration, abs=tol)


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
    matrix = np.diag(AXES) if robust else Asymmetric.matrix.T
    rows = [
        (i, "left", a, 0.0 if robust else 0.1, 1.0, matrix)
        for i in range(8)
        for _ in range(2 if robust and scheme else 1)
        for a in (1.0, -1.0)
    ]
    if scheme and not robust:
        rows.extend(
            (i, "right", a, 0.1, 0.6 if i == 7 and a == -1 else 1.0, matrix)
            for i in range(8)
            for a in (1.0, -1.0)
        )
    if robust:
        terminal_max = np.sqrt(1 - AXES[2] ** 2) / AXES[1]
    else:
        terminal_max, upper = 0.0, 8.0
        for _ in range(60):
            x = (terminal_max + upper) / 2
            if 0.1 * x + np.linalg.norm(matrix @ [0.2, x, 1.0]) <= 0.8:
                terminal_max = x
            else:
                upper = x
    linear = [(8, "left", 0.0, 1.0, 0.0, terminal_max)]
    ref = solve_cone_reachability(GRID, linear, rows, 0.0, 0.0, backend=backend)
    u, sd, _ = solver.compute_parameterization(0, 0)
    np.testing.assert_allclose(sd**2, ref.x, atol=2e-6)
    np.testing.assert_allclose(u, ref.u, atol=2e-6)
    assert solver.compute_trajectory().duration == pytest.approx(ref.seconds, abs=2e-6)
    for values, key, start, end in [
        (solver.compute_feasible_sets(), "feasible", (0, np.inf), (0, np.inf)),
        (solver.compute_controllable_sets(0, 0), "controllable", (0, np.inf), 0.0),
        (solver.compute_reachable_sets(0, 0), "reachable", 0.0, (0, np.inf)),
    ]:
        direct = solve_cone_reachability(
            GRID, linear, rows, start, end, backend=backend
        )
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


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("mu", [0.0, 1e-3])
def test_common_terminal_acceleration(backend, mu):
    class Terminal(c.ConicConstraint):
        def __init__(self, limit):
            super().__init__()
            self.limit = limit

        def compute_constraint_params(self, path, gridpoints):
            a = np.ones((len(gridpoints), 1))
            rhs = 2 * a
            rhs[-1] = self.limit
            bounds = np.tile([-2.0, 2.0], (len(gridpoints), 1))
            bounds[-1] = [1.0, 2.0]
            b = np.zeros_like(a)
            b[-1] = 1.0
            return a, b, -rhs, np.zeros((*a.shape, 3, 3)), bounds, None

    def solve(limit, *extra, end=0.0):
        return cp.retime(
            PATH,
            [VEL, ACC, Terminal(limit), *extra],
            v_end=end,
            gridpoints=GRID,
            backend=backend,
            mu=mu,
        )

    assert solve(0.0).status == "Infeasible"
    assert solve(1.0).status == "Ok"
    assert solve(1.0, end=2.0**-28).status == "Infeasible"
    assert solve(1.0, c.LinearConstraint(ubound=[-2.0, 0.5])).status == "Infeasible"


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("mu", [0.0, 1e-3])
def test_constant_endpoint_cones(backend, mu):
    class Cap(c.ConicConstraint):
        def compute_constraint_params(self, path, gridpoints):
            b = np.ones((len(gridpoints), 1))
            rhs = 2 * b
            rhs[[0, -1]] = 0
            return b * 0, b, -rhs, np.zeros((*b.shape, 3, 3)), None, None

    for start, end in [(0.0, 0.0), (0.1, 0.0), (0.0, 0.1)]:
        result = cp.retime(
            PATH,
            [VEL, ACC, Cap()],
            gridpoints=GRID,
            backend=backend,
            mu=mu,
            v_start=start,
            v_end=end,
        )
        assert result.status == ("Infeasible" if start or end else "Ok")


@pytest.mark.parametrize("backend", BACKENDS)
def test_terminal_projection_and_free_collocation_acceleration(backend):
    grid = GRID[::4]
    robust = c.RobustLinear(c.JointAccelerationConstraint([1.0], 0), [0.1] * 3, 0)
    solver = TOPPRA([robust], PATH, grid, backend=backend)
    np.testing.assert_allclose(
        solver.compute_feasible_sets()[-1], [0.0, np.sqrt(99)], atol=2e-6
    )
    base = c.LinearConstraint(
        [1.0],
        [0.0],
        [0.0],
        [[1.0], [-1.0]],
        [[1.0, 1.0], [1.0, 1.0], [2.0, 0.0]],
        discretization_scheme=0,
    )
    for obj in (base, c.RobustLinear(base, [0.0] * 3, 0)):
        assert TOPPRA(
            [obj], PATH, grid, backend=backend
        ).compute_trajectory().duration == pytest.approx(2.0)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("mu", [0.0, 1e-3])
def test_exported_interpolation_rows(backend, mu):
    class Override(c.RobustLinear):
        def compute_constraint_params(self, path, gridpoints):
            a, b, k, P, ub, xb = super().compute_constraint_params(path, gridpoints)
            return a, b, k * 0.5, P, ub, xb

    grid = GRID[::2]
    path = ta.PiecewisePolynomialPath([0, 1], [[[1.0]], [[0.0]], [[0.0]]])
    for cls in (c.RobustLinear, Override):
        obj = cls(ACC, [0.01, 0.65, 0.01], 1)
        result = cp.retime(
            path, [VEL, obj], gridpoints=grid, backend=backend, mu=mu, return_data=True
        )
        assert result.status == "Ok"
        a, b, k, P, _, _ = obj.compute_constraint_params(path, grid)
        x, u = result.data.x, result.data.u
        residual = max(
            a[i, j] * u[i]
            + b[i, j] * x[i]
            + k[i, j]
            + np.linalg.norm(P[i, j].T @ [u[i], x[i], 1])
            for i, j in np.ndindex(a[:-1].shape)
        )
        assert residual <= (1e-5 if backend == "cuda32" else 1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
def test_duration_unresolved_interval(backend):
    m = np.nextafter(0.0, 1.0)
    obj = c.LinearConstraint([0.0], [2.0], [0.0], [[1.0], [-1.0]], [3 * m, 0.0])
    path = ta.PiecewisePolynomialPath([0, 0.5], [[[1.0]], [[0.0]]])
    solver = TOPPRAsd([obj], path, np.array([0.0, 0.5]), backend=backend)
    solver.set_desired_duration(1.0)
    assert solver.compute_parameterization(0, 0) == (None, None, None)
    assert solver.compute_trajectory() is None
    assert solver.problem_data.K is None
    assert (
        solver.problem_data.return_code
        == ta.ParameterizationReturnCode.ErrForwardPassFail
    )


def test_duration_backend_contract():
    with pytest.raises(NotImplementedError):
        TOPPRA(
            [c.RobustLinear(ACC, AXES)], PATH, GRID, backend="metal"
        ).compute_feasible_sets()
    solver = TOPPRAsd([ACC], PATH, GRID, backend="metal")
    solver.set_desired_duration(2.5)
    with pytest.raises(NotImplementedError):
        solver.compute_trajectory()
    if cp.has_cuda():
        for backend in ("cuda", "cuda64"):
            solver = TOPPRAsd([VEL, ACC], PATH, GRID, backend=backend)
            solver.set_desired_duration(2.5)
            assert solver.compute_trajectory().duration == pytest.approx(2.5)


def test_certified_greedy_duration():
    grid = GRID[::2]
    coupled = c.LinearConstraint(
        [0.5], [2.0], [0.0], [[1.0]], [1.25], xbound=[0.0, 1.0]
    )
    target = cp.retime(PATH, [coupled], gridpoints=grid, return_data=True).data[
        "seconds"
    ]
    solver = TOPPRAsd([coupled], PATH, grid)
    solver.set_desired_duration(target)
    assert solver.compute_trajectory().duration == pytest.approx(target)
    assert solver.problem_data.diagnostics.t_min is None
    solver.set_desired_duration(np.nextafter(target, 0.0))
    assert solver.compute_trajectory() is None


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("mu", [0.0, 1e-3])
def test_joint_norm_and_linear_terminal_bound(backend, mu):
    class TerminalNorm(c.ConicConstraint):
        def compute_constraint_params(self, path, gridpoints):
            a = np.ones((len(gridpoints), 1))
            b = np.zeros_like(a)
            b[-1] = 1.0
            matrix = np.zeros((*a.shape, 3, 3))
            matrix[-1, 0, 0, 0] = 1.0
            return a, b, -3 * a, matrix, None, None

    bounds = np.tile([-2.0, 2.0], (len(GRID), 1))
    bounds[-1] = [1.0, 2.0]
    constraints = [VEL, ACC, TerminalNorm(), c.LinearConstraint(ubound=bounds)]
    solver = TOPPRA(constraints, PATH, GRID, backend=backend)
    np.testing.assert_allclose(
        solver.compute_feasible_sets()[-1], [0.0, 1.0], atol=2e-6
    )
    for end, expected in ((1.0, "Ok"), (1.125, "Infeasible")):
        result = cp.retime(
            PATH, constraints, gridpoints=GRID, backend=backend, mu=mu, v_end=end
        )
        assert result.status == expected


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("axes", [(0, 0, 1), (0, 1e-6, 1), (1, 0, 1)])
def test_terminal_acceleration_below_speed_ulp(backend, axes):
    class Terminal(c.ConicConstraint):
        def compute_constraint_params(self, path, gridpoints):
            a = np.zeros((len(gridpoints), 2))
            a[-1] = [1e18, -1e18]
            k = np.full_like(a, -10.0)
            k[-1] = [0, -limit]
            matrix = np.zeros((*a.shape, 3, 3))
            matrix[-1] = np.diag(axes)
            return a, a * 0, k, matrix, None, None

    bounds = np.tile([-4.0, 4.0], (len(GRID), 1))
    bounds[-1] = [0.0, 2.0]
    for limit, extra, expected in [
        (0, [], "Infeasible"),
        (4, [], "Ok"),
        (4, [c.LinearConstraint(ubound=bounds)], "Infeasible"),
    ]:
        constraints = [VEL, ACC, Terminal(), *extra]
        interval = TOPPRA(constraints, PATH, GRID, backend=backend).compute_feasible_sets()[-1]
        if expected == "Ok":
            np.testing.assert_array_equal(interval, [0, 4])
        else:
            assert np.isnan(interval).all()
        for mu in (0, 1e-3):
            result = cp.retime(
                PATH, constraints, gridpoints=GRID, backend=backend, mu=mu, v_end=1
            )
            assert result.status == expected


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("radius", [0.0, 1.0, None])
def test_paired_fixed_stop(backend, radius):
    for margin, expected in [(0.0, "Ok"), (-0.1, "Infeasible")]:
        limits = np.full(len(GRID), 5.0)
        limits[-1] = (radius or 0.0) + margin
        base = c.LinearConstraint(
            [0.0], [1.0], [0.0], [[1.0]], limits, discretization_scheme=1
        )
        extra = (
            [base, c.RobustLinear(ACC, AXES, 0)]
            if radius is None
            else [c.RobustLinear(base, [0, 0, radius], 1)]
        )
        result = cp.retime(
            PATH, [VEL, ACC, *extra], gridpoints=GRID, backend=backend, mu=1e-3
        )
        assert result.status == expected


@pytest.mark.parametrize("index", range(4))
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_cone_coefficients(index, value):
    class Bad(c.ConicConstraint):
        def compute_constraint_params(self, path, gridpoints):
            a = np.ones((len(gridpoints), 1))
            data = [a, a * 0, -a, np.zeros((*a.shape, 3, 3))]
            data[index][-1, 0] = value
            return (*data, None, None)

    with pytest.raises(ValueError, match="finite cone"):
        TOPPRA([Bad()], PATH, GRID).compute_feasible_sets()
    for mu in (0, 1e-3):
        assert cp.retime(PATH, [Bad()], gridpoints=GRID, mu=mu).status == "InvalidInput"


def test_terminal_quadratic_witnesses():
    from chronopath.toppra.constraint._terminal import _certify_terminal_u

    tangent = (0, 0, 1, [[1, 0, -2], [0, 0, 1]])
    assert _certify_terminal_u(0, [], [tangent])
    assert not _certify_terminal_u(0, [(1, 0, -np.inf, np.nextafter(2.0, 0))], [tangent])
    lower = (-1, 0, 0, [[0, 0, 1], [0, 0, 1]])
    upper = (0, 0, 2, [[1, 0, 0], [1, 0, 0]])
    assert _certify_terminal_u(0, [], [lower, upper]) is True
    below = np.nextafter(np.sqrt(2), 0)
    assert _certify_terminal_u(0, [(1, 0, -np.inf, below)], [lower, upper]) is False
    assert _certify_terminal_u(0, [(1, 0, np.sqrt(2), np.inf)], [lower, upper]) is False
    negative = (1, 0, 0, lower[3])
    assert _certify_terminal_u(0, [], [negative, upper]) is True
    for rhs, expected in [(np.nextafter(2.0, 0), False), (np.nextafter(2.0, 3), True)]:
        assert _certify_terminal_u(0, [], [lower, (0, 0, rhs, upper[3])]) is expected


class TerminalRows(c.ConicConstraint):
    def __init__(self, rows, lower=0.0):
        self.rows = rows
        self.lower = lower

    def compute_constraint_params(self, path, grid):
        a = np.zeros((len(grid), len(self.rows)))
        b = np.zeros_like(a)
        k = np.full_like(a, -10.0)
        matrix = np.zeros((*a.shape, 3, 3))
        for j, (u, x, rhs, norm) in enumerate(self.rows):
            a[-1, j], b[-1, j], k[-1, j], matrix[-1, j] = u, x, -rhs, norm
        bounds = np.tile([0.0, np.inf], (len(grid), 1))
        bounds[-1, 0] = self.lower
        return a, b, k, matrix, None, bounds


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "shift,scale,lower,end",
    [
        (0.75, 2**52, 0, 19 / 16),
        (0.75, 2**52, 1.25, 19 / 16),
        (-0.5, 2**53, 0, 17 / 16),
        (-0.5, 2**53, 1.125, 17 / 16),
    ],
)
def test_shifted_terminal_projection(backend, shift, scale, lower, end):
    norm = [[scale, 0, 0], [0, 1, 0], [-scale, 0, 0]]
    terminal = TerminalRows([(shift * scale, 0, 1 + shift * scale, norm)], lower)
    constraints = [VEL, c.JointAccelerationConstraint([4.0]), terminal]
    grid = GRID[::2]
    solver = TOPPRA(constraints, PATH, grid, backend=backend)
    lo, hi = solver.compute_feasible_sets()[-1]
    assert lo == lower
    dtype = np.float32 if backend == "cuda32" else np.float64
    above = np.nextafter(dtype(hi), dtype(np.inf))
    factor = 1 - Fraction(shift) ** 2
    assert Fraction(hi) ** 2 * factor <= 1 < Fraction(float(above)) ** 2 * factor
    np.testing.assert_array_equal(
        solver.compute_controllable_sets(end, end)[-1], [end**2] * 2
    )
    np.testing.assert_array_equal(solver.compute_reachable_sets(0, 0)[-1], [lo, hi])
    for mu in (0, 1e-3):
        result = cp.retime(
            PATH, constraints, gridpoints=grid, backend=backend, mu=mu, v_end=end
        )
        assert result.status == "Ok"
        if not mu:
            np.testing.assert_array_equal(result.diagnostics.X[-1], [lo, hi])


@pytest.mark.parametrize("backend", BACKENDS)
def test_terminal_recession_and_finite_dtype_cap(backend):
    norm = [[1, 1, 0], [0, 0, 0], [0, 0, 0]]
    terminal = TerminalRows([(1.2, 0, 1e-20, norm), (1, 1e-18, 0, 0)])
    solver = TOPPRA([terminal], PATH, GRID, backend=backend)
    interval = solver.compute_feasible_sets()[-1]
    assert interval[0] == 0
    assert interval[1] == pytest.approx(1e-2 / (np.sqrt(2) - 1.2), rel=1e-7)
    assert np.isnan(solver.compute_controllable_sets(1, 2)[-1]).all()
    np.testing.assert_array_equal(solver.compute_reachable_sets(0, 0)[-1], interval)
    cap = TerminalRows([(0, 1, 1e40, 0)])
    with np.errstate(over="raise"):
        upper = TOPPRA([cap], PATH, GRID, backend=backend).compute_feasible_sets()[
            -1, 1
        ]
    assert upper == (np.finfo(np.float32).max if backend == "cuda32" else 1e40)


@pytest.mark.parametrize("backend", BACKENDS)
def test_unbounded_terminal_lower_rounding(backend):
    acc = c.JointAccelerationConstraint([4.0])
    limits = np.full(len(GRID), 10.0)
    for rhs in (0.0, -1.3):
        limits[-1] = rhs
        base = c.LinearConstraint([0.0], [-1.0], [0.0], [[1.0]], limits)
        constraints = (
            [acc, c.RobustLinearConstraint(base, [0, 0.5, 1], 0)]
            if rhs == 0
            else [base, c.RobustLinearConstraint(acc, [0, 0, 0], 0)]
        )
        solver = TOPPRA(constraints, PATH, GRID, backend=backend)
        lo, hi = solver.compute_feasible_sets()[-1]
        dtype = np.float32 if backend == "cuda32" else np.float64
        below = np.nextafter(dtype(lo), dtype(0))
        threshold = Fraction(4, 3) if rhs == 0 else Fraction(rhs) ** 2
        assert Fraction(float(below)) ** 2 < threshold <= Fraction(lo) ** 2
        assert hi == np.inf
        assert solver.compute_trajectory(2, 2) is not None


@pytest.mark.parametrize("backend", BACKENDS)
def test_terminal_retime_precision_and_scaled_linear_rows(backend):
    mixed = TerminalRows(
        [
            (0, 0, 1, np.diag([1, 0, 1])),
            (1e18, 1, 1.8, 0),
            (1e18, -1, -1.5, 0),
        ]
    )
    cap = TerminalRows([(0, 0, 3, np.diag([0, 1, 2]))])
    for terminal, end in [(mixed, np.sqrt(1.6)), (cap, 0)]:
        constraints = [VEL, c.JointAccelerationConstraint([4.0]), terminal]
        interval = TOPPRA(
            constraints, PATH, GRID, backend=backend
        ).compute_feasible_sets()[-1]
        if terminal is mixed:
            np.testing.assert_allclose(interval, [1.5, 1.8])
        else:
            assert Fraction(interval[1]) ** 2 <= 5
            assert interval[1] == pytest.approx(np.sqrt(5))
        for mu in (0, 1e-3):
            result = cp.retime(
                PATH, constraints, gridpoints=GRID, backend=backend, mu=mu, v_end=end
            )
            assert result.status == "Ok"
            if not mu:
                np.testing.assert_array_equal(result.diagnostics.X[-1], interval)


def terminal_limit(a, b, rhs):
    return c.LinearConstraint([a], [b], [0.0], [[1.0]], np.array([100.0] * 4 + [rhs]))


@pytest.mark.parametrize("backend", BACKENDS)
def test_coupled_terminal_infeasibility(backend):
    def inverse_dynamics(q, qd, qdd):
        return np.array([qdd[0] + qd[0] ** 2 + 0.485 * q[0]])

    collocation = c.DiscretizationType.Collocation
    torque = c.JointTorqueConstraint(
        inverse_dynamics, np.array([[-0.515, 0.515]]), [0.0], collocation
    )
    robust = c.RobustLinearConstraint
    acc = c.JointAccelerationConstraint([4.0])
    for constraints in (
        [VEL, acc, robust(torque, [0.5] * 3, collocation)],
        [
            acc,
            robust(terminal_limit(0, 1, 1), [0, 0.5, 0.5], collocation),
            terminal_limit(0, -1, -0.48),
        ],
    ):
        solver = TOPPRA(constraints, PATH, GRID[::2], backend=backend)
        assert np.isnan(solver.compute_feasible_sets()[-1]).all()
        assert np.isnan(solver.compute_controllable_sets(0, 2)[-1]).all()
        assert np.isnan(solver.compute_reachable_sets(0, 0)[-1]).all()


@pytest.mark.parametrize("backend", BACKENDS)
def test_separating_and_tangent_terminal_disks(backend):
    for offset in (1 / 32, 0):
        disks = TerminalRows(
            [
                (
                    0,
                    0,
                    5 * abs(d) - offset,
                    [[1, 0, 0], [0, 1, 0], [-1 - 3 * d, -25 / 16 - 4 * d, 0]],
                )
                for d in (-1 / 16, 5 / 16)
            ]
        )
        solver = TOPPRA([disks], PATH, GRID[::2], backend=backend)
        interval = solver.compute_feasible_sets()[-1]
        if offset:
            assert np.isnan(interval).all()
        else:
            np.testing.assert_array_equal(interval, [25 / 16] * 2)


def ray_constraints(axis):
    bounds = np.tile([-4.0, 4.0], (5, 1))
    bounds[-1] = [-np.inf, np.inf]
    return [
        c.LinearConstraint(ubound=bounds),
        c.RobustLinearConstraint(terminal_limit(-3, 0, 0), [1, 4, 0], 0),
        c.RobustLinearConstraint(terminal_limit(0, -3, 1), [axis, 1, 0], 0),
    ]


@pytest.mark.parametrize("backend", BACKENDS)
def test_irrational_terminal_recession(backend):
    grid = GRID[::2]
    for axis in (np.nextafter(2.0, 0), 2.0, np.nextafter(2.0, np.inf)):
        constraints = ray_constraints(axis)
        solver = TOPPRA(constraints, PATH, grid, backend=backend)
        lo, hi = solver.compute_feasible_sets()[-1]
        assert lo == 0
        if axis <= 2:
            assert hi == np.inf
        else:
            factor = 2 * (Fraction(axis) ** 2 - 4)
            dtype = np.float32 if backend == "cuda32" else np.float64
            above = np.nextafter(dtype(hi), dtype(np.inf))
            assert factor * Fraction(hi) ** 2 <= 6 * Fraction(hi) + 1
            assert factor * Fraction(float(above)) ** 2 > 6 * Fraction(float(above)) + 1
        np.testing.assert_array_equal(
            solver.compute_controllable_sets(1, 1)[-1], [1, 1]
        )
        assert solver.compute_trajectory(0, 1).duration == pytest.approx(
            0.8169872981077807, rel=1e-7
        )
        for mu in (0, 1e-3):
            result = cp.retime(
                PATH, constraints, gridpoints=grid, backend=backend, v_end=1, mu=mu
            )
            assert result.status == "Ok"


def test_fixed_terminal_independent_of_unknown_recession(monkeypatch):
    from chronopath.toppra.constraint import _terminal

    monkeypatch.setattr(_terminal, "_recession", lambda linear, cones: None)
    constraints = ray_constraints(2)
    solver = TOPPRA(constraints, PATH, GRID[::2])
    with pytest.raises(ArithmeticError, match="unresolved terminal recession"):
        solver.compute_feasible_sets()
    assert solver.compute_trajectory(0, 1) is not None
    result = cp.retime(PATH, constraints, gridpoints=GRID[::2], v_end=1, mu=0)
    assert result.status == "Ok"
    np.testing.assert_array_equal(result.diagnostics.X[-1], [1, 1])


@pytest.mark.parametrize("backend", BACKENDS)
def test_terminal_hint_overflow(backend):
    cap = np.diag([0, 1, 0])
    huge = TerminalRows([(1e308, 0, 1, cap)])
    reduced = TerminalRows([(1e308, 0, -1e308, np.diag([0, 0, 1e308])), (0, 0, 2, cap)])
    for terminal in (huge, reduced):
        constraints = [c.JointAccelerationConstraint([4.0]), terminal]
        solver = TOPPRA(constraints, PATH, GRID[::2], backend=backend)
        lo, hi = solver.compute_feasible_sets()[-1]
        assert lo == 0
        if terminal is huge:
            assert hi == np.finfo(np.float32 if backend == "cuda32" else float).max
        else:
            assert hi == 2
        result = cp.retime(
            PATH, constraints, gridpoints=GRID[::2], backend=backend, v_end=1
        )
        assert result.status == "Ok"


def test_upstream_constraint_diagnostics_and_scaling():
    path = ta.PolynomialPath([[0, 1], [0, 1]])
    grid = np.linspace(0, 1, 3)
    acceleration = c.JointAccelerationConstraint([1, 2])
    np.testing.assert_array_equal(
        acceleration.compute_constraint_params(path, grid, scaling=-1)[0],
        acceleration.compute_constraint_params(path, grid)[0],
    )
    for limit in (c.JointVelocityConstraint([1]), c.JointAccelerationConstraint([1])):
        with pytest.raises(ValueError) as error:
            limit.compute_constraint_params(path, grid)
        assert str(error.value) == "Wrong dimension: constraint dof (1) not equal to path dof (2)"
    with pytest.raises(ValueError) as error:
        c.RobustLinearConstraint(acceleration, [-1, 0, 0])
    assert str(error.value) == "Perturbation must be non-negative. Input [-1, 0, 0]"
    with pytest.raises(ValueError):
        c.JointVelocityConstraint([1.2, None])


def test_upstream_torque_factory_preserves_canonical_rows():
    path = ta.PolynomialPath([[0, 1], [1, -1]])
    torque = c.SecondOrderConstraint.joint_torque_constraint(
        lambda q, v, a: a, [[2, 1], [-1, 3]], [0.25, 0.5], 0
    )
    _, _, bias, matrix, bound, _, _ = torque.compute_constraint_params(path, [0, 0.5, 1])
    np.testing.assert_allclose(bias, np.tile([0.25, -0.5], (3, 1)))
    np.testing.assert_array_equal(matrix, np.tile(np.vstack((np.eye(2), -np.eye(2))), (3, 1, 1)))
    np.testing.assert_array_equal(bound, np.tile([1, 3, -2, 1], (3, 1)))


def test_upstream_stage_count_and_negative_speed():
    path = PATH
    algorithm = ta.algorithm.TOPPRAsd([c.JointAccelerationConstraint([1])], path, gridpoints=[0, 0.5, 1])
    assert algorithm._N == algorithm.N == 2
    algorithm.set_desired_duration(3)
    with pytest.raises(ta.exceptions.BadInputVelocities, match="Negative"):
        algorithm.compute_trajectory(-1, 0)


def test_upstream_plot_without_show(monkeypatch):
    import sys
    from unittest.mock import Mock

    pyplot = Mock()
    monkeypatch.setitem(sys.modules, "matplotlib", Mock(pyplot=pyplot))
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", pyplot)
    trajectory = ta.ParametrizeConstAccel(PATH, [0, 0.5, 1], [0, 1, 0])
    trajectory.plot_parametrization(show=False)
    pyplot.plot.assert_called_once()
    pyplot.show.assert_not_called()


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("irrational", [False, True])
def test_parallel_terminal_supports(backend, irrational):
    grid = GRID[::2]
    for rhs in (-1, 1):
        if irrational:
            constraints = ray_constraints(2)
            constraints[-1] = c.RobustLinearConstraint(
                terminal_limit(0, -3, rhs), [2, 1, 0], 0
            )
        else:
            constraints = [
                terminal_limit(-1, 1, 0),
                c.RobustLinearConstraint(terminal_limit(0, -5, rhs), [3, 4, 0], 0),
            ]
        solver = TOPPRA(constraints, PATH, grid, backend=backend)
        interval = solver.compute_feasible_sets()[-1]
        if rhs < 0:
            assert np.isnan(interval).all()
            assert np.isnan(solver.compute_controllable_sets(0, 2)[-1]).all()
            assert np.isnan(solver.compute_reachable_sets(0, 0)[-1]).all()
        else:
            np.testing.assert_array_equal(interval, [0, np.inf])
        result = cp.retime(PATH, constraints, gridpoints=grid, backend=backend)
        assert result.status == ("Infeasible" if rhs < 0 else "Ok")


@pytest.mark.parametrize("backend", BACKENDS)
def test_parabolic_terminal_projection(backend):
    row = (-1, 0, 1, [[1, 0, 0], [0, 2, 0], [-1, 0, 0]])
    for constraints, upper in (([], np.inf), ([ACC], 1.0)):
        solver = TOPPRA(
            [TerminalRows([row]), *constraints], PATH, GRID, backend=backend
        )
        np.testing.assert_array_equal(solver.compute_feasible_sets()[-1], [0, upper])


def _quadratic_duration_solver(coefficients, n, backend="cpu"):
    path = ta.PolynomialPath([[0, 1], coefficients])
    limits = [
        c.JointVelocityConstraint([1, 1]),
        c.JointAccelerationConstraint([2, 2], c.DiscretizationType.Interpolation),
    ]
    return TOPPRAsd(limits, path, np.linspace(0, 1, n + 1), backend=backend)


@pytest.mark.parametrize("n", [4, 16, 64])
@pytest.mark.parametrize("speed,target", [(0.5, 1.5), (0, 0.8)])
def test_reversing_joint_duration(n, speed, target):
    solver = _quadratic_duration_solver([0.125 * 0.375**2, -0.25 * 0.375, 0.125], n)
    solver.set_desired_duration(target)
    curve = solver.compute_trajectory(speed, speed)
    assert curve.duration == pytest.approx(1.5, abs=1e-12)
    np.testing.assert_allclose(solver.problem_data.sd_vec[[0, -1]], speed)
    data = solver.problem_data
    assert data.sd_vec.max() <= 1 + 1e-12
    assert np.abs(data.sdd_vec).max() <= 2 + 1e-12
    for side in (slice(None, -1), slice(1, None)):
        dq = 0.25 * (solver.gridpoints[side] - 0.375)
        assert (
            np.abs(dq * data.sdd_vec + 0.25 * data.sd_vec[side] ** 2).max() <= 2 + 1e-12
        )


@pytest.mark.parametrize("backend", ["cpu", "cuda64"] if cp.has_cuda() else ["cpu"])
@pytest.mark.parametrize(
    "start,end,target,expected",
    [
        (0, 0, 1.2, 1.5),
        (0.2, 0, 2.1153330622992534, 2.1153330622992534),
        (0.2, 0.2, 1.980666124598506, 1.980666124598506),
    ],
)
def test_arch_duration(backend, start, end, target, expected):
    solver = _quadratic_duration_solver([0, 0.8, -0.8], 32, backend)
    solver.set_desired_duration(target)
    assert solver.compute_trajectory(start, end).duration == pytest.approx(
        expected, abs=1e-12
    )
    np.testing.assert_allclose(solver.problem_data.sd_vec[[0, -1]], [start, end])


def test_random_stopped_duration():
    pytest.importorskip("scipy.interpolate")
    rng = np.random.default_rng(99)
    grid = np.linspace(0, 1, 33)
    limits = [
        c.JointVelocityConstraint([1.2, 1.5, 0.9, 1.8]),
        c.JointAccelerationConstraint(
            [2.4, 3, 1.8, 3.6], c.DiscretizationType.Interpolation
        ),
    ]
    for _ in range(50):
        points = rng.normal(0, 0.2, (5, 4)).cumsum(axis=0)
        path = ta.SplineInterpolator(np.linspace(0, 1, 5), points)
        target = cp.retime(path, limits, gridpoints=grid, return_data=True).data[
            "seconds"
        ]
        solver = TOPPRAsd(limits, path, grid)
        solver.set_desired_duration(target)
        assert solver.compute_trajectory().duration == pytest.approx(target, abs=1e-12)
        assert solver.problem_data.stopped_profile_status == "Ok"


def test_conflicting_extrema_duration():
    coupled = c.LinearConstraint([0.5], [2], [0], [[1]], [1.25], xbound=[0, 1])
    solver = TOPPRAsd([coupled], PATH, GRID[::2])
    solver.set_desired_duration(0.5)
    assert solver.compute_trajectory(0.2, 0) is None
    assert solver.problem_data.duration_status == "UnresolvedPredicate"
    assert (
        solver.problem_data.return_code
        == ta.ParameterizationReturnCode.ErrForwardPassFail
    )


def test_stopped_rows():
    from chronopath.toppra.algorithm._duration import _satisfies, solve_stopped_profile

    grid = np.array([0, 0.5, 1])
    rows = np.tile([[(0.0, 1, 0, 1), (1, 0, -1, 1)]], (3, 1, 1))
    rows[-1] = [(1, 0, 1, 2), (-1, 0, -3, -2)]
    result = solve_stopped_profile(grid, rows, 2, "cpu", None)
    assert result.seconds == pytest.approx(2)
    rows[-1][-1] = (-1, 0, -4, -3)
    assert not _satisfies(rows, result)
    assert solve_stopped_profile(grid, rows, 2, "cpu", None) is None


@pytest.mark.parametrize(
    "field,value",
    [
        ("x", -1e-15),
        ("x", np.nan),
        ("u", np.inf),
        ("spans", 0),
        ("spans", np.inf),
    ],
)
def test_stopped_rows_invalid_profile(field, value):
    from chronopath.toppra.algorithm._duration import _satisfies

    grid = np.array([0, 0.5, 1])
    rows = [[], [(0, 1, 0, 1)], []]
    result = solve_duration(grid, rows, 2)
    assert _satisfies(rows, result)
    getattr(result, field)[0] = value
    assert not _satisfies(rows, result)


def test_stopped_rows_tolerance():
    from chronopath.toppra.algorithm._duration import _satisfies

    grid = np.array([0, 0.5, 1])
    result = solve_duration(grid, [[], [(0, 1, 0, 1)], []], 2)
    rows = [[(1, 0, 0, 1 - 5e-10)], [], []]
    assert _satisfies(rows, result)
    rows[0][0] = (1, 0, 0, 1 - 2e-9)
    assert not _satisfies(rows, result)
