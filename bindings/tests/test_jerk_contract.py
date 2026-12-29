from dataclasses import replace

import numpy as np
import pytest
from chronopath import _native
from numpy.testing import assert_allclose

from _jerk_oracle import (
    jump_penalty_mutant,
    DenseSolver,
    Hermite,
    JerkProblem,
    JerkStatus,
    Path,
    Poly,
    Sampled,
    Trajectory,
    Violation,
    bezier,
    complex_jacobian,
    external_minimum,
    independent_sampled,
    masked,
    s_curve,
    scalar,
    spatial_mutant,
    tangent,
    verify_continuous_jerk,
    cubic_spline,
    hard_quintic,
)

LINE = Path((0, 1), ((Poly([0, 1]),),))
STEPS = (1e-4, 1e-5, 1e-6)


def curved(dof=2, model="C->B"):
    c = np.array(
        [[0.0, 0.0, 0.0], [1 / 3, 0.22, 0.05], [2 / 3, 0.51, 0.34], [1.0, 1.0, 0.8]]
    )[:, :dof]
    return JerkProblem(
        bezier(c),
        np.linspace(0, 1, 13),
        2.0,
        3.0,
        20.0,
        controls=c,
        mode="continuous" if model == "D" else "sampled",
    )


def check_curve(traj, grad, limits, expected, partials):
    verify_continuous_jerk(LINE, traj, *limits, tol=1e-11)
    assert_allclose(traj.knots_t[-1], expected, rtol=1e-13)
    assert_allclose(grad, partials, rtol=1e-13, atol=1e-14)


@pytest.mark.parametrize("J", [0.5, 1.0, 4.0, 32.0])
def test_pure_jerk(J):
    T = np.cbrt(32 / J)
    limits = (10.0, 10.0, J)
    traj, grad = s_curve(*limits)
    check_curve(traj, grad, limits, T, [0, 0, -T / (3 * J)])
    assert_allclose(np.diff(traj.knots_t), T / 4, rtol=1e-14)
    assert_allclose(
        [p.deriv(3)(0) for p in traj.local_seconds], np.array([1, -1, -1, 1]) * J
    )


@pytest.mark.parametrize(
    "limits,count",
    [
        ((3.0, 5.0, 4.0), 4),
        ((2.0, 1.0, 4.0), 6),
        ((0.5, 1.0, 4.0), 7),
        ((0.25, 3.0, 4.0), 5),
    ],
)
def test_combined(limits, count):
    V, A, J = limits
    traj, grad = s_curve(*limits)
    assert len(traj.local_seconds) == count
    if count == 4:
        T = np.cbrt(32 / J)
        partials = [0, 0, -T / (3 * J)]
    elif count == 6:
        T = A / J + np.hypot(A / J, 2 / np.sqrt(A))
        partials = [
            0,
            (2 * T / J - 4 / A**2) / (2 * T - 2 * A / J),
            -2 * T * A / J**2 / (2 * T - 2 * A / J),
        ]
    elif count == 7:
        T = 1 / V + V / A + A / J
        partials = [1 / A - 1 / V**2, 1 / J - V / A**2, -A / J**2]
    else:
        T = 1 / V + 2 * np.sqrt(V / J)
        partials = [1 / np.sqrt(V * J) - 1 / V**2, 0, -np.sqrt(V / J) / J]
    check_curve(traj, grad, limits, T, partials)
    for i, d in enumerate(np.eye(3) * 1e-5):
        fd = (
            s_curve(*(limits + d))[0].knots_t[-1]
            - s_curve(*(limits - d))[0].knots_t[-1]
        ) / 2e-5
        assert_allclose(fd, grad[i], atol=1e-9, rtol=5e-9)


@pytest.mark.parametrize("n", [16, 256, 1024])
def test_launch_mutant(n):
    grid = np.linspace(0, 1, n + 1)
    k = 1.7
    t = np.cbrt(6 * grid / k)
    x = (k * t**2 / 2) ** 2
    exact = Trajectory(np.array([0, t[-1]]), (Poly([0, 0, 0, k / 6]),))
    verify_continuous_jerk(
        LINE, exact, 5, 5, k, tol=1e-12, boundary=(0, 0, np.sqrt(x[-1]), k * t[-1])
    )
    assert_allclose(exact.local_seconds[0](t), grid, atol=1e-15)
    assert exact.local_seconds[0].deriv(3)(0) == k
    bad, j = spatial_mutant(grid, x)
    assert_allclose(j[0] / k, 2.25 * (2 ** (4 / 3) - 2), rtol=1e-13)
    assert_allclose(bad.knots_t[1] / t[1], 2 / 3, rtol=1e-14)
    with pytest.raises(Violation, match="initial"):
        verify_continuous_jerk(LINE, bad, 5, 5, k)


def test_real_bang_bang_mutant():
    grid = np.linspace(0, 1, 13)
    rows = [[(1.0, 0.0, -1.0, 1.0)] for _ in range(12)] + [[]]
    (result,) = _native.reachability(grid, [(rows, (0, 0), (0, 0))], "cpu")
    assert result["status"] == "Ok"
    x = np.array(result["x"])
    assert_allclose(x, 2 * np.minimum(grid, 1 - grid), atol=1e-14)
    bad, _ = spatial_mutant(grid, x)
    with pytest.raises(Violation, match="C2") as error:
        verify_continuous_jerk(LINE, bad, 2, 2, 100, boundary=(0, 1, 0, -1))
    assert_allclose([error.value.time, error.value.excess], [1, 2])


def test_penalty_mutant():
    x = jump_penalty_mutant()
    u = 6 * np.diff(x)
    assert abs(u).max() < 1 and abs(np.diff(u)).max() < 0.25 and abs(u[0]) > 0.96
    bad, _ = spatial_mutant(np.linspace(0, 1, 13), x)
    assert_allclose(bad.knots_t[-1], 2.13381, atol=5e-6, rtol=0)
    with pytest.raises(Violation, match="initial"):
        verify_continuous_jerk(LINE, bad, 2, 1, 6)


def test_hidden_peak_mutant():
    p = Poly([0, 0.9, 0, 0, 1 / 6, -1 / 15])
    nodes = np.array([0.0, 1.0])
    limits = (2.0, 1.0, 0.75)
    for i, limit in enumerate(limits, 1):
        assert np.max(abs(p.deriv(i)(nodes))) <= limit
    with pytest.raises(Violation, match="jerk") as error:
        verify_continuous_jerk(
            LINE,
            Trajectory(nodes, (p,)),
            *limits,
            boundary=(0.9, 0, p.deriv()(1), p.deriv(2)(1)),
        )
    assert_allclose([error.value.time, error.value.excess], [0.5, 0.25], atol=1e-14)


@pytest.mark.parametrize("order", [0, 1, 2])
def test_geometric_join_mutant(order):
    s = Poly([0, 1])
    path = Path((0, 0.37, 1), ((s,), (s + 0.1 * (s - 0.37) ** order,)))
    with pytest.raises(Violation, match="C2") as err:
        verify_continuous_jerk(
            path, Trajectory(np.array([0, 1]), (s,)), 3, 3, 3, boundary=(1, 0, 1, 0)
        )
    assert_allclose(err.value.time, 0.37)


def check_solution(p, result, model):
    assert result.status is JerkStatus.Ok
    assert np.isfinite(result.outputs()).all() and result.duration > 0
    if p.mode == "continuous":
        assert result.traj is not None
        assert result.traj.knots_t[-1] == result.duration
        verify_continuous_jerk(
            p.path, result.traj, p.v_lim, p.a_lim, p.j_lim, boundary=p.boundary
        )
        times = result.traj.knots_t
        assert_allclose(times, [0, result.duration / 2, result.duration], rtol=1e-13)
        dt = result.duration / 2
        local = np.linspace(0, dt, len(p.s) // 2 + 1)
        left, right = result.traj.local_seconds
        s, v, a, j = [
            np.r_[left.deriv(k)(local), right.deriv(k)(local)] for k in range(4)
        ]
        _, q, r, k = p.path.jets(s)
        physical = q * j[:, None] + 3 * r * (v * a)[:, None] + k * v[:, None] ** 3
        for actual, expected in [
            (result.x, v * v),
            (result.u, a),
            (result.j, physical),
            (result.sample, p.path.jets(left(0.37 * result.duration), 0)[0]),
        ]:
            assert actual.shape == expected.shape
            assert_allclose(actual, expected, atol=1e-10, rtol=1e-10)
        z = np.array(
            [
                result.duration,
                right(0),
                right.deriv()(0) * result.duration,
                right.deriv(2)(0) * result.duration**2,
            ]
        )
        _, g, H = Hermite(p).reduced(z)
        assert np.linalg.norm(g, np.inf) < 1e-9 and np.linalg.eigvalsh(H).min() > 0
        return
    x = result.x
    assert x.shape == p.s.shape
    assert_allclose(x[[0, -1]], np.square(p.boundary[::2]), atol=1e-14)
    assert (x[list(p.stops)] == 0).all()
    dt, u, j, slack = independent_sampled(p, x, model)
    assert np.min(slack) > 0 and abs(j).max() < p.j_lim
    assert_allclose(result.u, u, rtol=1e-11, atol=1e-13)
    assert_allclose(result.j, j, rtol=1e-10, atol=1e-10)
    assert_allclose(result.duration, dt.sum(), rtol=1e-13)
    starts = np.r_[0, dt.cumsum()]
    t = 0.37 * result.duration
    i = np.searchsorted(starts, t) - 1
    tau = t - starts[i]
    s = p.s[i] + np.sqrt(x[i]) * tau + 0.5 * u[i] * tau**2
    assert_allclose(result.sample, p.path.jets(s, 0)[0], atol=1e-12, rtol=1e-12)
    free = np.delete(np.arange(len(x)), [0, *p.stops, len(x) - 1])

    def objective(z):
        y = x.astype(z.dtype)
        y[free] = z
        times, _, _, slacks = independent_sampled(p, y, model)
        return times.sum() - p.mu * np.log(slacks).sum()

    residual = complex_jacobian(objective, x[free])
    assert abs(residual).max() < 1e-9


def test_sampled_claim_mutant():
    p = curved()
    result = DenseSolver("C->B").solve(p)
    check_solution(p, result, "C->B")
    with pytest.raises(AssertionError):
        check_solution(replace(p, mode="continuous"), result, "D")
    assert (
        DenseSolver("A").solve(replace(p, mode="continuous")).status
        is JerkStatus.Unresolved
    )


def check_gradient(actual, reference, tol=1e-8):
    assert np.isfinite(actual).all() and np.isfinite(reference).all()
    assert_allclose(actual, reference, atol=tol, rtol=0)


def test_scalar_frozen_mutant():
    x, dx = scalar()
    assert_allclose(x, 0.3762530706, atol=1e-10, rtol=0)
    fd = (scalar(1 + 1e-5)[0] - scalar(1 - 1e-5)[0]) / 2e-5
    check_gradient(dx, fd, 1e-9)
    check_gradient(dx, 0.2451470065, 1e-10)
    bad = scalar(frozen=True)[1]
    check_gradient(bad, 0.2384137552, 1e-10)
    assert 0.0274 < 1 - bad / dx < 0.0276
    with pytest.raises(AssertionError):
        check_gradient(bad, fd, 1e-9)


def check_adjoint(sens):
    rng = np.random.default_rng(103)
    for _ in range(6):
        v = rng.normal(size=sens.jacobian.shape[1])
        w = rng.normal(size=sens.jacobian.shape[0])
        check_gradient(sens.jvp(v) @ w, v @ sens.vjp(w), 1e-12)


def centered(solver, p, d, h):
    def solve(step):
        result = solver.solve(p.perturb(p.parameters() + step * d), backward=False)
        assert result.feasible
        return result.outputs()

    return (solve(h) - solve(-h)) / (2 * h)


@pytest.mark.parametrize("model", ["A", "B", "C->B", "D"])
@pytest.mark.parametrize("dof", [2, 3])
def test_implicit(model, dof):
    p = replace(curved(dof, model), boundary=(0.08, 0.02, 0.09, -0.02))
    solver = DenseSolver(model)
    result = solver.solve(p)
    check_solution(p, result, model)
    sens = result.sensitivities
    check_adjoint(sens)
    directions = np.eye(len(p.parameters()))
    selected = np.r_[0, -dof:0]
    for d in directions:
        exact = sens.jvp(d)
        fd = np.array([centered(solver, p, d, h) for h in STEPS])
        half = centered(solver, p, d, STEPS[0] / 2)
        check_gradient(exact[selected], (4 * half[selected] - fd[0, selected]) / 3)
        errors = np.max(abs(fd[:, selected] - exact[selected]), axis=1)
        assert errors[1] < 1e-8 and errors[2] < 1e-8, errors
        assert errors[1] <= max(1e-9, 0.1 * errors[0]), errors
        check_gradient(exact[selected], fd[1, selected])
        assert_allclose(exact, fd[1], rtol=2e-6, atol=2e-7)
    if model == "D":
        h = Hermite(p)
        mid = result.traj.local_seconds[1]
        T = result.duration
        z = np.array([T, mid(0), mid.deriv()(0) * T, mid.deriv(2)(0) * T * T])
        _, g, H = h.reduced(z)
        assert np.linalg.norm(g, np.inf) < 1e-9
        assert abs(H[0, 1:]).max() > 1e-3
    else:
        ref = Sampled(p, model)
        H = ref.system(result.x[ref.free])[2]
        assert abs(np.diag(H, 2)).min() > 0 and not np.any(np.triu(H, 3))
    assert_allclose(H, H.T, rtol=1e-11, atol=1e-10)
    assert np.linalg.eigvalsh(H).min() > 0


@pytest.mark.parametrize(
    "model,shift,frozen", [("B", 1.0, False), ("C->B", 0.0, True), ("D", 0.01, False)]
)
def test_backward_mutant(model, shift, frozen):
    p = curved(2, model)
    solver = DenseSolver(model, shift=shift, frozen=frozen)
    result = solver.solve(p)
    check_solution(p, result, model)
    d = np.eye(len(p.parameters()))[2]
    fd = centered(solver, p, d, 1e-5)
    with pytest.raises(AssertionError):
        check_gradient(result.sensitivities.jvp(d)[0], fd[0])


def test_nonconvex_midpoint_mutant():
    a, b = np.array([[2.0, 1.0, 2.0], [4.5, 4.0, 4.5]])

    def jerk(x):
        return np.sqrt(x[1]) * abs(np.diff(x, n=2)[0]) / 2

    assert jerk(a) == jerk(b) == 1
    mid = (a + b) / 2
    assert_allclose(jerk(mid), np.sqrt(2.5) * 0.75)
    assert jerk(mid) > 1
    for anchor in (1.0, 2.5, 4.0, 5.0):
        assert tangent(1, mid[1], anchor) < 0.75
        for t in np.linspace(0.1, 5, 50):
            assert tangent(1, t, anchor) * np.sqrt(t) <= 1 + 1e-15
    p = JerkProblem(
        LINE,
        np.array([0, 0.5, 1]),
        np.sqrt(5),
        5.0,
        4.0,
        boundary=(np.sqrt(3.25), 0, np.sqrt(3.25), 0),
    )
    for model in ("A", "C->B", "B"):
        ref = Sampled(p, model)
        assert (
            ref.system(mid[1:2], np.array([2.5]) if model == "C->B" else None) is None
        )
        result = ref.profile(mid[1:2])
        with pytest.raises(AssertionError):
            check_solution(p, result, model)


def spline(dof):
    s = Poly([0, 1])
    if dof <= 3:
        return Path((0, 1), ((s, s**2, s**3)[:dof],))
    breaks = (0.0, 0.31, 0.64, 1.0)
    knots = np.r_[np.zeros(3), breaks, np.ones(3)]
    g = np.array([knots[i + 1 : i + 4].mean() for i in range(6)])
    controls = np.stack(
        [g, *[(0.3 + 0.08 * j) * g + 0.025 * np.sin((j + 1) * g) for j in range(6)]],
        axis=1,
    )
    return cubic_spline(breaks, controls)


@pytest.mark.parametrize("n", [12, 24, 48])
@pytest.mark.parametrize("power", [1.0, 1.6])
@pytest.mark.parametrize("dof", [2, 3, 7])
@pytest.mark.parametrize("stop", [True, False])
def test_multistart(n, power, dof, stop):
    p = JerkProblem(
        spline(dof),
        np.linspace(0, 1, n + 1) ** power,
        2.0,
        3.0,
        20.0,
        boundary=(0, 0, 0, 0) if stop else (0.1, 0, 0.1, 0),
        stops=(n // 2,) if stop else (),
    )
    for model in ("A", "C->B"):
        results = [
            DenseSolver(model, seed).solve(p, backward=False) for seed in (0.05, 0.3)
        ]
        for result in results:
            check_solution(p, result, model)
        assert_allclose(results[0].duration, results[1].duration, atol=1e-9, rtol=0)
        assert_allclose(results[0].x, results[1].x, atol=1e-9, rtol=0)


@pytest.mark.parametrize(
    "boundary,A,J",
    [
        ((3.0, 0, 0, 0), 3.0, 20.0),
        ((0, 4.0, 0, 0), 3.0, 20.0),
        ((1.8, 0, 0, 0), 1.0, 20.0),
        ((1.0, 0, 0, 0), 3.0, 0.25),
    ],
)
def test_infeasible_mutant(boundary, A, J):
    p = JerkProblem(LINE, np.linspace(0, 1, 13), 2.0, A, J, boundary, mode="continuous")
    result = DenseSolver("D").solve(p)
    assert result.status is JerkStatus.Infeasible and not result.feasible
    fake = replace(result, status=JerkStatus.Ok)
    with pytest.raises(AssertionError):
        assert fake.status is JerkStatus.Infeasible


def check_mask(values, serial):
    assert np.isfinite(values.sum(axis=0)).all()
    for row, lane in zip(values, serial, strict=True):
        if lane.feasible:
            assert_allclose(
                row,
                np.r_[lane.duration, lane.sensitivities.jacobian[0]],
                atol=0,
                rtol=0,
            )
        else:
            assert not row.any() and lane.duration == 0 and lane.sensitivities is None


def test_nan_mask_mutant():
    p = curved(2, "D")
    singular = replace(p, path=bezier(p.controls * 0), controls=p.controls * 0)
    problems = [
        p,
        replace(p, boundary=(3.0, 0, 0, 0)),
        singular,
        replace(p, j_lim=18.0),
    ]
    solver = DenseSolver("D")
    lanes = solver.batch(problems)
    assert [lane.status for lane in lanes] == [
        JerkStatus.Ok,
        JerkStatus.Infeasible,
        JerkStatus.InsufficientAccuracy,
        JerkStatus.Ok,
    ]
    serial = [solver.solve(pr) for pr in problems]
    width = len(p.parameters())
    check_mask(masked(lanes, width), serial)
    check_mask(masked(lanes[1:3], width), serial[1:3])
    with pytest.raises(AssertionError):
        check_mask(masked(lanes, width, leak=True), serial)


@pytest.mark.parametrize("model", ["C->B", "D"])
@pytest.mark.parametrize("dof", [2, 3])
def test_external_mutant(model, dof):
    pytest.importorskip("scipy")
    p = curved(dof, model)
    solution = DenseSolver(model).solve(p)
    check_solution(p, solution, model)
    duration = external_minimum(p, model)
    check_gradient(solution.duration, duration, 2e-6)
    with pytest.raises(AssertionError):
        check_gradient(1.001 * solution.duration, duration, 2e-6)


def test_fixed_end_descent():
    p = curved(3, "D")
    ends = p.controls[[0, -1]]
    times = []
    for _ in range(7):
        result = DenseSolver("D").solve(p)
        check_solution(p, result, "D")
        times.append(result.duration)
        assert_allclose(p.path.jets(np.array([0.0, 1.0]))[0], ends, atol=1e-14)
        cot = np.zeros_like(result.outputs())
        cot[0] = 1.0
        grad = result.sensitivities.vjp(cot)[7:].reshape(p.controls.shape)
        c = p.controls.copy()
        c[1:-1] -= 0.025 * grad[1:-1]
        p = replace(p, path=bezier(c), controls=c)
    assert np.all(np.diff(times) < 0) and times[-1] < times[0] - 0.001


def test_tie_mutant():
    V = 1.875
    status, grad = hard_quintic(V, 10.0, 60.0)
    assert status is JerkStatus.InsufficientAccuracy and grad is None
    left, right = [hard_quintic(V + d, 10.0, 60.0)[1] for d in (-1e-6, 1e-6)]
    with pytest.raises(AssertionError):
        check_gradient(left, right)


def test_spline_joins():
    path = spline(7)
    grid = np.linspace(0, 1, 101)
    assert_allclose(path.jets(grid)[0][:, 0], grid, atol=1e-14)
    p = Poly([0, 1])
    verify_continuous_jerk(
        path,
        Trajectory(np.array([0.0, 1.0]), (p,)),
        3.0,
        3.0,
        10.0,
        tol=1e-10,
        boundary=(1, 0, 1, 0),
    )


@pytest.mark.parametrize("model", ["A", "C->B", "D"])
def test_counterfeit_profile_mutant(model):
    p = curved(2, model)
    result = DenseSolver(model).solve(p)
    check_solution(p, result, model)
    with pytest.raises(AssertionError):
        check_solution(p, replace(result, j=np.zeros_like(result.j)), model)


def test_reversal_mutant():
    t = Poly([0, 1])
    p = t + 5 * t * (1 - t) * (1 - 2 * t)
    with pytest.raises(Violation, match="reversal"):
        verify_continuous_jerk(
            LINE,
            Trajectory(np.array([0.0, 1.0]), (p,)),
            10,
            40,
            100,
            boundary=(6, -30, 6, 30),
        )


def test_invalid_inputs():
    p = curved()
    for invalid in (
        replace(p, j_lim=np.nan),
        replace(p, s=np.zeros(3)),
        replace(p, mu=0.0),
    ):
        with pytest.raises(ValueError):
            DenseSolver("A").solve(invalid)
    assert (
        DenseSolver("A").solve(replace(p, torque_limits=(1.0,))).status
        is JerkStatus.Unresolved
    )


@pytest.mark.parametrize("model", ["A", "B", "C->B", "D"])
def test_one_joint(model):
    p = JerkProblem(
        LINE,
        np.linspace(0, 1, 13 if model == "D" else 3),
        2.0,
        3.0,
        20.0 if model == "D" else 1.0,
        mode="continuous" if model == "D" else "sampled",
    )
    solver = DenseSolver(model)
    result = solver.solve(p)
    check_solution(p, result, model)
    check_adjoint(result.sensitivities)
    for direction in np.eye(len(p.parameters()))[:3]:
        check_gradient(
            result.sensitivities.jvp(direction)[0],
            centered(solver, p, direction, 1e-5)[0],
        )


def test_s_curve_mutant():
    limits = (0.5, 1.0, 4.0)
    traj, grad = s_curve(*limits)
    with pytest.raises(AssertionError):
        check_curve(traj, grad * 0, limits, 2.75, [-3.0, -0.25, -1 / 16])


def test_moving_sample_mutant():
    p = curved(2, "D")
    solver = DenseSolver("D")
    result = solver.solve(p)
    direction = np.eye(len(p.parameters()))[9]
    jac = result.sensitivities.jacobian.copy()
    jac[-2:] = 0
    mutant = replace(result.sensitivities, jacobian=jac)
    check_adjoint(mutant)
    with pytest.raises(AssertionError):
        check_gradient(
            mutant.jvp(direction)[-2:], centered(solver, p, direction, 1e-5)[-2:]
        )
