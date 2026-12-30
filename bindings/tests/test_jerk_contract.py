from dataclasses import replace

import numpy as np
import pytest
from chronopath import _native
from numpy.testing import assert_allclose

from _jerk_candidate import BACKEND, Native as SampledNative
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
    JerkSolver,
    JerkSolution,
    polynomial_jets,
    regular_joins,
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
MODELS = ("A", "B", "C->B", "D")
MAX_LINE_GAP = 0.40


class Native(SampledNative):
    def __init__(self, model, backend=BACKEND):
        if model != "D":
            super().__init__(model, backend)
            return
        self.model = model
        self.framework, _, self.device = backend.rpartition("-")

    def solve(self, p, backward=True):
        if self.model != "D":
            return super().solve(p, backward)
        if p.mode != "continuous" or p.torque_limits is not None or p.rnea is not None:
            return JerkSolution(JerkStatus.Unresolved)
        return self.batch([p], backward)[0]

    def batch(self, problems, backward=True):
        if self.model != "D":
            return super().batch(problems, backward)
        return [
            JerkSolution(
                JerkStatus[r.status.name],
                r.duration,
                r.x,
                r.u,
                r.j,
                r.traj,
                r.sensitivities,
                r.sample,
            )
            for r in self.prepare(problems, backward).results
        ]


CONTINUOUS = BACKEND in ("cpu", "torch-cpu", "jax-cpu")


def paired(models):
    pairs = [
        (factory, model)
        for factory in (DenseSolver, Native)
        for model in models
        if factory is DenseSolver or model != "D" or CONTINUOUS
    ]
    return pytest.mark.parametrize("candidate,model", pairs, indirect=["candidate"])


@pytest.fixture(params=[DenseSolver, Native] if CONTINUOUS else [DenseSolver])
def candidate(request):
    return request.param


def moving_boundary(model):
    return (0.08, 0.02, 0.09, -0.02) if model == "D" else (0.08, 0, 0.09, 0)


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


def trajectory_state(traj, fraction):
    time = fraction * traj.knots_t[-1]
    i = np.searchsorted(traj.knots_t, time) - 1
    clock = traj.local_seconds[i]
    local = time - traj.knots_t[i]
    return clock(local), clock.deriv()(local)


def check_continuous_outputs(p, result):
    rows = (result.x, result.u, result.j)
    if result.sensitivities is None and all(row is None for row in rows):
        return
    assert all(row is not None for row in rows), "incomplete continuous outputs"
    traj = result.traj
    states = []
    for time, side in p.continuous_samples(result.duration):
        i = np.searchsorted(traj.knots_t, time, side=side) - 1
        clock = traj.local_seconds[i]
        local = time - traj.knots_t[i]
        states.append([clock.deriv(order)(local) for order in range(4)])
    s, v, a, j = np.array(states).T
    _, q, r, k = polynomial_jets(p.path, s)
    physical = q * j[:, None] + 3 * r * (v * a)[:, None] + k * v[:, None] ** 3
    for actual, expected in zip(rows, (v * v, a, physical), strict=True):
        assert actual.shape == expected.shape
        assert_allclose(actual, expected, atol=1e-10, rtol=1e-10)


def check_solution(p, result, model):
    assert result.status is JerkStatus.Ok
    assert np.isfinite(result.duration) and result.duration > 0
    assert result.sample is not None and np.isfinite(result.sample).all()
    assert all(
        row is None or np.isfinite(row).all() for row in (result.x, result.u, result.j)
    )
    if p.mode == "continuous":
        assert not p.stops, "continuous interior stops unsupported"
        traj = result.traj
        assert traj is not None and traj.knots_t[-1] == result.duration
        verify_continuous_jerk(
            p.path, traj, p.v_lim, p.a_lim, p.j_lim, boundary=p.boundary
        )
        check_continuous_outputs(p, result)
        s, _ = trajectory_state(traj, 0.37)
        expected = polynomial_jets(p.path, s, 0)[0]
        assert result.sample.shape == expected.shape
        assert_allclose(result.sample, expected, atol=1e-10, rtol=1e-10)
        if p.path == LINE and not any(p.boundary):
            optimum = s_curve(*p.limits[:, 0])[0].knots_t[-1]
            assert (
                optimum - 1e-6 <= result.duration <= (1 + MAX_LINE_GAP) * optimum
            ), "duration gap"
        return
    assert not any(p.boundary[1::2]) and regular_joins(p.path)
    assert np.isfinite(result.outputs()).all()
    x = result.x
    assert x.shape == p.s.shape and np.all(x >= 0)
    assert_allclose(x[[0, -1]], np.square(p.boundary[::2]), atol=1e-14)
    assert (x[list(p.stops)] == 0).all()
    geometry = polynomial_jets(p.path, p.s)
    dt, u, j, slack = independent_sampled(p, x, model, geometry)
    assert np.min(slack) > 0 and np.all(abs(j) < p.j_lim)
    assert result.u.shape == u.shape and result.j.shape == j.shape
    assert_allclose(result.u, u, rtol=1e-11, atol=1e-13)
    assert_allclose(result.j, j, rtol=1e-10, atol=1e-10)
    assert_allclose(result.duration, dt.sum(), rtol=1e-13)
    starts = np.r_[0, dt.cumsum()]
    t = 0.37 * result.duration
    i = np.searchsorted(starts, t) - 1
    tau = t - starts[i]
    s = p.s[i] + np.sqrt(x[i]) * tau + 0.5 * u[i] * tau**2
    assert_allclose(
        result.sample, polynomial_jets(p.path, s, 0)[0], atol=1e-12, rtol=1e-12
    )
    free = np.delete(np.arange(len(x)), [0, *p.stops, len(x) - 1])

    def objective(z):
        y = x.astype(z.dtype)
        y[free] = z
        times, _, _, slacks = independent_sampled(p, y, model, geometry)
        return times.sum() - p.mu * np.log(slacks).sum()

    residual = complex_jacobian(objective, x[free])
    assert abs(residual).max() < 1e-9


def check_reference(p, result, model):
    check_solution(p, result, model)
    if model == "D":
        assert result.x is not None
        times = result.traj.knots_t
        assert_allclose(times, [0, result.duration / 2, result.duration], rtol=1e-13)
        right = result.traj.local_seconds[1]
        z = np.array(
            [
                result.duration,
                right(0),
                right.deriv()(0) * result.duration,
                right.deriv(2)(0) * result.duration**2,
            ]
        )
        _, g, H = Hermite(p).reduced(z)
        assert abs(H[0, 1:]).max() > 1e-3
    else:
        ref = Sampled(p, model)
        _, g, H = ref.system(result.x[ref.free])
        assert not np.any(np.triu(H, 3))
        if len(H) > 2 and not p.stops:
            assert abs(np.diag(H, 2)).min() > 0
    assert np.linalg.norm(g, np.inf) < 1e-9
    assert_allclose(H, H.T, rtol=1e-11, atol=1e-10)
    assert np.linalg.eigvalsh(H).min() > 0


@pytest.mark.parametrize("candidate", [DenseSolver, Native], indirect=True)
def test_sampled_claim_mutant(candidate):
    p = curved()
    result = candidate("C->B").solve(p)
    check_solution(p, result, "C->B")
    with pytest.raises(AssertionError):
        check_solution(replace(p, mode="continuous"), result, "D")
    assert (
        candidate("A").solve(replace(p, mode="continuous")).status
        is JerkStatus.Unresolved
    )


def check_gradient(actual, reference, tol=1e-8):
    assert np.shape(actual) == np.shape(reference)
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


def check_adjoint(sens, inputs, outputs):
    rng = np.random.default_rng(103)
    for _ in range(6):
        v = rng.normal(size=inputs)
        w = rng.normal(size=outputs)
        check_gradient(sens.jvp(v) @ w, v @ sens.vjp(w), 1e-12)


def centered(solver, p, d, h):
    def solve(step):
        result = solver.solve(p.perturb(p.parameters() + step * d), backward=False)
        assert result.feasible
        return result.outputs()

    return (solve(h) - solve(-h)) / (2 * h)


@paired(["A", "B", "C->B", "D"])
@pytest.mark.parametrize("dof", [2, 3])
def test_implicit(candidate, model, dof):
    p = replace(curved(dof, model), boundary=moving_boundary(model))
    solver: JerkSolver = candidate(model)
    result = solver.solve(p)
    check_solution(p, result, model)
    sens = result.sensitivities
    check_adjoint(sens, len(p.parameters()), len(result.outputs()))
    check_forward_vjp(solver, p, result)
    directions = np.eye(len(p.parameters()))
    selected = np.r_[0, -dof:0]
    for index, d in enumerate(directions):
        if model != "D" and index in (4, 6):
            continue
        exact = sens.jvp(d)
        fd = np.array([centered(solver, p, d, h) for h in STEPS])
        half = centered(solver, p, d, STEPS[0] / 2)
        check_gradient(exact[selected], (4 * half[selected] - fd[0, selected]) / 3)
        errors = np.max(abs(fd[:, selected] - exact[selected]), axis=1)
        assert errors[1] < 1e-8 and errors[2] < 1e-8, errors
        assert errors[1] <= max(1e-9, 0.1 * errors[0]), errors
        check_gradient(exact[selected], fd[1, selected])
        assert_allclose(exact, fd[1], rtol=2e-6, atol=2e-7)
        check_weighted(sens, d, fd[1])
        if index in (4, 6):
            assert abs(exact[0]) > 1e-5


def check_forward_vjp(solver, p, result):
    rng = np.random.default_rng(183)
    d = rng.normal(size=len(p.parameters()))
    controls = len(d) - p.controls.size
    boundary = d[controls - len(p.boundary) : controls]
    if p.mode == "sampled":
        boundary[1::2] = 0
    if not any(p.boundary):
        boundary[:] = 0
    d /= np.linalg.norm(d)
    w = rng.normal(size=len(result.outputs()))
    w /= np.linalg.norm(w)
    h = 1e-5
    values = [w @ result.outputs()]
    for step in (h, 2 * h):
        shifted = solver.solve(p.perturb(p.parameters() + step * d), False)
        assert shifted.feasible
        values.append(w @ shifted.outputs())
    fd = (-3 * values[0] + 4 * values[1] - values[2]) / (2 * h)
    check_gradient(d @ result.sensitivities.vjp(w), fd, 2e-6)


def check_weighted(sens, d, fd):
    rng = np.random.default_rng(872)
    for _ in range(3):
        w = rng.normal(size=len(fd))
        w /= np.linalg.norm(w)
        check_gradient(d @ sens.vjp(w), w @ fd, 2e-6)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("dof", [2, 3])
@pytest.mark.parametrize("rest", [False, True])
def test_reference_stationarity(model, dof, rest):
    p = curved(dof, model)
    if not rest:
        p = replace(p, boundary=moving_boundary(model))
    check_reference(p, DenseSolver(model).solve(p, False), model)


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
            check_reference(p, result, model)
        assert_allclose(results[0].duration, results[1].duration, atol=1e-9, rtol=0)
        assert_allclose(results[0].x, results[1].x, atol=1e-9, rtol=0)


@pytest.mark.parametrize(
    "boundary,A,J",
    [
        ((3.0, 0, 0, 0), 3.0, 20.0),
        ((0, 4.0, 0, 0), 3.0, 20.0),
        ((1.8, 0, 0, 0), 1.0, 20.0),
        ((0, 0, 1.8, 0), 1.0, 20.0),
        ((1.0, 0, 0, 0), 3.0, 0.25),
        ((0, 0, 1.0, 0), 3.0, 0.25),
    ],
)
def test_infeasible_mutant(candidate, boundary, A, J):
    p = JerkProblem(LINE, np.linspace(0, 1, 13), 2.0, A, J, boundary, mode="continuous")
    solver = candidate("D")
    result = solver.solve(p)
    assert result.status is JerkStatus.Infeasible and not result.feasible
    valid = solver.solve(replace(p, boundary=(0, 0, 0, 0), a_lim=3.0, j_lim=20.0))
    assert valid.feasible
    with pytest.raises(AssertionError):
        check_solution(p, replace(valid, status=result.status), "D")
    with pytest.raises(Violation, match="initial|terminal"):
        check_solution(p, valid, "D")


def check_batch(solver: JerkSolver, problems, width, model):
    serial = [solver.solve(p) for p in problems]
    lanes = solver.batch(problems)
    size = len(problems[0].parameters())
    rng = np.random.default_rng(103)
    weights = []
    expected = np.zeros(size)
    for p, lane, ref in zip(problems, lanes, serial, strict=True):
        assert lane.status is ref.status
        if not ref.feasible:
            assert lane.duration == 0 and lane.sensitivities is None
            assert all(
                field is None
                for field in (lane.x, lane.u, lane.j, lane.traj, lane.sample)
            )
            weights.append(None)
            continue
        check_solution(p, lane, model)
        assert_allclose(
            lane.outputs(), ref.outputs(), atol=1e-11, rtol=1e-11, equal_nan=False
        )
        assert np.isfinite(lane.outputs()).all()
        for d in np.eye(size):
            check_gradient(lane.sensitivities.jvp(d), ref.sensitivities.jvp(d))
        for w in np.eye(len(ref.outputs())):
            check_gradient(lane.sensitivities.vjp(w), ref.sensitivities.vjp(w))
        weights.append(rng.normal(size=len(ref.outputs())))
        expected += ref.sensitivities.vjp(weights[-1])

    masked = np.array([np.full(width, np.nan) if w is None else w for w in weights])
    finite = np.array([rng.normal(size=width) if w is None else w for w in weights])
    masked_gradient = np.copy(solver.batch_reduce(problems, masked))
    finite_gradient = solver.batch_reduce(problems, finite)
    check_gradient(masked_gradient, expected)
    check_gradient(finite_gradient, expected)


@paired(MODELS)
def test_batch(candidate, model):
    p = curved(2, model)
    bad = replace(p, boundary=(3.0, 0, 0, 0))
    solver = candidate(model)
    assert solver.solve(bad).status is JerkStatus.Infeasible
    valid = solver.solve(p)
    assert valid.feasible and solver.solve(replace(p, j_lim=18.0)).feasible
    width = len(valid.outputs())
    check_batch(solver, [p, bad, replace(p, j_lim=18.0)], width, model)
    check_batch(solver, [bad, bad], width, model)


def test_batch_mutants():
    class EmptySum(DenseSolver):
        def batch_reduce(self, problems, weights):
            grads = [
                r.sensitivities.vjp(w)
                for r, w in zip(self.batch(problems), weights, strict=True)
                if r.feasible
            ]
            return np.asarray(np.sum(grads, axis=0))

    class MissingTrajectory(DenseSolver):
        def batch(self, problems):
            return [replace(lane, traj=None) for lane in super().batch(problems)]

    class FiniteWeightLeak(DenseSolver):
        def batch_reduce(self, problems, weights):
            gradient = super().batch_reduce(problems, weights)
            for lane, w in zip(self.batch(problems), weights, strict=True):
                if not lane.feasible and np.isfinite(w).all():
                    gradient += w[0]
            return gradient

    p = curved(2, "D")
    problems = [p, replace(p, boundary=(3.0, 0, 0, 0))]
    width = len(DenseSolver("D").solve(p, False).outputs())
    for mutant in (MissingTrajectory, FiniteWeightLeak):
        with pytest.raises(AssertionError):
            check_batch(mutant("D"), problems, width, "D")

    for model in MODELS:
        p = curved(2, model)
        bad = replace(p, boundary=(3.0, 0, 0, 0))
        width = len(DenseSolver(model).solve(p, False).outputs())
        with pytest.raises(AssertionError):
            check_batch(EmptySum(model), [bad, bad], width, model)


def test_nan_mask_mutant():
    class Leaky(DenseSolver):
        def batch_reduce(self, problems, weights):
            lanes = self.batch(problems)
            mask = np.array([lane.feasible for lane in lanes])
            rows = np.array(
                [
                    lane.sensitivities.vjp(w)
                    if lane.feasible
                    else np.full(len(p.parameters()), np.nan)
                    for lane, p, w in zip(lanes, problems, weights, strict=True)
                ]
            )
            return (rows * mask[:, None]).sum(axis=0)

    p = curved(2, "D")
    singular = replace(p, path=bezier(p.controls * 0), controls=p.controls * 0)
    assert DenseSolver("D").solve(singular).status is JerkStatus.InsufficientAccuracy
    problems = [
        p,
        replace(p, boundary=(3.0, 0, 0, 0)),
        singular,
        replace(p, j_lim=18.0),
    ]
    width = len(DenseSolver("D").solve(p, False).outputs())
    check_batch(DenseSolver("D"), problems, width, "D")
    with pytest.raises(AssertionError):
        check_batch(Leaky("D"), problems, width, "D")


@paired(["C->B", "D"])
@pytest.mark.parametrize("dof", [2, 3])
def test_external_mutant(candidate, model, dof):
    pytest.importorskip("scipy")
    p = curved(dof, model)
    solution = candidate(model).solve(p)
    check_solution(p, solution, model)
    duration = external_minimum(p, model)
    if model == "D":
        assert solution.duration <= duration + 2e-6
    else:
        check_gradient(solution.duration, duration, 2e-6)
    reference = DenseSolver(model).solve(p, False)
    check_gradient(reference.duration, duration, 2e-6)
    with pytest.raises(AssertionError):
        check_gradient(1.001 * reference.duration, duration, 2e-6)


def test_fixed_end_descent(candidate):
    p = curved(3, "D")
    ends = p.controls[[0, -1]]
    times = []
    for _ in range(7):
        result = candidate("D").solve(p)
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
    check_reference(p, result, model)
    with pytest.raises(AssertionError):
        check_reference(p, replace(result, j=np.zeros_like(result.j)), model)


def test_continuous_counterfeit(candidate):
    p = curved(2, "D")
    result = candidate("D").solve(p)
    check_solution(p, result, "D")
    for bad in (
        replace(result, j=np.zeros_like(result.j)),
        replace(result, x=None),
        replace(result, u=result.u[:-1]),
        replace(result, x=None, u=None, j=None),
    ):
        with pytest.raises(AssertionError):
            check_solution(p, bad, "D")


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


@pytest.mark.parametrize("candidate", [DenseSolver, Native], indirect=True)
def test_invalid_inputs(candidate):
    p = curved()
    for invalid in (
        replace(p, j_lim=np.nan),
        replace(p, s=np.zeros(3)),
        replace(p, mu=0.0),
    ):
        with pytest.raises(ValueError):
            candidate("A").solve(invalid)
    assert (
        candidate("A").solve(replace(p, torque_limits=(1.0,))).status
        is JerkStatus.Unresolved
    )


@paired(["A", "B", "C->B", "D"])
def test_one_joint(candidate, model):
    p = JerkProblem(
        LINE,
        np.linspace(0, 1, 13 if model == "D" else 3),
        2.0,
        3.0,
        20.0 if model == "D" else 1.0,
        mode="continuous" if model == "D" else "sampled",
    )
    solver = candidate(model)
    result = solver.solve(p)
    check_solution(p, result, model)
    check_adjoint(result.sensitivities, len(p.parameters()), len(result.outputs()))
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


@paired(MODELS)
@pytest.mark.parametrize("dof", [2, 3])
def test_rest_sensitivities(candidate, model, dof):
    solver = candidate(model)
    p = curved(dof, model)
    result = solver.solve(p)
    check_solution(p, result, model)
    sens = result.sensitivities
    check_adjoint(sens, len(p.parameters()), len(result.outputs()))
    check_forward_vjp(solver, p, result)
    for i, d in enumerate(np.eye(len(p.parameters()))):
        if 3 <= i < 7:
            continue
        fd = centered(solver, p, d, 1e-5)
        exact = sens.jvp(d)
        check_gradient(exact[-dof:], fd[-dof:])
        check_gradient(exact[0], fd[0])
        assert_allclose(exact, fd, rtol=2e-6, atol=2e-7)
        check_weighted(sens, d, fd)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("rest", [True, False])
def test_moving_sample_mutant(model, rest):
    solver = DenseSolver(model)
    p = curved(2, model)
    if not rest:
        p = replace(p, boundary=moving_boundary(model))
    result = solver.solve(p)
    sens = result.sensitivities
    if model == "D":
        s, speed = trajectory_state(result.traj, 0.37)
    else:
        traj, _ = spatial_mutant(p.s, result.x)
        s, speed = trajectory_state(traj, 0.37)
    velocity = polynomial_jets(p.path, s, 1)[1] * speed
    for index in (2, 7, 9):
        d = np.eye(len(p.parameters()))[index]
        fd = centered(solver, p, d, 1e-5)
        check_gradient(sens.jvp(d)[-2:], fd[-2:])
        check_weighted(sens, d, fd)
        for mutation in ("omit", "zero", "reverse"):
            jac = sens.jacobian.copy()
            if mutation == "omit":
                jac[-2:] -= 0.37 * np.outer(velocity, jac[0])
            elif mutation == "zero":
                jac[-2:] = 0
            else:
                jac[:, index] *= -1
            mutant = replace(sens, jacobian=jac)
            check_adjoint(mutant, len(d), len(fd))
            with pytest.raises(AssertionError):
                check_gradient(mutant.jvp(d)[-2:], fd[-2:])
            with pytest.raises(AssertionError):
                check_weighted(mutant, d, fd)


def test_vjp_mutant():
    p = curved()
    result = DenseSolver("B").solve(p)

    class Corrupt:
        def jvp(self, v):
            return result.sensitivities.jvp(v)

        def vjp(self, w):
            return -result.sensitivities.vjp(w)

    with pytest.raises(AssertionError):
        check_adjoint(Corrupt(), len(p.parameters()), len(result.outputs()))


@pytest.mark.parametrize(
    "limits", [(3.0, 5.0, 4.0), (2.0, 1.0, 4.0), (0.5, 1.0, 4.0), (0.25, 3.0, 4.0)]
)
@pytest.mark.parametrize("mu", [1e-2, 1e-4])
def test_line_quality(candidate, limits, mu):
    p = JerkProblem(LINE, np.linspace(0, 1, 13), *limits, mode="continuous", mu=mu)
    result = candidate("D").solve(p)
    check_solution(p, result, "D")
    check_reference(p, DenseSolver("D").solve(p, False), "D")
    exact, _ = s_curve(*limits)
    for factor in (1.0, 3.0):
        traj = Trajectory(
            exact.knots_t * factor,
            tuple(piece(Poly([0, 1 / factor])) for piece in exact.local_seconds),
        )
        s, _ = trajectory_state(traj, 0.37)
        profile = JerkSolution(
            JerkStatus.Ok, traj.knots_t[-1], traj=traj, sample=np.array([s])
        )
        if factor == 1:
            check_solution(p, profile, "D")
            with pytest.raises(AssertionError):
                check_solution(p, replace(profile, sample=np.array([s + 0.1])), "D")
        else:
            with pytest.raises(AssertionError, match="duration gap"):
                check_solution(p, profile, "D")


def test_seven_span_outputs():
    limits = (0.5, 1.0, 4.0)
    p = JerkProblem(LINE, np.linspace(0, 1, 23), *limits, mode="continuous")
    traj, _ = s_curve(*limits)
    speed = np.r_[0, 1, 4, 8, 12, 15, np.full(6, 16)] / 32
    accel = np.r_[0, 0.5, 1, 1, 1, 0.5, np.zeros(6)]
    jerk = np.repeat([4, 0, -4, 0, -4, 0, 4], [2, 2, 2, 11, 2, 2, 3])
    result = JerkSolution(
        JerkStatus.Ok,
        2.75,
        np.r_[speed, speed[::-1]] ** 2,
        np.r_[accel, -accel[::-1]],
        jerk[:, None],
        traj,
        sample=np.array([trajectory_state(traj, 0.37)[0]]),
    )
    check_solution(p, result, "D")
    with pytest.raises(AssertionError):
        check_solution(p, replace(result, j=np.roll(result.j, 1, axis=0)), "D")


def test_continuous_stop_mutant(candidate):
    p = JerkProblem(LINE, np.linspace(0, 1, 13), 2.0, 3.0, 20.0, mode="continuous")
    solver = candidate("D")
    result = solver.solve(p)
    check_solution(p, result, "D")
    stop = replace(p, stops=(6,))
    assert solver.solve(stop).status is JerkStatus.Unresolved
    with pytest.raises(AssertionError, match="stops"):
        check_solution(stop, result, "D")


@paired(MODELS[:-1])
@pytest.mark.parametrize("case", ["stop", "graded"])
def test_sampled_grid(candidate, model, case):
    p = curved(2, model)
    problem = replace(p, stops=(6,)) if case == "stop" else replace(p, s=p.s**1.6)
    check_solution(problem, candidate(model).solve(problem, False), model)


@pytest.mark.parametrize("candidate", [DenseSolver, Native], indirect=True)
def test_sampled_braking(candidate):
    p = JerkProblem(
        LINE, np.array([0.0, 0.5, 1.0]), 2.0, 3.0, 0.25, boundary=(1.0, 0.0, 0.0, 0.0)
    )
    result = candidate("B").solve(p)
    check_solution(p, result, "B")
    assert_allclose(result.x[1], 0.5750297677216659, atol=1e-10, rtol=0)


@paired(MODELS[:-1])
def test_sampled_unsupported(candidate, model):
    p = curved(2, model)
    solver = candidate(model)
    for i in (1, 3):
        bad = replace(p, boundary=tuple(np.eye(4)[i] * 0.02))
        with pytest.raises(NotImplementedError):
            Sampled(bad, model)
        assert solver.solve(bad).status is JerkStatus.Unresolved
    s = Poly([0, 1])
    path = Path((0, 0.31, 1), ((s,), (s + 0.2 * (s - 0.31) ** 2,)))
    bad = replace(p, path=path, controls=None)
    assert solver.solve(bad).status is JerkStatus.Unresolved
    with pytest.raises(AssertionError):
        check_solution(bad, solver.solve(replace(bad, path=LINE)), model)


@pytest.mark.parametrize("kind", ["jerk", "C2"])
def test_nonlinear_clock(kind):
    t = Poly([0, 1])
    clock = 0.6 * t + 0.4 * t**2
    traj = Trajectory(np.array([0.0, 1.0]), (clock,))
    if kind == "jerk":
        q = t**2 - 0.18 * t**3
        path = Path((0, 1), ((q,),))
        limit = 2.9256567248849326
        assert max(abs(q(clock).deriv(3)(np.linspace(0, 1, 65)))) < limit
    else:
        path = Path((0, 0.31, 1), ((t,), (t + 0.2 * (t - 0.31) ** 2,)))
        limit = 100
    with pytest.raises(Violation, match=kind) as error:
        verify_continuous_jerk(
            path, traj, 100, 100, limit, boundary=(0.6, 0.8, 1.4, 0.8)
        )
    if kind == "jerk":
        assert_allclose(error.value.time, 0.269031857, atol=1e-9)
    else:
        assert_allclose(clock(error.value.time), 0.31, atol=1e-12)


@paired(MODELS)
def test_multiknot(candidate, model):
    p = JerkProblem(
        spline(7), np.linspace(0, 1, 13), 2.0, 3.0, 20.0, mode=curved(2, model).mode
    )
    result = candidate(model).solve(p)
    check_solution(p, result, model)
    ref = DenseSolver(model).solve(p, False)
    check_reference(p, ref, model)
    if model == "D":
        assert result.duration <= 1.40 * ref.duration


@pytest.mark.filterwarnings("error::RuntimeWarning")
@paired(MODELS)
def test_axes(candidate, model):
    s = Poly([0, 1])
    solver = candidate(model)
    for joint in (0 * s, (s - 0.5) ** 2, 0.03 * s):
        times = []
        for pair in ((joint, s), (s, joint)):
            p = JerkProblem(
                Path((0, 1), (pair,)),
                np.linspace(0, 1, 13),
                2.0,
                3.0,
                20.0,
                mode=curved(2, model).mode,
            )
            result = solver.solve(p)
            check_solution(p, result, model)
            if model == "D":
                ref = DenseSolver(model).solve(p, False)
                check_reference(p, ref, model)
                assert result.duration <= 1.40 * ref.duration
            times.append(result.duration)
        assert_allclose(*times, atol=1e-10, rtol=0)


def heterogeneous(model):
    return replace(
        curved(2, model),
        v_lim=np.array([2.0, 0.5]),
        a_lim=np.array([3.0, 1.0]),
        j_lim=np.array([20.0, 5.0]),
    )


def check_vector_sensitivities(solver, p, result, require_limit_effect):
    size = len(p.parameters())
    controls = size - p.controls.size
    limits = controls - len(p.boundary)
    check_adjoint(result.sensitivities, size, len(result.outputs()))
    check_forward_vjp(solver, p, result)
    for i, d in enumerate(np.eye(size)):
        if limits <= i < controls:
            continue
        fd = centered(solver, p, d, 1e-5 if i < limits else 2e-6)
        if require_limit_effect and i < limits:
            assert abs(fd[0]) > 1e-7
        check_gradient(result.sensitivities.jvp(d), fd, 2e-6)
        check_weighted(result.sensitivities, d, fd)


@paired(MODELS)
def test_heterogeneous(candidate, model):
    p = heterogeneous(model)
    solver = candidate(model)
    result = solver.solve(p)
    check_solution(p, result, model)
    check_vector_sensitivities(solver, p, result, require_limit_effect=True)
    flipped = p.controls[:, ::-1]
    permuted = replace(
        p,
        path=bezier(flipped),
        controls=flipped,
        v_lim=p.v_lim[::-1],
        a_lim=p.a_lim[::-1],
        j_lim=p.j_lim[::-1],
    )
    swapped = solver.solve(permuted)
    check_solution(permuted, swapped, model)
    assert_allclose(swapped.duration, result.duration, atol=1e-10, rtol=0)
    assert_allclose(swapped.j[:, ::-1], result.j, atol=1e-9)


@paired(MODELS)
def test_controlling_joint(candidate, model):
    p = heterogeneous(model)
    c = p.controls * [1, 0.3]
    p = replace(p, controls=c, path=bezier(c))
    _, q, _, _ = polynomial_jets(p.path, p.s)
    limits = np.abs(q[1:-1]) / p.v_lim
    assert set(limits.argmax(axis=1)) == {0, 1}
    if model == "A":
        assert_allclose(Sampled(p, model).cap, np.min(1 / limits**2, axis=1))
    solver = candidate(model)
    result = solver.solve(p)
    check_solution(p, result, model)
    check_vector_sensitivities(solver, p, result, require_limit_effect=False)


@pytest.mark.parametrize("model", MODELS)
def test_external_inputs(model):
    pytest.importorskip("scipy")
    p = curved(2, model)
    cases = [heterogeneous(model), replace(p, boundary=moving_boundary(model))]
    stopped = replace(p, stops=(6,))
    if model == "D":
        with pytest.raises(NotImplementedError):
            external_minimum(stopped, model)
    else:
        cases.append(stopped)
        with pytest.raises(NotImplementedError):
            external_minimum(replace(p, boundary=moving_boundary("D")), model)
    for problem in cases:
        reference = DenseSolver(model).solve(problem, False)
        check_reference(problem, reference, model)
        check_gradient(reference.duration, external_minimum(problem, model), 2e-6)
