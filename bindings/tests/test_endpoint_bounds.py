from math import inf, nan

import numpy as np
import pytest

import chronopath as cp
import chronopath.toppra as ta
from chronopath import _native
from chronopath.toppra import constraint as c

LINE = ta.PolynomialPath([0, 1])
ACC = c.JointAccelerationConstraint([1])
VEL = c.JointVelocityConstraint([2])
BACKENDS = ["cpu"] + (["cuda", "cuda64", "cuda32"] if cp.has_cuda() else [])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "start,end,expected",
    [
        (0, "free", [0, 2]),
        ("free", 0, [2, 0]),
        ((0, None), (0, inf), [4, 4]),
        ((0, 0.5), (1, None), [0.25, 2.25]),
        (np.int32(0), (0, np.float32(0.5)), [0, 0.25]),
        ((1, 1), (1.5, 1.5), [1, 2.25]),
    ],
)
def test_exact_profiles(backend, start, end, expected):
    args = dict(gridpoints=[0, 1], v_start=start, v_end=end, return_data=True)
    result = cp.retime(LINE, [ACC, VEL], backend=backend, **args)
    ref = cp.retime(LINE, [ACC, VEL], **args)
    assert result.status == ref.status == "Ok"
    np.testing.assert_allclose(result.profile.x, expected, atol=2e-6)
    np.testing.assert_allclose(result.profile.u, np.diff(expected) / 2, atol=2e-6)
    assert result.profile.T == pytest.approx(2 / np.sqrt(expected).sum(), abs=2e-6)
    for key in ("X", "K", "L"):
        np.testing.assert_allclose(
            getattr(result.diagnostics, key), getattr(ref.diagnostics, key), atol=2e-6
        )
    for key in (
        "active_ties",
        "monotone_successor",
        "unresolved_predicates",
        "greedy_stop_stage",
    ):
        assert getattr(result.diagnostics, key) == result.data[key]


def test_native_sets_in_squared_units():
    result = cp.retime(
        LINE,
        [ACC],
        gridpoints=[0, 1],
        v_start=(0.25, 0.5),
        v_end=(1, None),
        return_data=True,
    )
    rows = [[(1.0, 0.0, -1.0, 1.0)], []]
    (raw,) = _native.reachability(
        [0.0, 1.0], [(rows, (0.0625, 0.25), (1.0, inf))], "cpu"
    )
    for key in ("status", "x", "u", "seconds", "feasible", "controllable", "reachable"):
        assert result.data[key] == raw[key]


@pytest.mark.parametrize("backend", BACKENDS)
def test_status_and_batch(backend):
    args = dict(gridpoints=[0, 1], backend=backend)
    assert cp.retime(LINE, [ACC], v_end=2, **args).status == "Infeasible"
    assert (
        cp.retime(LINE, [ACC], v_start="free", v_end="free", **args).status
        == "Unbounded"
    )
    stopped = cp.retime(LINE, [ACC], v_end=(0, 0), **args)
    assert stopped.status == "GreedyStop" and stopped.diagnostics.greedy_stop_stage == 0
    results = cp.retime(
        [LINE, ta.PolynomialPath([0, 4])], [ACC], v_end=(1, None), **args
    )
    assert [r.status for r in results] == ["Ok", "Infeasible"]
    row = c.LinearConstraint([1.0], [2.0], [0.0], [[1.0]], [1.0])
    result = cp.retime(
        ta.PolynomialPath([0, 1], s_end=0.5),
        [row],
        gridpoints=[0, 0.5],
        backend=backend,
        v_start="free",
        v_end="free",
    )
    assert result.status == "Ok" and not result.diagnostics.monotone_successor
    np.testing.assert_allclose(result.profile.x, [1, 0], atol=2e-6)


@pytest.mark.parametrize(
    "bad",
    [
        True,
        np.bool_(False),
        np.datetime64("2026-01-01"),
        np.timedelta64(1, "s"),
        (0, np.timedelta64(1, "s")),
        np.timedelta64(1, "ns"),
        None,
        [],
        [0, 1],
        (),
        (0,),
        (0, 1, 2),
        (None, 1),
        "fast",
        -1,
        inf,
        -inf,
        nan,
        (inf, inf),
        (1, 0),
        (0, -inf),
        (0, nan),
        (-1, 0),
        (0, True),
        1e200,
        1e-200,
        (0, 1e200),
        (0, 1e-200),
        10**400,
        1j,
        np.array([1]),
    ],
)
def test_invalid_per_lane(bad):
    results = cp.retime([LINE, LINE], [ACC], v_end=bad, certify="sample")
    assert len(results) == 2
    for result in results:
        assert result.status == "InvalidInput" and "speed" in result.diagnostics.message


@pytest.mark.parametrize(
    "backend",
    ["cpu", "metal", "cuda", "cuda64", "cuda32"],
)
@pytest.mark.parametrize("speed", ["free", (0, 0.5)])
def test_smooth_rejection_before_dispatch(backend, speed):
    for rows in ([ACC], [c.RobustLinear(ACC, [0.1] * 3)]):
        with pytest.raises(
            ValueError, match="interval/free endpoint speeds require mu=0"
        ):
            cp.retime(
                LINE, rows, mu=0.01, backend=backend, v_start=speed, certify="sample"
            )


def test_singleton_smooth():
    args = dict(mu=0.01, gridpoints=[0, 0.5, 1])
    a = cp.retime(LINE, [ACC], v_end=(0.5, 0.5), **args)
    b = cp.retime(LINE, [ACC], v_end=0.5, **args)
    assert a.status == b.status == "Ok"
    np.testing.assert_array_equal(a.profile.x, b.profile.x)


@pytest.mark.parametrize("backend", BACKENDS)
def test_terminal_projection_and_cones(backend):
    projection = c.LinearConstraint(
        [1.0, -1.0], [1.0, 1.0], [0.0, 0.0], np.eye(2), [1.0, 1.0]
    )
    result = cp.retime(
        LINE, [projection], gridpoints=[0, 1], v_end="free", backend=backend
    )
    np.testing.assert_allclose(result.diagnostics.X[-1], [0, 1], atol=2e-6)
    assert result.profile.x[-1] == pytest.approx(1, abs=2e-6)
    cone = c.RobustLinear(c.JointAccelerationConstraint([1], 0), [0.1] * 3, 0)
    for end in ("free", (0.5, 1.0), (0.5, 0.5)):
        args = dict(gridpoints=[0, 1], v_end=end, return_data=True)
        actual = cp.retime(LINE, [cone], backend=backend, **args)
        ref = cp.retime(LINE, [cone], **args)
        assert actual.status == ref.status == "Ok"
        assert actual.data.escalated in (True, False)
        np.testing.assert_allclose(actual.profile.x, ref.profile.x, atol=2e-6)
        np.testing.assert_allclose(
            actual.diagnostics.X[-1], [0, np.sqrt(99)], atol=2e-6
        )
        assert actual.profile.x[-1] == pytest.approx(
            {
                "free": 2 * (1 - np.sqrt(0.0199)) / 0.99,
                (0.5, 1.0): 1.0,
                (0.5, 0.5): 0.25,
            }[end],
            abs=2e-6,
        )


def test_projection_uncertainty(monkeypatch):
    from chronopath.toppra.constraint import _cone

    def ambiguous(*args):
        raise ArithmeticError("ambiguous projection")

    monkeypatch.setattr(_cone, "_project_terminal", ambiguous)
    result = cp.retime(
        LINE, [c.RobustLinear(ACC, [0.1] * 3)], gridpoints=[0, 1], v_end="free"
    )
    assert result.status == "UnresolvedPredicate"


def test_facade_and_duration():
    solver = ta.algorithm.TOPPRA([ACC, VEL], LINE, [0, 0.5, 1])
    curve = solver.compute_trajectory("free", (0, 0.5))
    assert curve.evald(curve.duration) == pytest.approx(0.5)
    _, sd, _, k = solver.compute_parameterization((0, 0.5), "free", True)
    np.testing.assert_allclose(sd, [0.5, np.sqrt(1.25), 1.5])
    np.testing.assert_array_equal(k, solver.compute_controllable_sets("free"))
    np.testing.assert_array_equal(
        solver.compute_reachable_sets((0.25, 0.5))[0], [0.0625, 0.25]
    )
    np.testing.assert_array_equal(solver.compute_controllable_sets(1, None)[-1], [1, 4])
    duration = ta.algorithm.TOPPRAsd([ACC, VEL], LINE, [0, 0.5, 1])
    for speed in ("free", (0, 1)):
        with pytest.raises(ValueError, match="point"):
            duration.compute_trajectory(speed, 0)
        with pytest.raises(ValueError, match="point"):
            duration.compute_parameterization(0, speed)
    duration.set_desired_duration(0.1)
    assert duration.compute_trajectory((0, 0), (0, 0)).duration == pytest.approx(2)


@pytest.mark.parametrize("pair", [False, True])
@pytest.mark.parametrize(
    "speed, target",
    [(1.509, t) for t in (0.1, 0.7, 0.8, 1.0, 1.2)] + [(2.759, 0.8)],
)
def test_duration_singleton_membership(speed, target, pair):
    solver = ta.algorithm.TOPPRAsd(
        [c.JointAccelerationConstraint([5]), c.JointVelocityConstraint([3])],
        LINE,
        [0, 0.5, 1],
    )
    solver.set_desired_duration(target)
    curve = solver.compute_trajectory(
        (0, 0) if pair else 0, (speed, speed) if pair else speed
    )
    data = solver.problem_data
    assert data.return_code == ta.ParametrizationReturnCode.Ok
    np.testing.assert_array_equal(data.K[-1], [speed * speed] * 2)
    assert curve.duration == pytest.approx(data.diagnostics.seconds)
    assert curve.evald(curve.duration) == pytest.approx(speed)
