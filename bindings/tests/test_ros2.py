from array import array
from collections import UserList
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from importlib.util import find_spec
from math import floor
from types import SimpleNamespace

import numpy as np
import pytest

import chronopath as cp
from chronopath import ros2, toppra as ta

LIMITS = dict(velocity_limits=2, acceleration_limits=4)
GRID = np.linspace(0.0, 1.0, 33)
LINE = ta.PolynomialPath([0.0, 1.0])


def solve(q=((0.0,), (1.0,)), **opts):
    return ros2.retime_waypoints(q, **(LIMITS | opts))


def test_analytic_unit_line():
    result = solve(dt=0.25)
    assert result.status == "Ok" and result.duration == pytest.approx(1.0, abs=1e-14)
    np.testing.assert_allclose(result.times, np.arange(5) / 4, atol=1e-15, rtol=0)
    np.testing.assert_allclose(
        result.positions[:, 0], [0, 0.125, 0.5, 0.875, 1], atol=1e-14, rtol=0
    )
    np.testing.assert_allclose(
        result.velocities[:, 0], [0, 1, 2, 1, 0], atol=1e-14, rtol=0
    )
    np.testing.assert_allclose(
        result.accelerations[:, 0], [4, 4, -4, -4, -4], atol=1e-14, rtol=0
    )
    np.testing.assert_array_equal(result.sec, [0, 0, 0, 0, 1])
    np.testing.assert_array_equal(
        result.nanosec, [0, 250000000, 500000000, 750000000, 0]
    )
    assert result.sec.dtype == np.int32 and result.nanosec.dtype == np.uint32
    for value in (
        result.times,
        result.positions,
        result.velocities,
        result.accelerations,
    ):
        assert value.dtype == np.float64 and value.flags.owndata


@pytest.mark.parametrize("mu", [0.0, 0.01])
def test_direct_reference(mu):
    v, a = [[-1.0, 2.0]], [[-3.0, 4.0]]
    bounds = [
        ta.constraint.JointVelocityConstraint(v),
        ta.constraint.JointAccelerationConstraint(a),
    ]
    ref = cp.retime(
        LINE, bounds, gridpoints=GRID, mu=mu, safety_margin=0.1, backend="cpu"
    )
    t = np.array([0.0, 0.37 * ref.trajectory.duration, ref.trajectory.duration])
    result = solve(
        times=t,
        velocity_limits=v,
        acceleration_limits=a,
        mu=mu,
        safety_margin=0.1,
        certify="sample",
    )
    assert result.report.verdict in ("sampled", "proven")
    assert not np.shares_memory(result.times, t)
    for k, value in enumerate(
        (result.positions, result.velocities, result.accelerations)
    ):
        np.testing.assert_allclose(
            value[:, 0], ref.trajectory(t, k), rtol=2e-13, atol=2e-14
        )


@pytest.mark.parametrize("mu", ["auto", 0.01])
def test_jerk_reference(mu):
    ref = cp.retime_jerk(
        LINE,
        cp.JerkConstraint([1.8], [3.6], [25.0]),
        gridpoints=GRID,
        mu=mu,
        model="A",
        backward=False,
    )
    speeds = np.sqrt(ref.x)
    duration = np.cumsum(np.diff(GRID) / ((speeds[:-1] + speeds[1:]) * 0.5))[-1]
    assert (
        abs(ref.duration - duration) <= 8 * len(GRID) * np.finfo(float).eps * duration
    )
    curve = ta.ParametrizeConstAccel(
        LINE, GRID, speeds, packed=np.r_[ref.x, ref.u, duration]
    )
    t = np.array([0.0, 0.37 * curve.duration, curve.duration])
    result = solve(
        times=t,
        velocity_limits=[[-2, 3]],
        acceleration_limits=[[-5, 4]],
        jerk_limits=[[-25, 80]],
        mu=mu,
        safety_margin=0.1,
    )
    limits = [
        ta.constraint.JointVelocityConstraint([[-2, 3]]),
        ta.constraint.JointAccelerationConstraint([[-5, 4]]),
    ]
    options = dict(
        velocity_limits=[[-2, 3]],
        acceleration_limits=[[-5, 4]],
        jerk_limits=[[-25, 80]],
        mu=mu,
        safety_margin=0.1,
        certify="sample",
    )
    report = cp.verify_between_nodes(curve.path, curve, limits, method="sample")
    assert solve(**options).report.verdict == report.verdict
    caps = result.jerk_diagnostics["effective_limits"]
    for key, expected in (("velocity", 1.8), ("acceleration", 3.6), ("jerk", 25.0)):
        np.testing.assert_array_equal(caps[key], [expected])
    for k, value in enumerate(
        (result.positions, result.velocities, result.accelerations)
    ):
        np.testing.assert_allclose(value[:, 0], curve(t, k), rtol=2e-13, atol=2e-14)


@pytest.mark.parametrize("mu", ["auto", 0.01])
@pytest.mark.parametrize("seed", range(20) if find_spec("scipy") else [0])
def test_jerk_splines(mu, seed):
    rng = np.random.default_rng(seed)
    s = np.linspace(0, 1, 3 + seed % 4)
    q = np.column_stack((rng.uniform(0.75, 1.25) * s, rng.uniform(-0.03, 0.03, len(s))))
    options = dict(mu=mu, jerk_limits=25, certify="sample", safety_margin=0.1)
    if find_spec("scipy") is None:
        with pytest.raises(ImportError, match="SciPy"):
            solve(q, **options)
        return
    result = solve(q, **options)
    assert result.report.verdict in ("sampled", "proven")
    np.testing.assert_allclose(result.positions[[0, -1]], q[[0, -1]], atol=1e-14)


@pytest.mark.parametrize("duration", [0, -1, np.inf, np.nan, 1.0])
def test_invalid_jerk_duration(monkeypatch, duration):
    ref = cp.retime_jerk(
        LINE,
        cp.JerkConstraint([2], [4], [25]),
        gridpoints=GRID,
        mu=0.01,
        model="A",
        backward=False,
    )
    bad = SimpleNamespace(
        feasible=True,
        diagnostics=ref.diagnostics,
        status=ref.status,
        x=ref.x,
        u=ref.u,
        duration=duration,
    )
    monkeypatch.setattr(cp, "retime_jerk", lambda *a, **kw: bad)
    with pytest.raises(RuntimeError, match="invalid jerk duration"):
        solve(mu=0.01, jerk_limits=25)


@pytest.mark.parametrize("scalar", [np.int64, np.float32, Fraction])
@pytest.mark.parametrize("mu, jerk", [(0, None), (0.01, None), (0.01, 25)])
@pytest.mark.parametrize("interval", [False, True])
def test_endpoint_types(scalar, mu, jerk, interval):
    start = (scalar(0), scalar(1)) if interval else scalar(0)
    end = (scalar(0), None) if interval else scalar(0)
    options = dict(mu=mu, jerk_limits=jerk, v_start=start, v_end=end)
    if jerk and interval:
        for q in ([[0]], [[0], [1]]):
            with pytest.raises(ValueError, match="scalar endpoint"):
                solve(q, **options)
        return
    assert solve([[0]], **options).status == "Stationary"
    result = solve(**options)
    ref = solve(
        mu=mu,
        jerk_limits=jerk,
        v_start=(0.0, 1.0) if interval else 0.0,
        v_end="free" if interval else 0.0,
    )
    np.testing.assert_array_equal(result.velocities, ref.velocities)
    np.testing.assert_array_equal(result.times, ref.times)


def test_endpoints_filter_and_ownership():
    q = np.array([[0.0, 1.0], [0.0, 1.0], [1.0, 0.0], [1.0, 0.0]])
    result = solve(
        q,
        joint_names=["a", "b"],
        v_start=(0.5, None),
        v_end="free",
        velocity_limits=[2, 2],
        acceleration_limits=[4, 4],
    )
    assert result.joint_names == ("a", "b") and result.times.shape == (33,)
    assert result.velocities[0, 0] >= 0.5 and result.velocities[-1, 0] > 0
    assert not np.shares_memory(q, result.positions)
    np.testing.assert_allclose(result.positions[[0, -1]], q[[0, -1]], atol=1e-14)
    tiny = solve([[0.0], [1e-8]])
    assert tiny.duration == pytest.approx(1e-4, abs=1e-17)


def test_spline_dependency_and_return_loop():
    if find_spec("scipy") is None:
        with pytest.raises(ImportError, match="SciPy"):
            solve([[0], [1], [0]])
        return
    loop = solve([[0], [1], [1], [0]], bc_type="natural")
    np.testing.assert_allclose(loop.positions[[0, 16, 32], 0], [0, 1, 0], atol=1e-14)
    assert solve([[0], [0.3], [0.9], [1]]).times.size == 35


def test_stationary():
    r = solve([[2], [2]], times=[0], certify="enclose", v_start="free", v_end=(0, None))
    assert r.status == "Stationary" and r.report is None and r.duration == 0
    np.testing.assert_array_equal(r.positions, [[2]])
    for value in (r.times, r.sec, r.nanosec, r.velocities, r.accelerations):
        assert value.size == 1 and not value.any()


@pytest.mark.parametrize(
    "q",
    [
        [],
        [[]],
        [1],
        [[1], [2, 3]],
        [[1, True]],
        [[1j]],
        [["2"]],
        [[np.nan]],
        [[np.inf]],
        np.array([[True]]),
        [[np.timedelta64(1, "s")]],
        [[np.datetime64("2026-01-01")]],
        [[[1]]],
    ],
)
def test_invalid_waypoints(q):
    with pytest.raises(ValueError):
        solve(q)


@pytest.mark.parametrize(
    "names", ["ab", b"ab", ("a", "a"), ("a", " "), ("a", 2), ["a"], {"a", "b"}]
)
def test_invalid_names(names):
    with pytest.raises(ValueError):
        solve([[0.0, 1.0]], joint_names=names)


@pytest.mark.parametrize(
    "key", ["velocity_limits", "acceleration_limits", "jerk_limits"]
)
@pytest.mark.parametrize(
    "bad",
    [
        0,
        -1,
        True,
        np.nan,
        np.inf,
        "1",
        1j,
        [1, True],
        [[1, -1]],
        [[-2], [3]],
        [[0, 1]],
        [1, 2],
    ],
)
def test_invalid_limits(key, bad):
    with pytest.raises(ValueError):
        solve([[0]], mu=0.01, **{key: bad})


@pytest.mark.parametrize(
    "opts",
    [
        dict(dt=True),
        dict(dt=np.inf),
        dict(dt=0),
        dict(dt=-1),
        dict(dt=1, times=[0]),
        dict(mu=True),
        dict(mu=-1),
        dict(mu=np.nan),
        dict(mu="auto"),
        dict(safety_margin=True),
        dict(safety_margin=1),
        dict(safety_margin=-0.1),
        dict(safety_margin=np.inf),
        dict(bc_type="clamped"),
        dict(certify="none"),
        dict(v_start=0.1),
        dict(v_end=(1, None)),
        dict(v_start=(2, 1)),
        dict(v_end=True),
        dict(v_end=np.nan),
        dict(jerk_limits=1),
        dict(jerk_limits=1, mu=0.01, v_start=(0, 0)),
        dict(jerk_limits=1, mu="auto", v_end="free"),
        dict(
            jerk_limits=1,
            mu=0.01,
            velocity_limits=np.nextafter(0.0, 1.0),
            safety_margin=0.9,
        ),
        dict(times=[0.0, 1.0]),
        dict(times=[]),
        dict(times=[[0]]),
        dict(times=[False]),
        dict(times=[np.nan]),
    ],
)
def test_prevalidation_even_at_rest(opts):
    with pytest.raises(ValueError):
        solve([[0]], **opts)


@pytest.mark.parametrize(
    "times",
    [[-1, 0], [0.1, 0.5], [0, 0.5], [0, 1.1], [0, 0.5, 0.4, 1], [0, 0, 1], [0, np.inf]],
)
def test_invalid_times(times):
    with pytest.raises(ValueError):
        solve(times=times)


def test_dt_schedule():
    for dt, expected in [
        (2, [0, 1]),
        (0.25, [0, 0.25, 0.5, 0.75, 1]),
        (0.4, [0, 0.4, 0.8, 1]),
    ]:
        np.testing.assert_array_equal(ros2._schedule([0.0, 1.0], dt, None), expected)
    assert solve(dt=2).times.size == 2
    with pytest.raises(ValueError, match="sample limit"):
        solve(dt=np.nextafter(0.0, 1.0))
    with pytest.raises(ValueError, match="sample limit"):
        ros2._schedule([0.0, 1_000_000.0], 1, None)
    assert ros2._schedule([0.0, 999_999.0], 1, None).size == 1_000_000
    with pytest.raises(ValueError, match="nanosecond"):
        solve(times=[0.0, 1e-10, solve().duration])


def test_exact_stamps():
    for center in (0.5e-9, 1.5e-9, 1 / 1024, 0.9999999995, 1.0000000005, 2**31 - 1.0):
        for t in (np.nextafter(center, 0.0), center, np.nextafter(center, np.inf)):
            ns = floor(Fraction(float(t)) * 10**9 + Fraction(1, 2))
            sec, nano = ros2._stamps([t])
            assert (sec[0], nano[0]) == divmod(ns, 10**9)
    assert ros2._stamps([np.nextafter(2.0**31, 0.0)])[0][0] == 2**31 - 1
    for bad in (2.0**31, 1e100):
        with pytest.raises(OverflowError):
            ros2._stamps([bad])
    for bad in ([-1e-12], [0.0, 0.4e-9], [1.0, 0.5], [np.nan]):
        with pytest.raises(ValueError):
            ros2._stamps(bad)


@pytest.mark.parametrize(
    "certify,verdict",
    [("sample", "violated"), ("sample", None), ("enclose", "sampled")],
)
def test_verification_failure(monkeypatch, certify, verdict):
    report = None if verdict is None else SimpleNamespace(verdict=verdict)
    ref = cp.retime(
        LINE, [ta.constraint.JointAccelerationConstraint([4])], gridpoints=GRID
    )
    diagnostics = replace(ref.diagnostics, internode=report)
    monkeypatch.setattr(
        cp, "retime", lambda *a, **kw: replace(ref, diagnostics=diagnostics)
    )
    with pytest.raises(RuntimeError) as failure:
        solve(certify=certify)
    assert failure.value.report is report and failure.value.diagnostics is diagnostics
    assert failure.value.status == cp.RetimeStatus.Ok


def test_nonconvergence(monkeypatch):
    ref = cp.retime(
        LINE, [ta.constraint.JointAccelerationConstraint([4])], gridpoints=GRID
    )
    monkeypatch.setattr(
        cp,
        "retime",
        lambda *a, **kw: replace(
            ref, diagnostics=replace(ref.diagnostics, converged=False)
        ),
    )
    with pytest.raises(RuntimeError):
        solve(mu=0.01)
    jerk = SimpleNamespace(status="Ok", feasible=True, diagnostics={"converged": False})
    monkeypatch.setattr(cp, "retime_jerk", lambda *a, **kw: jerk)
    with pytest.raises(RuntimeError) as failure:
        solve(mu="auto", jerk_limits=25)
    assert not failure.value.diagnostics["converged"]


def message():
    def point(q):
        return SimpleNamespace(
            positions=array("d", [q]),
            velocities=[99.0],
            accelerations=[],
            effort=[],
            time_from_start=SimpleNamespace(sec=42, nanosec=43),
        )

    return SimpleNamespace(
        header=SimpleNamespace(stamp=SimpleNamespace(sec=9)),
        joint_names=["x"],
        points=[point(0), point(1)],
    )


def test_bridge():
    msg = message()
    original = deepcopy(msg)
    out = ros2.retime_joint_trajectory(msg, dt=0.25, **LIMITS)
    assert out.header == msg.header and out.joint_names == ["x"]
    assert len(out.points) == len({id(p.time_from_start) for p in out.points}) == 5
    assert out.points[2].velocities == pytest.approx([2.0])
    assert out.points[-1].time_from_start.sec == 1
    for p in out.points:
        assert type(p.time_from_start.nanosec) is int
        assert all(
            type(x) is float for x in p.positions + p.velocities + p.accelerations
        )
    out.header.stamp.sec = 0
    out.points[0].positions[0] = -1
    out.joint_names[0] = "changed"
    assert msg == original


@pytest.mark.parametrize(
    "field,bad", [("effort", [0]), ("velocities", [1, 2]), ("accelerations", [np.nan])]
)
def test_stale_fields(field, bad):
    msg = message()
    setattr(msg.points[-1], field, bad)
    with pytest.raises(ValueError):
        ros2.retime_joint_trajectory(msg, **LIMITS)


class InPlace(SimpleNamespace):
    def __setattr__(self, key, value):
        if key in ("velocities", "accelerations"):
            getattr(self, key)[:] = value
        else:
            super().__setattr__(key, value)


def test_shared_derivatives():
    msg = message()
    point = msg.points[0]
    point.velocities = point.accelerations = []
    msg.points[0] = InPlace(**vars(point))
    with pytest.raises(TypeError):
        ros2.retime_joint_trajectory(msg, **LIMITS)
    assert point.velocities == point.accelerations == []


def test_view_rejected_before_write():
    class View(np.ndarray):
        def __deepcopy__(self, memo):
            return self.view()

    class LateFailure(InPlace):
        def __setattr__(self, key, value):
            if key == "accelerations":
                raise ValueError("read-only")
            super().__setattr__(key, value)

    msg = message()
    point = msg.points[0]
    point.velocities = np.array([99.0]).view(View)
    msg.points[0] = LateFailure(**vars(point))
    original = point.velocities.tobytes()
    with pytest.raises(TypeError):
        ros2.retime_joint_trajectory(msg, **LIMITS)
    assert point.velocities.tobytes() == original


@pytest.mark.parametrize("cross_point", [False, True])
def test_copied_buffer_overlap(cross_point):
    shared = np.array([99.0])

    class SharedCopy(np.ndarray):
        def __deepcopy__(self, memo):
            return shared.view()

    msg = message()
    point = msg.points[0]
    point.velocities = np.array([99.0]).view(SharedCopy)
    if not cross_point:
        point.accelerations = np.array([0.0]).view(SharedCopy)
    msg.points[0] = InPlace(**vars(point))
    with pytest.raises(TypeError):
        ros2.retime_joint_trajectory(msg, **LIMITS)
    np.testing.assert_array_equal(shared, [99.0])


@pytest.mark.parametrize(
    "field", ["positions", "velocities", "accelerations", "sec", "nanosec"]
)
def test_final_readback(field):
    class Corrupt(SimpleNamespace):
        def __setattr__(self, key, value):
            super().__setattr__(key, value)
            if key == "points":
                point = self.points[-1]
                if field in ("sec", "nanosec"):
                    setattr(point.time_from_start, field, 123)
                else:
                    getattr(point, field)[0] = 123.0

    msg = Corrupt(**vars(message()))
    original = deepcopy(msg)
    with pytest.raises(TypeError):
        ros2.retime_joint_trajectory(msg, **LIMITS)
    assert msg == original


@pytest.mark.parametrize(
    "case",
    [
        "sort",
        "frame",
        "replace",
        "drop",
        "shared_names",
        "shared_header",
        "shared_stamp",
    ],
)
def test_points_setter_corrupts_metadata(case):
    class Trajectory(SimpleNamespace):
        def __setattr__(self, key, value):
            super().__setattr__(key, value)
            if key != "points":
                return
            if case == "sort":
                self.joint_names.sort()
            elif case == "frame":
                self.header.frame_id = ""
            elif case == "replace":
                self.header = SimpleNamespace(frame_id="other")
            elif case == "drop":
                del self.header
            elif case == "shared_names":
                self.joint_names = msg.joint_names
            elif case == "shared_header":
                self.header = msg.header
            else:
                self.header.stamp = msg.header.stamp

    msg = Trajectory(**vars(message()))
    msg.joint_names = ["wrist", "elbow"]
    msg.header.frame_id = "base"
    for point in msg.points:
        point.positions.append(point.positions[0] / 2)
        point.velocities = []
    original = deepcopy(msg)
    with pytest.raises(TypeError):
        ros2.retime_joint_trajectory(msg, **LIMITS)
    assert msg == original


def test_array_header():
    msg = message()
    msg.header = np.array([1, 2])
    out = ros2.retime_joint_trajectory(msg, **LIMITS)
    np.testing.assert_array_equal(out.header, msg.header)
    assert not np.shares_memory(out.header, msg.header)


def test_shared_joint_names():
    class Names(UserList):
        def __deepcopy__(self, memo):
            return self

    msg = message()
    msg.joint_names = Names(msg.joint_names)
    with pytest.raises(TypeError):
        ros2.retime_joint_trajectory(msg, **LIMITS)


class Alias(SimpleNamespace):
    def __deepcopy__(self, memo):
        return self


class Reject(SimpleNamespace):
    def __setattr__(self, key, value):
        if key == "accelerations":
            raise ValueError("read-only")
        super().__setattr__(key, value)


@pytest.mark.parametrize(
    "case", ["message", "point", "duration", "header", "setter", "empty", "missing"]
)
def test_incompatible_copy(case):
    msg = message()
    point = msg.points[0]
    if case == "message":
        msg = Alias(**vars(msg))
    elif case == "point":
        msg.points[0] = Alias(**vars(point))
    elif case == "duration":
        point.time_from_start = Alias(**vars(point.time_from_start))
    elif case == "header":
        msg.header = Alias(**vars(msg.header))
    elif case == "setter":
        msg.points[0] = Reject(**vars(point))
    elif case == "empty":
        msg.points = []
    else:
        del point.time_from_start
    original = repr(msg)
    with pytest.raises(TypeError):
        ros2.retime_joint_trajectory(msg, **LIMITS)
    assert repr(msg) == original


@pytest.mark.parametrize(
    "bad", [np.array([[3.0], [0.0]]), np.array([[np.nan], [0.0]]), np.zeros(2)]
)
def test_invalid_sample_rejected(monkeypatch, bad):
    ref = cp.retime(
        LINE, [ta.constraint.JointAccelerationConstraint([4])], gridpoints=GRID
    )

    class Curve:
        times = ref.trajectory.times
        duration = ref.trajectory.duration

        def __call__(self, t, k):
            return bad if k == 1 else np.zeros((len(t), 1))

    monkeypatch.setattr(cp, "retime", lambda *a, **kw: replace(ref, trajectory=Curve()))
    with pytest.raises(RuntimeError) as failure:
        solve(dt=2)
    assert failure.value.diagnostics is ref.diagnostics


def test_solver_failure():
    with pytest.raises(RuntimeError) as failure:
        solve(v_start=10)
    assert failure.value.status != cp.RetimeStatus.Ok
    assert failure.value.diagnostics is not None


def test_enclosure_requires_proof(monkeypatch):
    report = SimpleNamespace(verdict="proven")
    monkeypatch.setattr(cp, "verify_between_nodes", lambda *a, **kw: report)
    options = dict(jerk_limits=25, mu=0.01, certify="enclose")
    assert solve(**options).report is report
    report.verdict = "sampled"
    with pytest.raises(RuntimeError) as failure:
        solve(**options)
    assert failure.value.report is report
