from fractions import Fraction
from itertools import accumulate, product

import chronopath as cp
import chronopath.toppra as ta
import numpy as np
import pytest
from chronopath.retime import Profile
from chronopath.toppra.constraint import JointAccelerationConstraint as A
from chronopath.toppra.constraint import JointVelocityConstraint as V

LINE = ta.PolynomialPath([0, 1])
LIMITS = [V([4])]


def triangle(s, v):
    grid = list(accumulate(map(Fraction, np.diff(s)), initial=Fraction(0)))
    states = [min(6 * t, 6 * (grid[-1] - t), v * v) for t in grid]
    x = np.array(states, float)
    u = np.array(
        [
            float((b - a) / Fraction(h))
            for a, b, h in zip(states, states[1:], 2 * np.diff(s))
        ]
    )
    speed = np.sqrt(x)
    total = np.cumsum(2 * np.diff(s) / (speed[:-1] + speed[1:]))[-1]
    return Profile(s, x, u, total, speed, u)


@pytest.mark.parametrize("mu", [0, 0.01])
def test_solver_exports(mu):
    for v, n, p in product((1, 2, 3), range(3, 103), (1, 1.5)):
        s = np.linspace(0, 1, n) ** p
        result = cp.retime(LINE, [V([v]), A([3])], gridpoints=s, mu=mu)
        assert result.status == "Ok", (v, n, p)
        cases = [result.profile, result.trajectory]
        if not mu:
            cases.append(triangle(s, v))
        for case in cases:
            report = cp.verify_between_nodes(
                LINE, case, LIMITS, method="sample", samples=1
            )
            assert report.verdict == "sampled", (v, n, p)


@pytest.mark.parametrize("edit", [np.nextafter(1.5, 0), 1.5 + 5e-13])
def test_single_stage_edit(edit):
    u = np.array([edit])
    profile = Profile(
        np.array([0.0, 1.0]), np.array([1.0, 4.0]), u, 2 / 3, np.array([1.0, 2.0]), u
    )
    traj = ta.ParametrizeConstAccel(
        LINE, profile.s, profile.sd, packed=np.r_[profile.x, u, profile.T]
    )
    for case in (profile, traj):
        with pytest.raises(ValueError, match="acceleration"):
            cp.verify_between_nodes(LINE, case, LIMITS)


def test_packed_corruptions():
    for mu, v, n, p in product((0, 0.01), (1, 2, 3), (5, 17, 42), (1, 1.5)):
        result = cp.retime(
            LINE, [V([v]), A([3])], gridpoints=np.linspace(0, 1, n) ** p, mu=mu
        )
        for index in (1, -1, n):
            traj = result.trajectory
            if index == 1:
                traj.times[1] = np.nextafter(traj.times[1], np.inf)
            else:
                packed = traj.packed.copy()
                packed[index] += 1e-6
                traj = ta.ParametrizeConstAccel(
                    LINE, traj.s, result.profile.sd, packed=packed
                )
            with pytest.raises(ValueError, match="packed"):
                cp.verify_between_nodes(LINE, traj, LIMITS)


def test_profile_clock_and_span():
    profile = triangle(np.linspace(0, 1, 9), 2)
    for total in (np.nextafter(profile.T, np.inf), np.nan, [profile.T]):
        with pytest.raises(ValueError, match="timing"):
            cp.verify_between_nodes(LINE, profile._replace(T=total), LIMITS)
    with np.errstate(over="raise"), pytest.raises(ValueError, match="span"):
        cp.verify_between_nodes(LINE, ([0, 1e308], [1, 1]), LIMITS)


@pytest.mark.parametrize(
    "backend",
    (["metal"] if cp.has_metal() else [])
    + (["cuda32", "cuda64"] if cp.has_cuda() else [])
    + ["cpu"],
)
def test_host_clock(backend):
    r = cp.retime(
        LINE,
        [V([2]), A([3])],
        gridpoints=np.linspace(0, 1, 30) ** 1.5,
        mu=0.01,
        backend=backend,
    )
    assert r.status == "Ok"
    extended = ta.PolynomialPath([0, 1], s_end=2)
    t = np.nextafter(r.trajectory.times[-1], 0.0)
    state = cp.clock.evaluate(r.trajectory.s, r.trajectory.packed, t)
    expected = "sampled" if state.s > 1 else "proven"
    for value in (r.profile, r.trajectory):
        assert cp.verify_between_nodes(LINE, value, LIMITS).verdict == expected
        assert cp.verify_between_nodes(extended, value, LIMITS).verdict == "proven"
    with pytest.raises(ValueError, match="timing"):
        cp.verify_between_nodes(LINE, r.profile._replace(T=r.profile.T * 1.01), LIMITS)


def test_fp32_clock_boundary():
    s = np.array([0, 0.5, 1], np.float32)
    x = np.ones_like(s)
    u = np.zeros_like(s[:-1])
    edge = np.float32(1 + 2 * len(s) * np.finfo(np.float32).eps)
    profile = Profile(s, x, u, edge, x, u)
    assert cp.verify_between_nodes(LINE, profile, LIMITS).verdict == "sampled"
    extended = ta.PolynomialPath([0, 1], s_end=2)
    assert cp.verify_between_nodes(extended, profile, LIMITS).verdict == "proven"
    with pytest.raises(ValueError, match="timing"):
        cp.verify_between_nodes(
            LINE, profile._replace(T=np.nextafter(edge, np.float32(np.inf))), LIMITS
        )


@pytest.mark.parametrize("power,extra", [(20, 0), (20, 5), (22, 0), (22, 5)])
def test_rounded_final_duration(power, extra):
    path = ta.PolynomialPath([0, 1], s_end=2)
    s = np.array([0, 1 - 2.0**-power, 1])
    x = np.array([1.0, 1.0, 4.0])
    u = np.array([0.0, 1.5 * 2**power])
    total = float(np.float32(1 - 2.0**-power / 3) + np.float32(extra * 2**-23))
    profile = Profile(s, x, u, total, np.sqrt(x), u)
    traj = ta.ParametrizeConstAccel(path, s, profile.sd, packed=np.r_[x, u, total])
    assert traj(np.nextafter(total, 0), 1) > 2.01
    for value in (profile, traj):
        assert cp.verify_between_nodes(path, value, [V([2.01])]).verdict == "sampled"
        assert cp.verify_between_nodes(path, value, [V([6])]).verdict == "proven"


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_mixed_state_precision(dtype):
    s = np.array([0, 1e-12, 1])
    x = np.array([1.0, 1.0 + 1e-8, 1.0])
    u = np.zeros(2, dtype=dtype)
    speed = np.sqrt(x)
    total = np.cumsum(2 * np.diff(s) / (speed[:-1] + speed[1:]))[-1]
    with pytest.raises(ValueError, match="acceleration"):
        cp.verify_between_nodes(
            LINE, Profile(s, x, u, total, speed, u), [V([2]), A([1])]
        )


def test_widened_clock_requires_lossless_total():
    s = np.array([0.0, 1.0])
    x = np.array([1.0, 4.0])
    u = np.array([1.5], np.float32)
    total = float(np.float32(2 / 3))
    p = Profile(s, x, u, total, np.sqrt(x), u)
    assert cp.verify_between_nodes(LINE, p, LIMITS).verdict == "sampled"
    extended = ta.PolynomialPath([0, 1], s_end=2)
    assert cp.verify_between_nodes(extended, p, LIMITS).verdict == "proven"
    with pytest.raises(ValueError, match="timing"):
        cp.verify_between_nodes(LINE, p._replace(T=np.nextafter(total, np.inf)), LIMITS)
    s = np.array([0.0, 0.7])
    u = np.array([float(np.float32(1.5 / s[-1]))])
    total = s[-1] / 1.5
    p = Profile(s, x, u, total, np.sqrt(x), u)
    with pytest.raises(ValueError, match="acceleration"):
        cp.verify_between_nodes(LINE, p, LIMITS)
    raw = p._replace(u=u.astype(np.float32))
    assert cp.verify_between_nodes(LINE, raw, LIMITS).verdict == "proven"
    widened = p._replace(T=float(np.float32(total)))
    assert cp.verify_between_nodes(LINE, widened, LIMITS).verdict == "proven"


@pytest.mark.parametrize(
    "ulps,accel", [(1, 1e10), (1, 1e38), (2, 2**24), (16, 1650000)]
)
def test_unresolved_device_span(ulps, accel):
    s = np.array([0.5, 0.5 + ulps * 2**-24], np.float32)
    x = np.array([1.0, 4.0], np.float32)
    u = np.array([accel], np.float32)
    total = np.float32((s[1] - s[0]) / 1.5)
    p = Profile(s, x, u, total, np.sqrt(x), u)
    traj = ta.ParametrizeConstAccel(
        LINE, s, p.sd, packed=np.r_[x, u, total].astype(float)
    )
    for value in (p, traj):
        with pytest.raises(ValueError, match="acceleration"):
            cp.verify_between_nodes(LINE, value, [V([2.01])])


def test_rounded_clock_curvature():
    path = ta.PolynomialPath([0, 0, 0.5], s_end=2)
    x = np.array([1.0, 1.0])
    u = np.array([0.0])
    p = Profile(np.array([0.0, 1.0]), x, u, 1.0, x, u)
    assert cp.verify_between_nodes(path, p, LIMITS).verdict == "proven"
    rounded = p._replace(T=float(np.nextafter(np.float32(1), np.float32(2))))
    assert cp.verify_between_nodes(path, rounded, [V([1])]).verdict == "sampled"


@pytest.mark.parametrize("dtype,index", [(np.float32, 149), (np.float64, 528)])
def test_interior_clock_speed(dtype, index):
    s = np.array([0, 0.001, index / 10001, 1], dtype)
    speed = np.array([0.125, 0.125, 1.5, 1.5], dtype)
    x = speed**2
    u = np.diff(x) / (2 * np.diff(s))
    times = np.cumsum(2 * np.diff(s) / (speed[:-1] + speed[1:]))
    profile = Profile(s, x, u, times[-1], speed, u)
    t = np.nextafter(times[1], dtype(0))
    assert cp.clock.evaluate(s, np.r_[x, u, times[-1]], t).w > 1.5
    report = cp.verify_between_nodes(LINE, profile, [V([1.5])])
    assert report.stages[1].verdict == "sampled"
    assert cp.verify_between_nodes(LINE, profile, [V([1.51])]).verdict == "proven"


def test_clock_reaches_acceleration_switch_early():
    s = np.array([0.0, 0.27, 1.0])
    path = ta.PiecewisePolynomialPath(s, [[1.0, 10.0], [0.0, 0.27]])
    speed = np.array([0.25, 0.5, 0.5])
    x = speed**2
    u = np.diff(x) / (2 * np.diff(s))
    total = np.cumsum(2 * np.diff(s) / (speed[:-1] + speed[1:]))[-1]
    traj = ta.ParametrizeConstAccel(path, s, speed, packed=np.r_[x, u, total])
    assert traj(np.nextafter(traj.times[1], 0), 2) > 3
    for limit, expected in [(1, "sampled"), (4, "proven")]:
        incoming, outgoing = cp.verify_between_nodes(path, traj, [A([limit])]).stages
        assert incoming.verdict == expected
        assert outgoing.verdict == "violated" and outgoing.witness == s[1]


def test_exact_clock_remainder_alignment():
    traj = ta.ParametrizeConstAccel(
        LINE, [0, 1], np.ones(2), packed=np.array([1.0, 1.0, 0.0, 1.0])
    )
    report = cp.verify_between_nodes(LINE, traj, LIMITS, remainders={"tangent": [1, 1]})
    assert report.verdict == "proven"


@pytest.mark.parametrize("packed", [False, True])
def test_remainder_switch_uses_active_acceleration(packed):
    s = np.array([1.0, 1.75, 2.5])
    path = ta.PiecewisePolynomialPath(s, [[0, 5], [1, 1], [0, 0.75]])
    speed = np.array([0.5, 1.0, 0.5])
    traj = ta.ParametrizeConstAccel(
        path, s, speed, packed=np.r_[speed**2, 0.5, -0.5, 2.0] if packed else None
    )
    rem = {
        "coefficients": [[[1, 0, 0, 0]], [[1, 7.5, 0, 0]]],
        "tangent": [0, 0],
        "curvature": [0, 0],
    }
    assert traj(np.nextafter(1.0, 0), 2) == 10.5
    for limit, expected in [(10, "sampled"), (11, "proven")]:
        report = cp.verify_between_nodes(path, traj, [A([limit])], remainders=rem)
        assert report.stages[0].verdict == expected


def test_curved_braking_to_rest():
    path = ta.PiecewisePolynomialPath([0, 1], [[[0.5]], [[1.0]], [[0.0]]])
    limits = [V([3]), A([4])]
    result = cp.retime(
        path, limits, gridpoints=np.linspace(0, 1, 11), v_start=1, v_end=0
    )
    relaxed = [V([3.1]), A([4.1])]
    assert cp.verify_between_nodes(path, result.profile, relaxed).verdict == "proven"
    assert cp.refine_grid(path, limits).termination == "Proven"


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_curved_position_quantization(dtype):
    ulp = float(np.finfo(dtype).eps)
    s = np.array([1, 1 + ulp], dtype)
    path = ta.PiecewisePolynomialPath(
        s, np.array([[[-0.25 / ulp]], [[1]], [[0]]], dtype)
    )
    x = np.array([1, 9], dtype)
    u = np.array([4 / ulp], dtype)
    total = dtype(ulp / 2)
    p = Profile(s, x, u, total, np.sqrt(x), u)
    state = cp.trajectory.evaluate(path, s, np.r_[x, u, total], dtype(ulp / 4))
    assert state.q_dot.item() == 2
    assert cp.verify_between_nodes(path, p, [V([1.7])]).verdict == "sampled"

    if dtype == np.float64:
        traj = ta.ParametrizeConstAccel(path, s, np.sqrt(x))
        assert cp.verify_between_nodes(path, traj, [V([1.7])]).verdict == "sampled"
        assert cp.verify_between_nodes(path, traj, [V([4])]).verdict == "proven"
        assert cp.verify_between_nodes(path, (s, x), [V([1.7])]).verdict == "proven"
        traj.times[-1] *= 2
        with pytest.raises(ValueError, match="timing"):
            cp.verify_between_nodes(path, traj, [V([4])])


@pytest.mark.parametrize(
    "length, speeds, rate, total, limit",
    [
        (
            2.642696724966617,
            [0.19480010486875682, 2.700442933427136],
            1.3725458709098215,
            1.8255439629842465,
            [-100, 13.50221466713568],
        ),
        (
            1.5569343186756854,
            [3.445193041429402, 0.7352123968009967],
            -3.638181035774168,
            0.7448724013404543,
            [3.6760619840049826, 100],
        ),
    ],
)
def test_fused_speed_limit(length, speeds, rate, total, limit):
    s, v = np.array([0.0, length]), np.array(speeds)
    path = ta.PiecewisePolynomialPath([-1, length + 2], np.array([[[5.0]], [[0.0]]]))
    t = np.nextafter(total, 0.0)
    fused = float(Fraction(v[0]) + Fraction(rate) * Fraction(t))
    assert limit[0] <= 5 * (v[0] + rate * t) <= limit[1]
    assert not limit[0] <= 5 * fused <= limit[1]
    u = np.array([rate])
    for value in (
        Profile(s, v * v, u, total, v, u),
        ta.ParametrizeConstAccel(path, s, v, packed=np.r_[v * v, u, total]),
        ta.ParametrizeConstAccel(path, s, v),
    ):
        assert cp.verify_between_nodes(path, value, [V([limit])]).verdict == "sampled"
        assert cp.verify_between_nodes(path, value, [V([20])]).verdict == "proven"
