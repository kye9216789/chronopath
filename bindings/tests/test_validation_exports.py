from fractions import Fraction
from itertools import accumulate, product

import numpy as np
import pytest

import chronopath as cp
import chronopath.toppra as ta
from chronopath.retime import Profile
from chronopath.toppra.constraint import (
    JointAccelerationConstraint as A,
    JointVelocityConstraint as V,
)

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
    for value in (r.profile, r.trajectory):
        assert cp.verify_between_nodes(LINE, value, LIMITS).verdict == "proven"
    with pytest.raises(ValueError, match="timing"):
        cp.verify_between_nodes(LINE, r.profile._replace(T=r.profile.T * 1.01), LIMITS)


def test_fp32_clock_boundary():
    s = np.array([0, 0.5, 1], np.float32)
    x = np.ones_like(s)
    u = np.zeros_like(s[:-1])
    edge = np.float32(1 + 2 * len(s) * np.finfo(np.float32).eps)
    profile = Profile(s, x, u, edge, x, u)
    assert cp.verify_between_nodes(LINE, profile, LIMITS).verdict == "proven"
    with pytest.raises(ValueError, match="timing"):
        cp.verify_between_nodes(
            LINE, profile._replace(T=np.nextafter(edge, np.float32(np.inf))), LIMITS
        )
