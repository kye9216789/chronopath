from fractions import Fraction

import numpy as np
import pytest

import chronopath as cp
import chronopath.toppra as ta
from chronopath.toppra.constraint import (
    JointAccelerationConstraint as A,
    JointVelocityConstraint as V,
    JointTorqueConstraint as Torque,
)

PROFILE = ([0, 1], [1, 1])


@pytest.mark.parametrize("factory", ["scipy", "chronopath"])
def test_knot_crossing(factory):
    scipy = pytest.importorskip("scipy.interpolate")
    s = np.array([0, 0.2, 0.75, 1])
    q = s + 2 * s**2 - 4 / 3 * s**3
    cls = scipy.CubicSpline if factory == "scipy" else ta.SplineInterpolator
    path = cls(s, q)
    assert cp.verify_between_nodes(path, PROFILE, [V([2.1]), A([5])]).proven_stages == 1
    assert np.max(path(s, 1)) < 1.9
    r = cp.verify_between_nodes(path, PROFILE, [V([1.9])])
    assert r.violated_stages == 1
    assert path(r.witness, 1) > 1.9
    assert isinstance(r.stages[0].exact_witness, Fraction)


def test_narrow_peak_missed_by_sampling():
    p = ta.PolynomialPath([0, 0, 3, -3])
    limits = [V([[-3, 1.0]])]
    assert cp.verify_between_nodes(p, PROFILE, limits).verdict == "proven"
    limits = [V([[-3, np.nextafter(1.0, 0.0)]])]
    r = cp.verify_between_nodes(p, PROFILE, limits, samples=1, depth=0)
    assert r.worst_sampled_margin >= 0
    assert r.verdict == "violated"
    t = r.stages[0].exact_witness
    assert 6 * t - 9 * t**2 > Fraction.from_float(limits[0].vlim[0, 1])


def test_remainder_and_sampling():
    def sine(s, order=0):
        return (np.sin(s), np.cos(s), -np.sin(s))[order]

    c = [V([1.1]), A([1.1])]
    assert cp.verify_between_nodes(sine, PROFILE, c).sampled_stages == 1
    r = cp.verify_between_nodes(
        sine, PROFILE, c, remainders={"tangent": [0, 1], "curvature": [-1, 0]}
    )
    assert r.verdict == "proven"
    assert (
        cp.verify_between_nodes(
            sine, PROFILE, c, remainders={"tangent": [0, 2], "curvature": [-1, 0]}
        ).verdict
        == "sampled"
    )

    def wave(s, order=0):
        return (
            np.sin(np.pi * s),
            np.pi * np.cos(np.pi * s),
            -(np.pi**2) * np.sin(np.pi * s),
        )[order]

    r = cp.verify_between_nodes(wave, PROFILE, [A([9])])
    assert r.verdict == "violated" and r.witness == 0.5
    with pytest.raises(ValueError):
        cp.verify_between_nodes(sine, PROFILE, c, remainders={"tangent": [0, 1]})


def test_torque():
    p = ta.PolynomialPath([0.0, 1.0])

    def torque(q, v, a):
        return a + np.sin(np.pi * q)

    c = [Torque(torque, [1.1])]
    assert cp.verify_between_nodes(p, PROFILE, c).verdict == "sampled"
    rem = {"effort": [[1, 1], [0, 0], [0, 1]]}
    assert cp.verify_between_nodes(p, PROFILE, c, remainders=rem).verdict == "proven"
    assert (
        cp.verify_between_nodes(p, PROFILE, [Torque(torque, [0.9])]).verdict
        == "violated"
    )


@pytest.mark.parametrize("scheme", ["collocation", "interpolation"])
def test_refine(scheme):
    p = ta.PolynomialPath([0, 1, 2, -4 / 3])
    limits = [V([1.9]), A([30])]
    r = cp.refine_grid(
        p, limits, gridpoints=[0, 1], v_start=1, v_end=1, scheme=scheme, budget=0.1
    )
    assert r.history[0].violations == 1
    assert r.termination == "Proven" and r.report.verdict == "proven"
    assert r.budget == "Met" and r.history[-1].gap["total"] <= 0.1
    assert not r.history[1].warm
    assert r.gridpoints.tolist() == [0, 0.5, 1]


def test_budget_rescales():
    p = ta.PolynomialPath([0, 1, 2, -4 / 3])
    r = cp.refine_grid(
        p, [V([1.9]), A([30])], gridpoints=[0, 1], v_start=1, v_end=1, budget=0.01
    )
    assert r.termination == "Proven" and len(r.history) > 2
    for h in r.history[1:]:
        assert h.mu * h.inequalities == pytest.approx(0.005)
        assert h.gap["total"] <= 0.01


def test_retime_opt_in():
    path = ta.PolynomialPath([0.0, 1.0])
    c = [V([2]), A([3])]

    def solve(**options):
        return cp.retime(path, c, gridpoints=np.linspace(0, 1, 9), **options)

    raw = solve()
    assert raw.diagnostics.internode is None
    r = solve(certify="enclose")
    assert r.diagnostics.internode == cp.verify_between_nodes(path, r.profile, c)
    np.testing.assert_array_equal(r.profile.x, raw.profile.x)
    assert solve(certify="sample").diagnostics.internode.proven_stages == 0
    with pytest.raises(ValueError, match="constant acceleration"):
        cp.verify_between_nodes(path, solve(parametrizer="spline"), c)


def test_rational_path_and_invalid_profiles():
    from chronopath.nurbs import DynamicNurbsPath

    p = DynamicNurbsPath(
        np.array([0.0, 0.0, 1.0, 1.0]),
        1,
        np.array([[0.0], [1.0]]),
        np.array([1.0, 2.0]),
    )
    c = [V([3.0])]
    assert cp.verify_between_nodes(p, PROFILE, c).verdict == "sampled"
    for x in ([0, 0], [np.nan, 1], [-1, 1]):
        with pytest.raises(ValueError):
            cp.verify_between_nodes(p, ([0, 1], x), c)


def test_override_is_not_certified_as_base_polynomial():
    class OtherPath(ta.PolynomialPath):
        def __call__(self, s, order=0):
            return 3 * np.sin(s) if order == 0 else 3 * np.cos(s)

    p = OtherPath([0.0, 1.0])
    assert cp.verify_between_nodes(p, PROFILE, [V([2])]).verdict == "violated"
    assert cp.verify_between_nodes(p, PROFILE, [V([4])]).verdict == "sampled"


def test_terminal_knot_includes_right_hand_value():
    p = ta.PiecewisePolynomialPath([0.0, 1.0, 2.0], [[1.0, 3.0], [0.0, 1.0]])
    r = cp.verify_between_nodes(p, PROFILE, [V([2])])
    assert r.verdict == "violated" and r.witness == 1.0
    refined = cp.refine_grid(p, [V([3.0]), A([10.0])], gridpoints=[0.0, 2.0])
    assert refined.gridpoints.tolist() == [0.0, 1.0, 2.0]
