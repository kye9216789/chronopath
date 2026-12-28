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
    limits = [V([2.1]), A([5])]
    assert cp.verify_between_nodes(path, PROFILE, limits).verdict == "sampled"
    exact = cls([0, 0.5, 1], [0, 0.25, 1])
    assert cp.verify_between_nodes(exact, PROFILE, limits).verdict == "proven"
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


def test_periodic_terminal_is_sampled():
    si = pytest.importorskip("scipy.interpolate")
    knots = [0, 0.5, 1]
    for path, limit in (
        (si.PPoly([[3, 0], [0, 0]], knots, extrapolate="periodic"), 2),
        (si.CubicSpline(knots, [0, 1, 0.5], extrapolate="periodic"), 3),
    ):
        grid = knots[1:]
        r = cp.verify_between_nodes(path, (grid, [1, 1]), [V([limit])])
        assert r.verdict == "violated" and r.witness == 1
        assert r.stages[0].exact_witness is None
        with pytest.raises(ValueError, match="polynomial"):
            cp.refine_grid(path, [V([limit])], gridpoints=grid)


def test_unsupported_polynomial_domains():
    si = pytest.importorskip("scipy.interpolate")
    for path in (
        si.PPoly([[2], [0]], [0, 0.5], extrapolate=True),
        si.PPoly([[1], [0]], [1, 0]),
        ta.SplineInterpolator([0], [1]),
    ):
        assert cp.verify_between_nodes(path, PROFILE, [V([3])]).verdict == "sampled"
        with pytest.raises(ValueError, match="polynomial"):
            cp.refine_grid(path, [V([3])], gridpoints=PROFILE[0])


@pytest.mark.parametrize("attr", ["jets", "__call__"])
def test_instance_override(attr):
    p = ta.PolynomialPath([0, 1])
    setattr(p, attr, getattr(p, attr))
    assert cp.verify_between_nodes(p, PROFILE, [V([2])]).verdict == "sampled"
    with pytest.raises(ValueError):
        cp.refine_grid(p, [V([2])])


@pytest.mark.parametrize("key", ["samples", "depth"])
@pytest.mark.parametrize("value", [True, False, 1.5])
def test_integer_options(key, value):
    with pytest.raises(ValueError):
        cp.verify_between_nodes(
            ta.PolynomialPath([0, 1]), PROFILE, [V([2])], **{key: value}
        )


def test_witness_at_left_limit_and_between_floats():
    si = pytest.importorskip("scipy.interpolate")
    path = si.PPoly([[2, 0], [0, 0], [0, 0.5]], [0, 0.5, 1])
    r = cp.verify_between_nodes(path, PROFILE, [V([1.5])], samples=1)
    assert 0.375 < r.witness < 0.5 and path(r.witness, 1) > 1.5
    h = 2.0**-52
    path = si.PPoly([[-2 / h**2], [3 / h], [0], [0]], [1, 1 + h])
    r = cp.verify_between_nodes(path, (path.x, [1, 1]), [V([1])], samples=1)
    assert r.verdict == "violated" and r.witness is None
    assert r.stages[0].exact_witness == 1 + Fraction(1, 2**53)


@pytest.mark.parametrize("sign", [-1, 1])
def test_rounded_speed_cannot_overrule_exact_sign(sign):
    a = sign * 657 / 128
    p = ta.PolynomialPath([0, a])
    limit = 7.258893050618152
    assert Fraction(limit) ** 2 > 2 * Fraction(a) ** 2
    for kwargs in (
        {},
        {"method": "sample"},
        {"remainders": {"tangent": [a, a]}},
        {"remainders": {"coefficients": [a, 0, 0, 0], "tangent": [0, 0]}},
    ):
        r = cp.verify_between_nodes(p, ([0, 1], [2, 2]), [V([limit])], **kwargs)
        assert r.verdict == ("sampled" if "method" in kwargs else "proven")
        assert r.worst_sampled_margin >= 0
        lower = np.nextafter(limit, 0)
        assert (
            cp.verify_between_nodes(p, ([0, 1], [2, 2]), [V([lower])], **kwargs).verdict
            == "violated"
        )


def test_torque_axis_one():
    path = ta.PiecewisePolynomialPath(
        [0.0, 1.0], np.array([[[1.0, 4.0]], [[0.0, 0.0]]]), axis=1
    )
    for limits, expected in (([2, 5], "sampled"), ([2, 3], "violated")):
        torque = Torque(lambda q, v, a: a, limits)
        r = cp.verify_between_nodes(path, ([0, 1], [1, 3]), [torque], samples=1)
        assert r.verdict == expected


def test_acceleration_switch_is_half_open():
    grid = [0.0, 1.0, 2.0]
    path = ta.PiecewisePolynomialPath(grid, [[0, 0.5], [1, 1], [0, 1]])
    constraint = A(
        [[-2.0, 1.0]],
        discretization_scheme=ta.constraint.DiscretizationType.Collocation,
    )
    rem = {
        "coefficients": [[[1, 0, 0, 0]], [[1, 1, 0, 0]]],
        "tangent": [0, 0],
        "curvature": [0, 0],
    }
    for kwargs in ({}, {"method": "sample"}, {"remainders": rem}):
        r = cp.verify_between_nodes(path, (grid, [0, 1, 0]), [constraint], **kwargs)
        assert r.verdict == ("sampled" if "method" in kwargs else "proven")
        assert r.worst_sampled_margin == 0.5
    r = cp.retime(path, [V([3]), constraint], gridpoints=grid, certify="sample")
    assert r.diagnostics.internode.verdict == "sampled"


@pytest.mark.parametrize("scheme", ["collocation", "interpolation"])
def test_refine_terminal_jump(scheme):
    p = ta.PiecewisePolynomialPath([0.0, 1.0, 2.0], [[1.0, 100.0], [0.0, 1.0]])
    r = cp.refine_grid(p, [V([10]), A([10])], gridpoints=[0, 0.5, 1], scheme=scheme)
    assert r.termination == "Proven" and len(r.history) == 1
    assert abs(100 * r.profile.u[-1]) <= 10


@pytest.mark.parametrize("iterations", [1, 2])
def test_iteration_limit(iterations):
    r = cp.refine_grid(
        ta.PolynomialPath([0, 1]),
        [V([2]), A([3])],
        gridpoints=np.linspace(0, 1, 9),
        max_iterations=iterations,
    )
    assert r.termination == "Nonconverged(IterationLimit)"


def test_packed_trajectory_clock():
    path = ta.PolynomialPath([0, 1], 0, 4)
    duration = 2 / (1 + np.sqrt(3))

    def trajectory(u, total):
        return ta.ParametrizeConstAccel(
            path, [0, 1], np.sqrt([1.0, 3.0]), packed=np.array([1.0, 3.0, u, total])
        )

    for traj in (
        trajectory(1, 1.1),
        trajectory(1 + 5e-13, duration),
        trajectory(np.nextafter(1.0, 2.0), duration),
        trajectory(1, np.nextafter(duration, 1)),
    ):
        with pytest.raises(ValueError, match="packed"):
            cp.verify_between_nodes(path, traj, [V([2])])
    traj = trajectory(1, duration)
    assert cp.verify_between_nodes(path, traj, [V([2])]).verdict == "proven"
    traj.times[0] = 0.1
    with pytest.raises(ValueError, match="timing"):
        cp.verify_between_nodes(path, traj, [V([2])])


def test_independently_rounded_solver_exports():
    paths = [ta.PolynomialPath([0, slope]) for slope in (1, 1.5)]
    limits = [V([2]), A([3])]
    batch = cp.retime(paths, limits, gridpoints=np.linspace(0, 1, 5), certify="enclose")
    assert all(r.diagnostics.internode.verdict == "proven" for r in batch)
    for count in (30, 100):
        r = cp.retime(
            paths[0], limits, gridpoints=np.linspace(0, 1, count), certify="enclose"
        )
        assert r.diagnostics.internode.verdict == "proven"


@pytest.mark.parametrize(
    "coefficients,profile,constraint,limit,remainder",
    [
        (
            [0, 0.01, 0.94, 0.1],
            PROFILE,
            V,
            2.19,
            {"tangent": [0.01, np.nextafter(2.19, np.inf)]},
        ),
        (
            [0, 0.03],
            ([0, 0.03], [1e-16, 31]),
            A,
            15.5,
            {"tangent": [0.03, 0.03], "curvature": [-1, 1]},
        ),
    ],
)
def test_polynomial_sample_sign(coefficients, profile, constraint, limit, remainder):
    path = ta.PolynomialPath(coefficients)
    for options, expected in (
        ({"method": "sample"}, "sampled"),
        ({"remainders": remainder}, "sampled"),
        ({}, "proven"),
    ):
        report = cp.verify_between_nodes(
            path, profile, [constraint([limit])], **options
        )
        assert report.verdict == expected
        assert report.worst_sampled_margin == 0
        lower = constraint([np.nextafter(limit, 0)])
        assert (
            cp.verify_between_nodes(path, profile, [lower], **options).verdict
            == "violated"
        )


@pytest.fixture(params=["torch", "jax"])
def tensor(request):
    xp = pytest.importorskip(request.param)
    if request.param == "jax":
        with xp.enable_x64(True):
            yield lambda values: xp.numpy.asarray(values, dtype=xp.numpy.float64)
    else:
        yield lambda values: xp.tensor(values, dtype=xp.float64, device="cpu")


@pytest.mark.parametrize("nodes", [9, 30, 100])
def test_tensor_certification(tensor, nodes):
    path = ta.PiecewisePolynomialPath(tensor([0, 1]), tensor([[[1]], [[0]]]))
    limits = [V([2]), A([3])]
    grid = np.linspace(0, 1, nodes)
    result = cp.retime(path, limits, gridpoints=grid, mu=0.01, certify="enclose")
    assert result.diagnostics.internode.verdict == "proven"
    traj = result.trajectory
    assert cp.verify_between_nodes(path, traj, limits).verdict == "proven"
    refined = cp.refine_grid(path, limits, gridpoints=grid, mu=0.01)
    assert refined.termination == "Proven" and refined.report.verdict == "proven"
    times = np.asarray(traj.times).copy()
    times[1] = np.nextafter(times[1], np.inf)
    traj.times = tensor(times)
    with pytest.raises(ValueError, match="timing"):
        cp.verify_between_nodes(path, traj, limits)


def test_tensor_nonfinite_limit(tensor):
    path = ta.PolynomialPath([0, 1])
    limit = V(tensor([[-np.inf, np.nextafter(1.0, 0)]]))
    with pytest.raises(ValueError, match="nonfinite"):
        cp.verify_between_nodes(path, PROFILE, [limit])
