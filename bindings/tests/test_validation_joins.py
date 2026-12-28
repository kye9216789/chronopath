from fractions import Fraction
from importlib.util import find_spec

import chronopath as cp
import chronopath.toppra as ta
import numpy as np
import pytest
from chronopath.retime import Profile
from chronopath.toppra.constraint import JointAccelerationConstraint as A
from chronopath.toppra.constraint import JointTorqueConstraint as Torque
from chronopath.toppra.constraint import JointVelocityConstraint as V

KNOTS = [0, 0.5, 1]
LIMITS = [V([2]), A([1])]


def make_path(factory, slope, position):
    c = [[1, slope], [0, position]]
    if factory == "scipy":
        return pytest.importorskip("scipy.interpolate").PPoly(c, KNOTS)
    return ta.PiecewisePolynomialPath(KNOTS, c)


def exports(path, s, x):
    speed = np.sqrt(x)
    u = np.diff(x) / (2 * np.diff(s))
    total = np.cumsum(2 * np.diff(s) / (speed[:-1] + speed[1:]))[-1]
    yield s, x
    yield Profile(s, x, u, total, speed, u)
    yield ta.ParametrizeConstAccel(path, s, speed)
    yield ta.ParametrizeConstAccel(path, s, speed, packed=np.r_[x, u, total])


def assert_join(report, stage, expected):
    assert report.verdict == expected
    if expected == "violated":
        assert report.violated_stages == 1
        assert report.stages[stage].exact_witness == Fraction(1, 2)
        assert report.stages[stage].witness == 0.5
    else:
        assert report.witness is None


@pytest.mark.parametrize("factory", ["scipy", "native"])
@pytest.mark.parametrize("grid", [KNOTS, [0, 0.25, 0.75, 1], [0, 1]])
@pytest.mark.parametrize("slope,position", [(1, 1.5), (-1, 0.5), (1, 0.5)])
def test_moving_join(factory, grid, slope, position):
    path = make_path(factory, slope, position)
    stage = int(np.searchsorted(grid[1:-1], 0.5, side="right"))
    expected = "proven" if (slope, position) == (1, 0.5) else "violated"
    for value in exports(path, np.array(grid), np.ones(len(grid))):
        assert_join(
            cp.verify_between_nodes(path, value, LIMITS, samples=2), stage, expected
        )
    result = cp.refine_grid(
        path, [V([2]), A([3])], gridpoints=grid, v_start=1, v_end=1, max_rounds=0
    )
    assert (result.termination == "Proven") == (expected == "proven")
    refined_stage = int(np.searchsorted(result.gridpoints[1:-1], 0.5, side="right"))
    assert_join(result.report, refined_stage, expected)


@pytest.mark.parametrize("factory", ["scipy", "native"])
@pytest.mark.parametrize("position", [0.5, 1.5])
def test_stop_only_removes_velocity_jump(factory, position):
    path = make_path(factory, -1, position)
    for value in exports(path, np.array(KNOTS), np.array([1.0, 0.0, 1.0])):
        report = cp.verify_between_nodes(path, value, LIMITS)
        assert_join(report, 1, "proven" if position == 0.5 else "violated")


@pytest.mark.parametrize("factory", ["scipy", "native"])
def test_limit_order_and_remainders(factory):
    moving = (KNOTS, [1, 1, 1])
    corner = make_path(factory, -1, 0.5)
    jump = make_path(factory, 1, 1.5)
    rem = {"tangent": [-1, 1], "curvature": [0, 0]}
    assert_join(cp.verify_between_nodes(corner, moving, [V([2])]), 1, "proven")
    assert_join(
        cp.verify_between_nodes(jump, moving, [V([2])], remainders=rem), 1, "violated"
    )
    assert_join(
        cp.verify_between_nodes(corner, moving, LIMITS, remainders=rem), 1, "violated"
    )
    torque = Torque(lambda q, v, a: a, [2])
    effort = {"effort": [[-1, 1], [0, 0], [0, 0]]}
    assert_join(
        cp.verify_between_nodes(corner, moving, [torque], remainders=effort),
        1,
        "violated",
    )


@pytest.mark.parametrize("factory", ["scipy", "native"])
@pytest.mark.parametrize("grid", [[0, 1], [0, 0.2, 0.75, 1]])
def test_spline_rounding(factory, grid):
    knots = np.array([0, 0.2, 0.75, 1])
    scipy = pytest.importorskip("scipy.interpolate")
    cls = scipy.CubicSpline if factory == "scipy" else ta.SplineInterpolator
    path = cls(knots, knots + 2 * knots**2 - 4 / 3 * knots**3)
    limits = [V([4]), A([10])]
    for value in exports(path, np.array(grid), np.ones(len(grid))):
        assert_join(cp.verify_between_nodes(path, value, limits), 0, "sampled")
    result = cp.refine_grid(
        path, limits, gridpoints=grid, v_start=1, v_end=1, max_rounds=0, mu=1
    )
    assert result.termination != "Proven"
    assert result.report.verdict == "sampled"


@pytest.mark.parametrize("factory", ["scipy", "native"])
def test_small_residuals_and_exact_motion(factory):
    for slope, position in [(np.nextafter(1.0, 2), 0.5), (1, np.nextafter(0.5, 1))]:
        path = make_path(factory, slope, position)
        assert_join(
            cp.verify_between_nodes(path, (KNOTS, [1, 1, 1]), LIMITS), 1, "sampled"
        )
    path = make_path(factory, -1, 0.5)
    tiny = np.nextafter(0.0, 1)
    assert_join(
        cp.verify_between_nodes(path, (KNOTS, [1, tiny, 1]), LIMITS), 1, "violated"
    )
    assert_join(
        cp.verify_between_nodes(path, ([0, 0.5], [1, 1]), LIMITS), 0, "violated"
    )
    assert_join(cp.verify_between_nodes(path, ([0.5, 1], [1, 1]), LIMITS), 0, "proven")


def test_vector_joins_with_multiple_knots_in_one_stage():
    path = ta.PiecewisePolynomialPath(
        [0, 0.25, 0.5, 1],
        [[[1, 0], [1, 0], [1, 0]], [[0, 0], [0.25, np.nextafter(0.0, 1)], [0.5, 1]]],
        axis=1,
    )
    for end, expected in [(0.375, "sampled"), (1, "violated")]:
        report = cp.verify_between_nodes(path, ([0, end], [1, 1]), [V([2, 2])])
        assert_join(report, 0, expected)


@pytest.mark.parametrize("name", [name for name in ("torch", "jax") if find_spec(name)])
@pytest.mark.parametrize(
    "dtype", ["float64", "float32"] if cp.has_cuda() else ["float64"]
)
def test_tensor_exports(name, dtype):
    if name == "torch":
        import torch

        device = "cuda" if cp.has_cuda() else "cpu"
        check_exports(
            lambda a: torch.tensor(a, dtype=getattr(torch, dtype), device=device),
            device,
        )
    else:
        import jax

        device = jax.devices("gpu" if cp.has_cuda() else "cpu")[0]
        with jax.enable_x64(True), jax.default_device(device):
            check_exports(
                lambda a: jax.numpy.asarray(a, dtype=dtype),
                "cuda" if cp.has_cuda() else "cpu",
            )


def check_exports(array, backend):
    for slope, position, expected in [
        (1, 1.5, "violated"),
        (-1, 0.5, "violated"),
        (1, 0.5, "proven"),
    ]:
        path = ta.PiecewisePolynomialPath(
            array(KNOTS), array([[[1], [slope]], [[0], [position]]])
        )
        for nodes in (8, 9):
            result = cp.retime(
                path,
                [V([2]), A([3])],
                gridpoints=np.linspace(0, 1, nodes),
                mu=0.01,
                backend=backend,
            )
            assert result.status == "Ok"
            for value in (result.profile, result.trajectory):
                report = cp.verify_between_nodes(path, value, [V([4]), A([6])])
                assert_join(report, (nodes - 1) // 2, expected)


@pytest.mark.parametrize("factory", ["scipy", "native"])
@pytest.mark.parametrize("slope,position", [(1, 1), (2, 1), (-1, None), (1, None)])
def test_clock_reaches_join_beyond_terminal_grid(factory, slope, position):
    knot = np.nextafter(0.21, 1.0)
    knots = [0, knot, 1]
    c = [[1, slope], [0, knot if position is None else position]]
    if factory == "scipy":
        path = pytest.importorskip("scipy.interpolate").PPoly(c, knots)
    else:
        path = ta.PiecewisePolynomialPath(knots, c)
    grid = np.array([0.0, 0.21])
    pair, profile, default, packed = exports(path, grid, np.array([1.0, 0.0]))
    limits = [A([6])] if slope == -1 else [V([2])]
    assert cp.verify_between_nodes(path, pair, limits).verdict == "proven"
    times = np.array([np.nextafter(0.42, 0), 0.42])
    for trajectory in (default, packed):
        positions = cp.clock.evaluate(grid, trajectory.packed, times)[0]
        np.testing.assert_array_equal(positions, [knot, grid[-1]])
        if position is not None:
            assert abs(np.diff(path(positions))[0]) > 2 * np.diff(times)[0]
    for value in (profile, default, packed):
        expected = "proven" if position is None and slope == 1 else "sampled"
        assert cp.verify_between_nodes(path, value, limits).verdict == expected


@pytest.mark.parametrize("remainders", [None, {"tangent": [0, 0]}])
def test_unsupported_polynomial_joins(remainders):
    ppoly = pytest.importorskip("scipy.interpolate").PPoly
    for path in (
        ppoly([[0, 1, 1]], [0, 0.5, 0.5, 1]),
        ppoly([[1, 0]], [1, 0.5, 0]),
        ppoly([[0, 1]], KNOTS, extrapolate="periodic"),
        ppoly([[0]], [0, 0.5], extrapolate=True),
    ):
        report = cp.verify_between_nodes(
            path, ([0, 1], [1, 1]), [V([1])], remainders=remainders
        )
        assert report.verdict == "sampled"


def assert_unsupported(path, constraints, speed=1.0):
    grid = [0.0, 1.0]
    options = dict(gridpoints=grid, v_start=speed, v_end=speed)
    for method in ("enclose", "sample"):
        with pytest.raises(ValueError, match="one constraint per joint limit type"):
            cp.retime(path, constraints, certify=method, **options)
        with pytest.raises(ValueError, match="one constraint per joint limit type"):
            cp.verify_between_nodes(path, (grid, [speed**2] * 2), constraints, method=method)
    with pytest.raises(ValueError, match="one constraint per joint limit type"):
        cp.refine_grid(path, constraints, max_rounds=0, **options)


@pytest.mark.parametrize(
    "path,speed,status",
    [
        (ta.PolynomialPath([0.0, 1.0, 3.0, -2.0]), 1.0, "Ok"),
        (ta.PolynomialPath([0.0, 1.0]), 2.0, "Infeasible"),
        (
            ta.PiecewisePolynomialPath(KNOTS, [[-4, 0], [3, 0], [1, 1], [0, 0.75]]),
            1.0,
            "Ok",
        ),
    ],
)
def test_borrowed_velocity_limits(path, speed, status):
    loose = V([4])
    loose.compute_constraint_params = V([1]).compute_constraint_params
    assert_unsupported(path, [loose], speed)
    result = cp.retime(path, [loose], gridpoints=[0, 1], v_start=speed, v_end=speed)
    assert result.status == status


@pytest.mark.parametrize("limit", [V, A, lambda bound: Torque(lambda q, v, a: a, bound)])
@pytest.mark.parametrize("bound_method", [True, False])
def test_canonical_override_calls(limit, bound_method):
    path = ta.PolynomialPath([0.0, 1.0])
    loose, tight = limit([4]), limit([1])
    calls = []

    def callback(path, grid):
        calls.append(path)
        return tight.compute_constraint_params(path, grid)

    if bound_method:
        loose.compute_constraint_params = tight.compute_constraint_params
    else:
        loose.compute_constraint_params = callback
    assert_unsupported(path, [loose])
    assert not calls
    result = cp.retime(path, [loose], gridpoints=[0, 1], v_start=1, v_end=1)
    assert result.status == "Ok"
    if not bound_method:
        assert len(calls) == 1


def test_unsupported_families_preflight():
    c = ta.constraint
    path = ta.PolynomialPath([0.0, 1.0])

    def unexpected(*args):
        pytest.fail("unexpected constraint callback")

    base = A([2])
    base.compute_constraint_params = unexpected
    assert_unsupported(path, [V([2]), c.RobustLinearConstraint(base, [0, 0, 0])])
    for constraint in (
        c.JointVelocityConstraintVarying(unexpected),
        c.SecondOrderConstraint(unexpected, unexpected, unexpected, 1),
        c.LinearConstraint(),
        c.ConicConstraint(),
    ):
        constraint.compute_constraint_params = unexpected
        assert_unsupported(path, [A([2]), constraint])


def test_native_velocity_certificates():
    path = ta.PolynomialPath([0.0, 1.0, 3.0, -2.0])
    options = dict(gridpoints=[0, 1], v_start=1, v_end=1, certify="enclose")
    tight = cp.retime(path, [V([1])], **options).diagnostics.internode
    assert_join(tight, 0, "violated")
    assert tight.worst_sampled_margin == -1.5
    loose = cp.retime(path, [V([4])], **options).diagnostics.internode
    assert loose.verdict == "proven"
