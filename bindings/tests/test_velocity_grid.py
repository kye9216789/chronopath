import math
from fractions import Fraction

import numpy as np
import pytest

import chronopath as cp
from chronopath.enclosed import EnclosedPath
from chronopath.grid import refine_velocity_grid
from chronopath.toppra import PiecewisePolynomialPath, PolynomialPath
from chronopath.toppra.constraint import JointVelocityConstraintVarying as Varying

LINE = PolynomialPath([0, 1])


def refine(row, path=LINE, **options):
    defaults = dict(
        gridpoints=path.path_interval, max_points=17, max_rounds=10, atol=0.01
    )
    return refine_velocity_grid(path, row, **(defaults | options))


def constant(band):
    return Varying(lambda s: band, vlim_interval=lambda a, b: (band, band))


def dip(start, end):
    def bounds(a, b):
        low = 0.5 if a <= end and b >= start else 2.0
        high = 0.5 if start < a and b < end else 2.0
        return [[-high, low]], [[-low, high]]

    return Varying(lambda s: [0.5 if start < s < end else 2.0], vlim_interval=bounds)


@pytest.mark.parametrize("start,end", [(0.006, 0.009), (0.706, 0.709)])
def test_hidden_dip(start, end):
    row = dip(start, end)
    grid = refine(row)
    assert grid.status == "sampled" and grid.stop_reason == "tolerance"
    assert grid.probes == 3 and grid.history[0].max_score == 0
    bounded = refine(row, mode="interval", caps=True, max_points=33)
    assert any(start < s < end for s in bounded.grid)
    assert bounded.xbound[:, 1].min() == 0.25
    assert bounded.stop_reason == "max_rounds"


def test_default_verifier_misses_half_unit_overspeed():
    row = dip(0.006, 0.009)
    for constraint in (Varying(row.vlim_func), row):
        pair = ([0, 1], [1, 1])
        missed = cp.verify_between_nodes(LINE, pair, [constraint])
        assert missed.verdict == "sampled" and missed.worst_sampled_margin == 1.0
        found = cp.verify_between_nodes(LINE, pair, [constraint], samples=999)
        assert found.verdict == "violated" and found.witness == 0.007
        assert found.worst_sampled_margin == -0.5


@pytest.mark.parametrize("sign", [-1, 1])
def test_both_columns_and_joints_cache_and_ties(sign):
    calls = []

    def band(s):
        calls.append(s)
        return [[-1, 1], [-2 - s, 2] if sign < 0 else [-2, 2 + s]]

    result = refine(
        Varying(band),
        PolynomialPath([[0, 1], [0, -1]]),
        gridpoints=[0, 0.5, 1],
        max_points=4,
    )
    assert result.stop_reason == "max_points"
    np.testing.assert_array_equal(result.grid, [0, 0.25, 0.5, 1])
    assert len(calls) == len(set(calls)) == result.probes == 7
    assert [r.max_score for r in result.history] == [0.5, 0.5]
    assert [r.points for r in result.history] == [3, 4]


def test_nonuniform_binary_midpoint():
    a = 1.0
    unit = math.ulp(a)
    path = PolynomialPath([0, 1], a, a + 3 * unit)
    result = refine(
        Varying(lambda s: [1.0 if s == a + 3 * unit else 2.0]), path, max_rounds=0
    )
    assert result.history[0].max_score == 3
    assert result.stop_reason == "max_rounds"


def test_events_knots_and_budget():
    path = PiecewisePolynomialPath([0, 0.25, 1], [[1, 1], [0, 0.25]])
    row = constant([[-1, 1]])
    with pytest.raises(ValueError, match="mandatory"):
        refine(row, path, events=[0.75, 0.5], max_points=4)
    result = refine(row, path, events=[0.75, 0.5, 0.25, 0.5], max_points=5)
    np.testing.assert_array_equal(result.grid, np.linspace(0, 1, 5))


@pytest.mark.parametrize(
    "options",
    [
        dict(gridpoints=[0, 0.9]),
        dict(gridpoints=[0, 0.5, 0.5, 1]),
        dict(gridpoints=[0, np.nan, 1]),
        dict(events=[-1]),
        dict(events=[np.inf]),
        dict(events=[[0.25]]),
        dict(atol=0),
        dict(atol=-1),
        dict(atol=np.inf),
        dict(atol=np.nan),
        dict(atol=True),
        dict(max_rounds=True),
        dict(max_rounds=-1),
        dict(max_rounds=1.5),
        dict(max_points=True),
        dict(max_points=-1),
        dict(max_points=2.0),
        dict(max_points=1),
        dict(mode="other"),
        dict(caps=True),
        dict(caps=1),
    ],
)
def test_invalid_options(options):
    with pytest.raises(ValueError):
        refine(constant([[-1, 1]]), **options)


def test_invalid_providers():
    with pytest.raises(TypeError, match="Varying"):
        refine(None)
    with pytest.raises(ValueError, match="vlim_interval"):
        refine(Varying(lambda s: [1]), mode="interval")
    with pytest.raises(ValueError, match="dimension"):
        refine(Varying(lambda s: [1, 2]))


@pytest.mark.parametrize(
    "bad",
    [
        ([[-2, 1]], [[-3, 2]]),
        ([[-2, 1]], [[-1, 2], [-1, 2]]),
        ([[-2, 2]], [[-2, 2]]),
        ([[-2, 1]], [[np.nan, 2]]),
    ],
)
def test_dishonest_or_invalid_box(bad):
    with pytest.raises(ValueError, match="envelope"):
        refine(
            Varying(lambda s: [1 if s == 0.5 else 2], vlim_interval=lambda a, b: bad),
            mode="interval",
        )


def test_ancestor_box_contradicted_later():
    row = Varying(
        lambda s: [0.5 if s == 0.25 else 2],
        vlim_interval=lambda a, b: ([[-2, 1]], [[-1, 2]])
        if b - a == 1
        else ([[-2, 0.5]], [[-0.5, 2]]),
    )
    with pytest.raises(ValueError, match="inconsistent"):
        refine(row, mode="interval")


def test_jump_empty_common_band_has_priority():
    def limit(s):
        return [[-2.0, -1.0]] if s < 0.25 else [[1.0, 2.0]]

    def box(a, b):
        if a >= 0.5:
            return [[-20.0, 2.0]], [[1.0, 20.0]]
        return limit(math.nextafter(a, -math.inf)), limit(b)

    result = refine(
        Varying(limit, vlim_interval=box),
        gridpoints=[0, 0.5, 1],
        mode="interval",
        atol=30,
        max_points=4,
    )
    assert result.status == "unresolved" and result.stop_reason == "max_points"
    assert result.history[-1].unresolved == 2 and 0.25 in result.grid


def test_adjacent_and_one_sided():
    row = constant([[-np.inf, 2.0]])
    assert refine(row).history[0].max_score == 0
    assert refine(row, mode="interval").stop_reason == "tolerance"
    with pytest.raises(ValueError, match="finite"):
        refine(row, mode="interval", caps=True)
    path = PolynomialPath([0, 1], 1.0, math.nextafter(1.0, 2.0))
    result = refine(row, path)
    assert result.stop_reason == "no_interior" and result.probes == 2


@pytest.mark.parametrize("band", [[[0.1, 2]], [[-2, -0.1]]])
def test_positive_speed_requirement(band):
    with pytest.raises(ValueError, match="containing zero"):
        refine(constant(band), mode="interval", caps=True)


@pytest.mark.parametrize("limit", [1e-200, 1e200])
def test_unrepresentable_squared_cap(limit):
    with pytest.raises(ValueError, match="flow"):
        refine(constant([[-limit, limit]]), mode="interval", caps=True)


def test_reverse_and_directed_rounding():
    result = refine(
        constant([[-1.0, 2.0]]), PolynomialPath([0, -3]), mode="interval", caps=True
    )
    for cap in result.xbound[:, 1]:
        assert Fraction(cap) <= Fraction(1, 9) < Fraction(math.nextafter(cap, math.inf))


def test_incident_caps_and_vanishing_tangents():
    path = PiecewisePolynomialPath([0, 0.5, 1], [[3, -1], [0, 1.5]])
    limits = constant([[-1.0, 6.0]])
    result = refine(limits, path, mode="interval", caps=True)
    np.testing.assert_array_equal(result.xbound[:, 1], [1, 1, 1])
    incoming = refine(constant([[-2.0, 3.0]]), path, mode="interval", caps=True)
    np.testing.assert_array_equal(incoming.xbound[:, 1], [1, 1, 1])
    zero = refine(limits, PolynomialPath([1]), mode="interval", caps=True)
    assert zero.cap_constraint(v_start=1, v_end=1) is None
    curved = PolynomialPath([0, 0, 3, -2])
    result = refine(limits, curved, mode="interval", caps=True)
    assert result.xbound[0, 1] <= (6 / 1.5) ** 2
    with pytest.raises(ValueError, match="certified"):
        refine(limits, PolynomialPath([0, 1, 2, 3, 4, 5]), mode="interval", caps=True)


def test_enclosed_path():
    class Line:
        path_interval = (0.0, 1.0)
        dof = 1

        def __call__(self, s, order):
            return (s, np.ones_like(s), np.zeros_like(s))[order][..., None]

    path = EnclosedPath(
        Line(),
        breaks=(0.0, 0.25, 1.0),
        joins=((True, True),),
        bounds=lambda a, b: (np.ones((1, 2)), np.zeros((1, 2))),
    )
    result = refine(constant([[-1.0, 2.0]]), path, mode="interval", caps=True)
    np.testing.assert_array_equal(result.grid, [0, 0.25, 1])
    np.testing.assert_array_equal(result.xbound[:, 1], [4, 4, 4])


def test_stop_and_endpoint_conflict():
    result = refine(constant([[-1, 0]]), mode="interval", caps=True)
    with pytest.raises(ValueError, match="endpoint"):
        result.cap_constraint(v_start=1, v_end=0)
    with pytest.raises(ValueError, match="forced stops"):
        result.cap_constraint(v_start=0, v_end=0)


def test_separate_original_recheck():
    row = dip(0.39, 0.41)
    refined = refine(
        row, gridpoints=np.linspace(0, 1, 9), mode="interval", caps=True, max_rounds=0
    )
    np.testing.assert_array_equal(
        refined.xbound[:, 1], [4, 4, 4, 0.25, 0.25, 4, 4, 4, 4]
    )
    options = dict(v_start=1.0, v_end=1.0, safety_margin=0.2)
    result = cp.retime(
        LINE,
        [row, refined.cap_constraint(**options)],
        gridpoints=refined.grid,
        **options,
    )
    assert result.status == "Ok"
    report = cp.verify_between_nodes(
        LINE, result.trajectory, [row], method="enclose", strict_enclose=True
    )
    assert report.verdict == "proven"


def test_random_quartic_caps_against_independent_derivative():
    rng = np.random.default_rng(7543)
    limits = constant([[-1.0, 2.0], [-3.0, 0.5]])
    for coefficients in rng.normal(size=(12, 2, 5)):
        result = refine(
            limits,
            PolynomialPath(coefficients),
            gridpoints=np.linspace(0, 1, 9),
            mode="interval",
            caps=True,
        )
        s = np.linspace(0, 1, 1025)
        speed = np.sqrt(np.interp(s, result.grid, result.xbound[:, 1]))
        velocity = np.stack(
            [np.polynomial.Polynomial(c).deriv()(s) * speed for c in coefficients],
            axis=1,
        )
        assert np.all(velocity >= [-1.0, -3.0]) and np.all(velocity <= [2.0, 0.5])


def test_nonzero_endpoint_margin_conflict():
    result = refine(constant([[-1.0, 1.0]]), mode="interval", caps=True)
    with pytest.raises(ValueError, match="endpoint"):
        result.cap_constraint(v_start=1.0, v_end=0.0, safety_margin=0.1)
