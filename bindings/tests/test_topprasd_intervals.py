from dataclasses import replace
from decimal import Decimal, localcontext
from math import inf, nextafter

import numpy as np
import pytest

import chronopath as cp
import chronopath.duration as duration
import chronopath.toppra as ta
from chronopath.toppra import constraint as c
from chronopath.toppra.algorithm import algorithm
from chronopath.toppra.exceptions import BadInputVelocities

BACKENDS = ["cpu"] + (["cuda64", "cuda32"] if cp.has_cuda() else [])
LIMITS = [c.JointAccelerationConstraint([1]), c.JointVelocityConstraint([2])]
BAND = (0.5, 1.5)
CODE = ta.ParameterizationReturnCode


def solver(backend="cpu", limits=LIMITS, grid=(0, 1), mode=ta.ParametrizeSpline):
    path = ta.PolynomialPath([0, 1], s_end=grid[-1])
    return ta.algorithm.TOPPRAsd(limits, path, grid, backend=backend, parametrizer=mode)


def check_profile(result, target, backend):
    tol = 2e-6 if backend == "cuda32" and not result.escalated else 2e-14
    with localcontext() as ctx:
        ctx.prec = 60
        v = [Decimal(float(x)).sqrt() for x in result.x]
        seconds = sum(
            Decimal(float(h)) / (a + b) for h, a, b in zip(result.spans, v, v[1:])
        )
    assert abs(float(seconds) - target) <= tol
    assert abs(result.seconds - target) <= tol
    assert np.all((0 <= result.x) & (result.x <= 4))
    assert np.all(np.abs(result.u) <= 1)
    slopes = np.diff(result.x) / result.spans
    assert np.all(np.abs(slopes) <= 1 + 4 * np.finfo(float).eps)
    np.testing.assert_allclose(slopes, result.u, atol=tol, rtol=0)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("mode", [ta.ParametrizeConstAccel, ta.ParametrizeSpline])
def test_one_stage_bracket(backend, mode):
    timed = solver(backend, mode=mode)
    for target in (
        0.25,
        nextafter(2 / 3, 0),
        2 / 3,
        nextafter(2 / 3, inf),
        1,
        nextafter(2, 0),
        2,
        nextafter(2, inf),
        3,
    ):
        timed.set_desired_duration(target)
        curve = timed.compute_trajectory(BAND, BAND)
        assert isinstance(curve, mode)
        result = timed.problem_data.diagnostics
        assert result.t_min == pytest.approx(2 / 3, abs=1e-7)
        assert result.t_max == 2
        expected = min(max(target, 2 / 3), 2)
        check_profile(result, expected, backend)
        assert curve.duration == pytest.approx(expected, abs=2e-6)
        if target <= 2 / 3 or target >= 2:
            assert result.alpha == (1 if target <= 2 / 3 else 0)
            assert result.d_alpha_dt is None
        if target == 1:
            device32 = backend == "cuda32" and not result.escalated
            tol = 2**-20 if device32 else 2e-14
            assert result.alpha == pytest.approx(0.375, abs=tol)
            np.testing.assert_allclose(
                timed.problem_data.sd_vec, [1, 1], atol=tol, rtol=0
            )
    timed.set_desired_duration(4)
    u, sd, v, k = timed.compute_parameterization("free", "free", True, atol=1)
    assert v.shape == (1, 0)
    np.testing.assert_array_equal(k, [[0, 4], [0, 4]])
    np.testing.assert_allclose(sd, [0.25, 0.25])
    np.testing.assert_array_equal(u, [0])
    result = timed.problem_data.diagnostics
    assert (result.t_min, result.t_max, result.dwell_limit) == (0.5, inf, True)
    check_profile(result, 4, backend)


def projection(grid, start, end):
    linprog = pytest.importorskip("scipy.optimize").linprog
    eye = np.eye(len(grid))
    rows = np.diff(eye, axis=0)
    spans = 2 * np.diff(grid)
    bounds = [(0, 4)] * len(grid)
    bounds[0], bounds[-1] = start, end
    values = []
    for direction in (1, -1):
        column = []
        for objective in eye:
            lp = linprog(
                direction * objective,
                np.vstack([rows, -rows]),
                np.r_[spans, spans],
                bounds=bounds,
            )
            assert lp.success
            column.append(direction * lp.fun)
        values.append(column)
    return np.array(values).T


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "start,end,s,e",
    [
        ((0.25, 0.5), (1, None), (0.0625, 0.25), (1, 4)),
        ((1, inf), (0, 0.5), (1, 4), (0, 0.25)),
        ("free", (0.5, 0.5), (0, 4), (0.25, 0.25)),
    ],
)
def test_projections(backend, start, end, s, e):
    grid = np.array([0, 0.25, 0.75, 1])
    timed = solver(backend, grid=grid)
    timed.set_desired_duration(1.5)
    _, _, _, k = timed.compute_parameterization(start, end, True)
    result = timed.problem_data.diagnostics
    check_profile(result, 1.5, backend)
    assert s[0] <= result.x[0] <= s[1] and e[0] <= result.x[-1] <= e[1]
    np.testing.assert_array_equal(k, projection(grid, (0, 4), e))
    np.testing.assert_array_equal(k, timed.compute_controllable_sets(end))
    np.testing.assert_array_equal(
        timed.compute_reachable_sets(start), projection(grid, s, (0, 4))
    )
    np.testing.assert_array_equal(
        np.column_stack([result.slow, result.fast]), projection(grid, s, e)
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_unbounded_controllable(backend):
    lock = c.LinearConstraint([1], [0], [0], [[1], [-1]], [0, 0])
    timed = solver(backend, [lock])
    timed.set_desired_duration(2)
    _, sd, _, k = timed.compute_parameterization((0.25, 1), "free", True)
    np.testing.assert_allclose(sd, [0.5, 0.5])
    np.testing.assert_array_equal(k, [[0, inf]] * 2)
    result = timed.problem_data.diagnostics
    assert (result.t_min, result.t_max) == (1, 4)


@pytest.mark.parametrize("backend", BACKENDS)
def test_stops_and_infeasibility(backend):
    timed = solver(backend)
    timed.set_desired_duration(4)
    assert timed.compute_trajectory(0, (0.5, 1)).duration == 4
    data = timed.problem_data
    assert data.diagnostics.t_max == 4
    assert timed.compute_trajectory(0, 0) is None
    assert data.return_code == CODE.ErrForwardPassFail
    assert data.duration_status == data.stopped_profile_status == "UnresolvedPredicate"
    assert timed.compute_parameterization((0, 0.25), (1.75, 2), True) == (None,) * 4
    assert data.return_code == CODE.FailUncontrollable
    assert data.duration_status == "Infeasible"
    assert data.stopped_profile_status is data.controllable_status is None


@pytest.mark.parametrize("backend", BACKENDS)
def test_incompatible_corners(backend):
    equality = c.LinearConstraint([1], [2], [0], [[1], [-1]], [1, -1], xbound=[0, 1])
    timed = solver(backend, [equality], (0, 0.5))
    timed.set_desired_duration(0.75)
    assert timed.compute_trajectory((0, 1), (0, 1)) is None
    data = timed.problem_data
    assert data.duration_status == data.diagnostics.status == "UnresolvedPredicate"
    assert data.return_code == CODE.ErrForwardPassFail


@pytest.mark.parametrize("backend", BACKENDS)
def test_stopped_rescue(backend):
    coupled = c.LinearConstraint([0.5], [2], [0], [[1]], [1], xbound=[0, 1])
    timed = solver(backend, [coupled], np.linspace(0, 1, 5))
    timed.set_desired_duration(3)
    assert timed.compute_trajectory((0, 0.5), "free").duration == pytest.approx(3)
    data = timed.problem_data
    assert data.duration_status == "UnresolvedPredicate"
    assert data.stopped_profile_status == data.diagnostics.status == "Ok"
    assert data.diagnostics.t_min is None
    np.testing.assert_allclose(data.sd_vec, [0, 2 / 3, 0, 2 / 3, 0], atol=2e-7)
    for start, end in ((BAND, "free"), ("free", BAND)):
        assert timed.compute_parameterization(start, end, True) == (None,) * 4
        assert data.duration_status == "UnresolvedPredicate"
        assert data.stopped_profile_status is data.controllable_status is None
        assert data.return_code == CODE.ErrForwardPassFail


@pytest.mark.parametrize(
    "bad", [-1, True, (0, np.timedelta64(1, "s")), (1, 0), (0, np.nan), (-1, 1)]
)
def test_invalid_speed_resets_attempt(bad):
    timed = solver()
    timed.set_desired_duration(1)
    assert timed.compute_trajectory(BAND, BAND) is not None
    data = timed.problem_data
    with pytest.raises(BadInputVelocities if type(bad) is int else ValueError):
        timed.compute_trajectory("free", bad)
    assert data.K is data.sd_vec is data.sdd_vec is data.v_vec is None
    assert (
        data.diagnostics is data.duration_status is data.stopped_profile_status is None
    )
    assert data.controllable_status is data.controllable_unresolved_predicates is None


@pytest.mark.parametrize("key", ["controllable", "reachable"])
@pytest.mark.parametrize(
    "bad",
    [None, [(-1, 2)], [(0, inf)], [(inf, inf)], [(2, 1)], [(0, np.nan)], [(3, 4)]],
)
def test_invalid_auxiliary(monkeypatch, key, bad):
    timed = solver()
    timed.set_desired_duration(1)
    raw = dict(
        status="Ok",
        unresolved_predicates=2,
        controllable=[(0, 2)] * 2,
        reachable=[(0, 2)] * 2,
    )
    if bad is None:
        raw[key] = [(0, 2)]
    else:
        raw[key] = bad + [(0, 2)]
        if bad == [(0, inf)]:
            raw["controllable"] = raw["reachable"] = raw[key]
    monkeypatch.setattr(algorithm, "_reach", lambda *args: (raw,))
    assert timed.compute_parameterization(BAND, BAND, True) == (None,) * 4
    assert timed.problem_data.return_code == CODE.ErrForwardPassFail


@pytest.mark.parametrize("index", [0, -1])
def test_actual_endpoint_in_controllable_set(monkeypatch, index):
    timed = solver()
    timed.set_desired_duration(0.25)
    raw = dict(
        status="GreedyStop",
        unresolved_predicates=1,
        controllable=[(0, 4)] * 2,
        reachable=[(0, 4)] * 2,
    )
    raw["controllable"][index] = (0, nextafter(2.25, 0))
    monkeypatch.setattr(algorithm, "_reach", lambda *args: (raw,))
    assert timed.compute_parameterization(BAND, BAND, True) == (None,) * 4
    assert timed.problem_data.return_code == CODE.ErrForwardPassFail


@pytest.mark.parametrize(
    "change",
    [
        dict(x=np.array([nextafter(0.25, 0), 1])),
        dict(x=np.array([1, nextafter(2.25, inf)])),
        dict(x=np.array([np.nan, 1])),
        dict(u=np.array([inf])),
        dict(seconds=0),
        dict(seconds=inf),
    ],
)
def test_invalid_returned_profile(monkeypatch, change):
    timed = solver()
    timed.set_desired_duration(1)
    assert timed.compute_trajectory(BAND, BAND) is not None
    bad = replace(timed.problem_data.diagnostics, **change)
    monkeypatch.setattr(duration, "solve_duration", lambda *a, **kw: bad)
    assert timed.compute_parameterization(BAND, BAND, True) == (None,) * 4
    assert timed.problem_data.return_code == CODE.ErrForwardPassFail


@pytest.mark.parametrize("backend", BACKENDS)
def test_fixed_bracket(backend):
    timed = solver(backend)
    timed.set_desired_duration(1)
    scalar = timed.compute_parameterization(1, 1, True)
    pair = timed.compute_parameterization((1, 1), (1, 1), True)
    for a, b in zip(scalar, pair):
        np.testing.assert_array_equal(a, b)
    result = timed.problem_data.diagnostics
    assert result.t_min == result.t_max == result.alpha == 1
    assert result.d_alpha_dt is None


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("mode", ["spline", "const_accel"])
@pytest.mark.parametrize("return_data", [None, False, True])
def test_collapsed_clock_prefix(backend, mode, return_data):
    timed = solver(backend, grid=[0, np.nextafter(1.0, 0.0), 1], mode=mode)
    timed.set_desired_duration(0.1)
    assert timed.compute_trajectory(1, 1) is not None
    data = timed.problem_data
    previous = data.diagnostics
    assert data.return_code == CODE.Ok
    assert all(v is not None for v in (data.K, data.sd_vec, data.sdd_vec, data.v_vec))
    if return_data is None:
        assert timed.compute_trajectory(0, "free") is None
    else:
        result = timed.compute_parameterization(0, "free", return_data)
        assert result == (None,) * (4 if return_data else 3)
    assert data.return_code == CODE.ErrForwardPassFail
    assert data.K is data.sd_vec is data.sdd_vec is data.v_vec is None
    assert data.diagnostics is not previous
    assert data.diagnostics.status == "Ok"
    assert data.diagnostics.x[0] == 0


@pytest.mark.parametrize("message", ["callback failed", "invalid time profile"])
def test_parametrizer_error_propagates(message):
    timed = solver()
    timed.set_desired_duration(1)
    data = timed.problem_data

    def fail(*args, **kwargs):
        assert data.return_code == CODE.ErrUnknown
        assert data.K is data.sd_vec is data.sdd_vec is data.v_vec is None
        raise ValueError(message)

    timed.parametrizer = fail
    with pytest.raises(ValueError, match=message):
        timed.compute_trajectory(1, 1)


def test_exact_linear_only():
    timed = solver()
    timed.set_desired_duration(1)
    with pytest.raises(ValueError, match="safety_margin"):
        timed.compute_trajectory(BAND, "free", safety_margin=0.01)
    with pytest.raises(TypeError):
        timed.compute_parameterization(BAND, "free", mu=0.01)
    for mu in (0, 0.01):
        with pytest.raises(TypeError):
            cp.retime(timed.path, LIMITS, mu=mu, duration=1)
    for unsupported in (
        solver("metal"),
        solver(limits=[c.RobustLinear(LIMITS[0], [0.1] * 3)]),
    ):
        unsupported.set_desired_duration(1)
        with pytest.raises(NotImplementedError):
            unsupported.compute_trajectory(BAND, "free")


def test_adjacent_stops_in_returned_profile(monkeypatch):
    timed = solver()
    timed.set_desired_duration(1)
    assert timed.compute_trajectory("free", "free") is not None
    bad = replace(timed.problem_data.diagnostics, x=np.zeros(2))
    monkeypatch.setattr(duration, "solve_duration", lambda *a, **kw: bad)
    assert timed.compute_parameterization("free", "free", True) == (None,) * 4
    assert timed.problem_data.return_code == CODE.ErrForwardPassFail
