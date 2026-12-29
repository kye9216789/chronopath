from fractions import Fraction as Q
from itertools import combinations
from math import inf, sqrt

import numpy as np
import pytest

import chronopath as cp
from chronopath import _native


BACKENDS = ["cpu"] + (["cuda64", "cuda32"] if cp.has_cuda() else [])
ZERO = (0, 0)


def vertices(rows, span, left, right):
    constraints = [(1, 0, left[1]), (-1, 0, -left[0]),
                   (0, 1, right[1]), (0, -1, -right[0])]
    for a, b, lo, hi in rows:
        b = Q(b)
        slope = Q(a) / span
        if hi < inf:
            constraints.append((b - slope, slope, hi))
        if lo > -inf:
            constraints.append((slope - b, -slope, -lo))
    planes = [(Q(a), Q(b), Q(d)) for a, b, d in constraints if d < inf]
    for (a, b, c), (d, e, f) in combinations(planes, 2):
        det = a * e - b * d
        if det:
            x, y = (c * e - b * f) / det, (a * f - c * d) / det
            if all(i * x + j * y <= k for i, j, k in planes):
                yield x, y


def project(rows, span, left, right, axis):
    if left is None or right is None:
        return None
    values = [p[axis] for p in vertices(rows, span, left, right)]
    return (min(values), max(values)) if values else None


def clip(a, b):
    if a is not None and max(a[0], b[0]) <= min(a[1], b[1]):
        return max(a[0], b[0]), min(a[1], b[1])


def oracle(nodes, rows, start, end):
    spans = list(map(Q, 2 * np.diff(nodes)))
    stages = list(zip(rows, spans + [Q(1)]))
    feasible = [project(r, h, (0, inf), (ZERO if all(a == 0 for a, *_ in r) else (-inf, inf)), 0) for r, h in stages]
    k = [None] * len(nodes)
    k[-1] = clip(feasible[-1], end)
    for i in reversed(range(len(spans))):
        k[i] = project(*stages[i], feasible[i], k[i + 1], 0)
    reachable = [clip(feasible[0], start)]
    for i in range(len(spans)):
        reachable.append(project(*stages[i], reachable[-1], feasible[i + 1], 1))
    initial = clip(k[0], start)
    if initial is None:
        return feasible, k, reachable, [], [], None
    x, u, seconds = [initial[1]], [], 0.
    for i, h in enumerate(spans):
        y = project(*stages[i], (x[-1], x[-1]), k[i + 1], 1)[1]
        u.append((y - x[-1]) / h)
        seconds += float(h) / (sqrt(y) + sqrt(x[-1]))
        x.append(y)
    return feasible, k, reachable, x, u, seconds


def cases():
    box = (0, 1, 0, 3)
    terminal = [(0, -2, -2, -.25), (0, 0, 0, 0)]
    rows = [[box, (1, .25, -inf, 1), (-1, -.25, -inf, 1)],
            [box, (-1, .125, -1, inf), (1, -.125, -1, inf), (0, 2, .25, 4)],
            [box, (1, 0, -1.5, 1.5)], terminal]
    yield rows, (.125, .5), (0, .75)
    yield rows, (.25, .25), (.5, .5)
    yield rows, (4, 4), (.5, .5)
    yield rows, ZERO, ZERO
    yield [rows[0], [box, (1, 0, 0, 0)], *rows[2:]], ZERO, (.125, .75)
    yield [rows[0], [box, (1, 0, 1, 1), (1, 0, -1, 0)], *rows[2:]], ZERO, (.25, .25)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("nodes", [[0., .25, .5, .75], [0., .1, .625, 1.]])
def test_exact_vertex_lp(nodes, backend):
    lanes = list(cases())
    results = _native.reachability(nodes, lanes, backend)
    atol = 1e-13 if backend != "cuda32" else 3e-6
    for lane, result in zip(lanes, results, strict=True):
        expected = oracle(nodes, *lane)
        for key, ranges in zip(("feasible", "controllable", "reachable"), expected[:3]):
            for actual, ref in zip(result[key], ranges, strict=True):
                if ref is None:
                    assert actual is None
                else:
                    np.testing.assert_allclose(actual, np.array(ref, float), rtol=0, atol=atol)
        if expected[-1] is None:
            assert result["status"] == "Infeasible"
            assert result["seconds"] is None
        else:
            assert result["status"] == "Ok"
            for key, ref in zip(("x", "u", "seconds"), expected[3:]):
                np.testing.assert_allclose(result[key], np.array(ref, float), rtol=0, atol=atol)


@pytest.mark.parametrize("backend", BACKENDS)
def test_thin_exact_predicates(backend):
    lanes = []
    for d in (3, 7, 11, 19, 31):
        y = 1 / d
        for v in (np.nextafter(y, -inf), y, np.nextafter(y, inf)):
            assert Q(v) * d != 1
            lanes.append(([[(d, 0, 1, 1)], []], ZERO, (v, v)))
    results = _native.reachability([0., .5], lanes, backend)
    for r, (rows, _, end) in zip(results, lanes):
        if backend != "cpu":
            assert r["status"] == "Infeasible"
        else:
            assert r["status"] == "Ok"
            assert abs(rows[0][0][0] * r["u"][0] - 1) < 1e-14
            assert r["x"][-1] == end[0]
    if backend != "cpu":
        assert any(r["unresolved_predicates"] for r in results)


@pytest.mark.parametrize("backend", BACKENDS)
def test_diagnostics(backend):
    stopped, tied, decreasing, unbounded = _native.reachability([0., .5], [
        ([[], []], ZERO, ZERO),
        ([[(1, 0, -inf, 1)], []], ZERO, (0, 1)),
        ([[(1, 2, -inf, 1)], []], (0, 1), (0, 1)),
        ([[], []], ZERO, (0, inf)),
    ], backend)
    assert stopped["status"] == "GreedyStop" and stopped["greedy_stop_stage"] == 0
    assert tied["active_ties"] and tied["monotone_successor"]
    assert decreasing["x"] == [1., 0.] and not decreasing["monotone_successor"]
    assert decreasing["seconds"] > 1 / (2 * sqrt(.5))
    assert unbounded["status"] == "Unbounded"


@pytest.mark.parametrize("row", [(1, 0, 0, 0), (0, 1, 1, 0), (0, 1, inf, inf), (0, np.nan, 0, 1)])
def test_invalid_terminal(row):
    with pytest.raises(ValueError):
        _native.reachability([0., 1.], [([[], [row]], ZERO, ZERO)])


@pytest.mark.parametrize("backend", BACKENDS)
def test_small_span_and_unrepresentable_lane(backend):
    tiny = np.nextafter(0., 1.)
    normal = ([[(1, 0, -1, 1)], []], (1, 1), (0, 2))
    overflow = ([[(0, tiny, 1, 1)], []], (1, 1), (0, 2))
    good, bad = _native.reachability([0., 2. ** -80], [normal, overflow], backend)
    assert good["status"] == "Ok" and good["u"] == [1.]
    assert bad["status"] == "UnresolvedPredicate" and bad["unresolved_predicates"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_zero_crossing_at_successor(backend):
    lanes = [([[(0, d, 0, 1), (1, d + 1, -inf, 1)], [(1, 0, -1, 1)], []],
              (0, 10), ZERO) for d in (3, 5, 6, 7, 9, 10, 11, 13, 19)]
    for r in _native.reachability([0., .5, 1.], lanes, backend):
        assert (r["status"], r["greedy_stop_stage"]) == ("GreedyStop", 1)
        assert r["x"][1] == 0. and not np.signbit(r["x"][1])
        if backend != "cpu":
            assert r["unresolved_predicates"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_tiny_start_and_signed_zero(backend):
    tiny = 2. ** -150
    for end in (0., 2 * tiny):
        lanes = [([[], []], (0, tiny), (end, end)),
                 ([[(0, 1, 0, tiny)], []], (0, 1), (end, end))]
        for r in _native.reachability([0., .5], lanes, backend):
            assert r["status"] == "Ok" and r["x"] == [tiny, end]
            assert r["seconds"] == pytest.approx(1 / (sqrt(tiny) + sqrt(end)), rel=1e-15)
            if backend == "cuda32":
                assert r["unresolved_predicates"]
    r, = _native.reachability(
        [0., .5, 1.], [([[(1, 0, 0, 1)], [], []], (-0., -0.), (-0., -0.))], backend)
    assert r["x"] == [0., 1., 0.] and not np.signbit(r["x"]).any()


@pytest.mark.parametrize("backend", BACKENDS)
def test_subnormal_witness(backend):
    m = float.fromhex("0x1p-1074")
    for b, k in ((2, 1), (3, 1), (2, 3), (2, 2), (2, 4)):
        r, = _native.reachability([0., .5], [([[(0, b, 0, k*m)], []], (0, 1), ZERO)], backend)
        if k % b:
            assert r["status"] == "UnresolvedPredicate" and r["unresolved_predicates"]
            assert r["seconds"] is None
        else:
            assert r["status"] == "Ok" and r["x"] == [k*m/b, 0.]
            assert r["seconds"] == 1 / sqrt(k*m/b)


@pytest.mark.parametrize("backend", BACKENDS)
def test_cancelling_duration(backend):
    for p in (53, 24):
        limit = -1 / 3 + 2. ** -p
        rows = [[(0, 3, 0, 1), (1, 0, -inf, limit)], [(1, 0, -1, 1)], []]
        r, = _native.reachability([0., .5, 1.], [(rows, (0, 1), ZERO)], backend)
        y = Q(1, 3) + Q(limit)
        if backend == "cpu" or r["unresolved_predicates"]:
            x = Q(1 / 3)
            assert 3 * x < 1 < 3 * Q(np.nextafter(float(x), inf))
            y = x + Q(limit)
            assert r["x"] == [float(x), float(y), 0.]
            assert Q(r["x"][1]) - x == Q(r["u"][0]) == Q(limit)
        expected = 1 / (sqrt(1 / 3) + sqrt(y)) + 1 / sqrt(y)
        assert r["status"] == "Ok"
        assert r["seconds"] == pytest.approx(expected, rel=1e-9)
        if backend == ("cuda64" if p == 53 else "cuda32"):
            assert r["unresolved_predicates"]
    rows = [[(0, 3, 0, 4), (1, 4, -inf, 4)], [(0, 1, 1e-17, 1), (1, 0, -1, 1)], []]
    floor, = _native.reachability([0., .5, 1.], [(rows, (0, 10), ZERO)], backend)
    expected = 1 / (sqrt((4 - Q(1e-17)) / 3) + sqrt(1e-17)) + 1 / sqrt(1e-17)
    assert floor["seconds"] == pytest.approx(expected, rel=1e-14)
    a = 2. ** 44 * (1 + 2. ** -52)
    b, d = a + 2. ** -8, 2. ** -6 * (1 + 2. ** -52)
    y = 2. ** -50 * (1 - 2. ** -53)
    large, = _native.reachability([0., .5], [([[(a, b, -inf, d)], []], (0, 1), (y, 1))], backend)
    x = (Q(d) - Q(a) * Q(y)) / (Q(b) - Q(a))
    assert large["seconds"] == pytest.approx(1 / (sqrt(x) + sqrt(y)), rel=1e-14)
    if backend != "cpu":
        assert floor["unresolved_predicates"] and large["unresolved_predicates"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_point_ties_only(backend):
    exact = (3, 0, -inf, 3.)
    above = (3, 0, -inf, np.nextafter(3., inf))
    below = (3, 0, -inf, np.nextafter(3., -inf))
    for rows, cap, tie in [([exact], 1, True), ([above], 1, False), ([below], 1, False),
                           ([exact, above], 2, False), ([exact, below], 2, False),
                           ([above, above], 1, False), ([below, below], 1, True),
                           ([exact, exact], 2, True), ([exact, above], 1, True)]:
        for order in (rows, rows[::-1]):
            r, = _native.reachability([0., .5], [([order, []], ZERO, (0, cap))], backend)
            assert r["status"] == "Ok" and r["active_ties"] is tie
            if backend != "cpu" and above in rows:
                assert r["unresolved_predicates"]
            if backend != "cpu" and all(row == exact for row in rows):
                assert not r["unresolved_predicates"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_cruise_and_adjacent_caps(backend):
    cap = .64
    limits = [cap, np.nextafter(cap, inf), np.nextafter(cap, -inf),
              cap + 1e-5, cap + 1e-6, cap - 1e-6]
    lanes = [([[(0, 1, 0, cap)], [(0, 1, 0, limit)]], (0, 1), (0, 1))
             for limit in limits]
    results = _native.reachability([0., .5], lanes, backend)
    assert results[0]["unresolved_predicates"] == 0
    assert results[0]["u"] == [0.] and results[0]["seconds"] == .625
    for r, limit in zip(results, limits, strict=True):
        assert r["status"] == "Ok" and not r["active_ties"]
        tol = np.finfo(np.float32 if backend == "cuda32" else np.float64).eps
        np.testing.assert_allclose(r["x"], [cap, limit], atol=tol, rtol=0.)
        assert abs(r["u"][0] - (limit - cap)) <= tol
        assert abs(r["seconds"] - 1 / (sqrt(cap) + sqrt(limit))) <= tol
        if abs(limit - cap) > tol:
            assert r["u"][0] * (limit - cap) > 0.


@pytest.mark.parametrize("backend", [b for b in BACKENDS if b != "cpu"] or ["cpu"])
def test_nonuniform_cruise_batch(backend):
    nodes = np.linspace(0., 1., 17)**1.25
    box = (0, 1, 0, .8**2)
    rows = [[box, (1, 0, -1.5, 1.5)]] * 16 + [[box]]
    results = _native.reachability(nodes, [(rows, ZERO, ZERO)] * 512, backend)
    assert len(results) == 512
    assert all(r["status"] == "Ok" and not r["unresolved_predicates"] for r in results)
    expected = np.minimum(np.minimum(3 * nodes, 3 * (1 - nodes)), .8**2)
    duration = np.sum(2 * np.diff(nodes) / (np.sqrt(expected[:-1]) + np.sqrt(expected[1:])))
    tol = 3e-6 if backend == "cuda32" else 1e-13
    np.testing.assert_allclose([r["x"] for r in results], np.tile(expected, (512, 1)),
                               atol=tol, rtol=0.)
    np.testing.assert_allclose([r["seconds"] for r in results], duration, atol=tol, rtol=0.)


@pytest.mark.parametrize("backend", BACKENDS)
def test_constant_contradiction_is_lane_local(backend):
    bad = ([[(0, 0, 1, inf)], []], ZERO, (1, 1))
    good = ([[(0, 0, -inf, 0)], []], ZERO, (1, 1))
    results = _native.reachability([0., .5], [bad, good], backend)
    assert [r["status"] for r in results] == ["Infeasible", "Ok"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_exported_control_respects_active_row(backend):
    rows = [[(3, 0, -10, 1)], [(1, 1, -10, 2)], [], []]
    r, = _native.reachability([0, .5, 1, 1.5], [(rows, ZERO, ZERO)], backend)
    assert r["status"] == "Ok"
    x, y = map(Q, r["x"][1:3])
    for u in (y - x, Q(r["u"][1])):
        assert -10 <= x + u <= 2 + Q(1e-14)
    if backend != "cpu":
        assert r["unresolved_predicates"]


def test_packed_layout_and_lane_isolation():
    nodes = np.linspace(0., 1., 17)
    rows = np.broadcast_to([1., 0., -1., 1.], (32, 17, 1, 4)).copy()
    rows[2, -1, 0] = (0., 0., 1., 2.)
    rows[4, -1, 0] = (1., 0., 2., 3.)
    for data in (rows, rows[:1]):
        buf, flags = _native.packed_reachability(nodes, data, ZERO, ZERO)
        packed = np.frombuffer(buf, float).reshape(len(data), -1)
        for i, flag in enumerate(flags):
            if i == 2:
                assert flag[0] == "Infeasible"
                assert np.isnan(packed[i, :34]).all()
            else:
                assert flag[0] == "Ok"
                np.testing.assert_allclose(packed[i, :17], 2*np.minimum(nodes, 1-nodes))
                assert packed[i, 33] == pytest.approx(2.)
    for bad in (rows[:, ::-1], rows[..., :3], rows[:, :16].copy()):
        with pytest.raises(ValueError):
            _native.packed_reachability(nodes, bad, ZERO, ZERO)
    with pytest.raises(BufferError):
        _native.packed_reachability(nodes, rows.astype("f"), ZERO, ZERO)
