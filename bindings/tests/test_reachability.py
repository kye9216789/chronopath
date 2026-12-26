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
    assert all(r["status"] == "Infeasible" for r in results)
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
