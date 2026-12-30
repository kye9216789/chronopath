from dataclasses import FrozenInstanceError
from fractions import Fraction

import numpy as np
import pytest

import chronopath as cp
import chronopath.toppra as ta
from chronopath.enclosed import taylor_bounds
from chronopath.toppra import constraint as c

PAIR = np.array([0.0, 1.0]), np.ones(2)
V = c.JointVelocityConstraint([2.0])
A = c.JointAccelerationConstraint([3.0])


class Line:
    dof = 1
    path_interval = (0.0, 1.5)

    def __call__(self, s, order):
        return (s, np.ones_like(s), np.zeros_like(s))[order][..., None]


def exact(a, b):
    return np.ones((1, 2)), np.zeros((1, 2))


def view(bounds=exact, joins=(), breaks=Line.path_interval, path=None):
    return cp.EnclosedPath(path or Line(), breaks=breaks, joins=joins, bounds=bounds)


def verify(*rows, path=None, profile=PAIR, **options):
    return cp.verify_between_nodes(path or view(), profile, rows, **options)


def test_view_contract():
    path = view()
    assert path(0.5).shape == (1,)
    assert path(PAIR[0], 2).shape == (2, 1)
    with pytest.raises(FrozenInstanceError):
        path.frame = "body"
    with pytest.raises(ValueError):
        path(2.0)
    with pytest.raises(ValueError):
        view(path=ta.PolynomialPath([0.0, 1.0]))
    with pytest.raises(ValueError):
        verify(V, remainders={})
    assert verify(V, method="sample").verdict == "sampled"
    assert verify(V, A).verdict == "proven"


@pytest.mark.parametrize(
    "knots,joins",
    [
        ([0.0, 1.0], ()),
        ([0.0, 0.0, 1.5], [(True, True)]),
        ([0.0, np.nan, 1.5], [(True, True)]),
        ([0.0, 1.0, 1.5], ()),
        ([0.0, 1.0, 1.5], [(True, 1)]),
        ([0.0, 1.0, 1.5], [(np.bool_(True), True)]),
    ],
)
def test_bad_metadata(knots, joins):
    with pytest.raises(ValueError):
        view(breaks=knots, joins=joins)


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.bool_])
def test_precision(dtype):
    bad = np.ones((1, 2), dtype)

    class BadJet(Line):
        def __call__(self, s, order):
            value = super().__call__(s, order)
            return value.astype(dtype) if order == 2 else value

    for check in (
        lambda: view(path=BadJet()),
        lambda: view(breaks=np.array(Line.path_interval, dtype)),
        lambda: verify(V, profile=(PAIR[0], PAIR[1].astype(dtype))),
        lambda: verify(c.JointVelocityConstraint(bad)),
        lambda: verify(c.JointVelocityConstraintVarying(lambda s: bad)),
        lambda: verify(V, path=view(lambda a, b: (bad, bad))),
        lambda: verify(c.LinearConstraint(ubound=bad[0])),
        lambda: verify(c.RobustLinearConstraint(base(), np.zeros(3, dtype))),
        lambda: verify(
            c.JointVelocityConstraintVarying(
                lambda s: [1.0], vlim_interval=lambda a, b: (bad, bad)
            )
        ),
    ):
        with pytest.raises(ValueError, match="float64"):
            check()


@pytest.mark.parametrize(
    "box",
    [
        np.zeros(2),
        np.zeros((1, 2)),
        np.array([[2.0, 1.0]]),
        np.array([[0.0, np.inf]]),
        None,
    ],
)
def test_invalid_bounds(box):
    with pytest.raises(ValueError):
        verify(V, path=view(lambda a, b: (box, np.zeros((1, 2)))))
    with pytest.raises(ValueError):
        verify(V, path=view(lambda a, b: (np.ones((1, 2)), None)))


def base():
    return c.LinearConstraint(
        np.zeros(3),
        np.zeros(3),
        np.array([2.0**54, 1.0, -(2.0**54)]),
        np.ones((1, 3)),
        [0.5],
    )


def test_outward_control_and_projection():
    top = 1.0 / 3.0
    assert Fraction(1, 3) - Fraction(top) == Fraction(1, 54043195528445952)
    report = verify(
        c.LinearConstraint(ubound=[-1.0, top]),
        profile=(np.array([0.0, 1.5]), np.array([1.0, 2.0])),
    )
    assert report.verdict == "sampled"
    assert sum(map(Fraction, base().params[2])) == 1
    for row in (base(), c.RobustLinearConstraint(base(), np.zeros(3))):
        assert verify(row).verdict != "proven"


@pytest.mark.parametrize(
    "position,tangent,expected",
    [
        (False, True, "violated"),
        (None, True, "sampled"),
        (True, False, "violated"),
        (True, None, "sampled"),
    ],
)
def test_join_ownership(position, tangent, expected):
    k = np.nextafter(0.5, 1.0)
    path = view(joins=[(position, tangent)], breaks=(0.0, k, 1.5))
    grid = np.array([0.0, k, 1.0])
    for row in [A, c.LinearConstraint(ubound=[-2.0, 2.0])]:
        report = verify(row, path=path, profile=(grid, np.ones(3)))
        assert [r.verdict for r in report.stages] == ["proven", expected]
        assert (
            verify(row, path=path, profile=(grid[:2], np.ones(2))).verdict == expected
        )
    if position:
        assert verify(V, path=path).verdict == "proven"
        assert (
            verify(A, path=path, profile=(grid, np.array([1.0, 0.0, 1.0]))).verdict
            == "proven"
        )
        assert (
            verify(
                A,
                path=path,
                profile=(np.array([0.0, 0.5, 1.0]), np.array([1.0, 0.0, 1.0])),
            ).verdict
            == expected
        )


def test_clock_and_path_identity():
    path = view()
    trajectory = ta.ParametrizeConstAccel(
        path, np.array([0.0, 0.21]), np.array([1.0, 0.0])
    )
    assert verify(V, path=path, profile=trajectory).verdict == "sampled"
    with pytest.raises(ValueError, match="does not match"):
        verify(V, profile=trajectory)
    trajectory = ta.ParametrizeConstAccel(path, *PAIR)
    assert verify(V, path=path, profile=trajectory).verdict == "proven"
    trajectory._speeds = np.array([1.0, 1.5])
    assert verify(V, path=path, profile=trajectory).verdict == "sampled"


def test_outgoing_and_terminal():
    def raw(path, s):
        ub = np.stack(
            (np.where(s == 0.5, 0.0, -2.0), np.where(s == 1.0, -1.1, 2.0)), axis=1
        )
        return (None,) * 5 + (ub, None)

    row = c.LinearConstraint(raw)
    report = verify(row, profile=(np.array([0.0, 0.5, 1.0]), np.array([1.0, 2.0, 1.0])))
    assert report.stages[0].verdict == "sampled"
    assert report.stages[1].witness == 0.5
    assert verify(row).witness == 1.0


def fixed(fields):
    return tuple(None if v is None else (v, v) for v in fields)


class Cone(c.ConicConstraint):
    def __init__(self, bias=-2.0, radius=1.0):
        self.bias, self.radius = bias, radius

    def compute_constraint_params(self, path, s):
        zero = np.zeros((len(s), 1))
        matrix = np.zeros((len(s), 1, 3, 1))
        matrix[:, :, 2] = self.radius
        return zero, zero, zero + self.bias, matrix, None, None

    def continuous_bounds(self, path, a, b):
        return fixed(
            [
                v[0] if v is not None else None
                for v in self.compute_constraint_params(path, np.zeros(1))
            ]
        )


def test_mixed_conjunction_and_overflow():
    row = c.LinearConstraint([0.0], [1.0], [0.0], [[1.0]], [2.0])
    robust = c.RobustLinearConstraint(row, [0.1, 0.1, 0.1])
    assert verify(V, A, row, robust, Cone()).verdict == "proven"
    assert verify(V, A, row, robust, Cone(0.1, 0.0)).verdict == "violated"
    assert verify(V, A, row, robust, Cone(-1e200, 1e199)).verdict == "sampled"
    robust.ellipsoid_axes_lengths[0] = -1.0
    with pytest.raises(ValueError):
        verify(robust)


def test_hidden_dips_and_spikes():
    def limit(s):
        return np.where(s == 0.125, 0.5, 2.0)

    varying = c.JointVelocityConstraintVarying(
        lambda s: [float(limit(s))],
        vlim_interval=lambda a, b: (np.array([[-2.0, 0.5]]), np.array([[-0.5, 2.0]])),
    )
    linear = c.LinearConstraint(lambda p, s: ([0.0], [1.0], [0.0], [[1.0]], limit(s)))
    linear.continuous_bounds = lambda p, a, b: (
        *fixed([np.zeros(1), np.ones(1), np.zeros(1), np.eye(1)]),
        (np.array([0.5]), np.array([2.0])),
        None,
        None,
    )

    class Spike(Cone):
        def compute_constraint_params(self, path, s):
            a, b, _, m, *rest = super().compute_constraint_params(path, s)
            return a, b, -limit(s)[:, None], m, *rest

        def continuous_bounds(self, path, a, b):
            fields = list(super().continuous_bounds(path, a, b))
            fields[2] = np.array([-2.0]), np.array([-0.5])
            return fields

    for row in (varying, linear, Spike()):
        assert verify(V, row, samples=1).verdict == "sampled"
        assert verify(V, row, samples=7).witness == 0.125


def test_neighbor_sample_and_taylor():
    row = c.JointVelocityConstraintVarying(
        lambda s: [1.5 if s == 0.5 else 2.0],
        vlim_interval=lambda a, b: fixed([np.array([[-2.0, 2.0]])])[0],
    )
    with pytest.raises(ValueError, match="inconsistent"):
        verify(row, profile=(np.array([0.0, 0.5, 1.0]), np.ones(3)))
    bounds = taylor_bounds(
        0.0,
        2.0,
        np.array([[1.0], [2.0], [4.0]]),
        np.array([[-0.1, 0.2]]),
        np.array([[-0.5, 0.25]]),
    )
    d, bend = bounds(0.5, 1.0)
    assert d[0, 0] <= 1.65 and d[0, 1] >= 3.2
    assert bend[0, 0] <= 1.5 and bend[0, 1] >= 3.25


def test_subdivision_and_resolve():
    def wide(a, b):
        return np.array([[1.0, 1.05 if b - a <= 0.75 else 2.0]]), np.zeros((1, 2))

    path = view(wide)
    limit = c.JointVelocityConstraint([1.1])
    assert verify(limit, path=path, depth=0).verdict == "sampled"
    assert verify(limit, path=path, depth=1).verdict == "proven"
    options = dict(v_start=1.0, v_end=1.0, certify="enclose", safety_margin=0.05)

    def narrow(a, b):
        return wide(0.0, (b - a) * 60.0)

    path = view(narrow)
    grid = np.union1d([0.0, 1.5], path.breaks)
    for expected in ("sampled", "proven"):
        result = cp.retime(path, [limit, A], gridpoints=grid, **options)
        assert result.status == "Ok"
        report = result.diagnostics.internode
        assert report.verdict == expected
        unresolved = [r.stage for r in report.stages if r.verdict != "proven"]
        grid = np.union1d(grid, [(grid[i] + grid[i + 1]) / 2 for i in unresolved])


def test_robust_acceleration_and_joint_torque():
    robust = c.RobustLinearConstraint(A, np.full(3, 0.1))
    assert verify(robust).verdict == "proven"
    torque = c.JointTorqueConstraint(lambda q, v, a: a, np.array([2.0]))
    assert verify(torque).verdict == "sampled"
    torque.continuous_bounds = lambda p, a, b: fixed(
        (
            np.ones(1),
            np.zeros(1),
            np.zeros(1),
            np.array([[1.0], [-1.0]]),
            np.full(2, 2.0),
            None,
            None,
        )
    )
    assert verify(robust, torque).verdict == "proven"


def test_clock_overshoot_cannot_skip_a_join():
    knot = np.nextafter(0.21, 1.0)
    path = view(breaks=(0.0, knot, 1.5), joins=[(True, False)])
    grid = np.array([0.0, 0.21, 1.0])
    speeds = np.array([1.0, 0.0, 1.0])
    curve = ta.ParametrizeConstAccel(path, grid, speeds)
    report = verify(A, path=path, profile=curve)
    assert report.stages[0].verdict == "sampled"
    assert report.stages[1].verdict == "violated"


def test_subnormal_projection():
    from importlib.util import find_spec

    row = c.LinearConstraint([0.0], [0.0], [np.finfo(float).tiny], [[0.25]], [0.0])
    assert verify(row).verdict == "violated"
    if find_spec("torch") is not None:
        import torch

        try:
            if torch.set_flush_denormal(True):
                with pytest.raises(ValueError, match="gradual underflow"):
                    verify(row)
        finally:
            torch.set_flush_denormal(False)


class Corner:
    dof = 1

    def __init__(self, start, knot, end):
        self.path_interval = (start, end)
        self.knot = knot

    def __call__(self, s, order):
        r = s - self.knot
        return (abs(r), np.where(r < 0, -1.0, 1.0), np.zeros_like(s))[order][..., None]

    def enclosed(self):
        start, end = self.path_interval
        return view(
            lambda a, b: (np.array([[-1.0, 1.0]]), np.zeros((1, 2))),
            [(True, False)],
            (start, self.knot, end),
            self,
        )


@pytest.mark.parametrize("origin", [0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 100.0, 1024.0])
@pytest.mark.parametrize("size", [2, 3])
def test_moving_clock_at_corner(origin, size):
    from chronopath import clock

    grid = origin + np.arange(3) * 0.5
    path = Corner(*grid).enclosed()
    grid = grid[:size]
    speeds = np.array([1.0, 0.0, 1.0])[:size]
    curve = ta.ParametrizeConstAccel(path, grid, speeds)
    state = clock.evaluate(grid, curve.packed, np.float64(1.0 - 2.0**-27))
    assert state.s == grid[1] and state.w > 0
    for row in (
        c.JointAccelerationConstraint([2.0]),
        c.LinearConstraint(ubound=[-2.0, 2.0]),
    ):
        assert verify(row, path=path, profile=curve).verdict == "sampled"
        assert verify(row, path=path, profile=(grid, speeds**2)).verdict == "proven"


@pytest.mark.parametrize("size", [4, 5])
def test_isolated_clock_stop(size):
    from chronopath import clock

    grid = np.arange(size) * 0.5
    speeds = np.array([2.0**-49, 0.0, 1.0, 0.0, 1.0])[:size]
    path = Corner(0.0, 1.5, 2.0).enclosed()
    curve = ta.ParametrizeConstAccel(path, grid, speeds)
    t = curve.times[3]
    times = np.array([np.nextafter(t, 0.0), t, np.nextafter(t, np.inf)])[: size - 2]
    state = clock.evaluate(grid, curve.packed, times)
    assert state.s[1] == 1.5 and state.w[1] == 0.0 and np.all(np.diff(state.s) > 0)
    assert verify(A, path=path, profile=curve).verdict == "proven"


def test_immutable_taylor_domain_and_order():
    with pytest.raises(ValueError, match="order"):
        view()(0.5, True)
    a, b = np.array(0.0), np.array(1.0)
    error = np.zeros((1, 2))
    bounds = taylor_bounds(a, b, np.ones((1, 1)), error, error)
    a[()], b[()] = 0.25, 0.75
    np.testing.assert_array_equal(bounds(0.0, 1.0)[0], np.ones((1, 2)))


@pytest.mark.parametrize("h", [1.0, 2.0**-50])
@pytest.mark.parametrize("bound", [8.5, 9.5, 11.0])
def test_acceleration_cancellation_witness(h, bound):
    x = np.array([2.0**54 - 100, 2.0**54 - 94])
    d = h * (x[0] / 3)

    class Quadratic(Line):
        path_interval = (0.0, h)

        def __call__(self, s, order):
            return (s * (d - 0.5 * s), d - s, -np.ones_like(s))[order][..., None]

    def bounds(a, b):
        return np.array([[d - h, d]]), np.array([[-1.0, -1.0]])

    grid = np.array(Quadratic.path_interval)
    path = view(bounds, breaks=grid, path=Quadratic())
    rate = (Fraction(x[1]) - Fraction(x[0])) / (2 * Fraction(h))
    assert Fraction(d - h) * rate - Fraction(x[1]) == -9
    direct = c.JointAccelerationConstraint([bound])
    robust = c.RobustLinearConstraint(direct, np.zeros(3))
    for rows in ((direct,), (robust,), (direct, robust)):
        stage = verify(*rows, path=path, profile=(grid, x), samples=1).stages[0]
        assert stage.verdict == ("violated" if bound < 9 else "sampled")
        assert stage.witness == (h if bound < 9 else None)
        if bound == 9.5:
            assert stage.sampled_margin == 0.0


def test_velocity_witness_near_stop():
    class Cubic(Line):
        path_interval = (0.0, 67.0)

        def __call__(self, s, order):
            t = np.maximum(s - 62, 0.0)
            return (t**3 / 3, t**2, 2 * t)[order][..., None]

    def bounds(a, b):
        return np.array([[0.0, 25.0]]), np.array([[0.0, 10.0]])

    grid = np.array(Cubic.path_interval)
    path = view(bounds, breaks=grid, path=Cubic())
    bound = np.nextafter(16 / np.sqrt(67), np.inf)
    assert Fraction(16**2, 67) < Fraction(bound) ** 2
    stage = verify(
        c.JointVelocityConstraint([bound]),
        path=path,
        profile=(grid, np.array([1.0, 0.0])),
        samples=66,
    ).stages[0]
    assert stage.verdict == "sampled"
    assert stage.witness is None and stage.sampled_margin == 0.0


@pytest.mark.parametrize("wrapped", [False, True])
def test_cancellation_witness(wrapped):
    bias = np.array([2.0**54, -1.0, -(2.0**54)])
    assert sum(map(Fraction, bias)) == -1
    for rhs, expected in ((-0.5, "sampled"), (-1.0, "sampled"), (-1.5, "violated")):
        row = c.LinearConstraint(np.zeros(3), np.zeros(3), bias, np.ones((1, 3)), [rhs])
        if wrapped:
            row = c.RobustLinearConstraint(row, np.zeros(3))
        stage = verify(row, depth=0).stages[0]
        assert stage.verdict == expected
        assert (stage.witness is None) == (expected == "sampled")


def test_cone_cancellation_witness():
    class Cancel(Cone):
        def compute_constraint_params(self, path, s):
            a, b, c, matrix, ub, xb = super().compute_constraint_params(path, s)
            return a - 2.0**54, b - 1.0, c + 2.0**54, matrix, ub, xb

    profile = PAIR[0], np.array([1.0, 3.0])
    assert verify(Cancel(0.0, 0.5), profile=profile, depth=0).verdict == "sampled"
    assert verify(Cancel(0.0, 1.5), profile=profile, depth=0).verdict == "violated"


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("dtype", [np.bool_, np.float16, np.float32, np.float64])
def test_torque_rest_precision(wrapped, dtype):
    def inv_dyn(q, v, a):
        return a if v.any() or a.any() else np.zeros(1, dtype)

    torque = c.JointTorqueConstraint(inv_dyn, np.array([2.0]))
    torque.continuous_bounds = lambda p, a, b: fixed(
        (
            np.ones(1),
            np.zeros(1),
            np.zeros(1),
            np.array([[1.0], [-1.0]]),
            np.full(2, 2.0),
            None,
            None,
        )
    )
    row = c.RobustLinearConstraint(torque, np.zeros(3)) if wrapped else torque
    if dtype is np.float64:
        assert verify(row).verdict == "proven"
    else:
        with pytest.raises(ValueError, match="float64 inv_dyn"):
            verify(row)
    assert torque.inv_dyn is inv_dyn
