from fractions import Fraction
from importlib.util import find_spec

import chronopath as cp
import chronopath.toppra as ta
import numpy as np
import pytest
from chronopath import validation
from chronopath.nurbs import DynamicNurbsPath
from chronopath.retime import Profile, _host
from chronopath.toppra.constraint import JointAccelerationConstraint as A
from chronopath.toppra.constraint import JointVelocityConstraint as V


def devices():
    for name in ("torch", "jax"):
        if not find_spec(name):
            continue
        for dtype in ("float32", "float64"):
            yield name, "cpu", dtype
            if cp.has_cuda():
                yield name, "cuda", dtype
        if name == "torch" and cp.has_metal():
            yield name, "mps", "float32"


@pytest.fixture(params=list(devices()), ids=lambda spec: "-".join(spec))
def tensor(request):
    yield from _tensor(*request.param)


def _tensor(name, device, dtype):
    if name == "torch":
        import torch

        yield (
            lambda a: torch.tensor(a, device=device, dtype=getattr(torch, dtype)),
            device,
            dtype,
        )
    else:
        import jax

        target = jax.devices("gpu" if device == "cuda" else "cpu")[0]
        with jax.enable_x64(True), jax.default_device(target):
            yield lambda a: jax.numpy.asarray(a, dtype=dtype), device, dtype


def test_tensor_samples(tensor):
    array, _, _ = tensor
    s = array([0, 1])
    q = array([[0], [1]])
    paths = (
        ta.QuinticHermitePath(s, q, q * 0, q * 0),
        DynamicNurbsPath(
            array([0] * 6 + [1] * 6),
            5,
            array(np.linspace(0, 1, 6)[:, None]),
            array([1, 2, 1, 1, 2, 1]),
        ),
    )
    for path in paths:
        for limit, expected in ((5, "sampled"), (0.1, "violated")):
            report = cp.verify_between_nodes(
                path, ([0, 0.5, 1], [1, 1, 1]), [V([limit]), A([100])], samples=3
            )
            assert report.verdict == expected
            assert report.proven_stages == 0


def test_tensor_half_open(tensor):
    array, _, _ = tensor

    class Step(ta.AbstractGeometricPath):
        path_interval = array([0, 1])
        dof = 1

        def __call__(self, s, order=0):
            assert s.dtype == self.path_interval.dtype
            return (s >= 0.5) * 2.0 + s * 0

    report = cp.verify_between_nodes(Step(), ([0, 0.5, 1], [1, 1, 1]), [V([1])])
    assert [r.verdict for r in report.stages] == ["sampled", "violated"]


def test_tensor_clock(tensor):
    array, device, dtype = tensor
    path = ta.PiecewisePolynomialPath(array([0, 1]), array([[[1]], [[0]]]))
    if device == "cpu" and dtype == "float32":
        packed = array([1, 1, 1, 0, 0, 1])
        traj = ta.ParametrizeConstAccel(
            path, array([0, 0.5, 1]), packed[:3], packed=packed
        )
    else:
        backend = "metal" if device == "mps" else device
        r = cp.retime(
            path,
            [V([2]), A([3])],
            gridpoints=np.linspace(0, 1, 30) ** 1.5,
            mu=0.01,
            backend=backend,
        )
        assert r.status == "Ok", r.diagnostics
        assert cp.verify_between_nodes(path, r.profile, [V([4])]).verdict == "proven"
        traj = r.trajectory
    assert cp.verify_between_nodes(path, traj, [V([4])]).verdict == "proven"
    times = _host(traj.times).copy()
    times[1] = np.nextafter(times[1], np.array(np.inf, dtype=dtype))
    traj.times = array(times)
    with pytest.raises(ValueError, match="timing"):
        cp.verify_between_nodes(path, traj, [V([4])])
    packed = _host(traj.packed).copy()
    n = len(traj.s)

    def replay():
        edited = ta.ParametrizeConstAccel(
            path, traj.s, array(np.sqrt(packed[:n])), packed=array(packed)
        )
        return cp.verify_between_nodes(path, edited, [V([4])])

    if dtype == "float32":
        packed[-1] = np.nextafter(packed[-1], np.float32(np.inf))
        assert replay().verdict == "proven"
    packed[-1] *= 1.01
    with pytest.raises(ValueError, match="timing"):
        replay()


def test_jax_scan_total():
    jax = pytest.importorskip("jax")
    with jax.enable_x64(True):
        xp = jax.numpy
        s = xp.linspace(0, 1, 100)
        x = xp.full_like(s, 3.0)
        u = xp.zeros_like(s[:-1])
        dt = xp.diff(s) / xp.sqrt(x[:-1])
        total = xp.cumsum(dt)[-1]
        path = ta.PolynomialPath([0, 1])
        packed = xp.concatenate((x, u, total[None]))
        traj = ta.ParametrizeConstAccel(path, s, xp.sqrt(x), packed=packed)
        assert cp.verify_between_nodes(path, traj, [V([2])]).verdict == "proven"


def test_tensor_rounded_boundary(tensor):
    array, _, _ = tensor

    class StepDown(ta.AbstractGeometricPath):
        path_interval = array([0, 1])
        dof = 1

        def __call__(self, s, order=0):
            return (s <= 0.7) * 1.0

    limit = np.nextafter(np.sqrt(1e-7), 0.0)
    report = cp.verify_between_nodes(
        StepDown(), ([0.0, 0.7, 1.0], [0.0, 1e-7, 1.0]), [V([limit])], samples=1
    )
    assert report.stages[1].verdict == "violated"


def test_tensor_short_stage(tensor):
    array, device, dtype = tensor
    path = ta.PiecewisePolynomialPath(array([1, 2]), array([[[1]], [[0]]]))
    if device != "cpu" and dtype == "float32":
        result = cp.retime(
            path,
            [V([2]), A([3])],
            gridpoints=np.array([1.0, 1 + 1.4 * 2**-23, 2.0]),
            v_start=1.0,
            v_end=1.5,
            mu=0.01,
            backend="metal" if device == "mps" else "cuda",
            certify="enclose",
        )
        assert result.status == "Ok"
        assert result.diagnostics.internode.verdict == "proven"
        assert (
            cp.verify_between_nodes(path, result.profile, [V([2])]).verdict == "proven"
        )
    else:
        s = array([1, 1 + 2**-23, 2])
        packed = array([1, 1, 1, 0, 0, 1])
        traj = ta.ParametrizeConstAccel(path, s, packed[:3], packed=packed)
        assert cp.verify_between_nodes(path, traj, [V([2])]).verdict == "proven"


def test_tensor_executed_speed(tensor):
    array, _, dtype = tensor
    path = ta.PiecewisePolynomialPath(array([0, 2]), array([[[1]], [[0]]]))
    s = array([0, 1 - 2**-20, 1])
    total = float(np.float32(1 - 2**-20 / 3) + np.float32(5 * 2**-23))
    packed = array([1, 1, 4, 0, 1.5 * 2**20, total])
    traj = ta.ParametrizeConstAccel(path, s, array([1, 1, 2]), packed=packed)
    assert _host(traj(array([total - 2**-23]), 1)).item() == 2.6875
    assert cp.verify_between_nodes(path, traj, [V([2.01])]).verdict == "sampled"
    if dtype == "float32":
        for n, u in [(1, 1e10), (2, 2**24), (16, 1650000)]:
            s = array([0.5, 0.5 + n * 2**-24])
            packed = array([1, 4, u, n * 2**-24 / 1.5])
            traj = ta.ParametrizeConstAccel(path, s, array([1, 2]), packed=packed)
            with pytest.raises(ValueError, match="acceleration"):
                cp.verify_between_nodes(path, traj, [V([2.01])])


@pytest.fixture(
    params=[spec for spec in devices() if spec[2] == "float64"],
    ids=lambda spec: "-".join(spec),
)
def tensor64(request):
    yield from _tensor(*request.param)


def test_native_prefix_serial_total(tensor64):
    array, device, _ = tensor64
    step = (3 if device == "cuda" else 1) * 2.0**-53
    nodes = 0.5 + np.arange(32) * step
    s = np.r_[0.0, nodes, nodes[-1] + 4 * 2.0**-53]
    x = np.full_like(s, 1.5625)
    x[-1] = 4
    speed = np.sqrt(x)
    u = np.diff(x) / (2 * np.diff(s))
    dt = 2 * np.diff(s) / (speed[:-1] + speed[1:])
    totals = [np.cumsum(dt)[-1]]
    path = ta.PiecewisePolynomialPath(array([0.0, 2.0]), array([[[1.0]], [[0.0]]]))
    if path._xp.__name__ == "jax.numpy":
        totals.append(float(path._xp.cumsum(array(dt))[-1]))
    for total in totals:
        packed = array(np.r_[x, u, total])
        traj = ta.ParametrizeConstAccel(path, array(s), array(speed), packed=packed)
        profile = Profile(
            traj.s, array(x), array(u), packed[-1], array(speed), array(u)
        )
        query = np.nextafter(total, 0)
        observed = _host(traj(array(query), 1)).item()
        assert observed == 1.25 + u[-1] * (query - float(traj.times[-2]))
        expected = "sampled" if observed > 2.01 else "proven"
        for value in (profile, traj):
            assert cp.verify_between_nodes(path, value, [V([2.01])]).verdict == expected
            assert cp.verify_between_nodes(path, value, [V([4])]).verdict == "proven"


def test_braking_crosses_knot_before_stop(tensor):
    array, _, dtype = tensor
    scalar = np.dtype(dtype).type
    knot = np.nextafter(scalar(13.5), scalar(14))
    path = ta.PiecewisePolynomialPath(
        array([0, knot, 14.5]), array([[[1], [10]], [[0], [knot]]])
    )
    s, speed = array([0, 13.5, 14.5]), array([9, 0, 1])
    packed = array([81, 0, 1, -3, 0.5, 5])
    traj = ta.ParametrizeConstAccel(path, s, speed, packed=packed)
    query = array(3 - 2 * np.spacing(scalar(3)))
    assert _host(traj(query, 2)).item() == -30
    grid, _, rates, (v, times, _) = validation._profile(traj)
    rate = Fraction(rates[0])
    execution = validation._execution_bounds(
        grid[:2], Fraction(v[0]), Fraction(v[1]), rate, times[:2], scalar, False
    )
    assert execution is not None and execution[0] >= knot
    poly = validation._polynomial(validation._pieces(path))
    for limit, bounded in [(6, False), (31, True)]:
        constraints = [A([limit])]
        limits = validation._constraints(constraints)
        model = validation._model(poly, grid, limits, 1, None)
        assert validation._clock_stage(
            model, poly, limits, grid[0], rate, execution, False, 6
        ) == bounded
        incoming, outgoing = cp.verify_between_nodes(path, traj, constraints).stages
        assert incoming.verdict == "sampled" and incoming.witness is None
        assert outgoing.verdict == "violated" and outgoing.witness == knot


def test_position_speed_decoupling(tensor):
    array, _, dtype = tensor
    ulp = float(np.finfo(dtype).eps)
    s = array([1, 1 + 2 * ulp])
    for slopes, speeds, rate, query, bounds in [
        ([1, 10], [3, 1], -2, 0.2, [-22.5, 22.5]),
        ([10, 1], [1, 3], 2, 0.4, [2.2, 100]),
    ]:
        path = ta.PiecewisePolynomialPath(
            array([1, 1 + ulp, 1 + 2 * ulp]),
            array([[[slopes[0]], [slopes[1]]], [[0], [slopes[0] * ulp]]]),
        )
        speed = array(speeds)
        packed = array([speeds[0] ** 2, speeds[1] ** 2, rate / ulp, ulp])
        traj = ta.ParametrizeConstAccel(path, s, speed, packed=packed)
        observed = _host(traj(array(query * ulp), 1)).item()
        assert not bounds[0] <= observed <= bounds[1]
        assert cp.verify_between_nodes(path, traj, [V([bounds])]).verdict == "sampled"


@pytest.fixture(
    params=[
        spec
        for spec in devices()
        if spec[2] == "float64" and (spec[0] == "jax" or spec[1] == "cuda")
    ],
    ids=lambda spec: "-".join(spec),
)
def parallel_scan(request):
    yield from _tensor(*request.param)


def test_terminal_reverse_jump(parallel_scan):
    array, device, _ = parallel_scan
    path = ta.PiecewisePolynomialPath(array([0, 1]), array([[[0.01]], [[1]], [[0]]]))
    torch = path._xp.__name__ == "torch"
    count, step = (14, 29) if torch else (3 if device == "cuda" else 17, 25)
    cases = [(count, step, 6, 0.25, 0.26, 0.5)]
    if device == "cpu":
        cases.append((22, 51, 21, 0.125, 0.13, 0.75))
    for n, stride, width, first, base, stop in cases:
        ulp = np.spacing(base)
        nodes = base + np.arange(n) * stride * ulp
        s = np.r_[0, first, nodes, nodes[-1] + width * ulp]
        v = np.ones_like(s)
        v[:2] = s[1] / 4
        v[-1] = stop
        u = np.diff(v**2) / (2 * np.diff(s))
        total = np.cumsum(2 * np.diff(s) / (v[1:] + v[:-1]))[-1]
        packed = array(np.r_[v**2, u, total])
        traj = ta.ParametrizeConstAccel(path, array(s), array(v), packed=packed)
        t = np.nextafter(total, 0)
        elapsed = t - float(traj.times[-2])
        assert 1 + u[-1] * elapsed == 0
        exact = 1 + Fraction(u[-1]) * Fraction(elapsed)
        assert exact == (0 if stop == 0.5 else Fraction(1, 2**54))
        assert _host(traj(array(t), 1)).item() > 1.05
        assert cp.verify_between_nodes(path, traj, [V([1.05])]).verdict == "sampled"
        if stop == 0.5:
            jump = ta.PiecewisePolynomialPath(
                array([0, s[-2], 1]), array([[[10], [1]], [[0], [10 * s[-2]]]])
            )
            back = ta.ParametrizeConstAccel(jump, array(s), array(v), packed=packed)
            assert _host(back(array(t), 1)).item() == 15
            constraints = [A([1.1 * 2**50])]
            report = cp.verify_between_nodes(jump, back, constraints)
            assert report.verdict == "violated" and report.witness == s[-2]
            grid, x, rates, clock = validation._profile(back)
            pieces = validation._pieces(jump)
            poly = validation._polynomial(pieces)
            limits = validation._constraints(constraints)
            model = validation._model(poly, grid, limits, 1, None)
            safe = validation._clock_proof(
                poly, limits, clock, grid, x, rates, model, 6, pieces=pieces
            )
            assert not safe[-1]


@pytest.fixture(
    params=[("numpy", "cpu", "float64"), *devices()], ids=lambda spec: "-".join(spec)
)
def clock_array(request):
    name, device, dtype = request.param
    if name == "numpy":
        yield lambda x: np.asarray(x, float), np.float64
    else:
        for array, _, _ in _tensor(name, device, dtype):
            yield array, np.dtype(dtype).type


def test_constant_tangent_domain(clock_array):
    array, dtype = clock_array
    s, v = array([0, 13.5]), array([9, 0])
    packed = array([81, 0, -3, 3])
    path = ta.PiecewisePolynomialPath(s, array([[[1]], [[0]]]))
    query = array(3 - 2 * np.spacing(dtype(3)))
    assert cp.clock.evaluate(s, packed, query).s.item() > 13.5
    assert not cp.trajectory.evaluate(path, s, packed, query).valid.item()
    profile = Profile(s, v * v, packed[2:3], packed[-1], v, packed[2:3])
    for value in (
        profile,
        ta.ParametrizeConstAccel(path, s, v, packed=packed),
        ta.ParametrizeConstAccel(path, s, v),
    ):
        assert cp.verify_between_nodes(path, value, [V([10])]).verdict == "sampled"


def test_default_clock_quantization(clock_array):
    array, dtype = clock_array
    h = float(np.finfo(dtype).eps)
    s = array([1, 1 + h])
    path = ta.PiecewisePolynomialPath(s, array([[[-0.25 / h]], [[1]], [[0]]]))
    traj = ta.ParametrizeConstAccel(path, s, array([1, 3]))
    assert traj(array(h / 4), 1).item() == 2
    for limit, expected in [(1.7, "sampled"), (4, "proven")]:
        assert cp.verify_between_nodes(path, traj, [V([limit])]).verdict == expected

    s = array([2, 2.75, 3.5])
    path = ta.PiecewisePolynomialPath(s, array([[[0], [5]], [[1], [1]], [[0], [0.75]]]))
    traj = ta.ParametrizeConstAccel(path, s, array([0.5, 1, 0.5]))
    rem = {
        "coefficients": [[[1, 0, 0, 0]], [[1, 7.5, 0, 0]]],
        "tangent": [0, 0],
        "curvature": [0, 0],
    }
    assert traj(array(np.nextafter(dtype(1), dtype(0))), 2).item() == 10.5
    for limit, expected in [(10, "sampled"), (12, "proven")]:
        report = cp.verify_between_nodes(path, traj, [A([limit])], remainders=rem)
        assert report.verdict == expected


def test_final_acceleration_from_rest(clock_array):
    array, dtype = clock_array
    left, right = (
        (dtype(0.1), dtype(2.2)) if dtype == np.float32 else (dtype(0.2), dtype(1.2))
    )
    path = ta.PiecewisePolynomialPath(
        array([0, left, 3]), array([[[100], [1]], [[0], [100 * left]]])
    )
    s = array([left, right])
    for speed, t in [
        (1, np.nextafter(dtype(0), dtype(1))),
        (2.0 ** (-50 if dtype == np.float32 else -500), 2.0**-50),
    ]:
        rate = dtype(speed**2) / (dtype(2) * (right - left))
        total = (right - left) / dtype(speed / 2)
        packed = array([0, speed**2, rate, total])
        clock = cp.clock.evaluate(s, packed, array(t))
        state = cp.trajectory.evaluate(path, s, packed, array(t))
        assert state.valid.item() and clock.s.item() >= left and clock.w.item() >= 0
        assert 0 <= state.q_ddot.item() <= 2 * float(rate) <= 1
        traj = ta.ParametrizeConstAccel(path, s, array([0, speed]), packed=packed)
        report = cp.verify_between_nodes(path, traj, [A([2 * float(rate)])])
        assert report.verdict == ("sampled" if dtype == np.float32 else "proven")


def test_subnormal_clock_knots(clock_array):
    array, dtype = clock_array
    tiny = float(np.finfo(dtype).tiny)
    for h, expected in ((tiny / 2, "sampled"), (0.0, "proven"), (tiny, "proven")):
        for grid in ([h, 1], [-1, -h], [-1, h, 1.5]):
            s = array(grid)
            path = ta.PiecewisePolynomialPath(
                array([grid[0], grid[-1]]), array([[[1]], [[0]]])
            )
            traj = ta.ParametrizeConstAccel(path, s, array([1] * len(grid)))
            assert cp.verify_between_nodes(path, traj, [V([2])]).verdict == expected
