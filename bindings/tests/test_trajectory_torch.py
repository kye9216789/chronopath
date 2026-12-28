from importlib.util import find_spec
from math import comb

import numpy as np
import pytest

from chronopath import has_metal, kinematics, trajectory
from chronopath.nurbs import DynamicNurbsPath
from chronopath.paths import PiecewisePolynomial

KNOTS = [0.0] * 4 + [0.43] + [1.0] * 4
GRID = np.linspace(0, 1, 7)
CONTROLS = np.array([[0.0, 0.0], [0.14, 0.09], [0.47, -0.04], [0.81, 0.2], [1.0, 0.25]])
WEIGHTS = np.array([1.0, 1.15, 0.95, 0.9, 1.05])
TIMES = np.array([0.17, 0.39, 0.78])
LIMITS = ([1.4, 1.2], [2.1, 2.5])


def scipy_jets(k, p, c, w, s):
    spline = pytest.importorskip("scipy.interpolate").BSpline
    if w is None:
        w = np.ones(len(c))
    f = spline(k, np.column_stack((c * w[:, None], w)), p)
    h = [f(s, n) if n <= p else np.zeros_like(f(s)) for n in range(4)]
    out = []
    for n, a in enumerate(h):
        v = a[..., :-1].copy()
        for j in range(1, n + 1):
            v -= comb(n, j) * h[j][..., -1:] * out[n - j]
        out.append(v / h[0][..., -1:])
    return out


def jet_case(p, rational):
    k = [0.0] * (p + 1) + [0.23] * min(p, 2) + [0.625] + [1.0] * (p + 1)
    rng = np.random.default_rng(580 + p)
    m = len(k) - p - 1
    c = rng.normal(size=(2, m, 3))
    w = rng.uniform(0.7, 1.4, (2, m)) if rational else None
    s = np.array(
        [[0.0, 0.1, 0.23, 0.625, 0.9, 1.0], [0.07, 0.16, 0.42, 0.58, 0.625, 0.99]]
    )
    ref = np.stack(
        [scipy_jets(k, p, c[i], None if w is None else w[i], s[i]) for i in range(2)], 1
    )
    return k, c, w, s, ref


def objective(y):
    return (y.q + 0.12 * y.q_dot + 0.03 * y.q_ddot**2).sum()


def problem(xp, array, solve, backend):
    spec = kinematics.rest_to_rest(GRID, 2, mu=0.025, backend=backend)
    k, grid, v, a = map(array, (KNOTS, GRID, *LIMITS))

    def loss(c, w, t):
        path = DynamicNurbsPath(k, 3, c, w)
        _, qs, qss = path.jets(grid, 2)
        params = kinematics.joint_parameters(qs, qss, v, a, xp=xp)
        return objective(trajectory.evaluate(path, grid, solve(spec, params), t))

    return loss


def reference(c, w, t, profile=None):
    if profile is None:
        _, qs, qss, _ = scipy_jets(KNOTS, 3, c, w, GRID)
        params = kinematics.joint_parameters(qs, qss, *map(np.array, LIMITS), xp=np)
        spec = kinematics.rest_to_rest(GRID, 2, mu=0.025, tolerance=1e-12)
        profile = spec.solve(params).require()
    v = np.sqrt(profile[: len(GRID)])
    prefix = np.r_[0.0, np.cumsum(2 * np.diff(GRID) / (v[1:] + v[:-1]))]
    assert np.all((t > 0) & (t < prefix[-1]))
    i = np.searchsorted(prefix, t, side="right") - 1
    a = profile[len(GRID) + i]
    r = t - prefix[i]
    s = GRID[i] + v[i] * r + 0.5 * a * r * r
    speed = (v[i] + a * r)[:, None]
    q, qs, qss, _ = scipy_jets(KNOTS, 3, c, w, s)
    return (
        q + 0.12 * qs * speed + 0.03 * (qss * speed**2 + qs * a[:, None]) ** 2
    ).sum(), profile


def differences(f, args, h):
    result = []
    for a in args:
        g = np.empty_like(a)
        for index in np.ndindex(a.shape):
            x = a[index]
            a[index] = x + h
            hi = f(*args)
            a[index] = x - h
            lo = f(*args)
            a[index] = x
            g[index] = (hi - lo) / (2 * h)
        result.append(g)
    return result


def check_solver(value, grads, fp32):
    args = [a.copy() for a in (CONTROLS, WEIGHTS, TIMES)]
    ref, profile = reference(*args)
    full = differences(lambda *x: reference(*x)[0], args, 1e-5)
    direct = differences(lambda *x: reference(*x, profile)[0], args, 1e-5)
    assert all(np.max(abs(a - b)) > 0.01 for a, b in zip(full[:2], direct[:2]))
    tol = 3e-4 if fp32 else 2e-7
    np.testing.assert_allclose(value, ref, atol=tol, rtol=tol)
    for actual, expected in zip(grads, full):
        np.testing.assert_allclose(actual, expected, atol=tol, rtol=tol)


def mixed(array):
    return tuple(
        map(
            array,
            (
                [0.0, 0.5, 1.0],
                [[0.0, 1.0, 0.0], [np.nan] * 3, [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
                [[0.4, 1.0, 2.0, np.inf, -1.0, np.nan]] * 4,
                [[1.0, 1.2, 1.0], [1.0, 1.2, 1.0], [1.0, 0.0, 1.0], [1.0, np.nan, 1.0]],
                [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
                [[0.0], [0.45], [1.0]],
            ),
        )
    )


def mixed_loss(grid, x, t, w, k, c):
    y = trajectory.evaluate(DynamicNurbsPath(k, 2, c, w), grid, x, t)
    return objective(y), y


def check_mixed(y, grads):
    np.testing.assert_array_equal(y.valid, [[1, 1, 1, 0, 0, 0]] + [[0] * 6] * 3)
    np.testing.assert_array_equal(y.nonsmooth[0], [0, 1, 1, 0, 0, 0])
    for a in y[:3]:
        assert np.isfinite(a).all() and not a[~y.valid].any()
    for g in grads:
        assert np.isfinite(g).all() and g[0].any() and not g[1:].any()
    assert not grads[1][0, 3:].any()


def polynomial(c, t, array):
    y = trajectory.evaluate(
        PiecewisePolynomial(array([0.0, 0.5, 1.0]), c),
        array([0.0, 0.5, 1.0]),
        array([1.0, 1.0, 1.0]),
        t,
    )
    return objective(y)


def check_poly(grads):
    def loss(c, t):
        i = (t >= 0.5).astype(int)
        r = t - 0.5 * i
        a, b, d, e = c[:, i]
        return (
            a * r**3
            + b * r**2
            + d * r
            + e
            + 0.12 * (3 * a * r**2 + 2 * b * r + d)
            + 0.03 * (6 * a * r + 2 * b) ** 2
        ).sum()

    for g, ref in zip(grads, differences(loss, poly_inputs(), 1e-5)):
        np.testing.assert_allclose(g, ref, atol=2e-6, rtol=2e-6)


def poly_inputs():
    return np.arange(8.0).reshape(4, 2) / 8, np.array([0.2, 0.75])


devices = []
if find_spec("torch"):
    import torch

    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    if torch.backends.mps.is_available():
        devices.append("mps")


@pytest.fixture(params=devices)
def device(request):
    return request.param


def factory(device, fp32=False):
    return lambda x: torch.as_tensor(
        x,
        device=device,
        dtype=torch.float32 if fp32 or device == "mps" else torch.float64,
    )


def host(x):
    return x.detach().cpu().numpy()


@pytest.mark.parametrize("degree", range(1, 6))
@pytest.mark.parametrize("rational", [False, True])
def test_jets(device, degree, rational):
    array = factory(device)
    k, c, w, s, ref = jet_case(degree, rational)
    query = array(s).requires_grad_()
    jets = DynamicNurbsPath(
        array(k), degree, array(c), None if w is None else array(w)
    ).jets(query)
    tol = 3e-3 if device == "mps" else 1e-10
    np.testing.assert_allclose(host(torch.stack(jets)), ref, atol=tol, rtol=tol)
    (grad,) = torch.autograd.grad(jets[2].sum(), query)
    np.testing.assert_allclose(host(grad), ref[3].sum(-1), atol=tol, rtol=tol)


@pytest.mark.parametrize("fp32", [True, False])
def test_isolation(device, fp32):
    args = mixed(factory(device, fp32))
    inputs = tuple(a.requires_grad_() for a in args[1:4])
    loss, y = mixed_loss(*args)
    check_mixed(
        trajectory.Trajectory(*map(host, y)),
        list(map(host, torch.autograd.grad(loss, inputs))),
    )


def test_polynomial(device):
    array = factory(device)
    args = [array(a).requires_grad_() for a in poly_inputs()]
    check_poly(map(host, torch.autograd.grad(polynomial(*args, array), args)))


def test_solver(device):
    from chronopath.torch import solve

    array = factory(device, device != "cpu")
    loss = problem(torch, array, solve, "metal" if device == "mps" else device)
    args = [array(a).requires_grad_() for a in (CONTROLS, WEIGHTS, TIMES)]
    if device == "mps" and not has_metal():
        with pytest.raises(RuntimeError, match="MPS requires a Metal wheel"):
            loss(*args)
        return
    value = loss(*args)
    check_solver(
        host(value), list(map(host, torch.autograd.grad(value, args))), device != "cpu"
    )


def test_switch_callable(device):
    array = factory(device)
    grid = array([0.0, 0.5, 1.0])
    t = array([0.0, 1.0, 2.0])

    def jets(s):
        return s * s, 2 * s, torch.ones_like(s) * 2

    y = trajectory.evaluate(jets, grid, array([0.0, 1.0, 0.0]), t)
    np.testing.assert_array_equal(host(y.q_ddot), [0.0, 1.0, -2.0])
    assert y.nonsmooth.all()
    path = DynamicNurbsPath(
        array([0.0, 0.0, 1.0, 1.0]), 1, array([[[0.0], [2.0]], [[1.0], [4.0]]])
    )
    sample = trajectory.evaluate(path, grid, array([0.0, 1.0, 0.0]), array(1.0))
    np.testing.assert_array_equal(host(sample.q), [[1.0], [2.5]])


if "cuda" in devices:

    def test_cuda_graph():
        from chronopath.torch import solve

        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            array = factory("cuda", True)
            loss = problem(torch, array, solve, "cuda")
            args = [
                array(np.tile(a, (4,) + (1,) * a.ndim)).requires_grad_()
                for a in (CONTROLS, WEIGHTS, TIMES)
            ]

            def step():
                value = loss(*args)
                return value, *torch.autograd.grad(value, args)

            for _ in range(3):
                step()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                captured = step()
            for _ in range(3):
                with torch.no_grad():
                    args[0][1, 1, 0].add_(0.001)
                    args[1][2, 2].add_(0.003)
                    args[2][3, 0].add_(0.01)
                graph.replay()
                for a, b in zip(captured, step()):
                    assert b.isfinite().all() and b.abs().sum() > 0
                    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)


def failed_batch(array, solve_with_status, backend):
    spec = kinematics.rest_to_rest(GRID, 2, mu=0.025, backend=backend)
    grid = array(GRID)
    path = DynamicNurbsPath(array(KNOTS), 3, array(CONTROLS), array(WEIGHTS))
    rows = np.tile([1.0, 0.0, -2.0, 2.0], (2, len(spec.rows)))
    rows[1, 3] = -3.0

    def loss(params):
        profile, ok = solve_with_status(spec, params)
        y = trajectory.evaluate(path, grid, profile, array([0.17, 0.39, -0.1]))
        return objective(y), (ok, y.valid)

    return loss, array(rows)


def check_failed(value, status, gradient):
    assert np.isfinite(value) and value != 0
    np.testing.assert_array_equal(status[0], [True, False])
    np.testing.assert_array_equal(status[1], [[True, True, False], [False] * 3])
    assert np.isfinite(gradient).all() and gradient[0].any() and not gradient[1].any()


def test_failed_solver(device):
    from chronopath.trajectory import solve_with_status

    loss, p = failed_batch(
        factory(device, device != "cpu"),
        solve_with_status,
        "metal" if device == "mps" else device,
    )
    if device == "mps" and not has_metal():
        with pytest.raises(RuntimeError, match="MPS requires a Metal wheel"):
            loss(p.requires_grad_())
        return
    value, status = loss(p.requires_grad_())
    (gradient,) = torch.autograd.grad(value, p)
    check_failed(host(value), tuple(map(host, status)), host(gradient))


def test_dynamic_domain_and_batch(device):
    array = factory(device)
    k = array([-2.0, -2.0, 0.0, 0.0])
    c = array([[[1.0], [3.0]], [[0.0], [2.0]]]).requires_grad_()
    w = array([[1.0, 2.0], [2.0, 1.0]]).requires_grad_()
    s = array([[-2.0, -1.0, 0.0, 1.0], [-2.0, -1.0, 0.0, np.nan]]).requires_grad_()
    path = DynamicNurbsPath(k, 1, c, w)
    q = path(s)
    batched = torch.vmap(lambda a, b, u: DynamicNurbsPath(k, 1, a, b)(u))(c, w, s)
    torch.testing.assert_close(q, batched, equal_nan=True)
    np.testing.assert_allclose(
        host(q[:, :3, 0]), [[1.0, 7 / 3, 3.0], [0.0, 2 / 3, 2.0]], rtol=2e-7
    )
    assert q[:, 3].isnan().all()
    grads = torch.autograd.grad(q[:, :3].sum(), (c, w, s))
    assert all(g.isfinite().all() for g in grads) and not grads[-1][:, 3].any()
    with pytest.raises(ValueError):
        DynamicNurbsPath(k, 2, c, w)
    assert DynamicNurbsPath(array([-2.0, -1.0, -2.0, 0.0]), 1, c, w)(s).isnan().all()


def check_extreme_jets(xp, array, differentiate, fp32):
    tiny = 1e-25 if fp32 else 1e-180
    k = array([0.0, 0.0, 1.0, 1.0])
    for order, weight in ((1, tiny), (2, tiny), (3, 1e-15 if fp32 else 1e-110)):

        def loss(c, w, s):
            values = xp.stack(DynamicNurbsPath(k, 1, c, w).jets(s, order))
            return values[:, 0].sum(), values

        value, values, grads = differentiate(
            loss, array([[1.0], [3.0]]), array([weight, 1.0]), array([0.3, 0.0])
        )
        assert np.isfinite(value) and np.isfinite(values[:, 0]).all()
        if order == 1:
            assert np.isfinite(values[:, 1]).all()
        else:
            assert np.isnan(values[:, 1]).all()
        assert all(np.isfinite(a).all() for a in grads)
        assert grads[-1][1] == 0.0

    def velocity(c, t):
        path = DynamicNurbsPath(k, 1, c)
        y = trajectory.evaluate(path, array([0.0, 0.5, 1.0]), array([4.0, 4.0, 4.0]), t)
        return (y.q + y.q_dot + y.q_ddot).sum(), y.valid

    limit = np.finfo(np.float32 if fp32 else np.float64).max
    value, valid, grads = differentiate(
        velocity, array([[0.0], [0.75 * limit]]), array([0.1])
    )
    assert value == 0.0 and not valid.any()
    for g in grads:
        np.testing.assert_array_equal(g, 0.0)

    path = DynamicNurbsPath(
        array([0.0, 0.0, 0.5, 1.0, 1.0]),
        1,
        array([[0.0], [1.0], [2.0]]),
        array([tiny, tiny, 1.0 / tiny]),
    )
    for jet, want in zip(path.jets(array([0.25]), 2), (0.5, 2.0, 0.0)):
        np.testing.assert_allclose(
            host(jet) if xp.__name__ == "torch" else np.asarray(jet), want, rtol=2e-6
        )
    with pytest.raises(ValueError):
        path.jets(array([0.25]), True)


def check_rejected_samples(xp, array, differentiate, fp32, case):
    if case == "extreme":
        return check_extreme_jets(xp, array, differentiate, fp32)

    tiny_weight = 1e-25 if fp32 else 1e-180
    sub = 1e-42 if fp32 else 1e-315
    grid = array([0.0, 0.5, 1.0])
    x = array([1.0, 1.0, 1.0])

    if case == "rational":

        def loss(c, w, t):
            path = DynamicNurbsPath(array([0.0, 0.0, 1.0, 1.0]), 1, c, w)
            y = trajectory.evaluate(path, grid, x, t)
            return (y.q + y.q_dot + y.q_ddot).sum(), y.valid

        c, w = array([[1.0], [3.0]]), array([tiny_weight, 1.0])
        ref, ok, expected = differentiate(loss, c, w, array([0.3]))
        assert ok.all() and np.isfinite(ref)
        np.testing.assert_allclose(expected[1][0], -130.59259259259, rtol=2e-6)
        for invalid in [-1.0, np.nan, 0.0]:
            value, valid, grads = differentiate(loss, c, w, array([0.3, invalid]))
            np.testing.assert_array_equal(valid, [True, False])
            np.testing.assert_array_equal(value, ref)
            for actual, want in zip(grads, (*expected[:2], np.r_[expected[2], 0.0])):
                np.testing.assert_array_equal(actual, want)
        return

    if case == "spacing":

        def loss(c, s):
            knots = array([0.0, 0.0, 0.0, sub, 1.0, 1.0, 1.0])
            jets = xp.stack(DynamicNurbsPath(knots, 2, c).jets(s))
            return xp.where(xp.isfinite(jets), jets, 0.0).sum(), jets

        value, jets, grads = differentiate(
            loss, array([[0.0], [0.3], [0.7], [1.0]]), array([0.5, 0.8])
        )
        assert np.isnan(jets).all() and value == 0.0
        for g in grads:
            np.testing.assert_array_equal(g, 0.0)
        return

    def loss(c, w, s):
        path = DynamicNurbsPath(array([0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0]), 2, c, w)
        if case == "jets":
            jets = xp.stack(path.jets(s), -1)
            return jets[0].sum(), xp.isfinite(jets).all(-1).all(-1)
        y = trajectory.evaluate(path, grid, x, s)
        return (y.q[0] + y.q_dot[0] + y.q_ddot[0]).sum(), y.valid

    c = array([[0.0, 0.1], [0.3, 0.4], [0.7, 0.2], [1.0, 0.9]])
    weights = [[1.0, 1.2, 0.8, 1.1], [sub] * 4, [1.0, sub, sub, sub]]
    queries = [[0.2, 0.8]] * 3
    value, valid, grads = differentiate(loss, c, array(weights), array(queries))
    ref, _, expected = differentiate(loss, c, array(weights[:1] * 3), array(queries))
    assert valid[0].all() and not valid[1].any() and not valid[2, 1]
    np.testing.assert_array_equal(value, ref)
    for g, want in zip(grads, (expected[0], expected[1][0], expected[2][0])):
        assert np.isfinite(g).all()
        if g.ndim != want.ndim:
            np.testing.assert_array_equal(g[1:], 0.0)
            g = g[0]
        np.testing.assert_array_equal(g, want)


@pytest.mark.parametrize(
    "case", ["rational", "jets", "trajectory", "spacing", "extreme"]
)
@pytest.mark.parametrize("fp32", [True, False])
def test_rejected_samples(device, fp32, case):
    def differentiate(fn, *args):
        value, aux = fn(*(a.requires_grad_() for a in args))
        return (
            host(value),
            host(aux),
            tuple(map(host, torch.autograd.grad(value, args))),
        )

    check_rejected_samples(
        torch, factory(device, fp32), differentiate, fp32 or device == "mps", case
    )


def tight_curve(array, degree, fp32):
    width = {3: (1e-25, 1e-180), 4: (1e-13, 1e-110), 5: (1e-10, 1e-10)}
    h = width[degree][0 if fp32 else 1]
    knots = [0.0] * (degree + 1) + [h] + [1.0] * (degree + 1)
    return array(knots), array(np.arange(degree + 2)[:, None])


def tight_jets(k, c, s):
    degree = c.shape[0] - 2
    jets = DynamicNurbsPath(k, degree, c).jets(s, 2 if degree == 3 else 0)
    return sum(a[0].sum() for a in jets)


def tight_trajectory(k, c, grid, x, t):
    y = trajectory.evaluate(DynamicNurbsPath(k, 3, c), grid, x, t)
    return (y.q + y.q_dot + y.q_ddot).sum(), y.valid


def check_tight_clock(value, valid, dx, dt):
    np.testing.assert_array_equal(valid, [True] + [False] * (len(dt) - 1))
    np.testing.assert_array_equal(value, 6.25)
    np.testing.assert_array_equal(dt, [3.0] + [0.0] * (len(dt) - 1))
    np.testing.assert_array_equal(dx, [0.375, -1.59375, 3.84375])


@pytest.mark.parametrize("fp32", [True, False])
@pytest.mark.parametrize("degree", [3, 4, 5])
def test_tight_span(device, fp32, degree):
    array = factory(device, fp32)
    k, c = tight_curve(array, degree, fp32 or device == "mps")
    rejected = [-1.0, np.nan, 0.0] if degree == 3 else [-1.0, np.nan]
    for times in ([0.75], [0.75, *rejected]):
        t = array(times).requires_grad_()
        loss = tight_jets(k, c, t)
        (ds,) = torch.autograd.grad(loss, t)
        if degree != 3:
            np.testing.assert_allclose(
                host(ds), [degree] + [0.0] * (len(t) - 1), rtol=2e-6
            )
            continue
        np.testing.assert_array_equal(host(ds), [3.0] + [0.0] * (len(t) - 1))
        x = array([1.0, 1.0, 1.0]).requires_grad_()
        value, valid = tight_trajectory(k, c, array([0.0, 0.5, 1.0]), x, t)
        dx, dt = torch.autograd.grad(value, (x, t))
        check_tight_clock(*map(host, (value, valid, dx, dt)))
