from dataclasses import replace

import numpy as np
import pytest

from chronopath.kinematics import joint_parameters, rest_to_rest

KNOTS = (0.0,) * 4 + (1.0,) * 4
CASES = [(d, b, n) for d in (2, 3, 6) for b in (1, 8, 32) for n in (16, 32)]
STEPS = 60
RATE = 0.005


def curve_case(d, batch, n):
    spec = rest_to_rest(np.linspace(0, 1, n), d, backend="cuda", mu=0.001)
    rng = np.random.default_rng(51)
    p = rng.uniform(-0.6, 0.6, (batch, 4, d)).astype("f")
    p[:, :, :2] = [[0, 0], [0.15, 1.1], [0.8, -0.6], [1, 0.4]]
    p[:, 1:3] += rng.uniform(-0.02, 0.02, (batch, 2, d))
    w = rng.uniform(0.85, 1.15, (batch, 4)).astype("f")
    return (
        spec,
        p,
        w,
        np.linspace(0.95, 1.3, d, dtype="f"),
        np.linspace(3, 4, d, dtype="f"),
    )


def bernstein(nodes, p, w):
    s = np.asarray(nodes)
    t = 1 - s
    basis = np.array(
        [
            [t**3, 3 * s * t**2, 3 * s**2 * t, s**3],
            [-3 * t**2, 3 * t**2 - 6 * s * t, 6 * s * t - 3 * s**2, 3 * s**2],
            [6 * t, 18 * s - 12, 6 - 18 * s, 6 * s],
        ]
    ).transpose(0, 2, 1)
    h = basis @ np.column_stack((p * w[:, None], w))
    num, den = h[..., :-1], h[..., -1:]
    q = num[0] / den[0]
    tangent = (num[1] - q * den[1]) / den[0]
    curvature = (num[2] - q * den[2] - 2 * tangent * den[1]) / den[0]
    return tangent, curvature


def reference(spec, p, w, v, a):
    tangent, curvature = bernstein(spec.nodes, p, w)
    rows = []
    for i in range(len(spec.nodes) - 1):
        for k in (i, i + 1):
            rows.extend(
                (t, c, -limit, limit)
                for t, c, limit in zip(tangent[k], curvature[k], a)
            )
        if i + 1 < len(spec.nodes) - 1:
            rows.extend(
                (0, t * t, -(limit**2), limit**2) for t, limit in zip(tangent[i + 1], v)
            )
    return replace(spec, backend="cpu", tolerance=1e-11).solve(np.ravel(rows)).require()


def check_gradients(case, times, gp, gw):
    spec, points, weights, v, a = case
    p, w, v, a = (x.astype(float) for x in (points[-1], weights[-1], v, a))

    def time():
        return reference(spec, p, w, v, a)[-1]

    assert np.isfinite(times).all()
    np.testing.assert_allclose(times[-1], time(), rtol=1e-4)
    errors = []
    for x, grad in ((p, gp), (w, gw)):
        assert np.isfinite(grad).all()
        fd = np.empty_like(x)
        for idx in np.ndindex(x.shape):
            original = x[idx]
            h = 1e-5
            x[idx] = original + h
            plus = time()
            x[idx] = original - h
            minus = time()
            x[idx] = original
            fd[idx] = (plus - minus) / (2 * h)
        errors.append(float(np.max(abs(grad[-1] - fd))))
        np.testing.assert_allclose(grad[-1], fd, atol=1e-5, rtol=1e-5)
    print("fd", p.shape[-1], len(points), len(spec.nodes), *errors)


def check_training(case, points, weights, trajectory, history):
    spec, initial, _, v, a = case
    np.testing.assert_array_equal(points[:, [0, -1]], initial[:, [0, -1]])
    assert np.all(np.diff(np.vstack((history, trajectory[:, -1])), axis=0) < 0)
    assert np.all(weights > 0)
    n = len(spec.nodes)
    ratios = []
    samples = np.linspace(0, 1, 65)
    grid = np.asarray(spec.nodes)
    dense = grid[:-1, None] + np.diff(grid)[:, None] * samples
    for p, w, y in zip(
        points.astype(float), weights.astype(float), trajectory.astype(float)
    ):
        cpu = reference(spec, p, w, v.astype(float), a.astype(float))
        np.testing.assert_allclose(y[-1], cpu[-1], rtol=1e-4)
        t, c = bernstein(dense.ravel(), p, w)
        x = y[:n, None]
        u = np.diff(x, axis=0) / (2 * np.diff(spec.nodes)[:, None])
        np.testing.assert_allclose(u[:, 0], y[n:-1], atol=1e-5)
        assert x[0, 0] == x[-1, 0] == 0 and np.all(x >= 0)
        speed = np.sqrt(x[:, 0])
        seconds = np.sum(2 * np.diff(grid) / (speed[1:] + speed[:-1]))
        np.testing.assert_allclose(y[-1], seconds, rtol=1e-6)
        dense_x = x[:-1] + np.diff(x, axis=0) * samples
        dense_u = np.broadcast_to(u, dense_x.shape).reshape(-1, 1)
        dense_x = dense_x.reshape(-1, 1)
        ratios.append(
            [
                np.max(abs(t) * np.sqrt(dense_x) / v),
                np.max(abs(t * dense_u + c * dense_x) / a),
            ]
        )
    assert np.max(ratios) <= 1
    print(
        "training",
        points.shape[-1],
        history[::10, 0],
        trajectory[0, -1],
        np.max(ratios, axis=0),
    )


def test_joint_parameters():
    spec = rest_to_rest([0, 0.25, 1], 1)
    t = np.array([[0.0], [-2.0], [3.0]])
    a = np.array([4.0])
    params = joint_parameters(t, t + 1, a, a, xp=np)
    assert spec.rows == ((0, False), (0, True), (0, True), (1, False), (1, True))
    assert params.size == spec.inputs
    np.testing.assert_array_equal(
        params.reshape(-1, 4)[:4],
        [[0, 1, -4, 4], [-2, -1, -4, 4], [0, 4, -16, 16], [-2, -1, -4, 4]],
    )
    assert np.isfinite(spec.solve(params).require()).all()
    with pytest.raises(ValueError):
        joint_parameters(t, t[:-1], a, a, xp=np)
    with pytest.raises(ValueError):
        rest_to_rest([0, 1], 1)


def planar_case(d):
    case = curve_case(d, 1, 17)
    case[1][:, :, 2:] = 0.5
    return case


def stationary_joints(backend):
    spec = rest_to_rest([0, 0.25, 0.5, 1], 3, backend=backend)
    t = np.ones((6, 4, 3), dtype="f")
    t[0, 0, 0] = t[1, -1, 1] = t[2, 2, 0] = 0
    t[3:, :, 2] = np.array([0, 1e-19, 1e-20], "f")[:, None]
    c = np.zeros_like(t)
    c[0, 1, 1] = -2
    return spec, t, c, np.full(3, 4, "f")


def check_stationary(case, y, grad):
    spec, t, c, limits = case
    cpu = replace(spec, backend="cpu", tolerance=1e-11)

    def solve(tangent):
        return cpu.solve(
            joint_parameters(
                tangent, c, limits.astype(float), limits.astype(float), xp=np
            )
        ).require()

    t = t.astype(float)
    reference_y = solve(t)
    np.testing.assert_allclose(y, reference_y, atol=2e-5, rtol=2e-5)
    fd = np.empty_like(t)
    for i, j in np.ndindex(t.shape[1:]):
        delta = np.zeros_like(t)
        delta[:, i, j] = 1e-5
        fd[:, i, j] = (solve(t + delta)[:, -1] - solve(t - delta)[:, -1]) / 2e-5
    print("stationary", np.max(abs(y - reference_y)), np.max(abs(grad - fd)))
    np.testing.assert_allclose(grad, fd, atol=1e-5, rtol=1e-5)


def test_tiny_velocity_scaling():
    t = np.array([[0], [1e-19], [1e-20], [1]], "f")
    v = np.array([4], "f")
    rows = joint_parameters(t, t, v, v, xp=np).reshape(-1, 4)[[2, 5]]
    assert np.all(rows[:, 1] >= np.finfo("f").tiny)
    np.testing.assert_allclose(
        rows[:, 1].astype(float) / rows[:, 3],
        (t[1:3, 0].astype(float) / 4) ** 2,
        rtol=1e-7,
    )


@pytest.mark.parametrize("backend", ["metal", "cuda"])
def test_stationary_torch(backend):
    import chronopath as cp

    if not getattr(cp, "has_" + backend)():
        pytest.skip("requires native GPU")
    torch = pytest.importorskip("torch")
    from chronopath.torch import solve

    device = "mps" if backend == "metal" else "cuda"
    case = stationary_joints(backend)
    spec = case[0]
    t, c, limits = (torch.tensor(x, device=device) for x in case[1:])
    t.requires_grad_()
    y = solve(spec, joint_parameters(t, c, limits, limits, xp=torch))
    (grad,) = torch.autograd.grad(y[:, -1].sum(), t)
    check_stationary(case, y.detach().cpu().numpy(), grad.cpu().numpy())


def raw_rows(backend):
    import chronopath as cp

    spec = cp.Problem(
        (0, 0.5, 1),
        ("stop", "free", "stop"),
        ((0, False), (0, True), (1, False)),
        0.02,
        backend,
    )
    p = np.tile(np.array([1, 0, -4, 4, 0, 0, -1, 1, 1, 0, -4, 4], "f"), (7, 1))
    p[1, 7] = 5
    p[2, 5:8] = [2.0**-127, -(2.0**-126), 2.0**-126]
    p[3:, 6:8] = [[0, 1], [-1, 0], [1, 2], [-2, -1]]
    return spec, p


def check_rows(spec, p, y, grad):
    cpu = replace(spec, backend="cpu", tolerance=1e-11)
    ref = cpu.prepare(p[:3].astype(float))
    w = np.zeros((3, spec.outputs))
    w[:, -1] = 1
    np.testing.assert_allclose(y[:3], ref.result.require(), atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(grad[:3], ref.vjp(w).require(), atol=1e-6, rtol=2e-5)
    assert np.isnan(y[3:]).all()


@pytest.mark.parametrize("backend", ["metal", "cuda"])
def test_raw_rows(backend):
    import chronopath as cp

    if not getattr(cp, "has_" + backend)():
        pytest.skip("requires native GPU")
    torch = pytest.importorskip("torch")
    from chronopath.torch import solve

    spec, p = raw_rows(backend)
    device = "mps" if backend == "metal" else "cuda"
    x = torch.tensor(p, device=device, requires_grad=True)
    y = solve(spec, x)
    (grad,) = torch.autograd.grad(y[:3, -1].sum(), x)
    check_rows(spec, p, y.detach().cpu().numpy(), grad.cpu().numpy())
    w = np.zeros_like(y.detach().cpu().numpy())
    w[:3, -1] = 1
    check_rows(spec, p, spec.solve(p).values, spec.vjp(p, w).values)


VELOCITY_CASES = [
    (-96, -94),
    (-120, -95),
    (-126, -126),
    (-120, -120),
    (-96, -96),
    (0, 0),
    (80, 80),
    (-64, 0),
    (-95, 21),
    (0, -70),
]


def velocity_case(backend, e, f):
    k = 2 * (f - e) if e < f < 0 else 0
    spec = rest_to_rest([0, 0.5, 1], 2, backend=backend, mu=0.02 * 2.0 ** (-k / 2))
    t = np.tile(np.array([2.0 ** (-k - 2), 2.0**e], "f"), (1, 3, 1))
    v = np.array([16, 2.0**f], "f")
    a = np.array([1, max(1, 2.0**e)], "f")
    return spec, t, v, a


def check_velocity(case, y, ok, rows, gt, gv):
    spec, t, v, a = case
    row = rows.reshape(-1, 4)[5]
    if v[1] < t[0, 1, 1]:
        assert not ok.item() and np.isnan(y).all()
        return
    assert ok.item()
    ratio = float(t[0, 1, 1]) / float(v[1])
    if ratio == 2.0**-64:
        assert float(row[1]) / float(row[3]) == ratio**2
    else:
        assert row[3] == 1 and row[1] == np.float32(ratio**2)
    assert np.sqrt(float(y[0, 1])) * float(t[0, 1, 1]) <= float(v[1])
    cpu = replace(spec, backend="cpu", tolerance=1e-11)
    scaled = [float(gt[0, 1, 1]) * float(t[0, 1, 1]), float(gv[1]) * float(v[1])]
    t = t.astype(float) / a
    v = v.astype(float) / a

    def solve(dt, dv):
        tangent = t.copy()
        tangent[0, 1, 1] *= 1 + dt
        limits = v * [1, 1 + dv]
        p = joint_parameters(tangent, np.zeros_like(t), limits, np.ones(2), xp=np)
        return cpu.solve(p).require()[0]

    np.testing.assert_allclose(y[0], solve(0, 0), rtol=2e-5)
    h = 1e-5
    fd = np.array(
        [(solve(h, 0)[-1] - solve(-h, 0)[-1]), (solve(0, h)[-1] - solve(0, -h)[-1])]
    ) / (2 * h)
    print("velocity", case[1][0, 1, 1], case[2][1], scaled, fd)
    np.testing.assert_allclose(scaled, fd, atol=1e-10, rtol=2e-5)


def check_velocity_torch(backend, device, e, f):
    import torch
    from chronopath.torch import solve_with_status

    case = velocity_case(backend, e, f)
    t, v, a = (torch.tensor(x, device=device) for x in case[1:])
    t.requires_grad_()
    v.requires_grad_()
    p = joint_parameters(t, torch.zeros_like(t), v, a, xp=torch)
    y, ok = solve_with_status(case[0], p)
    gt, gv = torch.autograd.grad(y[0, -1], (t, v))
    check_velocity(case, *(x.detach().cpu().numpy() for x in (y, ok, p, gt, gv)))


@pytest.mark.parametrize("e,f", VELOCITY_CASES)
def test_velocity_mps(e, f):
    import chronopath as cp

    if not cp.has_metal():
        pytest.skip("requires native Metal")
    pytest.importorskip("torch")
    check_velocity_torch("metal", "mps", e, f)
