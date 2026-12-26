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
