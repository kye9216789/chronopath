"""CP-39 endpoint cancellation in CPU directional and loss derivatives."""

from decimal import Decimal as D, localcontext

import numpy as np
import pytest

import chronopath as cp


def problem(span=0.2, right=True, sign=1, neighbor=0):
    grid = (0, 0.1, 0.2, 0.3) if span == 0.2 else (-0.1, 0, span / 2, span / 2 + 0.1)
    spec = cp.Problem(
        grid,
        ("stop", "free", "free", "stop"),
        ((0, False), (1, right), (2, False)),
        float(np.float32(0.02)),
        tolerance=1e-12,
        iterations=200,
    )
    small, large = 2**-12, 2**15
    beta = (-1 if right else 1) / span
    if neighbor is None:
        small, large, beta = 1, 1, 0.25
    elif neighbor:
        beta = np.nextafter(beta, neighbor * np.inf)
    u, v = (small, large) if right else (large, small)
    outer = float(np.float32(0.2))
    p = np.array(
        [outer, 0, -u, u, sign, sign * beta, -20 * small, 20 * small, outer, 0, -v, v]
    )
    direction = np.zeros_like(p)
    direction[4:6] = 1, beta
    weight = np.eye(8)[1 + int(right)]
    return spec, p, direction, weight, np.eye(8)[5] + beta * weight


def decimal_products(spec, p, seeds):
    spans = [D(2 * (b - a)) for a, b in zip(spec.nodes, spec.nodes[1:])]
    point = [D(float(v)) for v in np.r_[spec.solve(p).require()[1:3], p]]
    mu = D(spec.mu)

    def objective(z):
        x = [D(0), *z[:2], D(0)]
        barrier = x[1].ln() + x[2].ln()
        time = D(0)
        for i, (_, right) in enumerate(spec.rows):
            a, b, low, high = z[2 + 4 * i : 6 + 4 * i]
            y = a * (x[i + 1] - x[i]) / spans[i] + b * x[i + right]
            barrier += (y - low).ln() + (high - y).ln()
            time += spans[i] / (x[i].sqrt() + x[i + 1].sqrt())
        return time - mu * barrier

    def partial(i, direction):
        h = D("1e-50")
        total = D(0)
        for s in (-1, 1):
            for t in (-1, 1):
                z = [x + t * h * D(float(v)) for x, v in zip(point, direction)]
                z[i] += s * h
                total += s * t * objective(z)
        return total / (4 * h * h)

    with localcontext() as ctx:
        ctx.prec = 210
        a, b, c = (partial(i, np.eye(14)[j]) for i, j in [(0, 0), (0, 1), (1, 1)])
        det = a * c - b * b
        assert a > 0 and det > 0
        products = []
        for seed in seeds:
            l0, l1 = (partial(i, np.r_[0, 0, seed]) for i in (0, 1))
            dx = [(b * l1 - c * l0) / det, (b * l0 - a * l1) / det]
            selected = dx[int(spec.rows[1][1])]
            loss = (dx[1] - dx[0]) / spans[1] + D(float(p[5] / p[4])) * selected
            products.append([float(selected), float(loss), *map(float, dx)])
        return np.array(products)


@pytest.mark.parametrize("right", [False, True])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("span", [0.1, 0.2, 0.3, 1.0, 1.3, 3.0])
def test_endpoint_products(span, right, sign):
    for neighbor in (-1, 0, 1, None):
        spec, p, v, w, loss = problem(span, right, sign, neighbor)
        axes = [4, 5, 8 if right else 0]
        ref = decimal_products(spec, p, [v, *np.eye(12)[axes]])
        j = spec.jvp(p, v).require() @ w
        g = spec.vjp(p, w).require()
        grad = spec.vjp(p, loss).require()
        np.testing.assert_allclose(j, ref[0, 0], rtol=2e-10, atol=1e-19)
        np.testing.assert_allclose(g[axes], ref[1:, 0], rtol=2e-10, atol=0)
        np.testing.assert_allclose(grad[axes], ref[1:, 1], rtol=2e-9, atol=0)
        assert abs(j - g @ v) <= 16 * np.finfo(float).eps * (abs(g) @ abs(v))


def test_joint_forward_secants():
    spec, p, v, w, _ = problem()
    ref = -7.187670125877233e-6
    np.testing.assert_allclose(spec.jvp(p, v).require() @ w, ref, rtol=2e-10, atol=0)
    for h in (2**-6, 2**-8, 2**-10):
        delta = spec.solve(p + h * v).require() - spec.solve(p - h * v).require()
        np.testing.assert_allclose(delta @ w / (2 * h), ref, rtol=1e-3, atol=0)


def test_equal_incident_quotients_cancel():
    spec = cp.Problem((0, 0.1, 0.2), ("stop", "free", "stop"), ((0, True),))
    p = np.array([0.0, 1, -1, 1])
    weight = np.array([0.0, 0, 0, 1, 1, 0])
    np.testing.assert_array_equal(spec.vjp(p, weight).require(), 0)


def test_torch_loss():
    torch = pytest.importorskip("torch")
    from chronopath.torch import solve

    spec, p, _, _, weight = problem()
    param = torch.tensor(p, requires_grad=True)
    (solve(spec, param) @ torch.tensor(weight)).backward()
    np.testing.assert_array_equal(param.grad.numpy(), spec.vjp(p, weight).require())
    np.testing.assert_allclose(param.grad[8].item(), 2.6339104066738162e-11, rtol=2e-9, atol=0)


def test_jax_loss_and_tangent():
    jax = pytest.importorskip("jax")
    from chronopath.jax import solve

    spec, p, v, _, weight = problem()
    with jax.enable_x64():
        param = jax.numpy.array(p)
        grad = jax.grad(lambda z: solve(spec, z) @ weight)(param)
        _, tangent = jax.jvp(lambda z: solve(spec, z), (param,), (jax.numpy.array(v),))
    np.testing.assert_array_equal(grad, spec.vjp(p, weight).require())
    np.testing.assert_array_equal(tangent, spec.jvp(p, v).require())
    np.testing.assert_allclose(grad[8], 2.6339104066738162e-11, rtol=2e-9, atol=0)


@pytest.mark.parametrize("right", [False, True])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize(
    "span,opposite,selected,bound",
    [
        (1.0, 1.0, 2**-12, 1e16),
        (1.0, 1.0, 2**-20, 1e10),
        (1.0, 2**-12, 2**15, 1e13),
        (0.2, 2**-12, 2**15, 1e13),
        (0.2, 2**-12, 2**15, 1e16),
    ],
)
def test_one_sided_tangents(right, sign, span, opposite, selected, bound):
    grid = (0, 0.1, 0.2, 0.3) if span == 0.2 else (0, 0.5, 1, 1.5)
    outer = float(np.float32(span))
    spec = cp.Problem(
        grid,
        ("stop", "free", "free", "stop"),
        ((0, False), (1, right), (2, False)),
        float(np.float32(0.02)) if span == 0.2 else 0.02,
        tolerance=1e-12,
        iterations=200,
    )
    u, v = (opposite, selected) if right else (selected, opposite)
    a, b = (-sign if right else sign), sign / span
    lo, hi = (0, bound) if sign > 0 else (-bound, 0)
    p = np.array([outer, 0, -u, u, a, b, lo, hi, outer, 0, -v, v])
    seeds = np.zeros((3, len(p)))
    seeds[:, 4] = a
    seeds[:, 5] = b, np.nextafter(b, -np.inf), np.nextafter(b, np.inf)
    ref = decimal_products(spec, p, seeds)
    actual = spec.jvp(np.tile(p, (len(seeds), 1)), seeds).require()
    np.testing.assert_allclose(actual[:, 1:3], ref[:, 2:], rtol=2e-10, atol=0)
