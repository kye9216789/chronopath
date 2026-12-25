"""CP-28 componentwise checks for weak rows and independent solves."""

from dataclasses import replace
from decimal import Decimal as D, localcontext

import numpy as np
import pytest

import chronopath as cp

pytestmark = pytest.mark.skipif(not cp.has_metal(), reason="requires Metal")
LEFT = tuple((i, False) for i in range(4))
SPEC = cp.Problem((0, 0.5, 1), ("stop", "free", "stop"), LEFT[:2], 0.02, "metal")


def close(actual, expected):
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    np.testing.assert_allclose(
        np.asarray(actual, float), expected, rtol=1e-5, atol=2.0**-149
    )


def backward(spec, p, w, direction=None):
    torch = pytest.importorskip("torch")
    if not torch.backends.mps.is_available():
        pytest.skip("requires MPS")
    from chronopath.torch import solve

    theta = torch.zeros(len(p), device="mps", requires_grad=True)
    param = torch.tensor(p, device="mps", requires_grad=True)
    if direction is not None:
        param = param + theta[:, None] * torch.tensor(direction, device="mps")
        param.retain_grad()
    np.testing.assert_array_equal(param.detach().cpu().numpy(), p)
    (solve(spec, param) * torch.tensor(w, device="mps")).sum().backward()
    grad = param.grad.cpu().numpy()
    return grad, None if direction is None else theta.grad.cpu().numpy()


def scalar_gradient(p, weight):
    # Independent stationarity for T=2/sqrt(x). Keep the supplied
    # binary32 values exact, including the asymmetric adjacent bounds.
    with localcontext() as ctx:
        ctx.prec = 125
        mu = D(float(np.float32(SPEC.mu)))
        rows = [D(float(z)) for z in p]
        x = D(".98")
        for _ in range(10):
            dt = -1 / (x * x.sqrt())
            g = dt - mu / x
            h = -3 * dt / (2 * x) + mu / x**2
            mixed = []
            for j, sign in [(0, 1), (4, -1)]:
                a, b, lo, hi = rows[j : j + 4]
                d = sign * a + (b if j else 0)
                lower, u = d * x - lo, hi - d * x
                g += mu * d * (1 / u - 1 / lower)
                h += mu * d * d * (1 / lower**2 + 1 / u**2)
                m = mu * (1 / u - 1 / lower + d * x * (1 / lower**2 + 1 / u**2))
                mixed.extend(
                    [sign * m, m if j else D(0), -mu * d / lower**2, -mu * d / u**2]
                )
            x -= g / h
        assert abs(g) < D("1e-110")
        return [float(-D(float(weight)) * dt * z / h) for z in mixed]


def neighbors(x):
    x = np.float32(x)
    return np.nextafter(x, np.float32(0)), x, np.nextafter(x, np.float32(np.inf))


@pytest.mark.parametrize("mps", [False, True])
def test_weak_loss(mps):
    cases = []
    for sign in [-1, 1]:
        for ratio in (1, 1.25):
            for a in neighbors(ratio * 2.0**-25):
                for k in (1.0, 2.0**-25, 1.5 * 2.0**-25):
                    for upper in neighbors(k):
                        cases.append((sign * a * k, k, upper, 1.0, 0, k * 2.0**25))
        for w in (
            512.0,
            *neighbors(1024.0),
            *neighbors(2048.0),
            4096.0,
            2.0**120,
            2.0**127,
        ):
            cases.append((sign * 2.0**-126, 1.0, 1.0, w, 0, 1.0))
        for k in (0.5, 0.75, 0.875):
            cases.append((sign * k * 2.0**-125, k, k, 2048.0, 2, k * 2.0**125))
    p = np.array([[a, 0, -k, h, 1, 0, -1, 1] for a, k, h, *_ in cases], "f")
    w = np.zeros((len(p), 6), "f")
    v = np.zeros_like(p)
    for i, (_, _, _, weight, col, seed) in enumerate(cases):
        w[i, -1] = weight
        v[i, col] = seed
    # An unrelated tiny stop cotangent forces a second pass that must
    # preserve the first pass's stored subnormal lower and upper columns.
    w[::2, 0] = 2.0**-126
    ref = np.array([scalar_gradient(row, weight) for row, weight in zip(p, w[:, -1])])
    chain = (ref * v).sum(axis=1)
    if mps:
        grad, actual = backward(SPEC, p, w, v)
    else:
        grad = SPEC.vjp(p, w).require()
        close(SPEC.jvp(p, v).require()[:, -1], chain / w[:, -1])
    close(grad, ref)
    # MPS arithmetic flushes stored subnormals. Compare amplified
    # chains only where the contributing raw gradient is normal.
    normal = np.max(np.where(v != 0, abs(ref), 0), axis=1) >= np.finfo("f").tiny
    if mps:
        close(actual[normal], chain[normal])


def check_jvp(spec, p, v):
    cpu = replace(spec, backend="cpu", tolerance=1e-11)
    ref = cpu.jvp(p.astype(float), v.astype(float)).require()
    close(spec.jvp(p, v).require(), ref)


@pytest.mark.parametrize("middle", ["fixed", "stop"])
@pytest.mark.parametrize("mps", [False, True])
def test_segmented_loss(middle, mps):
    spec = cp.Problem(
        (0, 0.5, 1, 1 + 2.0**-10, 1 + 2.0**-9),
        ("stop", "free", middle, "free", "stop"),
        LEFT,
        0.02,
        "metal",
    )
    prefix = [2.0**-30] if middle == "fixed" else []
    q = 2.0**-18
    seeds = [
        (0, 2.0**-64),
        *((1, t) for t in neighbors(2.0**-64)),
        (2.0**-65, 2.0**-126),
    ]
    for k in (1.0, 2.0**-64):
        p = np.tile(
            np.array(
                prefix + [1, 0, -1, 1] * 2 + [k, 0, -k * q, k * q, 1, 0, -q, q], "f"
            ),
            (len(seeds), 1),
        )
        w = np.zeros((len(p), 10), "f")
        w[:, [1, 3]] = seeds
        cpu = replace(spec, backend="cpu", tolerance=1e-12)
        ref = cpu.vjp(p.astype(float), w.astype(float)).require()
        close(backward(spec, p, w)[0] if mps else spec.vjp(p, w).require(), ref)


def test_small_tangents():
    spec = cp.Problem(
        (0, 0.5, 1, 1 + 2.0**-8, 1 + 2.0**-7),
        ("stop", "free", "stop", "free", "stop"),
        LEFT,
        0.02,
        "metal",
    )
    p = np.tile(np.array([1, 0, -1, 1] * 4, "f"), (6, 1))
    p[:, 8:12] *= np.repeat(neighbors(2.0**118), 2)[:, None]
    v = np.zeros_like(p)
    v[1::2, 3] = 1
    v[:, 11] = 1
    check_jvp(spec, p, v)
    # Even a single block can lose its entire RHS before the residual check.
    p = np.array([1, 0, -64, 64] * 2, "f")
    p[:4] *= 2.0**116
    v = np.zeros_like(p)
    v[3] = 1
    check_jvp(SPEC, p, v)


@pytest.mark.parametrize("right,a", [(False, 0), (True, 0), (True, -1)])
def test_uncoupled_endpoint(right, a):
    spec = cp.Problem(
        (0, 0.5, 1, 1.5),
        ("stop", "free", "free", "stop"),
        ((0, False), (1, right), (1, False), (2, False)),
        0.02,
        "metal",
    )
    cases = [(1, 0, 2.0**124), (1, -126, 1)] + [
        (0.001, e, 1) for e in range(-114, -108)
    ]
    p = np.array(
        [[1, 0, -1, 1] + [a, 1, -b, b] + [1, 0, -1, 1] * 2 for b, _, _ in cases], "f"
    )
    p[:, 4:8] *= np.exp2([e for _, e, _ in cases])[:, None]
    v = np.zeros_like(p)
    v[:, 7] = [seed for _, _, seed in cases]
    check_jvp(spec, p, v)


def test_large_moving_boundary():
    spec = replace(SPEC, kinds=("stop", "free", "fixed"))
    p = np.tile(np.array([0.0002] + [1, 0, -0.001, 0.001] * 2, "f"), (8, 1))
    v = np.zeros_like(p)
    v[:, 0] = np.exp2(np.arange(103, 111))
    check_jvp(spec, p, v)


def test_tight_nonbinary_rows():
    p = np.tile(np.array([1, 0, -0.001, 0.001] * 2, "f"), (6, 1))
    p[:, :4] *= np.float32(1.9) * np.exp2(np.repeat([-110, -95, -60], 2))[:, None]
    v = np.zeros_like(p)
    v[::2, 0] = 1
    v[1::2, 3] = 1
    check_jvp(SPEC, p, v)
