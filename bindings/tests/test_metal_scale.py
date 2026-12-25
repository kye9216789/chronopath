"""Positive row scaling leaves the primal solution and chained products invariant."""

from dataclasses import replace
from decimal import Decimal, localcontext

import numpy as np
import pytest

import chronopath as cp

pytestmark = pytest.mark.skipif(not cp.has_metal(), reason="requires Metal")
SPEC = cp.Problem(
    (0, 0.5, 1), ("stop", "free", "stop"), ((0, False), (1, False)), 0.02, "metal"
)
EXP = [-126, -120, -80, -65, -64, -63, 0, 16, 59, 60, 61, 64, 65, 66, 80, 110]
K = np.exp2(np.array(EXP, dtype="f"))


def inputs():
    p = np.tile(np.array([1.0, 0.0, -1.0, 1.0] * 2, dtype="f"), (len(K), 1))
    p[:, :4] *= K[:, None]
    return p


def test_mps_chain():
    torch = pytest.importorskip("torch")
    if not torch.backends.mps.is_available():
        pytest.skip("requires MPS")
    from chronopath.torch import solve

    k = K[K >= 1]
    theta = torch.ones(len(k), device="mps", requires_grad=True)
    p = torch.tensor(inputs()[K >= 1], device="mps")
    p[:, 3] = torch.tensor(k, device="mps") * theta
    solve(SPEC, p)[:, -1].sum().backward()
    grad = theta.grad.cpu().numpy().astype(float)
    print("MPS error", np.max(abs(grad - decimal_time())))
    np.testing.assert_allclose(grad, decimal_time(), atol=1e-5, rtol=0)


def decimal_time(offset=None):
    # T=2/sqrt(x). Bisect the scalar barrier stationarity equation,
    # then differentiate it with only the first upper bound moving.
    with localcontext() as ctx:
        ctx.prec = 70
        lo, hi, mu = Decimal(0), Decimal(1), Decimal(".02")
        upper = 1 + Decimal(offset or 0)
        hi = min(hi, upper)
        for _ in range(220):
            x = (lo + hi) / 2
            dt = -1 / (x * x.sqrt())
            f = dt - mu / x + mu * (1 / (upper - x) + 1 / (1 - x) - 2 / (1 + x))
            if f < 0:
                lo = x
            else:
                hi = x
        if offset is not None:
            return float(2 / x.sqrt())
        h = (
            -3 * dt / (2 * x)
            + mu / x**2
            + 2 * mu * (1 / (1 - x) ** 2 + 1 / (1 + x) ** 2)
        )
        return float(dt * mu / ((1 - x) ** 2 * h))


def test_scaled_time():
    p = inputs()
    v = np.zeros_like(p)
    v[:, 3] = K
    w = np.zeros((len(K), 6), dtype="f")
    w[:, -1] = 1
    ref = decimal_time()
    assert abs(ref + 0.5007563823535911) < 2e-16
    j = SPEC.jvp(p, v).require()[:, -1]
    g = SPEC.vjp(p, w).require()[:, 3] * K
    for actual in (j, g):
        print("time error", np.max(abs(actual.astype(float) - ref)))
        np.testing.assert_allclose(actual, ref, atol=1e-5, rtol=0)
    # Central differences include FP32 primal solve and subtraction error.
    # At the minimum normal input the negative perturbation is unsupported.
    assert SPEC.solve((p - v / 64)[:1]).status == ("Unsupported",)
    p, v = p[1:], v[1:]
    for h in (1 / 64, 1 / 256, 1 / 1024):
        plus, minus = (SPEC.solve(p + t * v).require()[:, -1] for t in (h, -h))
        fd = (plus - minus) / (2 * h)
        print("FD", h, np.max(abs(fd.astype(float) - ref)))
        secant = (decimal_time(h) - decimal_time(-h)) / (2 * h)
        print("secant error", np.max(abs(fd.astype(float) - secant)))
        np.testing.assert_allclose(fd, secant, atol=3e-4, rtol=0)
        if h <= 1 / 256:
            np.testing.assert_allclose(fd, ref, atol=1e-3, rtol=0)


@pytest.mark.parametrize("right", [False, True])
@pytest.mark.parametrize("sign", [-1, 1])
def test_scaled_columns(right, sign):
    spec = replace(SPEC, rows=((0, right), (1, False)))
    cpu = replace(spec, backend="cpu", tolerance=1e-12)
    p = inputs()
    p[:, 0] *= sign
    base = p[EXP.index(0)].astype(float)
    ref = cpu.jvp(np.tile(base, (8, 1)), np.eye(8)).require()
    np.testing.assert_allclose(
        spec.solve(p).require(),
        np.tile(cpu.solve(base).require(), (len(K), 1)),
        atol=1e-5,
        rtol=0,
    )
    jac = []
    for col in range(8):
        v = np.zeros_like(p)
        v[:, col] = K if col < 4 else 1
        jac.append(spec.jvp(p, v).require())
    jac = np.stack(jac, axis=1)
    w = np.zeros((len(K), 6), dtype="f")
    w[:, -1] = 1
    pull = spec.vjp(p, w).require()
    pull[:, :4] *= K[:, None]
    print(
        "columns", right, sign, np.max(abs(jac - ref)), np.max(abs(pull - ref[:, -1]))
    )
    np.testing.assert_allclose(jac, np.broadcast_to(ref, jac.shape), atol=1e-5, rtol=0)
    np.testing.assert_allclose(
        pull, np.broadcast_to(ref[:, -1], pull.shape), atol=1e-5, rtol=0
    )


def test_range_isolation():
    # The lower-bound gradient crosses the normal FP32 limit at 2**114.
    p = np.tile(inputs()[EXP.index(0)], (5, 1))
    p[:, :4] *= np.exp2(np.array([113, 114, -126, 127, 0], dtype="f"))[:, None]
    w = np.zeros((5, 6), dtype="f")
    w[:, -1] = [1, 1, 16, 1, 1]
    assert SPEC.solve(p).status == ("Converged",) * 5
    pull = SPEC.vjp(p, w)
    assert pull.status == ("Ok", "Ok", "Numerical", "Ok", "Ok")
    # Only lane 2 overflows. Require actual rounded subnormal tails on
    # lanes 1 and 3, including their sign and the unaffected second row.
    cpu = replace(SPEC, backend="cpu", tolerance=1e-12)
    ref = cpu.vjp(p.astype(float), w.astype(float)).require()
    assert np.max(abs(ref[2])) > np.finfo("f").max
    keep = [0, 1, 3, 4]
    np.testing.assert_allclose(pull.values[keep], ref[keep], rtol=1e-5, atol=2**-149)
    assert np.all(
        (abs(pull.values[[1, 3], 2]) > 0)
        & (abs(pull.values[[1, 3], 2]) < np.finfo("f").tiny)
    )
    v = np.zeros_like(p)
    v[:, 3] = p[:, 3]
    np.testing.assert_allclose(
        SPEC.jvp(p, v).require()[:, -1], decimal_time(), atol=1e-5, rtol=0
    )


def test_moving_boundaries():
    # Free/free curvature in the middle, free/fixed cross terms on the ends.
    spec = cp.Problem(
        (0, 0.25, 0.625, 1),
        ("fixed", "free", "free", "fixed"),
        ((0, True), (1, True), (2, True)),
        0.05,
        "metal",
    )
    cpu = replace(spec, backend="cpu", tolerance=1e-12)
    p = np.array([0.25, 0.5] + [1.0, 0.5, -1.0, 1.25] * 3)
    v = np.array([0.25, -0.125] + [0.25, -0.5, 0.25, 0.5] * 3)
    w = np.array([0.3, -0.1, 0.9, -0.6, -0.5, 1.2, 0.3, 1.4])
    scales = np.ones((3, 14))
    scales[:, 2:] = np.repeat(
        np.exp2([[80, -80, 65], [-65, 80, -80], [0, 0, 0]]), 4, axis=1
    )
    rows = (scales * p).astype("f")
    j = spec.jvp(rows, (scales * v).astype("f")).require()
    g = spec.vjp(rows, np.tile(w.astype("f"), (3, 1))).require() * scales
    for actual, ref in [(j, cpu.jvp(p, v).require()), (g, cpu.vjp(p, w).require())]:
        print("coupled", np.max(abs(actual - ref)))
        np.testing.assert_allclose(
            actual, np.broadcast_to(ref, actual.shape), atol=1e-5, rtol=0
        )


def test_unit_seed_at_minimum_scale():
    p = inputs()
    v = np.zeros_like(p)
    v[:, 3] = 1
    j = SPEC.jvp(p, v).require()
    np.testing.assert_allclose(j[:, -1] * K, decimal_time(), atol=1e-5, rtol=0)
    v[0, 3] = 16
    assert SPEC.jvp(p, v).status == ("Numerical",) + ("Ok",) * (len(K) - 1)


@pytest.mark.parametrize("reverse", [False, True])
def test_positive_scale_false_success(reverse):
    k = np.exp2(np.array([0, 16, 65, 80, 80], dtype="f"))
    k[-1] *= 1.375
    p = np.tile(inputs()[EXP.index(0)], (len(k), 1))
    p[:, :4] *= k[:, None]
    assert SPEC.solve(p).status == ("Converged",) * len(k)
    if reverse:
        w = np.zeros((len(k), 6), dtype="f")
        w[:, -1] = 1
        actual = SPEC.vjp(p, w).require()[:, 3] * k
    else:
        v = np.zeros_like(p)
        v[:, 3] = k
        actual = SPEC.jvp(p, v).require()[:, -1]
    np.testing.assert_allclose(actual, decimal_time(), atol=1e-5, rtol=0)
