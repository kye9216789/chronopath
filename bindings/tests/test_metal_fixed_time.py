"""Travel-time products must round after applying the direction or loss."""

from dataclasses import replace
from decimal import Decimal as D, localcontext

import chronopath as cp
import numpy as np
import pytest

pytestmark = pytest.mark.skipif(not cp.has_metal(), reason="requires Metal")
TINY = np.finfo("f").tiny
MAX = float(np.finfo("f").max)


def close(actual, expected):
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    np.testing.assert_allclose(
        np.asarray(actual, float), expected, rtol=1e-5, atol=2**-149
    )


def fixed_columns(x, spacing):
    # T = sum 2*spacing/(sqrt(x_i)+sqrt(x_{i+1})).
    with localcontext() as ctx:
        ctx.prec = 180
        speed = [D(float(y)).sqrt() for y in x]
        g = [D(0)] * len(x)
        for i, (a, b) in enumerate(zip(speed, speed[1:])):
            for j in (i, i + 1):
                if speed[j]:
                    g[j] -= D(float(spacing)) / (speed[j] * (a + b) ** 2)
        return np.array([float(z) for z, y in zip(g, x) if y])


@pytest.mark.parametrize("spacing,other", [(2**40, 2**-30), (2**-20, 2**80), (1, 1)])
@pytest.mark.parametrize("index", [0, 1, 2])
def test_fixed_columns(spacing, other, index):
    spec = cp.Problem((0, spacing, 2 * spacing), ("fixed",) * 3, (), 0.02, "metal")
    for value in (TINY, np.nextafter(TINY, np.float32(1)), 2**-125, 1):
        p = np.full(3, other, "f")
        p[index] = value
        assert spec.solve(p).status == ("Converged",)
        g = fixed_columns(p, spacing)
        for weight in (0, 1, -1, 2**-20, -(2**-20), 2**60):
            w = np.zeros(6, "f")
            w[-1] = weight
            result = spec.vjp(p, w)
            if np.max(abs(g * weight)) > MAX:
                assert result.status == ("Numerical",)
            else:
                close(result.require(), g * weight)
        for seed in (value, -value, 0, 1):
            v = np.zeros(3, "f")
            v[index] = seed
            result = spec.jvp(p, v)
            if abs(g @ v) > MAX:
                assert result.status == ("Numerical",)
            else:
                close(result.require()[-1], g @ v)


@pytest.mark.parametrize("reverse", [False, True])
def test_locked_neighbor_and_batch_isolation(reverse):
    kinds = ("fixed", "stop")
    spec = cp.Problem((0, 1), kinds[::-1] if reverse else kinds, (), 0.02, "metal")
    p = np.array([[1], [TINY], [TINY], [1]], "f")
    w = np.zeros((4, 4), "f")
    w[:, -1] = [1, 1, -(2**-64), -1]
    out = spec.vjp(p, w)
    assert out.status == ("Ok", "Numerical", "Ok", "Ok")
    close(out.values[[0, 2, 3], 0], [-1, 2.0**125, 1])
    v = np.array([[1], [1], [-TINY], [0]], "f")
    out = spec.jvp(p, v)
    assert out.status == ("Ok", "Numerical", "Ok", "Ok")
    close(out.values[[0, 2, 3], -1], [-1, 2.0**63, 0])


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "x_exp,s_exp,mu_exp",
    [(-36, 29, 45), (-36, 30, 45), (-36, 31, 45), (-30, 40, 55), (-20, 60, 75)],
)
def test_mixed_time(reverse, x_exp, s_exp, mu_exp):
    spacing, x = 2.0**s_exp, 2.0**x_exp
    kinds = ("fixed", "free", "stop")
    spec = cp.Problem(
        (0, spacing, 2 * spacing),
        kinds[::-1] if reverse else kinds,
        ((0, True), (1, False)),
        2.0**mu_exp,
        "metal",
    )
    cpu = replace(spec, backend="cpu", tolerance=1e-12)
    p = np.array([TINY] + [0, 1, x / 2, 2 * x] * 2, "f")
    v = np.zeros_like(p)
    v[0] = -TINY if reverse else TINY
    close(spec.jvp(p, v).require(), cpu.jvp(p.astype(float), v.astype(float)).require())
    for weight in (0, 1, -1, 2**-10, -(2**-16)):
        w = np.array([0, 0, 0, 0, 0, weight], "f")
        ref = cpu.vjp(p.astype(float), w.astype(float)).require()
        result = spec.vjp(p, w)
        if np.max(abs(ref)) > MAX:
            assert result.status == ("Numerical",)
        else:
            close(result.require(), ref)


def test_mps_weighted_fixed_time():
    torch = pytest.importorskip("torch")
    if not torch.backends.mps.is_available():
        pytest.skip("requires MPS")
    from chronopath.torch import solve

    s = 2.0**40
    spec = cp.Problem(
        (0, s, 2 * s),
        ("fixed", "free", "stop"),
        ((0, True), (1, False)),
        2.0**55,
        "metal",
    )
    p = np.array([TINY] + [0, 1, 2**-31, 2**-29] * 2, "f")
    t = torch.tensor(p, device="mps", requires_grad=True)
    (solve(spec, t)[-1] * (2**-10)).backward()
    cpu = replace(spec, backend="cpu", tolerance=1e-12)
    close(
        t.grad.cpu().numpy(),
        cpu.vjp(p.astype(float), np.array([0.0, 0, 0, 0, 0, 2**-10])).require(),
    )


def test_rounding_at_half_quantum():
    # With the other endpoint locked and x=1, dT/dx = -spacing.
    spec = cp.Problem((0, 2**-24), ("fixed", "stop"), (), 0.02, "metal")
    p = np.ones((6, 1), "f")
    seeds = np.array([TINY, np.nextafter(TINY, np.float32(1)), 3 * TINY], "f")
    seeds = np.concatenate((seeds, -seeds))
    expected = (-seeds.astype(float) * 2**-24).astype("f")
    w = np.zeros((6, 4), "f")
    w[:, -1] = seeds
    for got in (
        spec.jvp(p, seeds[:, None].copy()).require()[:, -1],
        spec.vjp(p, w).require()[:, 0],
    ):
        np.testing.assert_array_equal(got.view("u4"), expected.view("u4"))


def test_moving_fixed_crossed_overflow():
    s = 2.0**89
    spec = cp.Problem(
        (0, s, 2 * s),
        ("fixed", "free", "stop"),
        ((0, True), (1, False)),
        float(np.float32(0.02 * s)),
        "metal",
    )
    cpu = replace(spec, backend="cpu", tolerance=1e-12)
    p = np.array([2**-120, 0, 1, -1, 1, 0, 1, -1, 1], "f")
    for e in (-50, -22, -21, -20, -19):
        for sign in (-1, 1):
            v = np.eye(9, dtype="f")[0] * (sign * 2.0**e)
            w = np.eye(6, dtype="f")[-1] * (sign * 2.0**e)
            for product, reference, seed in [
                (spec.jvp, cpu.jvp, v),
                (spec.vjp, cpu.vjp, w),
            ]:
                ref = reference(p.astype(float), seed.astype(float)).require()
                got = product(p, seed)
                if np.max(abs(ref)) > MAX:
                    assert got.status == ("Numerical",)
                else:
                    close(got.require(), ref)


def velocity_column(bound, span, mu):
    # Both barriers see +/-x with symmetric bounds. The velocity-only
    # row also has a nonzero acceleration partial even at coefficient zero.
    with localcontext() as ctx:
        ctx.prec = 180
        b, s, m = map(D, (bound, span, mu))
        low, high = D(0), b
        for _ in range(540):
            x = (low + high) / 2
            dt = -(1 + s) / (2 * x * x.sqrt())
            gap = 1 / (b - x) - 1 / (b + x)
            if dt - m / x + 2 * m * gap < 0:
                low = x
            else:
                high = x
        curvature = 1 / (b - x) ** 2 + 1 / (b + x) ** 2
        hessian = -3 * dt / (2 * x) + m / x**2 + 2 * m * curvature
        dx = -m * (gap + x * curvature) / s / hessian
        return float(dx), float(dx * dt)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("exponent", [29, 30, 31, 50])
def test_velocity_only_overflowing_slope(reverse, exponent):
    tiny = 2.0**-101
    # Translate the reflected grid so its short edge survives in binary64.
    nodes = (-0.5, 0, tiny) if reverse else (0, tiny, 0.5)
    mu = float(np.float32(0.02))
    spec = cp.Problem(
        nodes, ("stop", "free", "stop"), ((0, True), (1, False)), mu, "metal"
    )
    b = 2.0**exponent
    rows = [[0, 1, -b, b], [1, 0, -b, b]]
    p = np.array(rows[::-1] if reverse else rows, "f").ravel()
    idx = 4 if reverse else 0
    dx, dt = velocity_column(b, 2 * tiny, mu)
    if reverse:
        dx, dt = -dx, -dt
    # The Python primal includes the unweighted acceleration, which can
    # exceed FP32 even when a separately requested product is representable.
    assert spec.solve(p).status == (("Converged",) if exponent == 29 else ("Range",))
    for i, weight, derivative in [(5, 1, dt), (1, 1, dx), (1, -2, dx), (1, 2**-90, dx)]:
        w = np.eye(6, dtype="f")[i] * weight
        got = spec.vjp(p, w)
        if abs(weight * derivative) > MAX:
            assert got.status == ("Numerical",)
        else:
            close(got.require()[idx], weight * derivative)
    for seed in (2**-120, -(2**-120), 1):
        v = np.eye(8, dtype="f")[idx] * seed
        got = spec.jvp(p, v)
        if abs(dx * seed / (2 * tiny)) > MAX:
            assert got.status == ("Numerical",)
        else:
            j = got.require()
            close(j[[1, -1]], np.array([dx, dt]) * seed)
            close(
                j[4 if reverse else 3], (-1 if reverse else 1) * dx * seed / (2 * tiny)
            )


@pytest.mark.parametrize(
    "spans,e,m,k,dv,dw,expected",
    [
        ((1, 1), 86, 80, -100, 0, 0, -4.993330252215962e-10),
        ((1, 4), 84, 80, -100, 0, 0, -9.986660504431924e-9),
        ((2**-49, 2**-49), 52, 50, 0, 50, 120, -0.002094354505019042),
    ],
)
def test_free_time_edges(spans, e, m, k, dv, dw, expected):
    # Decimal(210) stationary dT/dU times 2**dw. Each edge can flush
    # separately, even if the total column is normal (asymmetric case).
    spec = cp.Problem(
        (0, spans[0] / 2, sum(spans) / 2),
        ("stop", "free", "stop"),
        ((0, True), (1, False)),
        2.0**m,
        "metal",
    )
    x, scale = 2.0**e, 2.0**k
    p = np.array([0, scale, x * scale / 2, 1.5 * x * scale, 0, 1, x / 2, 1.5 * x], "f")
    v = np.eye(8, dtype="f")[3] * 2.0**dv
    w = np.eye(6, dtype="f")[-1] * 2.0**dw
    close(spec.jvp(p, v).require()[-1], expected * 2.0 ** (dv - dw))
    close(spec.vjp(p, w).require()[3], expected)
    if e == 86:
        w[1], w[-1] = TINY, 16
        close(spec.vjp(p, w).require()[3], -3.640549251906271e-9)


def test_free_time_scalar_loss():
    torch = pytest.importorskip("torch")
    jax = pytest.importorskip("jax")
    if not torch.backends.mps.is_available():
        pytest.skip("requires MPS")
    from chronopath.jax import solve as jax_solve
    from chronopath.torch import solve as torch_solve

    spec = cp.Problem(
        (0, 0.5, 1), ("stop", "free", "stop"), ((0, True), (1, False)), 2.0**80, "metal"
    )
    p = np.array([0, 2**-100, 2**-15, 3 * 2**-15, 0, 1, 2**85, 3 * 2**85], "f")
    w = np.array([0, TINY, 0, 0, 0, 16], "f")
    # Losing the two time partials reverses the sign of this loss gradient.
    expected = -3.640549251906271e-9
    t = torch.tensor(p, device="mps", requires_grad=True)
    (torch_solve(spec, t) * torch.tensor(w, device="mps")).sum().backward()
    close(t.grad[3].item(), expected)

    def loss(params):
        return jax.numpy.dot(jax_solve(spec, params), w)

    close(jax.grad(loss)(p)[3], expected)
    close(jax.jvp(loss, (p,), (np.eye(8, dtype="f")[3],))[1], expected)
