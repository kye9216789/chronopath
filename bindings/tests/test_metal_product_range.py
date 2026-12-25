"""CP-28 raw FP32 products, including seeds on opposite ends of the range."""

from dataclasses import replace

import numpy as np
import pytest
import chronopath as cp

pytestmark = pytest.mark.skipif(not cp.has_metal(), reason="requires Metal")
SPEC = cp.Problem(
    (0, 0.5, 1), ("stop", "free", "stop"), ((0, False), (1, False)), 0.02, "metal"
)


def raw_fixture(right):
    spec = replace(SPEC, rows=((0, right), (1, False)))
    row = [1, 0.0625, -1, 2] if right else [1, 0, -1, 1]
    cases = (
        [(-80, -120), (-80, -119)]
        if right
        else [
            (-126, -121),
            (-126, -115),
            (0, -121),
            (-80, -120),
            (-64, -116),
            (-126, -126),
            (-126, -122),
            (-126, -114),
            (-126, -113),
            (0, 0),
        ]
    )
    p = np.tile(np.array(row + [1, 0, -1, 1], "f"), (len(cases), 1))
    w = np.zeros((len(cases), 6), "f")
    for i, (e, t) in enumerate(cases):
        p[i, :4] *= 2.0**e
        w[i, -1] = 2.0**t
    ref = (
        replace(spec, backend="cpu", tolerance=1e-12)
        .vjp(p.astype(float), w.astype(float))
        .require()
    )
    # Independent Decimal central re-solves of the scalar optimum at
    # unit row scale (80 digits, h=2^-50, see PHASE5). Convert to raw units.
    columns = (
        [
            0.0007064297729056295,
            0.0007064297729056295,
            -9.27442108343301e-5,
            -0.00042166292227328075,
        ]
        if right
        else [0.5005841296319472, 0, -0.00017225272164390397, -0.5007563823535911]
    )
    oracle = np.array(columns) * (w[:, -1:].astype(float) / p[:, :1])
    np.testing.assert_allclose(ref[:, :4], oracle, rtol=1e-12, atol=0)
    return spec, p, w, ref


def raw_pullback(spec, p, w, mps):
    if mps:
        torch = pytest.importorskip("torch")
        if not torch.backends.mps.is_available():
            pytest.skip("requires MPS")
        from chronopath.torch import solve

        param = torch.tensor(p, device="mps", requires_grad=True)
        solve(spec, param).backward(torch.tensor(w, device="mps"))
        return param.grad.cpu().numpy()
    return spec.vjp(p, w).require()


@pytest.mark.parametrize("right", [False, True])
@pytest.mark.parametrize("mps", [False, True])
def test_raw_pullback(right, mps):
    spec, p, w, ref = raw_fixture(right)
    actual = raw_pullback(spec, p, w, mps)
    # Compare raw gradients before multiplying by K. Only final subnormal
    # rounding gets an absolute budget of one binary32 quantum.
    normal = abs(ref) >= np.finfo("f").tiny
    print("raw", right, mps, np.max(abs(actual[normal] / ref[normal] - 1)))
    np.testing.assert_allclose(actual.astype(float), ref, rtol=1e-5, atol=2.0**-149)


@pytest.mark.parametrize("slot,power", [(9, 31), (0, -90)])
def test_mixed_jvp(slot, power):
    spec = replace(SPEC, kinds=("fixed", "free", "fixed"), rows=((0, True), (1, False)))
    base = np.array([1.0, 1.0] + [1.0, 0.0, -1.0, 1.0] * 2)
    scale = np.array([1.0, 1.0] + [2.0**-126] * 4 + [2.0**127] * 4)
    p = np.tile((base * scale).astype("f"), (3, 1))
    v = np.zeros_like(p)
    v[:2, slot] = 2.0**power
    v[1:, 5] = 2.0**-30
    expected = (
        replace(spec, backend="cpu", tolerance=1e-12)
        .jvp(np.tile(base, (3, 1)), v.astype(float) / scale)
        .require()
    )
    result = spec.jvp(p, v).require()
    np.testing.assert_allclose(result.astype(float), expected, rtol=2e-5, atol=0)


def test_unrelated_large_cotangent():
    spec, p, w, ref = raw_fixture(False)
    # A cotangent on an exact stop has no free RHS. It must not set the
    # numerical scale for the time component.
    w[0, 0] = 2.0**80
    np.testing.assert_allclose(
        spec.vjp(p[0], w[0]).require().astype(float), ref[0], rtol=1e-5, atol=2.0**-149
    )


def test_independent_blocks():
    # The tiny block remains observable after the other block's large solve.
    spec = cp.Problem(
        (0, 0.5, 1, 1.5, 2),
        ("stop", "free", "stop", "free", "stop"),
        tuple((i, False) for i in range(4)),
        0.02,
        "metal",
    )
    cpu = replace(spec, backend="cpu", tolerance=1e-12)
    p = np.array([1.0, 0.0, -1.0, 1.0] * 4, "f")
    p[:4] *= 2.0**-126
    p[8:12] *= 2.0**80
    v = np.zeros_like(p)
    v[3], v[11] = 2.0**-30, 2.0**-15
    w = np.zeros(10, "f")
    w[1], w[3] = 2.0**-121, 2.0**80
    for method, seed in [("jvp", v), ("vjp", w)]:
        ref = getattr(cpu, method)(p.astype(float), seed.astype(float)).require()
        actual = getattr(spec, method)(p, seed).require().astype(float)
        np.testing.assert_allclose(actual, ref, rtol=1e-5, atol=2.0**-149)


def test_sign_zero_and_range():
    spec, p, w, ref = raw_fixture(False)
    p = np.tile(p[0], (5, 1))
    loss = np.tile(w[0], (5, 1))
    loss[:, -1] = [
        w[0, -1],
        0.0,
        16.0,
        np.nextafter(np.float32(0), np.float32(1)),
        -w[0, -1],
    ]
    out = spec.vjp(p, loss)
    assert out.status == ("Ok", "Ok", "Numerical", "Unsupported", "Ok")
    np.testing.assert_array_equal(out.values[1], 0)
    np.testing.assert_array_equal(out.values[0], -out.values[-1])
    np.testing.assert_allclose(
        out.values[0].astype(float), ref[0], rtol=1e-5, atol=2.0**-149
    )


def test_tiny_weight_mps_chain():
    torch = pytest.importorskip("torch")
    if not torch.backends.mps.is_available():
        pytest.skip("requires MPS")
    from chronopath.torch import solve

    spec, p, w, ref = raw_fixture(False)
    theta = torch.ones(3, device="mps", requires_grad=True)
    params = torch.tensor(p[:3], device="mps")
    params[:, 3] = torch.tensor(p[:3, 3], device="mps") * theta
    solve(spec, params).backward(torch.tensor(w[:3], device="mps"))
    expected = ref[:3, 3] * p[:3, 3]
    np.testing.assert_allclose(
        theta.grad.cpu().numpy().astype(float), expected, rtol=1e-5, atol=0
    )


def test_tiny_addend_to_normal_pullback():
    p = np.array([1, 0, -1, 1] * 2, "f")
    p[:4] *= 2.0**80
    w = np.zeros(6, "f")
    w[-1] = 1
    baseline = SPEC.vjp(p, w).require()
    # The x contribution alone is below even the smallest subnormal on
    # row zero. The sum still rounds to the ordinary time pullback.
    w[1] = 2.0**-121
    np.testing.assert_array_equal(SPEC.vjp(p, w).require(), baseline)


@pytest.mark.parametrize(
    "slope,bound",
    [
        (1, 0.001),
        (0.5, 0.001),
        (2, 0.001),
        (4, 0.001),
        (1, 0.002),
        (1, 0.0005),
        (1, 0.0001),
    ],
)
def test_tight_row_unit_tangent(slope, bound):
    # Include both sides of the original 2^96 seed threshold, and the
    # curvature-dependent range where intermediates overflowed before it.
    exponents = np.arange(-100, -70)
    p = np.tile(np.array([slope, 0, -bound, bound] * 2, "f"), (len(exponents), 1))
    p[:, :4] *= np.exp2(exponents[:, None])
    v = np.zeros_like(p)
    v[:, 3] = 1
    assert SPEC.solve(p).status == ("Converged",) * len(p)
    ref = (
        replace(SPEC, backend="cpu", tolerance=1e-11)
        .jvp(p.astype(float), v.astype(float))
        .require()
    )
    actual = SPEC.jvp(p, v).require().astype(float)
    print("tight", slope, bound, np.max(abs(actual[:, -1] / ref[:, -1] - 1)))
    np.testing.assert_allclose(actual, ref, rtol=1e-5, atol=0)


def test_nonfinite_slack():
    # The tiny a relative to b prevents rescaling the row. Even though all
    # four entries are finite, y - lo overflows for a positive trial x.
    spec = replace(SPEC, rows=((0, True), (1, False)))
    b = 1.9 * 2.0**127
    p = np.array([[0.5, b, -b, 0.15 * b, 1, 0, -1, 1], [1, 0, -1, 1] * 2], "f")
    assert spec.solve(p).status == ("Numerical", "Converged")
    assert spec.jvp(p, np.zeros_like(p)).status == ("Numerical", "Ok")


@pytest.mark.parametrize("mps", [False, True])
def test_default_mu_tiny_loss(mps):
    spec = replace(SPEC, mu=0.001)
    p = np.tile(np.array([1, 0, -1, 1] * 2, "f"), (2, 1))
    p[1, :4] *= 2.0**-126
    w = np.zeros((2, 6), "f")
    w[:, -1] = 2.0**-117
    ref = (
        replace(spec, backend="cpu", tolerance=1e-12)
        .vjp(p.astype(float), w.astype(float))
        .require()
    )
    actual = raw_pullback(spec, p, w, mps).astype(float)
    # The weak lower column depends on the squared active slack. At this
    # mu, the slack is about .002, amplifying FP32 x rounding by ~1000.
    np.testing.assert_allclose(actual, ref, rtol=1e-4, atol=2.0**-149)
    np.testing.assert_allclose(actual[:, 3], ref[:, 3], rtol=1e-5, atol=0)


@pytest.mark.parametrize("middle", ["stop", "fixed"])
def test_separated_directions(middle):
    spec = cp.Problem(
        (0, 0.5, 1, 1.5, 2),
        ("stop", "free", middle, "free", "stop"),
        tuple((i, False) for i in range(4)),
        0.02,
        "metal",
    )
    cpu = replace(spec, backend="cpu", tolerance=1e-12)
    prefix = [0.5] if middle == "fixed" else []
    start = len(prefix)
    p = np.tile(np.array(prefix + [1, 0, -1, 1] * 4, "f"), (9, 1))
    p[:, start : start + 4] *= 2.0**-120
    p[:, start + 8 : start + 12] *= np.exp2(np.arange(86, 95)[:, None])
    v = np.zeros_like(p)
    v[:, start + 3] = v[:, start + 11] = 1

    def check(method, rows, seed):
        ref = getattr(cpu, method)(rows.astype(float), seed.astype(float)).require()
        actual = getattr(spec, method)(rows, seed).require().astype(float)
        np.testing.assert_allclose(actual, ref, rtol=1e-5, atol=2.0**-149)

    check("jvp", p, v)
    if middle == "fixed":
        p[:, start + 8 : start + 12] = [1, 0, -1, 1]
        v[:, start + 11] = 0
        v[:6, 0] = np.exp2(np.arange(-91, -85))
        check("jvp", p[:6], v[:6])
        p[:, start : start + 4] = [1, 0, -1, 1]
        p[:, start + 8 : start + 12] *= 2.0**-80
        p = np.tile(p[0], (11, 1))
        w = np.zeros((11, 10), "f")
        w[:, 1] = 1
        w[:, 3] = np.exp2(np.arange(-126, -115))
        check("vjp", p, w)


def test_extreme_tangent_on_stopped_endpoint():
    p = np.array([1.0, 0.0, -1.0, 1.0] * 2, "f")
    p[:4] *= 2.0**-126
    v = np.zeros_like(p)
    # b multiplies a fixed zero. Its normalized direction would overflow,
    # but neither the free equations nor the loss depend on this column.
    v[1] = 16
    np.testing.assert_array_equal(SPEC.jvp(p, v).require(), 0)
    v[3] = p[3]
    np.testing.assert_allclose(
        SPEC.jvp(p, v).require()[-1], -0.5007563823535911, rtol=1e-5, atol=0
    )


def test_tight_range_edges():
    # Unit upper direction is representable at -114. One exponent lower,
    # dT itself crosses f32::MAX, independently of intermediate range.
    p = np.tile(np.array([1, 0, -0.001, 0.001] * 2, "f"), (3, 1))
    p[:, :4] *= np.exp2(np.array([-114, -115, -95])[:, None])
    v = np.zeros_like(p)
    v[:, 3] = 1
    result = SPEC.jvp(p, v)
    assert result.status == ("Ok", "Numerical", "Ok")
    ref = (
        replace(SPEC, backend="cpu", tolerance=1e-11)
        .jvp(p.astype(float), v.astype(float))
        .require()
    )
    assert abs(ref[1, -1]) > np.finfo("f").max
    np.testing.assert_allclose(result.values[[0, 2]], ref[[0, 2]], rtol=1e-5, atol=0)
    # Decimal(80) central re-solves in the original stored upper units.
    np.testing.assert_allclose(
        result.values[2, -1], -6.263546971291233e32, rtol=1e-5, atol=0
    )


def test_rhs_scale_transition():
    p = np.tile(np.array([1, 0, -0.001, 0.001] * 2, "f"), (5, 1))
    slack = float(p[0, 3] - SPEC.solve(p[0]).require()[1])
    # The upper column contributes mu*v/slack². Bracket the route change,
    # allowing for rounding of the actual device divisions.
    pivot = np.float32(2.0**108 * slack**2 / SPEC.mu)
    v = np.zeros_like(p)
    v[:, 3] = [
        pivot * 0.99,
        np.nextafter(pivot, np.float32(0)),
        pivot,
        np.nextafter(pivot, np.float32(np.inf)),
        pivot * 1.01,
    ]
    ref = (
        replace(SPEC, backend="cpu", tolerance=1e-11)
        .jvp(p.astype(float), v.astype(float))
        .require()
    )
    np.testing.assert_allclose(SPEC.jvp(p, v).require(), ref, rtol=1e-5, atol=0)
