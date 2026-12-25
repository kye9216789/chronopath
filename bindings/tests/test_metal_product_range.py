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


@pytest.mark.parametrize("right", [False, True])
@pytest.mark.parametrize("mps", [False, True])
def test_raw_pullback(right, mps):
    spec, p, w, ref = raw_fixture(right)
    if mps:
        torch = pytest.importorskip("torch")
        if not torch.backends.mps.is_available():
            pytest.skip("requires MPS")
        from chronopath.torch import solve

        param = torch.tensor(p, device="mps", requires_grad=True)
        solve(spec, param).backward(torch.tensor(w, device="mps"))
        actual = param.grad.cpu().numpy()
    else:
        actual = spec.vjp(p, w).require()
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
