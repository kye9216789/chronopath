"""CP-28 mixed derivative range tests on identical binary32 inputs."""

from dataclasses import replace

import numpy as np
import pytest

import chronopath as cp

pytestmark = pytest.mark.skipif(not cp.has_metal(), reason="requires Metal")


def scalar(spacing=0.5, mu=0.02, right=False):
    return cp.Problem(
        (0, spacing, 2 * spacing),
        ("stop", "free", "stop"),
        ((0, right), (1, False)),
        float(np.float32(mu)),
        "metal",
    )


def check(spec, rows, directions, weight=(0, 0, 0, 0, 0, 1)):
    p, v, w = (np.asarray(z, dtype="f") for z in (rows, directions, weight))
    p = np.broadcast_to(p, v.shape).copy()
    w = np.broadcast_to(w, (*v.shape[:-1], 6)).copy()
    cpu = replace(spec, backend="cpu", tolerance=1e-12)
    for fn, ref, seed in [(spec.jvp, cpu.jvp, v), (spec.vjp, cpu.vjp, w)]:
        actual = fn(p, seed).require()
        expected = ref(p.astype(float), seed.astype(float)).require()
        assert np.isfinite(actual).all() and np.isfinite(expected).all()
        np.testing.assert_allclose(
            actual.astype(float), expected, rtol=1e-5, atol=2**-149
        )


@pytest.mark.parametrize("right", [False, True])
def test_gap_and_empty_contributions(right):
    k = 2.0**-65
    coeff = [0, k] if right else [k, 0]
    if not right:
        # An untouched first row used to poison the second row via 0*inf.
        rows = [k, 0, -(2**-32), 1, 1, 0, -1, 1]
        check(scalar(), rows, np.vstack([np.zeros(8), np.eye(8)[[0, 7]]]))
    for lo, hi in [(-1, 2**-32), (-(2**-32), 1), (-(2**32), 2**33)]:
        rows = coeff + [lo, hi, 1, 0, -(2**33), 2**33]
        check(scalar(right=right), rows, np.vstack([np.zeros(8), np.eye(8)]))


def test_mixed_siblings_and_cancelled_coefficient():
    for a in (-65, -80, -126):
        v = np.zeros((6, 8), "f")
        v[:, 2] = np.repeat([2**15, 2**16, 2**17], 2)
        v[:, 3] = np.tile([2**-31, -(2**-31)], 3)
        check(scalar(), [2.0**a, 0, -1, 1, 1, 0, -1, 1], v)
    # A wholly absent free-node row is unsupported by the primal solver.
    # Instead cancel the direction da/span+db on an active mixed row.
    v = np.vstack([np.eye(8), np.eye(8)[0] - np.eye(8)[1]])
    check(scalar(right=True), [1, -0.5, -0.5, 1, 1, 0, -1, 1], v)


@pytest.mark.parametrize("e", [47, 48, 49, 50, 51, 52, 53, 85, *range(86, 99)])
def test_span_gap_and_adjoint(e):
    for scale in [1, 1.25]:
        s = 2.0**e
        rows = [scale * 2.0 ** (e - 65), 0, -scale, scale, 1, 0, -1, 1]
        v = np.eye(8)[[0, 3]] * scale
        v[0, 0] *= 2.0 ** (65 - e)
        check(scalar(s, 0.02 * s), rows, v)


def test_large_barrier_and_wide_pivot():
    for e in [14, 15, 16]:
        check(scalar(mu=2**e), [2**-65, 0, -1, 1] * 2, np.eye(8)[3])
    for e in [-34, -33, -32]:
        check(
            scalar(), [1, 0, -(2**32), 2**32] * 2, np.eye(8)[0], [0, 2.0**e, 0, 0, 0, 0]
        )


@pytest.mark.parametrize("e", range(60, 66))
def test_curvature_before_mu(e):
    for scale in [1, 2.0**e]:
        z = scale * 2.0**-e
        rows = [z, 0, -scale, scale, 1, 0, -(2**20), 2**20]
        v = np.zeros((3, 8), "f")
        v[:, 3] = [np.nextafter(np.float32(z), np.float32(t)) for t in (0, z, np.inf)]
        check(scalar(), rows, v)


@pytest.mark.parametrize("a,b,w,ex", [(-121, -90, -32, 41), (-126, -56, 0, 82)])
def test_mps_amplified_upper(a, b, w, ex):
    torch = pytest.importorskip("torch")
    if not torch.backends.mps.is_available():
        pytest.skip("requires MPS")
    from chronopath.torch import solve

    spec = scalar(2**-11)
    p = np.array([2.0**a, 0, -(2.0**b), 2.0**b, 1, 0, -(2**-19), 2**-19], "f")
    v = np.eye(8, dtype="f")[3] * float(2**ex)
    weight = np.eye(6, dtype="f")[1] * 2.0**w
    check(spec, p, v, weight)
    theta = torch.zeros((), device="mps", requires_grad=True)
    param = torch.tensor(p, device="mps") + theta * torch.tensor(v, device="mps")
    (solve(spec, param) * torch.tensor(weight, device="mps")).sum().backward()
    cpu = replace(spec, backend="cpu", tolerance=1e-12)
    ref = cpu.jvp(p.astype(float), v.astype(float)).require() @ weight
    assert 0.81 < ref < 0.82
    np.testing.assert_allclose(theta.grad.item(), ref, rtol=1e-5, atol=2**-149)
