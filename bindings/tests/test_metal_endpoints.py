"""CP-28 endpoint rows with disparate states and correlated directions."""

import numpy as np
import pytest

import chronopath as cp

pytestmark = pytest.mark.skipif(not cp.has_metal(), reason="requires Metal")


def close(actual, expected):
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(
        np.asarray(actual, float), expected, rtol=1e-5, atol=2**-149
    )


def problem(right, grid=(0, 0.5, 1, 1.5)):
    return cp.Problem(
        grid,
        ("stop", "free", "free", "stop"),
        ((0, False), (1, right), (2, False)),
        float(np.float32(0.02)),
        "metal",
    )


# Decimal(190) stationary solutions for represented inputs. See PHASE5
# for the equations. Mirror by reversing the states and negating b.
@pytest.mark.parametrize("right", [False, True])
@pytest.mark.parametrize(
    "small,large,b,x,axis,joint",
    [
        (
            2**-12, 2**15, -1,
            [0.00024398830995153107, 20786.57549160634],
            [0.0012211607831534152, 50379155711.746086, -16968.727672852005],
            [-2.6983196278971237e-11, 9.223615851994832e-09, 3.5400538905244544e-6],
        ),
        (
            2**-6, 2**13, np.nextafter(np.float32(-1), np.float32(-2)),
            [0.015547974846778567, 5522.310838828948],
            [0.020403937194058107, 44026552.368151926, -112.36633925814635],
            [-1.0989286847566439e-7, -5.505181687685329, 4.173450495915317e-5],
        ),
    ],
)
def test_endpoint_products(right, small, large, b, x, axis, joint):
    spec = problem(right)
    u, v = (small, large) if right else (large, small)
    sign = 1 if right else -1
    p = np.array(
        [1, 0, -u, u, 1, sign * b, -4 * small, 4 * small, 1, 0, -v, v], "f"
    )
    order = [1, 2, 7] if right else [2, 1, 7]
    close(spec.solve(p).require()[order[:2]], x)
    seed = np.zeros_like(p)
    seed[4] = 1
    close(spec.jvp(p, seed).require()[order], axis)
    weight = np.zeros(8, "f")
    weight[-1] = 1
    close(spec.vjp(p, weight).require()[4], axis[-1])

    # A dot product of individually rounded VJP entries loses this signal.
    p[4:8] *= 2**-20
    seed[5] = -sign
    close(spec.jvp(p, seed).require()[order], np.array(joint) * 2**20)


def test_rounded_reciprocal_seed():
    # da / 3 + db is nonzero even though rounded da / 3 equals -db.
    spec = problem(True, (4, 4.375, 5.875, 6.5))
    p = np.array(
        [0.75, 0, -2**-6, 2**-6, -3, 1, -2**-4, 2**-4, 1.25, 0, -8192, 8192],
        "f",
    )
    p[4:8] *= 2**-20
    seed = np.zeros_like(p)
    seed[4:6] = [1, -1 / 3]
    close(
        spec.jvp(p, seed).require()[[1, 2, 7]],
        [0.06568992855137387, 291507.2797000823, -14.057293068649805],
    )
