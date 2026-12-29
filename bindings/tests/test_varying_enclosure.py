import chronopath as cp
import chronopath.toppra as ta
import numpy as np
import pytest
from chronopath.toppra.constraint import JointVelocityConstraint as Fixed
from chronopath.toppra.constraint import JointVelocityConstraintVarying as Varying
from chronopath.toppra.constraint import LinearConstraint

PATH = ta.PolynomialPath([0, -1], 2, 3)
PAIR = ([2, 3], [1, 1])


@pytest.mark.parametrize("kind", ["piecewise", "polynomial", "lipschitz"])
def test_contact(kind):
    def limit(s):
        assert 2 <= s <= 3
        return np.array(
            [[-2.0, 2.0 + (float(s >= 2.5) if kind == "piecewise" else s - 2)]]
        )

    def bounds(a, b):
        if kind == "lipschitz":
            center = limit((a + b) / 2)
            return np.nextafter(center - (b - a) / 2, -np.inf), np.nextafter(
                center + (b - a) / 2, np.inf
            )
        return limit(a), limit(b)

    row = Varying(limit, vlim_interval=bounds)
    assert cp.verify_between_nodes(PATH, PAIR, [row, Fixed([2])]).verdict == "proven"
    assert (
        cp.verify_between_nodes(PATH, PAIR, [row], method="sample").verdict == "sampled"
    )
    report = cp.verify_between_nodes(PATH, PAIR, [Fixed([2]), Varying(limit)])
    assert report.verdict == "sampled"
    assert "vlim_interval" in report.stages[0].reasons[0]
    with pytest.raises(ValueError, match="constant joint"):
        cp.refine_grid(PATH, [row])


def test_native_witness_and_opaque():
    path = ta.PolynomialPath([0, 1, 3, -2])
    opaque = Varying(lambda s: [4])
    rows = [
        opaque,
        Fixed([2]),
        LinearConstraint(lambda p, s: ([0], [0], [0], [[1]], [1])),
    ]
    report = cp.verify_between_nodes(path, ([0, 1], [1, 1]), rows, samples=2)
    assert report.verdict == "violated"
    assert report.stages[0].exact_witness is not None
    assert len(report.stages[0].reasons) == 2


def test_hidden_jump_and_loose_band():
    row = Varying(
        lambda s: [0.5 if s == 2.125 else 2],
        vlim_interval=lambda a, b: ([[-2, 0.5]], [[-0.5, 2]]),
    )
    assert cp.verify_between_nodes(PATH, PAIR, [row], samples=1).verdict == "sampled"
    assert cp.verify_between_nodes(PATH, PAIR, [row], samples=7).witness == 2.125
    band = [[-np.inf, 0]]
    assert (
        cp.verify_between_nodes(
            PATH,
            PAIR,
            [Varying(lambda s: band, vlim_interval=lambda a, b: (band, band))],
        ).verdict
        == "proven"
    )


@pytest.mark.parametrize(
    "bad",
    [([[-3, 2]], [[-3, 2]]), ([[-1, 2]], [[-2, 2]]), ([[-2, 2]], [[-2, 2], [-2, 2]])],
)
def test_bad_bounds(bad):
    with pytest.raises(ValueError, match="envelope"):
        cp.verify_between_nodes(
            PATH, PAIR, [Varying(lambda s: [2], vlim_interval=lambda a, b: bad)]
        )


def test_knots_clock_and_unknown():
    row = Varying(lambda s: [2], vlim_interval=lambda a, b: ([[-2, 2]], [[-2, 2]]))
    for slopes in ([3, 1], [1, -3]):
        path = ta.PiecewisePolynomialPath([0, 0.5, 1], [slopes, [0, slopes[0] * 0.5]])
        assert (
            cp.verify_between_nodes(path, ([0, 1], [1, 1]), [row]).verdict == "violated"
        )
    path = ta.PolynomialPath([0, 1], 0, 0.21)
    trajectory = ta.ParametrizeConstAccel(
        path, np.array([0.0, 0.21]), np.array([1.0, 0.0])
    )
    assert cp.verify_between_nodes(path, trajectory, [row]).verdict == "sampled"

    class Exp:
        path_interval = (0.0, 1.0)

        def __call__(self, s, order):
            return np.exp(s)

    assert (
        cp.verify_between_nodes(Exp(), ([0, 1], [0.25, 0.25]), [row]).verdict
        == "sampled"
    )


@pytest.mark.parametrize(
    "backend", ["cpu", "cuda32", "cuda64"] if cp.has_cuda() else ["cpu"]
)
def test_contact_execution(backend):
    band = [[-2.0, 2.0]]
    row = Varying(lambda s: band, vlim_interval=lambda a, b: (band, band))
    result = cp.retime(
        PATH,
        [row],
        gridpoints=PAIR[0],
        v_start=1,
        v_end=1,
        backend=backend,
        certify="enclose",
    )
    assert result.status == "Ok"
    assert result.diagnostics.internode.verdict == "proven"
    assert cp.verify_between_nodes(PATH, result.trajectory, [row]).verdict == "proven"
