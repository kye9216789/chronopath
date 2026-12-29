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


def test_varying_box_checks_outgoing_switch_sample():
    def band(s):
        return [[-11.0, 12.0 if s >= 0.5 else 11.0]]

    row = Varying(band, vlim_interval=lambda a, b: (band(a), band(a)))
    with pytest.raises(ValueError, match="inconsistent"):
        cp.verify_between_nodes(
            ta.PolynomialPath([0, 1]), ([0, 0.5, 1], [1, 1, 1]), [row]
        )


@pytest.mark.parametrize("end", [0.21, 1.0])
def test_clock_excursion_outside_profile(end):
    if end == 0.21:
        array = np.array
    else:
        torch = pytest.importorskip("torch")

        def array(values):
            return torch.tensor(values, dtype=torch.float32)

    path = ta.PolynomialPath([0, 1], 0, 2)
    trajectory = ta.ParametrizeConstAccel(path, array([0.0, end]), array([1.0, 0.0]))

    def unexpected(*args):
        pytest.fail(f"excursion cannot be clipped or sent to a provider: {args}")

    linear = LinearConstraint(lambda p, s: (None,) * 5 + ([-5, 5], None))
    linear.continuous_bounds = unexpected
    varying = Varying(lambda s: [2], vlim_interval=unexpected)
    report = cp.verify_between_nodes(path, trajectory, [linear, varying])
    assert report.verdict == "sampled"
    assert len(report.stages[0].reasons) == 2
    assert all("outside profile" in reason for reason in report.stages[0].reasons)


@pytest.mark.parametrize(
    "slope, band", [(1, [-1.75, 1.75]), (1, [-np.inf, 1.75]), (-1, [-1.75, np.inf])]
)
def test_integer_tangent_preserves_physical_limits(slope, band):
    class Path:
        path_interval = (0.0, 1.0)

        def __call__(self, s, order):
            return (
                slope * s if order == 0 else np.full(len(s), slope if order == 1 else 0)
            )

    path = Path()
    row = Varying(lambda s: [band])
    with np.errstate(invalid="raise"):
        report = cp.verify_between_nodes(path, ([0, 1], [2.25, 2.25]), [row])
        result = cp.retime(
            path, [row], gridpoints=[0, 1], v_start=1.5, v_end=1.5, certify="enclose"
        )
    assert result.status == "Ok"
    for check in (report, result.diagnostics.internode):
        assert check.verdict == "sampled"
        assert check.worst_sampled_margin == pytest.approx(0.25)


@pytest.mark.parametrize(
    "path, rows",
    [
        (ta.PolynomialPath([[0, 1], [0, 1]]), [Varying(lambda s: [11, 1.01])]),
        (ta.PolynomialPath([0, 1]), [Fixed([10]), Varying(lambda s: [1.01])]),
    ],
)
def test_tightest_joint_margin(path, rows):
    report = cp.verify_between_nodes(path, ([0, 1], [1, 1]), rows)
    assert report.stages[0].sampled_margin == pytest.approx(0.01)
    assert report.worst_sampled_margin == pytest.approx(0.01)


def test_varying_negative_overflow_is_a_violation():
    row = Varying(lambda s: [[1e308, np.inf]])
    with np.errstate(over="raise"):
        report = cp.verify_between_nodes(
            ta.PolynomialPath([0, -1e308]), ([0, 1], [1, 1]), [row]
        )
    assert report.verdict == "violated"
    assert report.worst_sampled_margin == -np.inf
