import chronopath as cp
import chronopath.toppra as ta
import numpy as np
import pytest
from chronopath.toppra import constraint as c

PATH = ta.PolynomialPath([0, 1])
PAIR = ([0, 1], [1, 1])
BACKENDS = ["cpu", "cuda32", "cuda64"] if cp.has_cuda() else ["cpu"]


def fixed(fields):
    return tuple(None if v is None else (v, v) for v in fields)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("method", ["sample", "enclose"])
def test_twist(backend, method):
    path = ta.PolynomialPath([[0, v] for v in (1, 2, 2, 0, 0, 0)])

    def twist(path, s):
        tangent = path(s, 1).reshape(-1, 2, 3)
        return (
            np.zeros(2),
            np.sum(tangent**2, axis=-1),
            np.zeros(2),
            np.eye(2),
            [16, 1],
            None,
            None,
        )

    row = c.LinearConstraint(twist)
    row.continuous_bounds = lambda p, a, b: fixed(
        ([0, 0], [9, 0], [0, 0], np.eye(2), [16, 1], None, None)
    )
    result = cp.retime(
        path,
        [row],
        gridpoints=[0, 1],
        v_start=1,
        v_end=1,
        certify=method,
        backend=backend,
    )
    assert result.status == "Ok"
    report = result.diagnostics.internode
    assert report.verdict == ("sampled" if method == "sample" else "proven")
    assert (
        cp.verify_between_nodes(path, result.trajectory, [row], method=method) == report
    )
    assert cp.verify_between_nodes(path, ([0, 1], [2, 2]), [row]).verdict == "violated"


@pytest.mark.parametrize(
    "bounds",
    [
        dict(ubound=[0.1, np.inf]),
        dict(ubound=[-np.inf, -0.1]),
        dict(xbound=[2, np.inf]),
        dict(xbound=[0, 0.9]),
    ],
)
def test_simple(bounds):
    report = cp.verify_between_nodes(
        PATH, PAIR, [c.JointVelocityConstraint([2]), c.LinearConstraint(**bounds)]
    )
    assert report.verdict == "violated"
    assert "LinearConstraint" in report.stages[0].witness_row


def test_outgoing_final_and_hidden_dip():
    def raw(p, s):
        return (None,) * 5 + (
            np.stack(
                (np.where(s == 0.5, 0.0, -2.0), np.where(s == 1.0, -1.1, 2.0)), axis=1
            ),
            None,
        )

    report = cp.verify_between_nodes(
        PATH, ([0, 0.5, 1], [1, 2, 1]), [c.LinearConstraint(raw)]
    )
    assert report.stages[0].verdict == "sampled"
    assert report.stages[1].witness == 0.5
    assert cp.verify_between_nodes(PATH, PAIR, [c.LinearConstraint(raw)]).witness == 1
    row = c.LinearConstraint(
        lambda p, z: ([0], [1], [0], [[1]], np.where(abs(z - 0.125) < 1e-7, 0.5, 2))
    )
    assert cp.verify_between_nodes(PATH, PAIR, [row], samples=1).verdict == "sampled"
    assert cp.verify_between_nodes(PATH, PAIR, [row], samples=7).witness == 0.125


class Cone(c.ConicConstraint):
    def __init__(self, bias, norm):
        self.bias, self.norm = bias, norm

    def compute_constraint_params(self, path, s):
        zeros = np.zeros((len(s), 1))
        p = np.zeros((len(s), 2, 3, 1))
        p[:, 0, 2, 0] = self.norm
        p[:, 1] = 100.0
        return zeros, zeros, zeros + self.bias, p, None, None

    def continuous_bounds(self, path, a, b):
        return fixed(
            ([0], [0], [self.bias], np.array([[[0], [0], [self.norm]]]), None, None)
        )


@pytest.mark.parametrize(
    "bias,norm,expected",
    [
        (1, 0, "violated"),
        (0, 0, "proven"),
        (-2, 1, "proven"),
        (-1, 2, "violated"),
        (-1e200, 1e199, "sampled"),
    ],
)
def test_cone(bias, norm, expected):
    report = cp.verify_between_nodes(PATH, PAIR, [Cone(bias, norm)])
    assert report.verdict == expected


def test_robust_original_rows():
    row = c.RobustLinearConstraint(
        c.LinearConstraint([0], [1], [0], [[1]], [2]), [0, 0, 0.25], 1
    )
    assert cp.verify_between_nodes(PATH, PAIR, [row]).verdict == "proven"
    assert cp.verify_between_nodes(PATH, ([0, 1], [1, 2]), [row]).verdict == "violated"


def test_explicit_paired_and_invalid():
    class Paired(Cone):
        interpolation_rows_paired = True

        def compute_constraint_params(self, path, s):
            pytest.fail("paired rows evaluated")

    row = Paired(-2, 1)
    for invalid in [
        row,
        c.ConicConstraint(),
        c.LinearConstraint([[1], [1]], [0], [0], [[1]], [1]),
    ]:
        with pytest.raises(ValueError):
            cp.verify_between_nodes(PATH, PAIR, [invalid])
    row.continuous_params = lambda p, z: Cone.compute_constraint_params(row, p, z)
    assert cp.verify_between_nodes(PATH, PAIR, [row]).verdict == "proven"
    row.n_extra_vars = 1
    with pytest.raises(NotImplementedError):
        cp.verify_between_nodes(PATH, PAIR, [row])


def test_bad_metadata_and_refinement():
    row = c.LinearConstraint([0], [1], [0], [[1]], [2])
    row.continuous_bounds = lambda p, a, b: fixed(
        ([0], [0], [0], [[1]], [2], None, None)
    )
    with pytest.raises(ValueError, match="inconsistent"):
        cp.verify_between_nodes(PATH, PAIR, [row])
    for model in (row, Cone(-2, 1)):
        with pytest.raises(ValueError, match="constant joint"):
            cp.refine_grid(PATH, [model])


def test_subdivision_and_nonfinite_residual():
    def raw(p, z):
        return [0], [1], [0], [[1]], 1.125 + z, None, None

    row = c.LinearConstraint(raw)
    row.continuous_bounds = lambda p, a, b: (
        *fixed(([0], [1], [0], [[1]])),
        ([1.125 + a], [1.125 + b]),
        None,
        None,
    )
    pair = ([0, 1], [1, 2])
    assert cp.verify_between_nodes(PATH, pair, [row], depth=0).verdict == "sampled"
    assert cp.verify_between_nodes(PATH, pair, [row], depth=4).verdict == "proven"
    huge = c.LinearConstraint([0], [1e308], [0], [[2]], [0])
    assert cp.verify_between_nodes(PATH, PAIR, [huge]).verdict == "sampled"


def test_custom_final_requires_raw_contract():
    class Final(c.LinearConstraint):
        def compute_constraint_params(self, path, z):
            pytest.fail("discretized rows evaluated")

    row = Final()
    with pytest.raises(ValueError):
        cp.verify_between_nodes(PATH, PAIR, [row])
    row.continuous_params = lambda p, z: ([0], [1], [0], [[1]], [0.9], None, None)
    assert cp.verify_between_nodes(PATH, PAIR, [row]).verdict == "violated"


def test_constant_row_dependency():
    row = c.LinearConstraint([0, 0], [1, 1], [0, 0], [[1, -1]], [0.01])
    assert (
        cp.verify_between_nodes(PATH, ([0, 1], [0.25, 4]), [row], depth=0).verdict
        == "proven"
    )


def test_incoming_box_checks_outgoing_switch_sample():
    path = ta.PolynomialPath([0, 1], 0, 2)
    trajectory = ta.ParametrizeConstAccel(
        path, np.array([0.0, 0.5, 1.0]), np.array([10.0, 1.0, 1.0])
    )

    def raw(path, s):
        low = np.where(s >= 0.5, 0.0, -110.0)
        return (None,) * 5 + (np.stack((low, np.full_like(s, 110.0)), axis=1), None)

    row = c.LinearConstraint(raw)
    row.continuous_bounds = lambda p, a, b: fixed(
        (None,) * 5 + ([0.0 if a >= 0.5 else -110.0, 110.0], None)
    )
    with pytest.raises(ValueError, match="inconsistent"):
        cp.verify_between_nodes(path, trajectory, [row])


@pytest.mark.parametrize(
    "row, expected",
    [
        (c.LinearConstraint(ubound=[-5, 5]), 2.0),
        (c.LinearConstraint(ubound=[-5, 5], xbound=[0, 4]), 0.0),
        (c.LinearConstraint([0], [0], [1], [[1], [1]], [5, 1.25]), 0.25),
    ],
)
def test_tightest_feasible_margin(row, expected):
    report = cp.verify_between_nodes(PATH, ([0, 0.5, 1], [1, 4, 1]), [row])
    assert report.stages[0].sampled_margin == pytest.approx(expected)
    assert report.worst_sampled_margin == pytest.approx(expected)


def test_negative_overflow_is_a_bound_violation():
    row = c.LinearConstraint(ubound=[1e308, np.inf])
    with np.errstate(over="raise"):
        report = cp.verify_between_nodes(PATH, ([0.0, 0.5], [1e308, 0.0]), [row])
    assert report.verdict == "violated"
    assert report.worst_sampled_margin == -np.inf
    assert report.witness == 0.0
