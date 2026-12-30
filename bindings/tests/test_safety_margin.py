import numpy as np
import pytest

import chronopath as cp
import chronopath.toppra as ta
from chronopath.robot import RobotModel, example_urdf
from chronopath.toppra import constraint as c

LINE = ta.PolynomialPath([0, 1])
ACC = c.JointAccelerationConstraint([1])
BACKENDS = ["cpu"] + (["cuda", "cuda64", "cuda32"] if cp.has_cuda() else [])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("certify", ["sample", "enclose"])
def test_solve_once_and_verify_original(backend, certify):
    velocity = c.JointVelocityConstraint([[-2, 1]])
    acceleration = c.JointAccelerationConstraint([[-3, 1]], 0)
    limits = (velocity, acceleration)
    args = dict(
        gridpoints=[0, 0.5, 1],
        v_end="free",
        safety_margin=np.float64(0.25),
        return_data=True,
    )
    result = cp.retime(LINE, iter(limits), backend=backend, certify=certify, **args)
    ref = cp.retime(LINE, limits, **args)
    assert result.status == ref.status == "Ok"
    assert result.diagnostics.safety_margin == 0.25
    assert result.diagnostics.internode.worst_sampled_margin == pytest.approx(
        0.25, abs=2e-6
    )
    np.testing.assert_allclose(result.profile.x, [0, 0.5625, 0.5625], atol=2e-6)
    np.testing.assert_allclose(result.profile.x, ref.profile.x, atol=2e-6)
    np.testing.assert_allclose(result.diagnostics.X[:, 1], 0.5625, atol=2e-6)
    np.testing.assert_allclose(result.data["feasible"], result.diagnostics.X)
    np.testing.assert_array_equal(velocity.vlim, [[-2, 1]])
    np.testing.assert_array_equal(acceleration.alim, [[-3, 1]])
    assert acceleration.discretization_type == 0


@pytest.mark.parametrize("backend", BACKENDS)
def test_asymmetric_acceleration_and_batch(backend):
    limits = [c.JointAccelerationConstraint([[-2, 1]])]
    results = cp.retime(
        [LINE, ta.PolynomialPath([0, -1])],
        limits,
        backend=backend,
        gridpoints=[0, 1],
        v_end="free",
        safety_margin=0.25,
        certify="sample",
    )
    for result, u in zip(results, [0.75, 1.5]):
        assert result.profile.u[0] == pytest.approx(u, abs=2e-6)
        assert result.diagnostics.internode.worst_sampled_margin == pytest.approx(
            u / 3, abs=2e-6
        )
    saturated = cp.retime(
        LINE,
        limits,
        backend=backend,
        gridpoints=[0, 1],
        v_end=(1.25, None),
        safety_margin=0.25,
    )
    assert (
        saturated.status == "Infeasible" and saturated.diagnostics.safety_margin == 0.25
    )


def test_last_executed_control():
    path = ta.PolynomialPath([0, 0, 1])
    result = cp.retime(
        path,
        [c.JointAccelerationConstraint([2], 0)],
        gridpoints=[0, 1],
        v_end=(0, 1),
        safety_margin=0.25,
        certify="sample",
    )
    assert result.status == "Ok" and result.profile.u[-1] == 0.5
    assert result.diagnostics.internode.verdict == "violated"
    assert result.diagnostics.internode.worst_sampled_margin == pytest.approx(-1)


@pytest.mark.parametrize("backend", BACKENDS)
def test_varying_callback(backend):
    def limits(s):
        return [2 - s]

    varying = c.JointVelocityConstraintVarying(limits)
    provider = varying.vlim_interval = object()
    result = cp.retime(
        LINE,
        [varying, ACC],
        gridpoints=[0, 1],
        backend=backend,
        v_end="free",
        safety_margin=0.25,
        certify="sample",
    )
    assert result.profile.x[-1] == pytest.approx(0.5625, abs=2e-6)
    assert result.diagnostics.internode.worst_sampled_margin == pytest.approx(
        0.25, abs=2e-6
    )
    assert (
        varying.vlim_func is limits
        and varying.vlim_interval is provider
        and varying.dof is None
    )


@pytest.mark.parametrize(
    "bad",
    [
        True,
        False,
        np.bool_(False),
        np.datetime64("2026-01-01"),
        np.timedelta64(0, "s"),
        np.timedelta64(0, "ns"),
        -1,
        1,
        1.1,
        np.inf,
        np.nan,
        None,
        ".1",
        [],
    ],
)
def test_bad_margin(bad):
    with pytest.raises(ValueError, match="safety_margin"):
        cp.retime(LINE, [ACC], safety_margin=bad)


def test_unsupported_families_and_overrides():
    robot = RobotModel.from_urdf_string(example_urdf("planar2"))
    overridden = c.JointVelocityConstraint([1])
    overridden.compute_constraint_params = c.JointVelocityConstraint(
        [2]
    ).compute_constraint_params
    for obj in (
        c.JointVelocityConstraint([[1, 2]]),
        c.JointAccelerationConstraint([[-2, -1]]),
        c.JointVelocityConstraintVarying(lambda s: [[s, 2]]),
        c.LinearConstraint(),
        c.ConicConstraint(),
        c.RobustLinear(ACC, [0] * 3),
        c.JointTorqueConstraint(robot, [1] * robot.dof),
        overridden,
    ):
        with pytest.raises(ValueError, match="safety_margin"):
            cp.retime(LINE, [ACC, obj], gridpoints=[0, 1], safety_margin=0.1)
    result = cp.retime(LINE, [ACC], gridpoints=[0,.5,1], mu=0.01, safety_margin=0.1, certify="enclose")
    assert result.status == "Ok" and result.diagnostics.safety_margin == 0.1


def test_zero_bypass_and_facade():
    rows = [c.LinearConstraint([1], [0], [0], [[1], [-1]], [1, 1])]
    args = dict(gridpoints=[0, 1], v_end="free", return_data=True)
    assert (
        cp.retime(LINE, rows, **args).data
        == cp.retime(LINE, rows, safety_margin=0, **args).data
    )
    solver = ta.algorithm.TOPPRA([ACC], LINE, [0, 0.5, 1])
    u, sd, _ = solver.compute_parameterization(0, "free", safety_margin=0.5)
    np.testing.assert_allclose(u, 0.5)
    assert sd[-1] == pytest.approx(1)
    assert solver.compute_trajectory(
        0, "free", safety_margin=0.5
    ).duration == pytest.approx(2)
