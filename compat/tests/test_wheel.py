from importlib import import_module, metadata
from importlib.util import find_spec

import numpy as np
import pytest


def test_namespace():
    assert all(path.parts[0] != "toppra" for path in metadata.files("chronopath"))
    with pytest.raises(metadata.PackageNotFoundError):
        metadata.version("toppra")
    try:
        metadata.version("chronopath-toppra-compat")
    except metadata.PackageNotFoundError:
        assert find_spec("toppra") is None
        return
    import toppra

    assert toppra.__chronopath_compat__ is True
    assert not toppra.cpp.bindings_loaded()
    for module in (
        "_CythonUtils constants exceptions interpolator simplepath parametrizer utils planning_utils cpp "
        "algorithm algorithm.algorithm algorithm.reachabilitybased "
        "algorithm.reachabilitybased.reachability_algorithm "
        "algorithm.reachabilitybased.desired_duration_algorithm "
        "algorithm.reachabilitybased.time_optimal_algorithm "
        "constraint constraint.constraint constraint.linear_constraint constraint.linear_joint_velocity "
        "constraint.linear_joint_acceleration constraint.linear_second_order constraint.joint_torque constraint.conic_constraint "
        "solverwrapper solverwrapper.solverwrapper solverwrapper.cy_seidel_solverwrapper "
        "solverwrapper.qpoases_solverwrapper solverwrapper.hot_qpoases_solverwrapper "
        "solverwrapper.cvxpy_solverwrapper solverwrapper.ecos_solverwrapper"
    ).split():
        assert import_module("toppra." + module)
    from toppra.algorithm.reachabilitybased import TOPPRA
    from toppra.constraint.linear_joint_acceleration import JointAccelerationConstraint

    assert TOPPRA is toppra.algorithm.TOPPRA
    assert JointAccelerationConstraint is toppra.constraint.JointAccelerationConstraint


@pytest.mark.skipif(find_spec("toppra") is None, reason="requires compatibility wheel")
@pytest.mark.parametrize("parametrizer", ["ParametrizeConstAccel", "ParametrizeSpline"])
def test_nonuniform_duration(parametrizer):
    import toppra

    solver = toppra.algorithm.TOPPRAsd(
        [
            toppra.constraint.JointVelocityConstraint([40]),
            toppra.constraint.JointAccelerationConstraint([100]),
        ],
        toppra.PolynomialPath([0, 1, 0, 10]),
        gridpoints=[0, 0.07, 0.2, 0.5, 0.85, 1],
        parametrizer=parametrizer,
    )
    solver.set_desired_duration(1)
    curve = solver.compute_trajectory()
    assert curve.duration == pytest.approx(1)
    assert solver.problem_data.return_code == toppra.ParameterizationReturnCode.Ok
    u, sd, _, k = solver.compute_parameterization(0, 0, True)
    assert k.shape == (6, 2) and np.isfinite(k).all()
    np.testing.assert_array_equal(sd[[0, -1]], [0, 0])
    np.testing.assert_allclose(u, np.diff(sd**2) / (2 * np.diff(solver.ss)))
