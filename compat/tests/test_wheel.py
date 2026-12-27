from importlib import import_module, metadata
from importlib.util import find_spec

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
