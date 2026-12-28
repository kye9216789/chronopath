import numpy as np

from ..paths import AbstractGeometricPath, SplineInterpolator
from .algorithm import TOPPRA
from .constraint import JointAccelerationConstraint, JointVelocityConstraint
from .utils import _require_openrave


def retime_active_joints_kinematics(
    traj,
    robot,
    output_interpolator=False,
    vmult=1.0,
    amult=1.0,
    N=100,
    use_ravewrapper=False,
    additional_constraints=(),
    solver_wrapper=None,
):
    """For arrays or paths and a kinematic limits provider, return the Python trajectory."""
    if (
        use_ravewrapper
        or not isinstance(traj, (np.ndarray, AbstractGeometricPath))
        or not all(
            hasattr(robot, m) for m in ("GetActiveDOFMaxVel", "GetActiveDOFMaxAccel")
        )
    ):
        _require_openrave()
    path = (
        SplineInterpolator(np.linspace(0, 1, len(traj)), traj)
        if isinstance(traj, np.ndarray)
        else traj
    )
    constraints = [
        JointVelocityConstraint(np.asarray(robot.GetActiveDOFMaxVel()) * vmult),
        JointAccelerationConstraint(np.asarray(robot.GetActiveDOFMaxAccel()) * amult),
        *additional_constraints,
    ]
    algo = TOPPRA(
        constraints,
        path,
        np.linspace(*path.path_interval, N + 1),
        solver_wrapper=solver_wrapper,
    )
    curve = algo.compute_trajectory()
    return (None, curve) if output_interpolator else curve


def create_rave_torque_path_constraint(*args, **kwargs):
    _require_openrave()
