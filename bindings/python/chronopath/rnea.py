"""World-coordinate tensor dynamics. Warm static geometry before CUDA capture."""

from functools import lru_cache
from numbers import Real

import numpy as np

from .constraints import (
    _bits,
    _broadcast,
    _constant_rows,
    _stop_gradient,
    velocity_rows,
)
from .nurbs import _compatible


@lru_cache(maxsize=512)
def _torch_constant(data, shape, dtype, device):
    import torch

    return torch.tensor(data, dtype=dtype, device=device).reshape(shape)


def _constant(value, q, xp):
    array = np.asarray(value, dtype=float)
    if xp.__name__ == "torch":
        return _torch_constant(tuple(array.flat), array.shape, q.dtype, q.device)
    return xp.asarray(array, dtype=q.dtype)


def _states(robot, q, *args):
    xp = _compatible(q, *args)
    if xp is np or q.dtype not in (xp.float32, xp.float64):
        raise TypeError("expected float32 or float64 Torch or JAX states")
    if (
        not robot.dof
        or q.shape[-1:] != (robot.dof,)
        or any(x.shape != q.shape for x in args)
    ):
        raise ValueError("expected matching (..., dof) states")
    valid = xp.isfinite(q).all(-1)
    for x in args:
        valid = valid & xp.isfinite(x).all(-1)
    return xp, valid, tuple(xp.where(valid[..., None], x, 0.0) for x in (q, *args))


def _rotate(R, vector):
    return (R * vector[..., None, :]).sum(-1)


def _compose(R, other):
    return (R[..., :, :, None] * other[..., None, :, :]).sum(-2)


def _cross(xp, a, b):
    if xp.__name__ == "torch":
        return xp.linalg.cross(*xp.broadcast_tensors(a, b))
    return xp.cross(a, b)


def _kinematics(robot, q, xp):
    def const(x):
        return _constant(x, q, xp)

    eye = const(np.eye(3))
    zero = q[..., :1] * const(np.zeros(3))
    poses = {robot.links[0].name: (eye, zero)}
    steps = []
    i = 0
    for joint, link in zip(robot.joints, robot.links[1:]):
        parent, origin = poses[joint.parent]
        R = _compose(parent, const(joint.rotation))
        offset = _rotate(parent, const(joint.translation))
        axis = _rotate(R, const(joint.axis))
        pivot = zero
        if joint.kind == "revolute":
            x, y, z = joint.axis
            K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
            angle = q[..., i, None, None]
            anchor = offset + _rotate(R, const(joint.pivot))
            R = _compose(
                R,
                eye
                + xp.sin(angle) * const(K)
                + 2 * xp.sin(angle / 2) ** 2 * const(K @ K),
            )
            pivot = _rotate(R, const(joint.pivot))
            offset = anchor - pivot
        elif joint.kind == "prismatic":
            offset = offset + axis * q[..., i, None]
        poses[link.name] = R, origin + offset
        steps.append((joint, link, i, axis, offset, pivot))
        i += joint.kind != "fixed"
    return poses, steps, zero


def _inverse(robot, q, v, h, gravity, xp):
    poses, steps, zero = _kinematics(robot, q, xp)

    def cross(a, b):
        return _cross(xp, a, b)

    def transport(a, w, alpha, r):
        return a + cross(alpha, r) + cross(w, cross(w, r))

    states = {robot.links[0].name: (zero, zero, -gravity)}
    loads = {}
    for joint, link, i, axis, offset, pivot in steps:
        w, alpha, a = states[joint.parent]
        if joint.kind == "revolute":
            a = transport(a, w, alpha, offset + pivot)
            spin = axis * v[..., i, None]
            alpha = alpha + axis * h[..., i, None] + cross(w, spin)
            w = w + spin
            a = transport(a, w, alpha, -pivot)
        else:
            if joint.kind == "prismatic":
                a = a + axis * h[..., i, None] + 2 * cross(w, axis * v[..., i, None])
            a = transport(a, w, alpha, offset)
        states[link.name] = w, alpha, a
        R = poses[link.name][0]
        r = _rotate(R, _constant(link.com, q, xp))
        inertia = _compose(
            _compose(R, _constant(link.inertia, q, xp)), R.swapaxes(-1, -2)
        )
        force = link.mass * transport(a, w, alpha, r)
        moment = (
            _rotate(inertia, alpha) + cross(w, _rotate(inertia, w)) + cross(r, force)
        )
        loads[link.name] = force, moment
    tau = [None] * robot.dof
    for joint, link, i, axis, offset, pivot in reversed(steps):
        force, moment = loads[link.name]
        if joint.kind != "fixed":
            effort = (
                force if joint.kind == "prismatic" else moment - cross(pivot, force)
            )
            tau[i] = (effort * axis).sum(-1)
        if joint.parent in loads:
            f, m = loads[joint.parent]
            loads[joint.parent] = f + force, m + moment + cross(offset, force)
    return xp.stack(tau, -1)


def rnea(robot, q, qd, qdd):
    """Return generalized forces for (..., dof) states in robot.joint_names order."""
    xp, valid, (q, v, h) = _states(robot, q, qd, qdd)
    tau = _inverse(robot, q, v, h, _constant(robot.gravity, q, xp), xp)
    return xp.where(valid[..., None], tau, float("nan"))


def _coefficients(robot, q, v, h, xp):
    zero = xp.zeros_like(q)
    gravity = _constant(robot.gravity, q, xp)
    off = xp.zeros_like(gravity)
    tau = _inverse(
        robot,
        q[..., None, :],
        xp.stack((zero, v, zero), -2),
        xp.stack((v, h, zero), -2),
        xp.stack((off, off, gravity), 0),
        xp,
    )
    return tuple(tau[..., i, :] for i in range(3))


def torque_coefficients(robot, q, q_s, q_ss):
    """Return a, b, c for torque = a*u + b*x + c, with x = squared path speed."""
    xp, valid, states = _states(robot, q, q_s, q_ss)
    return tuple(
        xp.where(valid[..., None], value, float("nan"))
        for value in _coefficients(robot, *states, xp)
    )


def _limit(value, ref, xp):
    if not isinstance(value, Real):
        _compatible(ref, value)
    return _broadcast(value, ref, xp)


def torque_rows(
    robot,
    q,
    q_s,
    q_ss,
    tau_min,
    tau_max,
    *,
    coulomb=0.0,
    reversal="tighten",
    stops=None,
):
    """Finite torque intervals with CP-65 endpoint and reversal semantics."""
    if reversal not in ("tighten", "zero"):
        raise ValueError("expected tighten or zero")
    xp, valid, (q, v, h) = _states(robot, q, q_s, q_ss)
    a, b, c = _coefficients(robot, q, v, h, xp)
    lo, hi, fc = (_limit(x, q, xp) for x in (tau_min, tau_max, coulomb))
    good = (
        valid[..., None]
        & xp.isfinite(lo)
        & xp.isfinite(hi)
        & xp.isfinite(fc)
        & (fc >= 0)
        & (lo <= hi)
    )
    lo, hi, fc, c = (xp.where(good, x, 0.0) for x in (lo, hi, fc, c))
    stop = xp.zeros_like(v, dtype=xp.bool)
    if q.ndim >= 2:
        if stops is None:
            indices = xp.arange(
                q.shape[-2], **({"device": q.device} if xp.__name__ == "torch" else {})
            )
            stops = (indices == 0) | (indices == q.shape[-2] - 1)
        if stops.shape != (q.shape[-2],) or stops.dtype != xp.bool:
            raise ValueError("expected one boolean stop per node")
        stop = stops[:, None]
    elif stops is not None:
        raise ValueError("stops requires a node axis")
    bias = xp.sign(v) * fc
    if reversal == "tighten":
        reserve = stop | (v == 0)
        radius = xp.where(reserve, fc, 0.0)
        bias = xp.where(reserve, 0.0, bias)
        lower, upper = lo - (c + bias) + radius, hi - (c + bias) - radius
    else:
        lower, upper = lo - (c + bias), hi - (c + bias)
        lower = xp.where(stop, xp.maximum(lower, lo - c), lower)
        upper = xp.where(stop, xp.minimum(upper, hi - c), upper)
    rows = xp.stack((a, b, lower, upper), -1)
    return xp.where(good[..., None], rows, _constant_rows(good, xp.zeros_like(q), xp))


def forward_kinematics(robot, q, frame):
    """Return world rotation and position of a named link origin."""
    xp, valid, (q,) = _states(robot, q)
    poses, _, _ = _kinematics(robot, q, xp)
    if frame not in poses:
        raise ValueError("unknown link frame")
    rotation, position = poses[frame]
    return (
        xp.where(valid[..., None, None], rotation, float("nan")),
        xp.where(valid[..., None], position, float("nan")),
    )


def _frame(robot, q, frame, p_local, xp):
    poses, steps, zero = _kinematics(robot, q, xp)
    if frame not in poses:
        raise ValueError("unknown link frame")
    arm = zero
    if p_local is not None:
        point = np.asarray(p_local, dtype=float)
        if point.shape != (3,) or not np.isfinite(point).all():
            raise ValueError("expected a finite local 3-vector")
        point = _constant(point, q, xp)
        arm = arm + _rotate(poses[frame][0], point)
    linear, angular = [zero] * robot.dof, [zero] * robot.dof
    for joint, link, i, axis, offset, pivot in reversed(steps):
        if link.name != frame:
            continue
        if joint.kind == "revolute":
            angular[i] = axis + zero
            linear[i] = _cross(xp, axis, arm - pivot)
        elif joint.kind == "prismatic":
            linear[i] = axis + zero
        arm = arm + offset
        frame = joint.parent
    return xp.concatenate((xp.stack(linear, -1), xp.stack(angular, -1)), -2)


def frame_jacobian(robot, q, frame, *, p_local=None):
    """World-aligned (..., 6, dof) Jacobian, linear then angular."""
    xp, valid, (q,) = _states(robot, q)
    J = _frame(robot, q, frame, p_local, xp)
    return xp.where(valid[..., None, None], J, float("nan"))


def frame_velocity_rows(
    robot, q, q_s, frame, v_max, *, p_local=None, kind="linear", S=None
):
    """Return (..., 1, 4) speed rows. Limits broadcast to (..., 1).

    Static S acts in world axes on linear, angular or stacked spatial velocity.
    p_local is a static point in the named link. Invalid samples are infeasible.
    """
    xp, valid, (q, v) = _states(robot, q, q_s)
    J = _frame(robot, q, frame, p_local, xp)
    if kind == "linear":
        J = J[..., :3, :]
    elif kind == "angular":
        J = J[..., 3:, :]
    elif kind != "spatial":
        raise ValueError("expected linear, angular or spatial")
    limit = _limit(v_max, v[..., :1], xp)
    power = 60 if q.dtype == xp.float32 else 508
    peak_input = xp.maximum(xp.amax(xp.abs(v), -1, keepdims=True), xp.abs(limit))
    one = xp.ones_like(peak_input)
    boost = xp.where(peak_input < 2.0**-power, one * 2.0**power, one)
    velocity = _rotate(J, v * boost)
    limit = limit * boost
    if S is not None:
        matrix = np.asarray(S, dtype=float)
        n = J.shape[-2]
        if (
            matrix.shape != (n, n)
            or not np.isfinite(matrix).all()
            or not np.array_equal(matrix, matrix.T)
        ):
            raise ValueError("expected a symmetric frame metric")
        values, vectors = np.linalg.eigh(matrix)
        if values.min() < -np.finfo(float).eps * n * abs(values).max():
            raise ValueError("expected a positive semidefinite frame metric")
        factor = np.sqrt(values.clip(0))[:, None] * vectors.T
        velocity = _rotate(_constant(factor, q, xp), velocity)
    peak = xp.amax(xp.abs(velocity), -1, keepdims=True)
    good = valid[..., None] & xp.isfinite(peak) & xp.isfinite(limit) & (limit >= 0)
    magnitude = _bits(q_s, xp) & (
        0x7FFFFFFF if q.dtype == xp.float32 else 0x7FFFFFFFFFFFFFFF
    )
    flushed = (magnitude != 0) & (v * boost == 0)
    good = good & ~flushed.any(-1, keepdims=True)
    active = good & (peak > 0)
    scale = _stop_gradient(xp.where(active, peak, 1.0), xp)
    unit = xp.where(active, velocity, 0.0) / scale
    norm = scale * xp.sqrt(xp.where(active, (unit * unit).sum(-1, keepdims=True), 1.0))
    rows = velocity_rows(
        xp.where(active, norm, 0.0), 0.0, xp.where(good, limit, 0.0), xp=xp
    )
    return xp.where(
        good[..., None], rows, _constant_rows(good, xp.zeros_like(peak), xp)
    )
