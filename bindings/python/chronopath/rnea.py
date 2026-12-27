"""World-coordinate tensor dynamics. Warm static geometry before CUDA capture."""

from decimal import Decimal, localcontext
from fractions import Fraction
from functools import lru_cache
from math import hypot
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
            K = _skew(joint.axis)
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
    lo, hi, fc = (_limit(x, q, xp) for x in (tau_min, tau_max, coulomb))
    good = (
        valid[..., None]
        & xp.isfinite(lo)
        & xp.isfinite(hi)
        & xp.isfinite(fc)
        & (fc >= 0)
        & (lo <= hi)
    )
    stop = xp.zeros_like(v, dtype=xp.bool)
    if q.ndim >= 2:
        if stops is None:
            indices = xp.arange(
                q.shape[-2], **({"device": q.device} if xp.__name__ == "torch" else {})
            )
            stops = (indices == 0) | (indices == q.shape[-2] - 1)
        if stops.shape != (q.shape[-2],) or stops.dtype != xp.bool:
            raise ValueError("expected one boolean stop per node")
        if xp.__name__ == "torch" and stops.device != q.device:
            raise ValueError("expected stops on the same device")
        stop = stops[:, None]
    elif stops is not None:
        raise ValueError("stops requires a node axis")

    def intervals(q, v, h, lo, hi, fc):
        a, b, c = _coefficients(robot, q, v, h, xp)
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
        return xp.stack((a, b, lower, upper), -1)

    args = q, v, h, lo, hi, fc
    probe = intervals(*(_stop_gradient(x, xp) for x in args))
    good = (good & xp.isfinite(probe).all(-1)).all(-1, keepdims=True)
    rows = intervals(*(xp.where(good, x, 0.0) for x in args))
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


def _metric_factor(S, n, dtype):
    matrix = np.asarray(S, dtype=float)
    if (
        matrix.shape != (n, n)
        or not np.isfinite(matrix).all()
        or not np.array_equal(matrix, matrix.T)
    ):
        raise ValueError("expected a symmetric frame metric")
    a = [[Fraction(x) for x in row] for row in matrix]
    remaining = list(range(n))
    rows = np.zeros((n, n))
    scales = np.zeros(n)
    rounding = np.zeros((n, n))
    info = np.finfo(dtype)

    def checked(value):
        x = float(value)
        if value and not info.tiny <= abs(x) <= info.max:
            raise ValueError("frame metric factor outside working precision")
        return x

    for r in range(n):
        k = max(remaining, key=lambda i: a[i][i])
        d = a[k][k]
        if any(a[i][i] < 0 for i in remaining) or (
            not d and any(a[i][j] for i in remaining for j in remaining)
        ):
            raise ValueError("expected a positive semidefinite frame metric")
        if not d:
            break
        with localcontext() as context:
            context.prec = 90
            scales[r] = checked((Decimal(d.numerator) / Decimal(d.denominator)).sqrt())
        for i in remaining:
            value = a[k][i] / d
            rows[r, i] = checked(value)
            rounding[r, i] = abs(value - Fraction(float(dtype(rows[r, i]))))
        remaining.remove(k)
        for i in remaining:
            for j in remaining:
                a[i][j] -= a[i][k] * a[j][k] / d
    return rows, scales, rounding


def _chain(robot, frame):
    chain = []
    i = robot.dof
    for joint in reversed(robot.joints):
        i -= joint.kind != "fixed"
        if joint.child == frame:
            chain.append((joint, i))
            frame = joint.parent
    if frame != robot.links[0].name:
        raise ValueError("unknown link frame")
    return tuple(reversed(chain))


def _skew(axis):
    x, y, z = axis
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def _body_twist(chain, q, v, point, world, xp):
    def const(x):
        return _constant(x, q, xp)

    def cross(a, b):
        return _cross(xp, a, b)

    def peak(x):
        return xp.amax(xp.abs(x), -1, keepdims=True)

    R = const(np.eye(3))
    w = u = v[..., :1] * const(np.zeros(3))
    angular_scale = linear_scale = w[..., :1]
    for joint, i in chain:
        fixed = const(joint.rotation)
        u = _rotate(fixed.T, u + cross(w, const(joint.translation)))
        linear_scale = linear_scale + angular_scale * hypot(*joint.translation)
        w = _rotate(fixed.T, w)
        if world:
            R = _compose(R, fixed)
        if joint.kind == "fixed":
            continue
        speed = v[..., i, None]
        axis = const(joint.axis)
        if joint.kind == "prismatic":
            shift = q[..., i, None]
            u = u + cross(w, axis * shift) + axis * speed
            linear_scale = linear_scale + angular_scale * xp.abs(shift) + xp.abs(speed)
            continue
        pivot = const(joint.pivot)
        K = _skew(joint.axis)
        theta = q[..., i, None, None]
        delta = xp.sin(theta) * const(K) + 2 * xp.sin(theta / 2) ** 2 * const(K @ K)
        if world:
            R = R + _compose(R, delta)
        u = u + cross(w, pivot)
        du = _rotate(delta.swapaxes(-1, -2), u)
        w = w + _rotate(delta.swapaxes(-1, -2), w) + axis * speed
        last = joint is chain[-1][0]
        arm = point - joint.pivot if last else -np.asarray(joint.pivot)
        linear_scale = (
            linear_scale
            + angular_scale * (hypot(*joint.pivot) + hypot(*arm))
            + xp.abs(speed) * hypot(*np.cross(joint.axis, arm))
        )
        angular_scale = angular_scale + xp.abs(speed)
        base = u + cross(w, const(arm))
        if last:
            parallel, ratio = _parallel_balance(chain, point)
            if parallel:
                previous = v[..., chain[0][1], None]
                angular_scale = xp.where(previous == -speed, 0.0, angular_scale)
            if ratio is not None:
                balanced = (previous * ratio == -speed) & (peak(base) == 0)
                rotation_size = xp.amax(xp.abs(delta), (-2, -1))[..., None]
                linear_scale = xp.where(
                    balanced, linear_scale * rotation_size, linear_scale
                )
        u = base + du
    if not chain or chain[-1][0].kind != "revolute":
        u = u + cross(w, const(point))
        linear_scale = linear_scale + angular_scale * hypot(*point)
    if world:
        u, w = _rotate(R, u), _rotate(R, w)
    return u, w, linear_scale, angular_scale


def _parallel_balance(chain, point):
    if len(chain) != 2:
        return False, None
    first, second = (joint for joint, _ in chain)
    if (
        first.kind != "revolute"
        or second.kind != "revolute"
        or not np.array_equal(second.rotation, np.eye(3))
        or not np.array_equal(first.axis, second.axis)
        or np.count_nonzero(second.axis) != 1
    ):
        return False, None
    ratios = set()
    for axis, t, a, b, p in zip(
        second.axis, second.translation, first.pivot, second.pivot, point
    ):
        if axis:
            continue
        lever = Fraction(p) - Fraction(b)
        total = Fraction(t) - Fraction(a) + Fraction(p)
        if lever:
            ratios.add(total / lever)
        elif total:
            return True, None
    if len(ratios) != 1:
        return True, None
    ratio = ratios.pop()
    if (
        abs(ratio.numerator).bit_count() == ratio.denominator.bit_count() == 1
        and max(abs(ratio.numerator), ratio.denominator) <= 2**126
    ):
        return True, float(ratio)
    return True, None


def frame_velocity_rows(
    robot, q, q_s, frame, v_max, *, p_local=None, kind="linear", S=None
):
    """Return (..., 1, 4) speed rows. Limits broadcast to (..., 1).

    Static S acts in world axes on linear, angular or stacked spatial velocity.
    p_local is a static point in the named link. Invalid samples are infeasible.
    """
    xp, valid, (q, v) = _states(robot, q, q_s)
    chain = _chain(robot, frame)
    point = np.zeros(3) if p_local is None else np.asarray(p_local, dtype=float)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError("expected a finite local 3-vector")
    if kind not in ("linear", "angular", "spatial"):
        raise ValueError("expected linear, angular or spatial")
    limit = _limit(v_max, v[..., :1], xp)
    power = 60 if q.dtype == xp.float32 else 508
    peak_input = xp.maximum(xp.amax(xp.abs(v), -1, keepdims=True), xp.abs(limit))
    one = xp.ones_like(peak_input)
    boost = xp.where(peak_input < 2.0**-power, one * 2.0**power, one)
    u, w, lu, lw = _body_twist(chain, q, v * boost, point, S is not None, xp)
    if kind == "spatial":
        velocity, size = xp.concatenate((u, w), -1), xp.maximum(lu, lw)
    elif kind == "angular":
        velocity, size = w, lw
    else:
        velocity, size = u, lu
    limit = limit * boost
    dtype = np.float32 if q.dtype == xp.float32 else np.float64
    eps = np.finfo(dtype).eps.item()
    peak = xp.amax(xp.abs(velocity), -1, keepdims=True)
    resolved = (size == 0) | (peak > size * (8 * len(chain) * eps))
    if S is not None:
        rows, scales, rounding = _metric_factor(S, velocity.shape[-1], dtype)
        factor = _constant(rows, q, xp)
        weights = _constant(scales, q, xp)
        terms = factor * velocity[..., None, :]
        projection = terms.sum(-1)
        quantization = _rotate(_constant(rounding, q, xp), xp.abs(velocity))
        velocity = weights * projection
        peak = xp.amax(xp.abs(velocity), -1, keepdims=True)
        exact_pair = (
            (q == 0).all(-1, keepdims=True)
            & ((terms != 0).sum(-1) == 2)
            & (projection == 0)
            & ((terms == 0) | (xp.abs(factor) == 1)).all(-1)
        )
        error = xp.where(exact_pair, quantization, 8 * eps * xp.abs(terms).sum(-1))
        bound = xp.amax(error * weights, -1, keepdims=True)
        resolved = resolved & ((bound == 0) | (peak > bound))
        resolved = resolved & ~((projection != 0) & (velocity == 0)).any(
            -1, keepdims=True
        )
    good = (
        valid[..., None]
        & resolved
        & xp.isfinite(peak)
        & xp.isfinite(limit)
        & (limit >= 0)
    )
    magnitude = _bits(q_s, xp) & (
        0x7FFFFFFF if q.dtype == xp.float32 else 0x7FFFFFFFFFFFFFFF
    )
    angle_bits = _bits(q, xp) & (
        0x7FFFFFFF if q.dtype == xp.float32 else 0x7FFFFFFFFFFFFFFF
    )
    flushed = ((magnitude != 0) & (v * boost == 0)) | ((angle_bits != 0) & (q == 0))
    good = good & ~flushed.any(-1, keepdims=True)
    active = good & (peak > 0)
    rescale = (peak < 2.0**-power) | (peak > 2.0**power)
    scale = _stop_gradient(xp.where(active & rescale, peak, 1.0), xp)
    unit = xp.where(active, velocity, 0.0) / scale
    norm = scale * xp.sqrt(xp.where(active, (unit * unit).sum(-1, keepdims=True), 1.0))
    rows = velocity_rows(
        xp.where(active, norm, 0.0), 0.0, xp.where(good, limit, 0.0), xp=xp
    )
    return xp.where(
        good[..., None], rows, _constant_rows(good, xp.zeros_like(peak), xp)
    )
