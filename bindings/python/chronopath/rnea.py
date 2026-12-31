"""World-coordinate tensor dynamics. Warm static geometry before CUDA capture."""

from collections.abc import Sequence
from decimal import Decimal, localcontext
from fractions import Fraction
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

    with torch.inference_mode(False), torch.no_grad():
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
    """Finite torque intervals with endpoint and reversal semantics."""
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


def _configuration(robot, q):
    xp = _compatible(q)
    if q.dtype not in (xp.float32, xp.float64):
        raise TypeError("expected float32 or float64 configurations")
    if not robot.dof or q.shape[-1:] != (robot.dof,):
        raise ValueError("expected (..., dof) configurations")
    valid = xp.isfinite(q).all(-1)
    return xp, valid, xp.where(valid[..., None], q, 0.0)


def forward_kinematics(robot, q, frame):
    """Return world rotation and position of a named link origin."""
    xp, valid, q = _configuration(robot, q)
    poses, _, _ = _kinematics(robot, q, xp)
    if frame not in poses:
        raise ValueError("unknown link frame")
    rotation, position = poses[frame]
    return (
        xp.where(valid[..., None, None], rotation, float("nan")),
        xp.where(valid[..., None], position, float("nan")),
    )


def _local_point(p_local, q, xp):
    if p_local is None:
        return None
    raw = np.asarray(p_local)
    if raw.dtype.kind not in "iuf":
        raise TypeError("expected real integer or floating-point local coordinates")
    point = np.asarray(raw, dtype=np.float64)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError("expected a finite local 3-vector")
    return _constant(point, q, xp)


def _point_jacobian(frame, point, poses, steps, zero, n, xp):
    arm = zero
    if point is not None:
        arm = arm + _rotate(poses[frame][0], point)
    linear, angular = [zero] * n, [zero] * n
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
    xp, valid, q = _configuration(robot, q)
    poses, steps, zero = _kinematics(robot, q, xp)
    if frame not in poses:
        raise ValueError("unknown link frame")
    point = _local_point(p_local, q, xp)
    J = _point_jacobian(frame, point, poses, steps, zero, q.shape[-1], xp)
    return xp.where(valid[..., None, None], J, float("nan"))


jacobian = frame_jacobian


def kinematics_and_jacobian(robot, q, frames=None, *, p_local=None):
    """Return ((R, t), J) in world coordinates from one outward traversal.

    For float32/64 NumPy, Torch or JAX q of shape (*B, n) and a link name,
    the trailing shapes are (3, 3), (3,) and (6, n) (linear then angular).
    A nonempty sequence adds a frame axis after *B in order, including
    duplicates. None selects all model links, root first. The finite local
    3-vector shifts only J. Poses stay at link origins. Nonfinite lanes
    return NaNs. Keep robot, frames and p_local static under JIT.
    """
    xp, valid, q = _configuration(robot, q)
    single = isinstance(frames, str)
    if single:
        names = (frames,)
    elif frames is None:
        names = tuple(link.name for link in robot.links)
    elif isinstance(frames, Sequence) and not isinstance(frames, bytes):
        names = tuple(frames)
    else:
        raise TypeError("expected a link name or sequence of names")
    if not names or not all(isinstance(name, str) for name in names):
        raise ValueError("expected a nonempty sequence of link names")
    point = _local_point(p_local, q, xp)
    poses, steps, zero = _kinematics(robot, q, xp)
    if any(name not in poses for name in names):
        raise ValueError("unknown link frame")
    jacobians = [
        _point_jacobian(name, point, poses, steps, zero, q.shape[-1], xp)
        for name in names
    ]
    if single:
        R, t = poses[names[0]]
        J = jacobians[0]
    else:
        shape = q.shape[:-1] + (3, 3)
        R = xp.stack([xp.broadcast_to(poses[name][0], shape) for name in names], -3)
        t = xp.stack([poses[name][1] for name in names], -2)
        J = xp.stack(jacobians, -3)
        valid = valid[..., None]
    mask = valid[..., None, None]
    return (
        xp.where(mask, R, float("nan")),
        xp.where(valid[..., None], t, float("nan")),
    ), xp.where(mask, J, float("nan"))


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
    return tuple(
        (joint, i)
        for joint, i in reversed(chain)
        if joint.kind != "fixed"
        or np.any(joint.translation)
        or not np.array_equal(joint.rotation, np.eye(3))
    )


def _skew(axis):
    x, y, z = axis
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def _error_product(xp, a, b):
    product = a * b
    lost = (a != 0) & (b != 0) & (product == 0)
    return xp.where(lost, float("inf"), product)


def _error_map(xp, matrix, error):
    return _error_product(xp, xp.abs(matrix), error[..., None, :]).sum(-1)


def _body_twist(chain, q, v, point, world, xp, eps=None):
    def const(x):
        return _constant(x, q, xp)

    dtype = np.float32 if q.dtype == xp.float32 else np.float64

    def add(left, right, *, product=False):
        a, ea, la = left
        b, eb, lb = right
        total = a + b
        if eps is None:
            return total, None, None
        rounding = xp.where(
            (a != 0) & (b != 0) & (a != -b),
            xp.minimum(
                xp.minimum(xp.abs(a), xp.abs(b)),
                _error_product(xp, eps, xp.abs(a) + xp.abs(b)),
            ),
            0.0,
        )
        absorbed = (total == a) | (total == b)
        loss = la + lb + xp.where(absorbed, rounding, 0.0)
        if product:
            largest = xp.maximum(xp.abs(a), xp.abs(b))
            cancelled = xp.abs(total) < 0.5 * largest
            loss = loss + xp.where(cancelled & (eb > 0), 0.5 * eps * largest, 0.0)
        return total, ea + eb + rounding, loss

    def transform(matrix, pair, exact_coefficients=True):
        x, error, loss = pair
        if np.array_equal(matrix, np.eye(3)) and exact_coefficients:
            return pair
        m = const(matrix)
        terms = m * x[..., None, :]
        if eps is None:
            return terms.sum(-1), None, None
        magnitude = xp.abs(terms).sum(-1)
        single = (terms != 0).sum(-1) <= 1
        rounded = matrix.astype(dtype).astype(float)
        powers = np.frexp(np.abs(rounded))[0] == 0.5
        exact = single & (
            (terms == 0)
            | ((const(powers) != 0) & (xp.abs(terms) >= float(np.finfo(dtype).tiny)))
            | (xp.abs(x[..., None, :]) == 1)
        ).all(-1)
        rounding = _error_product(xp, 6 * eps, magnitude)
        if exact_coefficients:
            rounding = xp.where(exact, 0.0, rounding)
            if not np.array_equal(rounded, matrix):
                rounding = rounding + _error_map(
                    xp, const(matrix - rounded), xp.abs(x) + error
                )
        lost = ((const(matrix != 0) != 0) & (x[..., None, :] != 0) & (terms == 0)).any(
            -1
        )
        bound = _error_map(xp, m, error) + rounding
        value = terms.sum(-1)
        loss = _error_map(xp, m, loss)
        return value, xp.where(lost, float("inf"), bound), loss

    def translate(linear, angular, offset, exact=True):
        if exact and not np.any(offset):
            return linear
        return add(linear, transform(-_skew(offset), angular, exact), product=True)

    def rotate(delta, magnitude, pair, *, increment=False):
        x, error, loss = pair
        dx = _rotate(delta, x)
        if eps is None:
            return (dx if increment else x + dx), None, None
        size = _error_map(xp, magnitude, xp.abs(x))
        rounding = _error_product(xp, 12 * eps, size)
        if increment:
            return (
                dx,
                _error_map(xp, magnitude, error) + rounding,
                _error_map(xp, magnitude, loss),
            )
        rotation = const(np.eye(3)) + delta
        propagated = _error_map(xp, rotation, error)
        return add(
            (x, propagated, _error_map(xp, rotation, loss)),
            (dx, rounding, xp.zeros_like(dx)),
        )

    zero = v[..., :1] * const(np.zeros(3))
    w = u = (zero, zero, zero) if eps is not None else (zero, None, None)
    R = const(np.eye(3))
    rotation_error = xp.zeros_like(R)
    rotation_norm_error = zero[..., :1, None]
    for joint, i in chain:
        fixed = np.asarray(joint.rotation)
        u = transform(fixed.T, translate(u, w, joint.translation))
        w = transform(fixed.T, w)
        if world and not np.array_equal(fixed, np.eye(3)):
            if eps is not None:
                rotation_norm_error = rotation_norm_error + 6 * eps
                rotation_error = _compose(
                    rotation_error + 6 * eps * xp.abs(R), const(np.abs(fixed))
                )
            R = _compose(R, const(fixed))
        if joint.kind == "fixed":
            continue
        speed = v[..., i, None]
        axis = np.asarray(joint.axis)
        rate = transform(
            axis[:, None], (speed, xp.zeros_like(speed), xp.zeros_like(speed))
        )
        if joint.kind == "prismatic":
            shift = q[..., i, None]
            x, error, loss = transform(-_skew(axis), w)
            displacement = x * shift
            if eps is None:
                u = add(add(u, (displacement, None, None)), rate)
                continue
            lost = (x != 0) & (shift != 0) & (displacement == 0)
            bound = _error_product(xp, xp.abs(shift), error) + _error_product(
                xp, eps, xp.abs(displacement)
            )
            shifted = (
                displacement,
                xp.where(lost, float("inf"), bound),
                _error_product(xp, xp.abs(shift), loss),
            )
            u = add(add(u, shifted, product=True), rate)
            continue
        K = _skew(axis)
        theta = q[..., i, None, None]
        skew = xp.sin(theta) * const(K)
        symmetric = 2 * xp.sin(theta / 2) ** 2 * const(K @ K)
        delta = skew + symmetric
        magnitude = xp.abs(skew) + xp.abs(symmetric)
        if world:
            if eps is not None:
                size = _compose(xp.abs(R), magnitude)
                extent = xp.amax(magnitude.sum(-1), -1, keepdims=True)[..., None]
                rotation_norm_error = rotation_norm_error + xp.where(
                    extent > 0, (1 + 16 * extent) * eps, 0.0
                )
                rotation_error = (
                    _compose(rotation_error, xp.abs(const(np.eye(3)) + delta))
                    + xp.where(size > 0, eps * xp.abs(R), 0.0)
                    + 16 * eps * size
                )
            R = R + _compose(R, delta)
        u = translate(u, w, joint.pivot)
        inverse = delta.swapaxes(-1, -2), magnitude.swapaxes(-1, -2)
        w = add(rotate(*inverse, w), rate)
        if joint is not chain[-1][0]:
            u = translate(rotate(*inverse, u), w, -joint.pivot)
            continue
        du = rotate(*inverse, u, increment=True)
        base = translate(u, w, point - joint.pivot, not np.any(joint.pivot))
        ratio = _parallel_balance(chain, point)
        if eps is not None and ratio is not None:
            previous = v[..., chain[0][1], None]
            balanced = (
                (previous * ratio == -speed)
                & ((previous == 0) | (speed != 0))
                & (base[0] == 0).all(-1, keepdims=True)
            )
            base = (
                base[0],
                xp.where(balanced, 0.0, base[1]),
                xp.where(balanced, 0.0, base[2]),
            )
        u = add(base, du)
    if not chain or chain[-1][0].kind != "revolute":
        u = translate(u, w, point)
    if world:

        def to_world(pair):
            x, error, loss = pair
            value = _rotate(R, x)
            if eps is None:
                return value, None, None
            propagated = _error_map(xp, R, error)
            rounding = _error_map(
                xp, xp.minimum(rotation_error, rotation_norm_error), xp.abs(x) + error
            )
            active = (rotation_error != 0).any(-1)
            product_error = _error_product(xp, 3 * eps, _error_map(xp, R, xp.abs(x)))
            bound = propagated + rounding + xp.where(active, product_error, 0.0)
            return value, bound, _error_map(xp, R, loss)

        u, w = to_world(u), to_world(w)
    return u, w


def _parallel_balance(chain, point):
    if len(chain) != 2:
        return None
    first, second = (joint for joint, _ in chain)
    if (
        first.kind != "revolute"
        or second.kind != "revolute"
        or not np.array_equal(second.rotation, np.eye(3))
        or not np.array_equal(first.axis, second.axis)
        or np.count_nonzero(second.axis) != 1
    ):
        return None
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
            return None
    if len(ratios) != 1:
        return None
    ratio = ratios.pop()
    if (
        abs(ratio.numerator).bit_count() == ratio.denominator.bit_count() == 1
        and max(abs(ratio.numerator), ratio.denominator) <= 2**126
    ):
        return float(ratio)
    return None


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
    dtype = np.float32 if q.dtype == xp.float32 else np.float64
    eps = np.finfo(dtype).eps.item()

    def twist(angles, rates, precision=None):
        u, w = _body_twist(
            chain, angles, rates * boost, point, S is not None, xp, precision
        )
        if kind == "spatial":
            return tuple(
                xp.concatenate(pair, -1) if pair[0] is not None else None
                for pair in zip(u, w)
            )
        return w if kind == "angular" else u

    velocity, error, loss = twist(_stop_gradient(q, xp), _stop_gradient(v, xp), eps)
    limit = limit * boost
    good = valid[..., None] & xp.isfinite(limit) & (limit >= 0)
    if S is not None:
        rows, scales, rounding = _metric_factor(S, velocity.shape[-1], dtype)
        factor = _constant(rows, q, xp)
        weights = _constant(scales, q, xp)
        terms = factor * velocity[..., None, :]
        lost = (factor != 0) & (velocity[..., None, :] != 0) & (terms == 0)
        good = good & ~lost.any((-2, -1))[..., None]
        projection = terms.sum(-1)
        powers = _constant(np.frexp(np.abs(rows.astype(dtype)))[0] == 0.5, q, xp)
        normal_power = (powers != 0) & (xp.abs(terms) >= float(np.finfo(dtype).tiny))
        representable = (rounding == 0) | (rounding >= np.finfo(dtype).tiny)
        exact = (
            (_constant(representable.all(-1), q, xp) != 0)
            & ((terms == 0) | normal_power).all(-1)
            & (
                ((terms != 0).sum(-1) <= 1)
                | (((terms != 0).sum(-1) == 2) & (projection == 0))
            )
        )
        quantization = _error_map(
            xp, _constant(rounding, q, xp), xp.abs(velocity) + error
        )
        propagated = _error_map(xp, factor, error) + quantization
        projection_error = xp.where(
            exact, 0.0, _error_product(xp, 8 * eps, xp.abs(terms).sum(-1))
        )
        projected = propagated + projection_error
        loss = weights * _error_map(xp, factor, loss)
        velocity = weights * projection
        error = weights * projected
        lost = ((projection != 0) & (velocity == 0)) | ((projected != 0) & (error == 0))
        good = good & ~lost.any(-1, keepdims=True)
    good = good & (xp.isfinite(velocity) & xp.isfinite(error)).all(-1, keepdims=True)
    magnitude = _bits(q_s, xp) & (
        0x7FFFFFFF if q.dtype == xp.float32 else 0x7FFFFFFFFFFFFFFF
    )
    angle_bits = _bits(q, xp) & (
        0x7FFFFFFF if q.dtype == xp.float32 else 0x7FFFFFFFFFFFFFFF
    )
    flushed = ((magnitude != 0) & (v * boost == 0)) | ((angle_bits != 0) & (q == 0))
    good = good & ~flushed.any(-1, keepdims=True)

    def magnitude_2(vector):
        peak = xp.amax(xp.abs(vector), -1, keepdims=True)
        active = good & (peak > 0)
        rescale = (peak < 2.0**-power) | (peak > 2.0**power)
        scale = _stop_gradient(xp.where(active & rescale, peak, 1.0), xp)
        unit = xp.where(active, vector, 0.0) / scale
        squared = (unit * unit).sum(-1, keepdims=True)
        return xp.where(active, scale * xp.sqrt(xp.where(active, squared, 1.0)), 0.0)

    q = xp.where(good, q, 0.0)
    v = xp.where(good, v, 0.0)
    velocity = twist(q, v)[0]
    if S is not None:
        velocity = weights * _rotate(factor, velocity)
    norm = magnitude_2(velocity)
    bound = _stop_gradient((magnitude_2(error) + 8 * eps * norm) * (1 + 16 * eps), xp)
    tolerance = 2.0**-11 if dtype == np.float32 else 1e-6
    adjusted = magnitude_2(xp.abs(_stop_gradient(velocity, xp)) + loss)
    loss_bound = _stop_gradient(xp.maximum(adjusted, norm) - norm, xp)
    loss_bound = loss_bound + xp.where(
        loss_bound > eps * norm, _stop_gradient(eps * norm, xp), 0.0
    )
    speed = norm + xp.where(bound <= tolerance * norm, loss_bound, bound)
    good = good & xp.isfinite(speed) & ((limit > 0) | (speed == 0))
    rows = velocity_rows(
        xp.where(good, speed, 0.0), 0.0, xp.where(good, limit, 0.0), xp=xp
    )
    return xp.where(
        good[..., None], rows, _constant_rows(good, xp.zeros_like(speed), xp)
    )
