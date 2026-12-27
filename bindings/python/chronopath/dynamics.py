"""NumPy FP64 rigid-body inverse dynamics and path torque bounds in SI units."""

from fractions import Fraction
from typing import NamedTuple

import numpy as np
from numpy import cross

from . import Problem
from .robot import _array


def _rotate(R, v):
    return (R @ np.asarray(v)[..., None])[..., 0]


def _rotation(axis, angle):
    x, y, z = axis
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    t = angle[..., None, None]
    return np.eye(3) + np.sin(t) * K + 2 * np.sin(t / 2) ** 2 * (K @ K)


def _states(robot, *args):
    arrays = tuple(np.asarray(v, dtype=np.float64) for v in args)
    shape = arrays[0].shape
    if (
        not robot.dof
        or shape[-1:] != (robot.dof,)
        or any(
            v.shape != shape or not v.size or not np.isfinite(v).all() for v in arrays
        )
    ):
        raise ValueError("expected matching finite (..., dof) states")
    return arrays


def _transport(a, w, alpha, r):
    return a + cross(alpha, r) + cross(w, cross(w, r))


def rnea(robot, q, qd, qdd, *, gravity=None):
    """Return generalized forces for matching (..., dof) states in joint_names order."""
    q, qd, qdd = _states(robot, q, qd, qdd)
    g = robot.gravity if gravity is None else _array(gravity, (3,), "gravity")
    zero = np.zeros(3)
    frames = {robot.links[0].name: (np.eye(3), zero, zero, -g)}
    wrenches = {}
    steps = []
    i = 0
    for joint, link in zip(robot.joints, robot.links[1:]):
        P, w, alpha, a = frames[joint.parent]
        R = P @ joint.rotation
        offset = _rotate(P, joint.translation)
        axis = _rotate(R, joint.axis)
        pivot = zero
        if joint.kind == "revolute":
            anchor = offset + _rotate(R, joint.pivot)
            a = _transport(a, w, alpha, anchor)
            R = R @ _rotation(joint.axis, q[..., i])
            pivot = _rotate(R, joint.pivot)
            offset = anchor - pivot
            spin = axis * qd[..., i, None]
            alpha = alpha + axis * qdd[..., i, None] + cross(w, spin)
            w = w + spin
            a = _transport(a, w, alpha, -pivot)
        else:
            if joint.kind == "prismatic":
                offset = offset + axis * q[..., i, None]
                a = a + axis * qdd[..., i, None] + 2 * cross(w, axis * qd[..., i, None])
            a = _transport(a, w, alpha, offset)
        frames[link.name] = R, w, alpha, a
        r = _rotate(R, link.com)
        inertia = R @ link.inertia @ R.swapaxes(-1, -2)
        force = link.mass * _transport(a, w, alpha, r)
        moment = (
            _rotate(inertia, alpha) + cross(w, _rotate(inertia, w)) + cross(r, force)
        )
        wrenches[link.name] = force, moment
        steps.append((joint, i, axis, offset, pivot))
        i += joint.kind != "fixed"
    tau = np.empty_like(q)
    for joint, i, axis, offset, pivot in reversed(steps):
        force, moment = wrenches[joint.child]
        if joint.kind != "fixed":
            effort = (
                force if joint.kind == "prismatic" else moment - cross(pivot, force)
            )
            tau[..., i] = (axis * effort).sum(-1)
        if joint.parent in wrenches:
            f, m = wrenches[joint.parent]
            wrenches[joint.parent] = f + force, m + moment + cross(offset, force)
    if not np.isfinite(tau).all():
        raise ValueError("nonfinite inverse dynamics")
    return tau


def torque_coefficients(robot, q, q_s, q_ss, *, gravity=None):
    """Return frictionless a,b,c for a*u + b*x + c, x = speed squared."""
    q, q_s, q_ss = _states(robot, q, q_s, q_ss)
    zero = np.zeros_like(q)
    c = rnea(robot, q, zero, zero, gravity=gravity)
    a = rnea(robot, q, zero, q_s, gravity=(0, 0, 0))
    b = rnea(robot, q, q_s, q_ss, gravity=(0, 0, 0))
    return a, b, c


def _limits(shape, lower, upper):
    lo, hi = (
        np.broadcast_to(np.asarray(v, dtype=float), shape) for v in (lower, upper)
    )
    if not (lo <= hi).all() or np.isposinf(lo).any() or np.isneginf(hi).any():
        raise ValueError("invalid torque interval")
    return lo, hi


def _friction(direction, coulomb, reversal, viscous):
    if np.any(np.asarray(viscous) != 0):
        raise ValueError("viscous friction is nonlinear in squared speed")
    fc = np.broadcast_to(np.asarray(coulomb, dtype=float), direction.shape)
    if not np.isfinite(fc).all() or (fc < 0).any():
        raise ValueError("expected finite nonnegative Coulomb coefficients")
    if reversal not in ("zero", "tighten", "error"):
        raise ValueError("unknown reversal policy")
    radius = np.where(direction == 0, fc, 0.0)
    if reversal == "error" and radius.any():
        raise ValueError("undefined friction at reversal")
    return fc * np.sign(direction), radius if reversal == "tighten" else 0.0


def _stop_mask(stops, count):
    if stops is None:
        mask = np.zeros(count, dtype=bool)
        mask[[0, -1]] = True
        return mask
    mask = np.asarray(stops)
    if mask.dtype != np.bool_ or mask.shape != (count,):
        raise ValueError("expected a boolean stop mask with one entry per node")
    return mask


def torque_rows(
    robot,
    q,
    q_s,
    q_ss,
    tau_min,
    tau_max,
    *,
    gravity=None,
    coulomb=0.0,
    reversal="tighten",
    viscous=0.0,
    stops=None,
):
    """Return (..., dof, 4) rows [a,b,lo,hi] for forward motion.

    At zero tangent, tighten reserves both friction signs, zero omits friction,
    and error rejects ambiguous nonzero friction. A boolean stops mask along
    the node axis defaults to the first and last nodes for sampled paths.
    At stops, tighten covers both signs and zero includes both static zero
    friction and the adjacent motion limit. Error uses the motion tangent.
    Pass an all-false mask for motion limits alone.
    """
    a, b, c = torque_coefficients(robot, q, q_s, q_ss, gravity=gravity)
    lo, hi = _limits(c.shape, tau_min, tau_max)
    bias, radius = _friction(np.asarray(q_s, dtype=float), coulomb, reversal, viscous)
    if c.ndim == 1 and stops is not None:
        raise ValueError("stops requires a node axis")
    if c.ndim >= 2:
        mask = _stop_mask(stops, c.shape[-2])[:, None]
        if reversal == "tighten":
            radius = np.where(mask, np.maximum(abs(bias), radius), radius)
            bias = np.where(mask, 0.0, bias)
    with np.errstate(over="raise"):
        lower, upper = lo - (c + bias) + radius, hi - (c + bias) - radius
        if c.ndim >= 2 and reversal == "zero":
            lower = np.where(mask, np.maximum(lower, lo - c), lower)
            upper = np.where(mask, np.minimum(upper, hi - c), upper)
        lower, upper = _limits(c.shape, lower, upper)
    return np.stack((a, b, lower, upper), -1)


class TorqueReplay(NamedTuple):
    torques: np.ndarray
    peak_ratios: np.ndarray
    feasible: bool


def verify_torques(
    robot,
    q,
    q_dot,
    q_ddot,
    tau_min,
    tau_max,
    *,
    gravity=None,
    coulomb=0.0,
    reversal="tighten",
    viscous=0.0,
    direction=None,
):
    """Sampled interval check. Ratios use directional limits, or normalized
    distance from center for bounded intervals excluding zero. A one-sided
    minimum magnitude uses required divided by delivered magnitude.
    Tightening uses the worst sign at rest. Torques are nominal. Supply
    sampled path tangents as direction for one-sided motion at stops.
    """
    tau = rnea(robot, q, q_dot, q_ddot, gravity=gravity)
    if tau.ndim != 2:
        raise ValueError("expected (samples,dof)")
    lo, hi = _limits(tau.shape, tau_min, tau_max)
    velocity = np.asarray(q_dot, dtype=float)
    if direction is None:
        direction = velocity
    else:
        direction = _array(direction, tau.shape, "motion direction")
        if np.any((velocity != 0) & (np.sign(direction) != np.sign(velocity))):
            raise ValueError("motion direction must agree with nonzero velocity")
    bias, radius = _friction(direction, coulomb, reversal, viscous)
    with np.errstate(over="raise"):
        tau += bias
        low, high = tau - radius, tau + radius
    feasible = bool(((low >= lo) & (high <= hi)).all())
    center = np.zeros_like(tau)
    outside = (lo > 0) | (hi < 0)
    bounded = outside & np.isfinite(lo) & np.isfinite(hi)
    center[bounded] = lo[bounded] / 2 + hi[bounded] / 2

    def ratio(delta, limit):
        result = np.full_like(delta, np.inf)
        np.divide(np.maximum(delta, 0), limit, out=result, where=limit > 0)
        return np.where(delta <= 0, 0.0, result)

    ratios = np.maximum(
        ratio(center - low, center - lo), ratio(high - center, hi - center)
    )
    minimum = outside & ~bounded
    required = np.where(lo > 0, lo, -hi)
    delivered = np.where(lo > 0, low, -high)
    ratios[minimum] = ratio(required[minimum], delivered[minimum])
    return TorqueReplay(tau, ratios.max(0), feasible)


def _finite_sides(spans, topology, params, stops, caps=None):
    """Enclose missing sides using nonnegative x and endpoint reachability."""
    initial = {} if caps is None else caps
    caps = [0 if stop else initial.get(i) for i, stop in enumerate(stops)]
    linear = []
    for (i, right), (a, b, lo, hi) in zip(topology, params):
        slope = Fraction(a) / Fraction(spans[i])
        left = -slope + (0 if right else Fraction(b))
        right_coeff = slope + (Fraction(b) if right else 0)
        linear.append((i, left, right_coeff, lo, hi))
    for reverse in (False, True):
        for i, left, r, lo, hi in reversed(linear) if reverse else linear:
            target, source = (i, i + 1) if reverse else (i + 1, i)
            a, b = (left, r) if reverse else (r, left)
            if a < 0:
                a, b, hi = -a, -b, -lo
            if not a or not np.isfinite(hi) or (b < 0 and caps[source] is None):
                continue
            cap = (Fraction(hi) - (b * caps[source] if b < 0 else 0)) / a
            if cap < 0:
                raise ValueError("infeasible torque rows")
            if caps[target] is None or cap < caps[target]:
                caps[target] = cap
    for row, (i, left, r, lo, hi) in zip(params, linear):
        for side, sign in ((2, -1), (3, 1)):
            if np.isfinite(row[side]):
                continue
            bound = Fraction(0)
            for coeff, cap in zip((sign * left, sign * r), caps[i : i + 2]):
                if coeff > 0:
                    if cap is None:
                        raise ValueError(
                            "cannot enclose one-sided row without additional speed or torque bounds"
                        )
                    bound += coeff * cap
            if (side == 3 and bound < Fraction(lo)) or (
                side == 2 and -bound > Fraction(hi)
            ):
                raise ValueError("infeasible torque rows")
            try:
                redundant = float(bound + max(1, bound))
            except OverflowError as exc:
                raise ValueError("one-sided bound exceeds FP64 range") from exc
            if not np.isfinite(redundant):
                raise ValueError("one-sided bound exceeds FP64 range")
            row[side] = sign * redundant


def torque_problem(nodes, rows, *, stops=None, **options):
    """Pack both stage endpoints for a rest-to-rest CPU or CUDA FP64 solve.

    Pass the same stop mask to torque_rows for static friction at extra stops.
    One-sided rows require a finite implied opposite bound from the grid.
    The redundant side preserves feasibility and contributes to the barrier.
    """
    nodes = np.asarray(nodes, dtype=float)
    rows = np.asarray(rows, dtype=float)
    if (
        nodes.ndim != 1
        or len(nodes) < 3
        or rows.ndim != 3
        or rows.shape[0] != len(nodes)
        or not rows.shape[1]
        or rows.shape[2] != 4
        or not np.isfinite(rows[..., :2]).all()
    ):
        raise ValueError("expected (nodes,dof,4) torque rows")
    with np.errstate(over="ignore", invalid="ignore"):
        spans = 2.0 * np.diff(nodes)
    if not np.isfinite(spans).all():
        raise ValueError("expected finite doubled grid spans")
    _limits(rows.shape[:-1], rows[..., 2], rows[..., 3])
    stops = _stop_mask(stops, len(nodes))
    if not (stops[0] and stops[-1]) or (stops[:-1] & stops[1:]).any():
        raise ValueError("expected nonadjacent stops including both endpoints")
    if options.get("backend", "cpu") not in ("cpu", "cuda"):
        raise ValueError("expected FP64 CPU or CUDA")
    topology = []
    params = []
    for stage in range(len(nodes) - 1):
        for right in (False, True):
            for row in rows[stage + right]:
                if np.isfinite(row[2:]).any():
                    topology.append((stage, right))
                    params.append(row)
    spec = Problem(
        tuple(nodes),
        tuple("stop" if stop else "free" for stop in stops),
        tuple(topology),
        **options,
    )
    params = np.array(params, dtype=float).reshape(-1, 4)
    if not np.isfinite(params).all():
        _finite_sides(spans, topology, params, stops)
    return spec, params.ravel()


def tensor_problem(nodes, torque, *frames, **options):
    """Pack rest-to-rest tensor torque and frame rows at both stage endpoints."""
    from .constraints import _constant_rows, compile_constraints
    from .nurbs import _compatible

    if any(r.ndim < 3 or r.shape[-1] != 4 for r in (torque, *frames)):
        raise ValueError("expected (..., nodes, constraints, 4) rows")
    xp = _compatible(torque, *frames)
    packed = torque
    if frames:
        speed = xp.concatenate(frames, -2)

        def stopped(rows):
            a, b, lo, hi = (rows[..., i] for i in range(4))
            valid = (a == 0) & xp.isfinite(b) & (lo <= 0) & (hi >= 0)
            return _constant_rows(valid, xp.zeros_like(a), xp)

        speed = xp.concatenate(
            (
                stopped(speed[..., :1, :, :]),
                speed[..., 1:-1, :, :],
                stopped(speed[..., -1:, :, :]),
            ),
            -3,
        )
        packed = xp.concatenate((torque, speed), -2)
    a, b, lo, hi = (packed[..., i] for i in range(4))
    return compile_constraints(
        nodes, linear=(a, b, 0.0, lo, hi), start="stop", end="stop", xp=xp, **options
    )
