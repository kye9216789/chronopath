"""Host-side retiming for ordered, already unwrapped joint waypoints.

Positions are radians or metres. Check spline overshoot, collisions and controller
interpolation separately. Verification covers velocity and acceleration before
timestamp rounding. Sampled jerk does not exclude acceleration jumps.
"""

from collections.abc import Buffer, Sequence
from copy import deepcopy
from dataclasses import dataclass
from numbers import Real
from typing import Literal, Protocol, Required, TypedDict, TypeVar, Unpack

import numpy as np
from numpy.typing import ArrayLike

import chronopath as cp
from . import paths, toppra as ta
from ._endpoints import Speed, parse_speed
from ._margin import MarginError, validate_margin

try:
    from numpy.lib.array_utils import byte_bounds
except ImportError:
    from numpy import byte_bounds

__all__ = [
    "DurationLike",
    "JointTrajectoryPointLike",
    "JointTrajectoryLike",
    "JointSamples",
    "RetimeOptions",
    "retime_waypoints",
    "retime_joint_trajectory",
]


class DurationLike(Protocol):
    sec: int
    nanosec: int


class JointTrajectoryPointLike(Protocol):
    positions: Sequence[float]
    velocities: Sequence[float]
    accelerations: Sequence[float]
    time_from_start: DurationLike


class JointTrajectoryLike(Protocol):
    header: object
    joint_names: Sequence[str]
    points: Sequence[JointTrajectoryPointLike]


T = TypeVar("T", bound=JointTrajectoryLike)


class RetimeOptions(TypedDict, total=False):
    velocity_limits: Required[ArrayLike]
    acceleration_limits: Required[ArrayLike]
    jerk_limits: ArrayLike | None
    mu: float | Literal["auto"]
    v_start: Speed
    v_end: Speed
    safety_margin: float
    certify: Literal["sample", "enclose"] | None
    dt: float | None
    times: ArrayLike | None
    bc_type: Literal["natural", "not-a-knot"]


@dataclass(frozen=True)
class JointSamples:
    joint_names: tuple[str, ...] | None
    times: np.ndarray
    sec: np.ndarray
    nanosec: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray
    accelerations: np.ndarray
    duration: float
    status: Literal["Ok", "Stationary"]
    report: cp.InterNodeReport | None
    jerk_diagnostics: dict | None


def _real(value):
    return isinstance(value, Real) and not isinstance(
        value, (bool, np.bool_, np.datetime64, np.timedelta64)
    )


def _array(value, name):
    try:
        raw = np.asarray(value, dtype=None if isinstance(value, np.ndarray) else object)
        if raw.dtype.kind not in "iuf" and (
            raw.dtype.kind != "O" or not all(map(_real, raw.flat))
        ):
            raise ValueError
        result = np.array(raw, dtype=float, copy=True)
        if np.isfinite(result).all():
            return result
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"expected finite real {name}") from exc
    raise ValueError(f"expected finite real {name}")


def _scalar(value, name):
    if not _real(value):
        raise ValueError(f"expected a real scalar for {name}")
    return float(_array(value, name))


def _limits(value, dof, name):
    a = _array(value, name)
    if a.shape in ((), (dof,)):
        caps = np.broadcast_to(a, (dof,))
        a = np.column_stack((-caps, caps))
    if a.shape != (dof, 2) or not np.all((a[:, 0] < 0) & (a[:, 1] > 0)):
        raise ValueError(
            f"{name} requires positive caps or one negative/positive pair per joint"
        )
    return a


def _sequence(value):
    if isinstance(value, np.ndarray):
        return value.ndim > 0
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes))


def _names(value, dof):
    if (
        not _sequence(value)
        or len(value) != dof
        or not all(isinstance(name, str) and name.strip() for name in value)
        or len(set(value)) != dof
    ):
        raise ValueError("expected one distinct nonblank joint name per column")
    return tuple(value)


def _stamps(times):
    sec = np.empty(len(times), dtype=np.int32)
    nanosec = np.empty(len(times), dtype=np.uint32)
    previous = -1
    for i, t in enumerate(times):
        if not np.isfinite(t) or t < 0:
            raise ValueError("expected finite nonnegative times")
        n, d = float(t).as_integer_ratio()
        ns = (2 * n * 10**9 + d) // (2 * d)
        seconds, remainder = divmod(ns, 10**9)
        if seconds >= 2**31:
            raise OverflowError("duration exceeds signed int32 seconds")
        if ns <= previous:
            raise ValueError("timestamps must increase after nanosecond rounding")
        sec[i], nanosec[i] = seconds, remainder
        previous = ns
    return sec, nanosec


def _schedule(knots, dt, times):
    duration = float(knots[-1])
    if times is not None:
        if times[-1] != duration:
            raise ValueError("times must end at the exact duration")
        return times
    if dt is None or duration == 0:
        return np.array(knots, dtype=float, copy=True)
    if 999_999 * dt < duration:
        raise ValueError("dt would exceed the 1,000,000 sample limit")
    count = min(999_999, int(duration / dt) + 1)
    t = np.arange(count, dtype=float) * dt
    return np.append(t[t < duration], duration)


def _path(q, bc_type):
    s = np.linspace(0.0, 1.0, len(q))
    if len(q) == 2:
        path = paths.PiecewisePolynomial(s, np.stack((q[1] - q[0], q[0]))[:, None, :])
    else:
        try:
            path = paths.SplineInterpolator(s, q, bc_type)
        except ImportError as exc:
            raise ImportError(
                "Install SciPy to interpolate three or more waypoints"
            ) from exc
    return path, np.union1d(s, np.linspace(0.0, 1.0, 33))


class _RetimeError(RuntimeError):
    def __init__(self, message, status, diagnostics, report):
        super().__init__(f"{message} (status={status})")
        self.status, self.diagnostics, self.report = status, diagnostics, report


def _speed(endpoint):
    if endpoint.is_point:
        return float(endpoint.lo)
    if np.isinf(endpoint.hi):
        return "free" if endpoint.lo == 0 else (float(endpoint.lo), None)
    return float(endpoint.lo), float(endpoint.hi)


def _solve(path, grid, limits, caps, mu, start, end, margin, certify):
    if caps is None:
        r = cp.retime(
            path,
            limits,
            gridpoints=grid,
            v_start=_speed(start),
            v_end=_speed(end),
            mu=mu,
            safety_margin=margin,
            certify=certify,
            parametrizer="const_accel",
            backend="cpu",
        )
        diagnostics = r.diagnostics
        report = diagnostics.internode
        if (
            r.status != cp.RetimeStatus.Ok
            or r.profile is None
            or r.trajectory is None
            or (mu > 0 and not diagnostics.converged)
        ):
            raise _RetimeError("retiming failed", r.status, diagnostics, report)
        curve, duration = r.trajectory, r.profile.T
    else:
        r = cp.retime_jerk(
            path,
            cp.JerkConstraint(*caps),
            gridpoints=grid,
            boundary=(float(start.lo), 0.0, float(end.lo), 0.0),
            model="A",
            mu=mu,
            backward=False,
        )
        diagnostics = dict(
            r.diagnostics,
            effective_limits=dict(
                zip(("velocity", "acceleration", "jerk"), caps, strict=True)
            ),
        )
        if not r.feasible or (mu == "auto" and not diagnostics.get("converged")):
            raise _RetimeError("jerk retiming failed", r.status, diagnostics, None)
        speeds = np.sqrt(r.x)
        ends = np.cumsum(np.diff(grid) / ((speeds[:-1] + speeds[1:]) * 0.5))
        duration = float(ends[-1])
        if not (
            np.isfinite(r.duration)
            and r.duration > 0
            and np.isfinite(duration)
            and duration > 0
            and abs(r.duration - duration)
            <= 8 * len(grid) * np.finfo(float).eps * duration
        ):
            raise _RetimeError("invalid jerk duration", r.status, diagnostics, None)
        try:
            curve = ta.ParametrizeConstAccel(
                path, grid, speeds, packed=np.r_[r.x, r.u, duration]
            )
        except ValueError as exc:
            raise _RetimeError(
                "invalid jerk profile", r.status, diagnostics, None
            ) from exc
        report = None
        if certify is not None:
            try:
                report = cp.verify_between_nodes(path, curve, limits, method=certify)
            except (ValueError, RuntimeError, ArithmeticError) as exc:
                raise _RetimeError(
                    f"verification failed: {exc}", r.status, diagnostics, None
                ) from exc
    if not (
        np.isfinite(duration)
        and duration > 0
        and np.isfinite(curve.duration)
        and curve.duration > 0
    ):
        raise _RetimeError("invalid duration", r.status, diagnostics, report)
    allowed = ("proven", "sampled") if certify == "sample" else ("proven",)
    if certify is not None and (report is None or report.verdict not in allowed):
        raise _RetimeError("verification failed", r.status, diagnostics, report)
    return curve, r.status, diagnostics, report


def retime_waypoints(
    positions: ArrayLike,
    *,
    joint_names: Sequence[str] | None = None,
    velocity_limits: ArrayLike,
    acceleration_limits: ArrayLike,
    jerk_limits: ArrayLike | None = None,
    mu: float | Literal["auto"] = 0.0,
    v_start: Speed = 0.0,
    v_end: Speed = 0.0,
    safety_margin: float = 0.0,
    certify: Literal["sample", "enclose"] | None = None,
    dt: float | None = None,
    times: ArrayLike | None = None,
    bc_type: Literal["natural", "not-a-knot"] = "not-a-knot",
) -> JointSamples:
    """Sample solver knots, explicit times or up to 1,000,000 points spaced by dt.

    Endpoint speeds are ds/dt on the uniform [0, 1] waypoint parameter. Jerk
    retiming uses the smaller directional cap per joint and reports these
    effective limits after applying the margin to velocity and acceleration.
    """
    q = _array(positions, "positions")
    if q.ndim != 2 or not q.size:
        raise ValueError("expected a nonempty (N, D) waypoint matrix")
    dof = q.shape[1]
    names = None if joint_names is None else _names(joint_names, dof)
    v = _limits(velocity_limits, dof, "velocity_limits")
    a = _limits(acceleration_limits, dof, "acceleration_limits")
    start, end = parse_speed(v_start), parse_speed(v_end)
    margin = validate_margin(safety_margin, mu)
    if certify is not None and (
        not isinstance(certify, str) or certify not in ("sample", "enclose")
    ):
        raise ValueError("expected sample or enclose for certify")
    if not isinstance(bc_type, str) or bc_type not in ("natural", "not-a-knot"):
        raise ValueError("expected natural or not-a-knot for bc_type")
    if dt is not None:
        dt = _scalar(dt, "dt")
        if dt <= 0 or times is not None:
            raise ValueError("expected positive dt without explicit times")
    if times is not None:
        times = _array(times, "times")
        if (
            times.ndim != 1
            or not times.size
            or times[0] != 0
            or not np.all(times[1:] > times[:-1])
        ):
            raise ValueError("expected increasing times starting at zero")
    caps = None
    if not (isinstance(mu, str) and mu == "auto" and jerk_limits is not None):
        mu = _scalar(mu, "mu")
        if mu < 0 or (jerk_limits is not None and mu == 0):
            raise ValueError("mu must be nonnegative and strictly positive for jerk")
    if jerk_limits is not None:
        if not _real(v_start) or not _real(v_end):
            raise ValueError("jerk requires scalar endpoint speeds")
        j = _limits(jerk_limits, dof, "jerk_limits")
        caps = tuple(
            np.minimum(-b[:, 0], b[:, 1]) * scale
            for b, scale in ((v, 1 - margin), (a, 1 - margin), (j, 1.0))
        )
        if any(np.any(cap <= 0) for cap in caps):
            raise ValueError("effective limit underflow")
    q = q[np.r_[True, np.any(q[1:] != q[:-1], axis=1)]]
    if len(q) == 1:
        if start.lo or end.lo:
            raise ValueError("stationary endpoints must admit zero speed")
        t = _schedule([0.0], dt, times)
        return JointSamples(
            names,
            t,
            *_stamps(t),
            q,
            np.zeros_like(q),
            np.zeros_like(q),
            0.0,
            "Stationary",
            None,
            None,
        )
    path, grid = _path(q, bc_type)
    limits = (
        ta.constraint.JointVelocityConstraint(v),
        ta.constraint.JointAccelerationConstraint(a),
    )
    try:
        curve, status, diagnostics, report = _solve(
            path, grid, limits, caps, mu, start, end, margin, certify
        )
    except (_RetimeError, MarginError):
        raise
    except (ValueError, RuntimeError, ArithmeticError) as exc:
        raise _RetimeError(str(exc), cp.RetimeStatus.SolverFailure, None, None) from exc
    t = _schedule(curve.times, dt, times)
    sec, nanosec = _stamps(t)
    values = []
    for order, bounds in enumerate((None, v, a)):
        try:
            sample = np.array(curve(t, order), dtype=float, copy=True)
        except (ValueError, RuntimeError, ArithmeticError) as exc:
            raise _RetimeError(
                "trajectory evaluation failed", status, diagnostics, report
            ) from exc
        if sample.shape != (len(t), dof) or not np.isfinite(sample).all():
            raise _RetimeError(
                "invalid trajectory samples", status, diagnostics, report
            )
        if bounds is not None:
            tolerance = 64 * np.finfo(float).eps * np.abs(bounds)
            if np.any(sample < bounds[:, 0] - tolerance[:, 0]) or np.any(
                sample > bounds[:, 1] + tolerance[:, 1]
            ):
                raise _RetimeError(
                    "sample exceeds joint limits", status, diagnostics, report
                )
        values.append(sample)
    return JointSamples(
        names,
        t,
        sec,
        nanosec,
        *values,
        float(t[-1]),
        "Ok",
        report,
        diagnostics if caps is not None else None,
    )


def _extract(msg):
    try:
        if not _sequence(msg.points) or not len(msg.points) or msg.header is None:
            raise TypeError("expected a header and a nonempty sequence of points")
        if not _sequence(msg.joint_names):
            raise TypeError("expected a sequence of joint names")
        positions = []
        for point in msg.points:
            stamp = point.time_from_start
            if not hasattr(stamp, "sec") or not hasattr(stamp, "nanosec"):
                raise TypeError("expected a duration with sec and nanosec")
            if len(getattr(point, "effort", ())):
                raise ValueError("cannot retime nonempty effort")
            for field in ("velocities", "accelerations"):
                old = _array(getattr(point, field, ()), field)
                if old.shape not in ((0,), (len(msg.joint_names),)):
                    raise ValueError(f"expected empty or per-joint {field}")
            positions.append(point.positions)
        return positions
    except AttributeError as exc:
        raise TypeError("incompatible JointTrajectory message") from exc


_FIELDS = ("positions", "velocities", "accelerations")


def _members(msg, points):
    yield msg
    yield msg.header
    yield getattr(msg.header, "stamp", None)
    yield msg.joint_names
    yield msg.points
    for point in points:
        yield point
        yield point.time_from_start
        for field in _FIELDS:
            yield getattr(point, field, None)


def _check_detached(msg, result, points):
    used = set()
    buffers = []
    for copied, members in (
        (False, _members(msg, msg.points)),
        (True, _members(result, points)),
    ):
        for value in members:
            if value is None or isinstance(value, tuple):
                continue
            if id(value) in used:
                if copied:
                    raise TypeError("expected independent trajectory fields")
                continue
            used.add(id(value))
            if isinstance(value, Buffer):
                view = np.asarray(memoryview(value))
                if view.size:
                    lo, hi = byte_bounds(view)
                    buffers.append((lo, hi, copied, view))
    active = []
    for lo, hi, copied, view in sorted(buffers, key=lambda entry: entry[0]):
        active = [entry for entry in active if entry[0] > lo]
        for _, other_copied, other in active:
            if (copied or other_copied) and np.shares_memory(view, other):
                raise TypeError("expected independent trajectory buffers")
        active.append((hi, copied, view))


def _copy_message(msg, samples):
    result = deepcopy(msg)
    if (
        type(result) is not type(msg)
        or result is msg
        or result.header is msg.header
        or result.points is msg.points
        or (
            hasattr(getattr(msg.header, "stamp", None), "sec")
            and result.header.stamp is msg.header.stamp
        )
        or (
            not isinstance(msg.joint_names, tuple)
            and result.joint_names is msg.joint_names
        )
        or tuple(result.joint_names) != samples.joint_names
    ):
        raise TypeError("expected a detached trajectory and header")
    template = msg.points[0]
    points = [deepcopy(template) for _ in samples.times]
    _check_detached(msg, result, points)
    for i, point in enumerate(points):
        stamp = point.time_from_start
        if type(point) is not type(template) or type(stamp) is not type(
            template.time_from_start
        ):
            raise TypeError("expected matching points and durations")
        for field in _FIELDS:
            setattr(point, field, getattr(samples, field)[i].tolist())
        stamp.sec = int(samples.sec[i])
        stamp.nanosec = int(samples.nanosec[i])
    expected = tuple(points)
    header = result.header
    result.header = header
    result.points = points
    _check_detached(msg, result, expected)
    if _names(result.joint_names, len(samples.joint_names)) != samples.joint_names:
        raise TypeError("message changed joint names")
    if type(result.header) is not type(msg.header):
        raise TypeError("message changed header type")
    if isinstance(msg.header, np.ndarray):
        matches = np.array_equal(result.header, msg.header)
    else:
        matches = result.header == msg.header
    if not np.all(matches):
        raise TypeError("message changed header")
    if len(result.points) != len(expected):
        raise TypeError("message rejected replacement points")
    for i, point in enumerate(result.points):
        if point is not expected[i]:
            raise TypeError("message rejected replacement points")
        for field in _FIELDS:
            if not np.array_equal(getattr(point, field), getattr(samples, field)[i]):
                raise TypeError(f"message rejected {field}")
        stamp = point.time_from_start
        if (stamp.sec, stamp.nanosec) != (int(samples.sec[i]), int(samples.nanosec[i])):
            raise TypeError("message rejected duration")
    return result


def retime_joint_trajectory(msg: T, **options: Unpack[RetimeOptions]) -> T:
    """Return a detached message with replacement samples and preserved header."""
    positions = _extract(msg)
    samples = retime_waypoints(positions, joint_names=msg.joint_names, **options)
    try:
        return _copy_message(msg, samples)
    except Exception as exc:
        raise TypeError(
            "expected copy-safe messages with writable trajectory fields"
        ) from exc
