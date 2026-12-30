from numbers import Integral

import numpy as np

from .. import clock, trajectory
from ..paths import AbstractGeometricPath, PiecewisePolynomial, _namespace
from .constraint import _like


def _tracing(value):
    if _namespace(value).__name__ == "torch" and value.is_cuda:
        return _namespace(value).cuda.is_current_stream_capturing()
    if _namespace(value).__name__ != "jax.numpy":
        return False
    from jax import core

    return isinstance(value, core.Tracer)


def _check(valid, message):
    if not _tracing(valid) and not bool(valid.all()):
        raise ValueError(message)


class ParametrizeConstAccel(AbstractGeometricPath):
    _speeds = None

    @staticmethod
    def _prefixes(grid, profiles):
        x = profiles[:, :len(grid)]
        valid = np.isfinite(profiles).all(1) & (x >= 0).all(1)
        speeds = np.sqrt(np.where(valid[:, None], x, 1.))
        speed = (speeds[:, :-1] + speeds[:, 1:]) * .5
        ds = np.diff(grid)
        limit = np.finfo(float).max * np.minimum(speed, 1.)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            dt = ds / speed
            times = clock._prefix(np, dt, profiles)
        valid &= ((ds > 0) & (ds <= limit) & (dt > 0) & (dt <= limit)
                  & (times[:, 1:] > times[:, :-1])).all(1)
        return speeds, times, valid

    @classmethod
    def _from_prefix(cls, path, grid, packed, times):
        curve = cls.__new__(cls)
        curve.path, curve.xp, curve.s = path, _namespace(packed), grid
        curve.packed, curve.times = packed, times
        return curve

    def __init__(self, path, gridpoints, velocities, *, packed=None):
        self.path = path
        self.xp = xp = _namespace(velocities)
        if xp is np:
            velocities = np.asarray(velocities, dtype=float)
        self.s = _like(gridpoints, velocities)
        if self.s.ndim != 1 or velocities.shape != self.s.shape:
            raise ValueError("expected one speed per node")
        _check(velocities >= 0, "negative path speed")
        self.packed = velocities**2 if packed is None else packed
        self._speeds = velocities if packed is not None else None
        state = clock.evaluate(self.s, self.packed, self.s[:1] * 0, _speeds_override=self._speeds)
        _check(state.profile_valid, "invalid time profile")
        self.times = state.prefix

    @property
    def path_interval(self):
        return self.times[..., 0], self.times[..., -1]

    @property
    def dof(self):
        if hasattr(self.path, "dof"):
            return self.path.dof
        if isinstance(self.path, trajectory.DynamicNurbsPath):
            return self.path.ctrlpts.shape[-1]
        return self.path(self.s[:1], 0).size

    @property
    def waypoints(self):
        return self.times, trajectory._order_value(self.path, self.s, 0)

    def plot_parametrization(self, show=True):
        import matplotlib.pyplot as plt

        plt.plot(self.s, self.packed[: len(self.s)] ** 0.5)
        plt.xlabel("Path position")
        plt.ylabel("Path velocity")
        if show:
            plt.show()

    def ts_sample(self, dt_or_n):
        if isinstance(dt_or_n, Integral):
            if dt_or_n < 2:
                raise ValueError("expected at least two samples")
            return _like(np.linspace(0, 1, dt_or_n), self.s) * self.duration
        if not np.isfinite(dt_or_n) or dt_or_n <= 0:
            raise ValueError("expected positive dt")
        times = np.arange(0, float(self.duration), dt_or_n)
        return self.xp.concatenate(
            (_like(times[times < float(self.duration)], self.s), self.times[-1:])
        )

    def __call__(self, t, order=0):
        if order not in (0, 1, 2):
            raise ValueError("expected order 0, 1 or 2")
        state = trajectory.evaluate(
            self.path, self.s, self.packed, _like(t, self.s), _speeds_override=self._speeds
        )
        _check(state.valid, "invalid trajectory query")
        value = state[order]
        mask = state.valid.reshape(
            state.valid.shape + (1,) * (value.ndim - state.valid.ndim)
        )
        return self.xp.where(mask, value, float("nan"))


def _clamped(times, values, start, end):
    xp = _namespace(times)
    h = times[1:] - times[:-1]
    if _tracing(h):
        valid = (h > 0).all()
        h = xp.where(valid, h, 1.0)
        values = xp.where(valid, values, 0.0)
        start = xp.where(valid, start, 0.0)
        end = xp.where(valid, end, 0.0)
    width = h.reshape((-1,) + (1,) * (values.ndim - 1))
    slope = (values[1:] - values[:-1]) / width
    upper, rhs = [h[0] * 0], [start]
    for i in range(1, len(h)):
        left, right = h[i - 1], h[i]
        pivot = 2 * (left + right) - right * upper[-1]
        target = 3 * (right * slope[i - 1] + left * slope[i])
        rhs.append((target - right * rhs[-1]) / pivot)
        upper.append(left / pivot)
    derivatives = [end]
    for a, b in reversed(list(zip(upper, rhs))):
        derivatives.append(b - a * derivatives[-1])
    v = xp.stack(derivatives[::-1])
    cubic = (v[:-1] + v[1:] - 2 * slope) / width / width
    quadratic = (3 * slope - 2 * v[:-1] - v[1:]) / width
    return PiecewisePolynomial(times, xp.stack((cubic, quadratic, v[:-1], values[:-1])))


class ParametrizeSpline(ParametrizeConstAccel):
    def __init__(self, path, gridpoints, velocities, *, packed=None):
        super().__init__(path, gridpoints, velocities, packed=packed)
        _, values = self.waypoints
        tangent = trajectory._order_value(path, self.s, 1)
        first, last = tangent[0], tangent[-1]
        self.spline = _clamped(
            self.times, values, first * velocities[0], last * velocities[-1]
        )
        _check(self.xp.isfinite(self.spline.c), "nonfinite spline")

    def __call__(self, t, order=0):
        if order not in (0, 1, 2):
            raise ValueError("expected order 0, 1 or 2")
        value = self.spline(_like(t, self.s), order)
        _check(self.xp.isfinite(value), "invalid spline query")
        return value

    @property
    def ss_waypoints(self):
        return self.times

    def compute_rave_trajectory(self, *args, **kwargs):
        from .utils import _require_openrave

        _require_openrave()

    def check(self, t, constraint_check=None):
        """Sample deviation from q(s(t)) and optional check(q, q_dot, q_ddot)."""
        q = self(t)
        reference = super().__call__(t)
        return {
            "path_deviation": self.xp.abs(q - reference),
            "constraints": None
            if constraint_check is None
            else constraint_check(q, self(t, 1), self(t, 2)),
        }
