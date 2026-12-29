from abc import ABC, abstractmethod
from numbers import Integral

import numpy as np

from ._deprecated import deprecated


def _namespace(array):
    module = type(array).__module__.split(".")[0]
    if module == "torch":
        import torch

        return torch
    if module in ("jax", "jaxlib"):
        import jax.numpy as jnp

        return jnp
    return np


def _array(value, xp):
    if _namespace(value) is not xp:
        raise TypeError("expected arrays on the same backend")
    if xp is np:
        value = np.asarray(value)
        if value.dtype.kind in "iu":
            value = value.astype(np.float64)
    if value.dtype not in (xp.float32, xp.float64):
        raise TypeError("expected float32 or float64 arrays on the same backend")
    return value


def _order_key(values, xp):
    if xp.__name__ != "jax.numpy":
        return values
    integer = xp.int32 if values.dtype == xp.float32 else xp.int64
    bits = values.view(integer)
    return xp.where(bits < 0, xp.iinfo(integer).min - bits, bits)


def _comparison_key(values, dtype, xp):
    if values.dtype == dtype:
        return _order_key(values, xp)
    if xp.__name__ == "torch":
        return values.to(dtype)
    widened = values.astype(dtype)
    if xp is np:
        return widened
    key = _order_key(values, xp)
    subnormal = xp.abs(key) < (1 << xp.finfo(values.dtype).nmant)
    exact = key.astype(dtype) * float(xp.finfo(values.dtype).smallest_subnormal)
    return _order_key(xp.where(subnormal, exact, widened), xp)


def _knots(x, xp):
    x = _array(x, xp)
    if x.ndim != 1 or x.shape[0] < 2:
        raise ValueError("expected at least two breakpoints in one dimension")
    keys = _order_key(x, xp)
    valid = xp.all(xp.isfinite(x)) & xp.all(keys[1:] > keys[:-1])
    if (xp is np or (xp.__name__ == "torch" and x.device.type == "cpu")) and not valid:
        raise ValueError("expected finite strictly increasing breakpoints")
    return x, valid


class AbstractGeometricPath(ABC):
    @property
    @abstractmethod
    def path_interval(self): ...

    @property
    @abstractmethod
    def dof(self): ...

    @abstractmethod
    def __call__(self, s, order=0): ...

    @property
    def duration(self):
        start, end = self.path_interval
        return end - start

    @property
    def waypoints(self):
        return None

    @deprecated
    def get_duration(self):
        return self.duration

    @deprecated
    def get_path_interval(self):
        return self.path_interval

    @deprecated
    def get_dof(self):
        return self.dof

    def eval(self, s):
        return self(s)

    def evald(self, s):
        return self(s, 1)

    def evaldd(self, s):
        return self(s, 2)

    def jets(self, s, order=2):
        return tuple(self(s, i) for i in range(order + 1))


class PiecewisePolynomial(AbstractGeometricPath):
    @property
    def dof(self):
        return int(np.prod(self.c.shape[2:]))

    @property
    def waypoints(self):
        return self.x, self(self.x)

    def serialize(self):
        if self._xp is not np:
            raise TypeError("serialization requires host arrays")
        return dict(
            breakpoints=self.x.tolist(), coefficients=self.c.tolist(), axis=self.axis
        )

    @staticmethod
    def deserialize(data):
        return PiecewisePolynomial(**data)

    def __init__(self, breakpoints, coefficients, *, axis=0):
        xp = _namespace(coefficients)
        self.x, self._valid = _knots(breakpoints, xp)
        self.c = _array(coefficients, xp)
        if self.c.ndim < 2 or not self.c.shape[0] or self.c.shape[1] != len(self.x) - 1:
            raise ValueError(
                "expected (degree + 1, segments, *value_shape) coefficients"
            )
        if not isinstance(axis, Integral) or not 0 <= axis <= self.c.ndim - 2:
            raise ValueError("invalid query insertion axis")
        self.axis = axis
        self._xp = xp

    @classmethod
    def from_scipy(cls, spline):
        return cls(spline.x, spline.c, axis=spline.axis)

    @property
    def path_interval(self):
        return self.x[0], self.x[-1]

    def __call__(self, s, order=0):
        return self.jets(s, order)[order]

    def jets(self, s, order=3):
        if not isinstance(order, Integral) or not 0 <= order <= 3:
            raise ValueError("expected derivative order 0 through 3")
        xp = self._xp
        s = _array(s, xp)
        flat = s.reshape(-1)
        x = self.x
        if xp is not np:
            x = xp.where(self._valid, x, 0.0)
        dtype = xp.float64 if xp.float64 in (flat.dtype, x.dtype) else xp.float32
        knots = _comparison_key(x, dtype, xp)
        queries = _comparison_key(flat, dtype, xp)
        valid = self._valid & (queries >= knots[0]) & (queries <= knots[-1])
        safe_keys = xp.where(valid, queries, knots[0])
        safe = xp.where(valid, flat, x[:1]) if xp.__name__ == "jax.numpy" else safe_keys
        index = xp.searchsorted(knots[1:-1], safe_keys, side="right")
        broadcast = (-1,) + (1,) * (self.c.ndim - 2)
        r = (safe - x[index]).reshape(broadcast)
        coefficients = self.c[:, index]
        zero = coefficients[0] * 0 + r * 0
        jets = [coefficients[0] + zero] + [zero] * order
        for power, coefficient in enumerate(coefficients[1:], 1):
            for k in range(min(power, order), 0, -1):
                jets[k] = jets[k] * r + k * jets[k - 1]
            jets[0] = jets[0] * r + coefficient

        def output(value):
            masked = xp.where(valid.reshape(broadcast), value, float("nan"))
            moved = masked
            if self.axis:
                move = xp.movedim if xp.__name__ == "torch" else xp.moveaxis
                moved = move(masked, 0, self.axis)
            return moved.reshape(
                self.c.shape[2 : 2 + self.axis]
                + s.shape
                + self.c.shape[2 + self.axis :]
            )

        return tuple(output(value) for value in jets)


def quintic_hermite(breakpoints, q, q_s, q_ss):
    xp = _namespace(q)
    x, valid = _knots(breakpoints, xp)
    q, q_s, q_ss = (_array(a, xp) for a in (q, q_s, q_ss))
    if q.shape != q_s.shape or q.shape != q_ss.shape or not q.ndim or len(q) != len(x):
        raise ValueError("expected matching (knots, *value_shape) waypoint jets")
    h = xp.where(valid, x[1:] - x[:-1], 1.0).reshape((-1,) + (1,) * (q.ndim - 1))
    a = q_ss[:-1] * 0.5
    b = q_s[:-1]
    delta = ((q[1:] - q[:-1]) / h - b) / h - a
    slope = (q_s[1:] - b) / h - q_ss[:-1]
    curvature = (q_ss[1:] - q_ss[:-1]) * 0.5
    c3 = (10 * delta - 4 * slope + curvature) / h
    c4 = (-15 * delta + 7 * slope - 2 * curvature) / h / h
    c5 = (6 * delta - 3 * slope + curvature) / h / h / h
    return PiecewisePolynomial(x, xp.stack((c5, c4, c3, a, b, q[:-1])))


PiecewisePolynomialPath = PiecewisePolynomial


def _cubic_jets(knots, coefficients, grid):
    index = np.searchsorted(knots[1:-1], grid, side="right")
    r = (grid - knots[index])[None, :, None]
    a, b, c, d = coefficients[:, :, index]
    linear = a * r + b
    derivative = a * r + linear
    quadratic = linear * r + c
    return quadratic * r + d, derivative * r + quadratic, 2 * (a * r + derivative)


class QuinticHermitePath(PiecewisePolynomial):
    def __init__(self, breakpoints, q, q_s, q_ss):
        path = quintic_hermite(breakpoints, q, q_s, q_ss)
        super().__init__(path.x, path.c)


class PolynomialPath(PiecewisePolynomial):
    def __init__(self, coeff, s_start=0.0, s_end=1.0):
        if not len(coeff):
            raise ValueError("expected ascending powers per joint")
        rows = [coeff] if np.isscalar(coeff[0]) else coeff
        if any(np.ndim(row) != 1 or not len(row) for row in rows):
            raise ValueError("expected ascending powers per joint")
        self.coeff = np.zeros((len(rows), max(map(len, rows))))
        for i, row in enumerate(rows):
            self.coeff[i, : len(row)] = row
        shift = np.polynomial.Polynomial([s_start, 1])
        local = [np.polynomial.Polynomial(row)(shift).coef for row in self.coeff]
        c = np.zeros((self.coeff.shape[1], 1, len(local)))
        for j, row in enumerate(local):
            c[-len(row) :, 0, j] = row[::-1]
        super().__init__([s_start, s_end], c if len(local) > 1 else c[..., 0])


class SplineInterpolator(PiecewisePolynomial):
    def __init__(self, ss_waypoints, waypoints, bc_type="not-a-knot"):
        if len(ss_waypoints) == 1:
            self.x = self.ss_waypoints = np.asarray(ss_waypoints, dtype=float)
            values = np.asarray(waypoints, dtype=float)
            if (
                self.x.shape != (1,)
                or values.ndim not in (1, 2)
                or len(values) != 1
                or not values.size
                or not np.isfinite(values).all()
                or not np.isfinite(self.x).all()
            ):
                raise ValueError("expected a finite single waypoint")
            self.c = values[None]
            self._xp = np
            self.axis = 0
            self.cspl = None
            return
        from scipy.interpolate import CubicSpline

        self.cspl = CubicSpline(ss_waypoints, waypoints, bc_type=bc_type)
        super().__init__(self.cspl.x, self.cspl.c)
        self.ss_waypoints = self.x

    def jets(self, s, order=3):
        if self.cspl is not None:
            return super().jets(s, order)
        if not isinstance(order, Integral) or not 0 <= order <= 3:
            raise ValueError("expected derivative order 0 through 3")
        value = np.broadcast_to(self.c[0, 0], np.shape(s) + self.c.shape[2:])
        return (value,) + tuple(np.zeros_like(value) for _ in range(order))


class SimplePath(PiecewisePolynomial):
    def __init__(self, x, y, yd=None):
        from scipy.interpolate import CubicHermiteSpline

        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        if y.ndim == 1:
            y = y[:, None]
        if yd is None:
            yd = np.zeros_like(y)
            yd[1:-1] = (y[2:] - y[:-2]) / (x[2:] - x[:-2])[:, None]
        spline = CubicHermiteSpline(x, y, np.asarray(yd).reshape(y.shape))
        super().__init__(spline.x, spline.c)

    @property
    def waypoints(self):
        return self(self.x)


class UnivariateSpline(AbstractGeometricPath):
    def __init__(self, ss_waypoints, waypoints, **options):
        from scipy.interpolate import UnivariateSpline as Fit

        self.x, _ = _knots(ss_waypoints, np)
        self.y = np.asarray(waypoints)
        if self.y.ndim not in (1, 2) or len(self.y) != len(self.x):
            raise ValueError("expected one waypoint per knot")
        self.splines = [
            Fit(self.x, row, **options) for row in self.y.reshape(len(self.x), -1).T
        ]

    @property
    def dof(self):
        return len(self.splines)

    @property
    def path_interval(self):
        return self.x[0], self.x[-1]

    @property
    def waypoints(self):
        return self.x, self.y

    def __call__(self, s, order=0):
        return np.stack([f(s, nu=order) for f in self.splines], -1)


UnivariateSplineInterpolator = UnivariateSpline
