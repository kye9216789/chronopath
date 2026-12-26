from math import comb
from numbers import Integral

import numpy as np

from .clock import _namespace, _stop_gradient
from .paths import _order_key


def _compatible(reference, *arrays):
    xp = _namespace(reference)
    for a in arrays:
        if _namespace(a) is not xp or a.dtype != reference.dtype:
            raise TypeError("expected matching array backends and dtypes")
        if xp.__name__ == "torch" and a.device != reference.device:
            raise ValueError("expected arrays on the same device")
    return xp


def _local_data(xp, knots, degree, c, w, s, valid):
    is_torch = xp.__name__ == "torch"
    take = xp.take_along_dim if is_torch else xp.take_along_axis
    span = xp.searchsorted(_order_key(knots, xp), _order_key(s, xp), side="right") - 1
    span = span.clip(degree, c.shape[-2] - 1)
    offsets = (
        xp.arange(2 * degree, device=s.device) if is_torch else xp.arange(2 * degree)
    )
    indices = span[..., None] - degree + offsets
    window = take(knots, (indices + 1).reshape(-1), 0).reshape(indices.shape)
    window = xp.where(valid[..., None], window, 0.0)
    batch = span.shape[:-1]
    local = indices[..., : degree + 1]
    flat = local.reshape(batch + (span.shape[-1] * (degree + 1),))
    controls = xp.broadcast_to(c, batch + c.shape[-2:])
    controls = take(controls, flat[..., None], -2).reshape(local.shape + c.shape[-1:])
    controls = xp.where(valid[..., None, None], controls, 0.0)
    if w is not None:
        w = take(xp.broadcast_to(w, batch + w.shape[-1:]), flat, -1).reshape(
            local.shape
        )
    return window, controls, w


def _basis(xp, window, degree, s, order):
    jets = [xp.ones_like(s)]
    zero = xp.zeros_like(s)
    for p in range(1, degree + 1):
        lower = window[..., degree - p : degree]
        upper = window[..., degree : degree + p]
        width = upper - lower
        positive = width >= xp.finfo(window.dtype).tiny
        divisor = xp.where(positive, width, 1.0)
        scaled = [xp.where(positive, b, 0.0) / divisor for b in jets]
        left = xp.concatenate((zero, (s - lower) * scaled[0]), -1)
        right = xp.concatenate(((upper - s) * scaled[0], zero), -1)
        jets = [left + right] + [
            p * (xp.concatenate((zero, b), -1) - xp.concatenate((b, zero), -1))
            for b in scaled[:order]
        ]
    return xp.stack(jets + [jets[0] * 0.0] * (order + 1 - len(jets)), -2)


def _barrier(xp, value):
    if xp.__name__ == "jax.numpy":
        from jax import lax

        return lax.optimization_barrier(value)
    return value


def _weighted_basis(xp, b, w, valid):
    local = xp.where(valid[..., None], w, 0.0)
    scale = xp.amax(_stop_gradient(xp, local), -1)
    valid = valid & (scale >= xp.finfo(w.dtype).tiny)
    local = xp.where(valid[..., None], local, 0.0)
    weights = local / _barrier(xp, xp.where(valid, scale, 1.0)[..., None])
    return b * weights[..., None, :], valid


def _quotients(xp, numerator, denominator):
    scale = _stop_gradient(xp, denominator[..., :1])
    unit = _barrier(xp, denominator[..., :1] / scale)
    result = []
    for n in range(numerator.shape[-2]):
        value = numerator[..., n, :]
        for j in range(1, n + 1):
            value = value - comb(n, j) * denominator[..., j, None] * result[n - j]
        result.append(_barrier(xp, value / scale) / unit)
    return result


def _rational_jets(xp, numerator, denominator, valid):
    valid = (
        valid
        & xp.isfinite(denominator).all(-1)
        & (denominator[..., 0] >= xp.finfo(numerator.dtype).tiny)
    )
    trial = _quotients(
        xp,
        xp.where(valid[..., None, None], _stop_gradient(xp, numerator), 0.0),
        xp.where(valid[..., None], _stop_gradient(xp, denominator), 1.0),
    )
    for value in trial:
        valid = valid & xp.isfinite(value).all(-1)
    numerator = xp.where(valid[..., None, None], numerator, 0.0)
    denominator = xp.where(valid[..., None], denominator, 1.0)
    return _quotients(xp, numerator, denominator), valid


class DynamicNurbsPath:
    """Clamped knots, controls (..., M, d), optional positive weights (..., M).

    Scalar or (..., Q) queries broadcast over curve batches. Interior knots
    select the right span. Invalid samples return NaN jets with zero pullback.
    """

    def __init__(self, knots, degree, ctrlpts, weights=None):
        xp = _compatible(ctrlpts, knots)
        if ctrlpts.dtype not in (xp.float32, xp.float64):
            raise TypeError("expected float32 or float64")
        if not isinstance(degree, Integral) or isinstance(degree, bool) or degree < 1:
            raise ValueError("expected a positive degree")
        if ctrlpts.ndim < 2 or ctrlpts.shape[-2] <= degree or not ctrlpts.shape[-1]:
            raise ValueError("expected (..., M, d) controls with M > degree")
        m = ctrlpts.shape[-2]
        if knots.shape != (m + degree + 1,):
            raise ValueError("expected M + degree + 1 knots")
        if weights is not None:
            _compatible(ctrlpts, weights)
            if weights.shape[-1:] != (m,):
                raise ValueError("expected (..., M) weights")
            np.broadcast_shapes(ctrlpts.shape[:-2], weights.shape[:-1])
        self.knots, self.degree = knots, degree
        self.ctrlpts, self.weights = ctrlpts, weights

    @property
    def path_interval(self):
        return self.knots[0], self.knots[-1]

    def __call__(self, s, order=0):
        return self.jets(s, order)[order]

    def jets(self, s, order=3, *, valid=None):
        if (
            not isinstance(order, Integral)
            or isinstance(order, bool)
            or not 0 <= order <= 3
        ):
            raise ValueError("expected derivative order 0 through 3")
        c, w = self.ctrlpts, self.weights
        xp = _compatible(c, s)
        k, p = self.knots, self.degree
        scalar = not s.ndim
        if scalar:
            s = s.reshape(1)
        keys = _order_key(k, xp)
        tiny = xp.finfo(k.dtype).tiny
        topology = (
            xp.isfinite(k).all()
            & ((keys[1:] == keys[:-1]) | (k[1:] - k[:-1] >= tiny)).all()
            & (keys[p] == keys[0])
            & (keys[-p - 1] == keys[-1])
            & (keys[p + 1 :] > keys[: -p - 1]).all()
        )
        curve = topology & xp.isfinite(c).all(-1).all(-1)
        if w is not None:
            curve = curve & (xp.isfinite(w) & (w > 0)).all(-1)
        t = _order_key(s, xp)
        domain = curve[..., None] & xp.isfinite(s) & (t >= keys[0]) & (t <= keys[-1])
        valid = domain if valid is None else domain & valid
        k = xp.where(topology, k, 0.0)
        safe = xp.where(valid, s, 0.0)
        window, c, w = _local_data(xp, k, p, c, w, safe, valid)
        b = _basis(xp, window, p, safe[..., None], order)
        valid = valid & xp.isfinite(b).all(-1).all(-1)
        b = xp.where(valid[..., None, None], b, 0.0)
        if w is not None:
            b, valid = _weighted_basis(xp, b, w, valid)
        numerator = (b[..., None] * c[..., None, :, :]).sum(-2)
        valid = valid & xp.isfinite(numerator).all(-1).all(-1)
        if w is None:
            result = [numerator[..., n, :] for n in range(order + 1)]
        else:
            result, valid = _rational_jets(xp, numerator, b.sum(-1), valid)
        masked = tuple(xp.where(valid[..., None], a, float("nan")) for a in result)
        return tuple(a[..., 0, :] for a in masked) if scalar else masked
