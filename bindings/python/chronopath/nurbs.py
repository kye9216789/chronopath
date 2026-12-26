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


def _basis(xp, knots, degree, s, order):
    keys = _order_key(knots, xp)
    t = _order_key(s, xp)
    active = (
        (t >= keys[:-1])
        & ((t < keys[1:]) | ((t == keys[-1]) & (keys[1:] == keys[-1])))
        & (keys[1:] > keys[:-1])
    )
    basis = xp.where(active, xp.ones_like(s), 0.0)
    jets = [basis]
    for p in range(1, degree + 1):
        width = knots[p:] - knots[:-p]
        positive = width > 0
        divisor = xp.where(positive, width, 1.0)
        scaled = [xp.where(positive, b, 0.0) / divisor for b in jets]
        left = (s - knots[: -p - 1]) * scaled[0][..., :-1]
        right = (knots[p + 1 :] - s) * scaled[0][..., 1:]
        jets = [left + right] + [p * (b[..., :-1] - b[..., 1:]) for b in scaled[:order]]
    zero = jets[0] * 0.0
    return xp.stack(jets + [zero] * (order + 1 - len(jets)), -2)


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

    def jets(self, s, order=3):
        if not isinstance(order, Integral) or not 0 <= order <= 3:
            raise ValueError("expected derivative order 0 through 3")
        c, w = self.ctrlpts, self.weights
        xp = _compatible(c, s)
        k, p = self.knots, self.degree
        scalar = not s.ndim
        if scalar:
            s = s.reshape(1)
        keys = _order_key(k, xp)
        topology = (
            xp.isfinite(k).all()
            & (keys[1:] >= keys[:-1]).all()
            & (keys[p] == keys[0])
            & (keys[-p - 1] == keys[-1])
            & (keys[p + 1 :] > keys[: -p - 1]).all()
        )
        curve = topology & xp.isfinite(c).all(-1).all(-1)
        if w is not None:
            curve = curve & (xp.isfinite(w) & (w > 0)).all(-1)
        t = _order_key(s, xp)
        valid = curve[..., None] & xp.isfinite(s) & (t >= keys[0]) & (t <= keys[-1])
        k = xp.where(topology, k, 0.0)
        safe = xp.where(valid, s, k[0])
        b = _basis(xp, k, p, safe[..., None], order)
        c = xp.where(curve[..., None, None], c, 0.0)
        if w is not None:
            w = xp.where(curve[..., None], w, 1.0)
            w = w / _stop_gradient(xp, xp.amax(w, -1, keepdims=True))
            b = b * w[..., None, None, :]
            denominator = b.sum(-1)
            d = denominator[..., 0]
            valid = valid & xp.isfinite(d) & (d > 0)
            divisor = xp.where(valid, d, 1.0)[..., None]
        numerator = (b[..., None] * c[..., None, None, :, :]).sum(-2)
        result = []
        for n in range(order + 1):
            value = numerator[..., n, :]
            if w is not None:
                for j in range(1, n + 1):
                    value = (
                        value - comb(n, j) * denominator[..., j, None] * result[n - j]
                    )
                value = xp.where(valid[..., None], value, 0.0) / divisor
            result.append(value)
        masked = tuple(xp.where(valid[..., None], a, float("nan")) for a in result)
        return tuple(a[..., 0, :] for a in masked) if scalar else masked
