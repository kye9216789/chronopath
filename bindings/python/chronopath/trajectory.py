from typing import Any, NamedTuple

import numpy as np

from . import clock
from .nurbs import DynamicNurbsPath
from .paths import AbstractGeometricPath, PiecewisePolynomial


class Trajectory(NamedTuple):
    q: Any
    q_dot: Any
    q_ddot: Any
    valid: Any
    nonsmooth: Any


def solve_with_status(spec, params):
    """Solve packed profiles with zero failed-lane derivatives before reduction."""
    xp = clock._namespace(params)
    if xp.__name__ == "torch":
        from .torch import solve_with_status as solve

        return solve(spec, params)
    if xp.__name__ != "jax.numpy":
        raise TypeError("expected PyTorch or JAX parameters")
    import jax
    from .jax import solve

    @jax.custom_jvp
    def profile(p):
        return solve(spec, p)

    @profile.defjvp
    def product(primals, tangents):
        y, push = jax.linearize(lambda p: solve(spec, p), *primals)
        valid = xp.isfinite(y).all(-1, keepdims=True)
        dy = push(xp.where(valid, tangents[0], 0.0))
        return y, xp.where(valid, dy, 0.0)

    y = profile(params)
    return y, xp.isfinite(y).all(-1)


def _query_dtype(value, query):
    if isinstance(query, np.ndarray) and isinstance(value, (np.ndarray, np.generic)):
        return np.asarray(value, dtype=query.dtype)
    return value


def _order_value(path, query, order):
    return _query_dtype(path(query, order), query)


def _path_jets(path, query):
    if hasattr(path, "jets"):
        jets = path.jets(query, 2)
        if isinstance(path, AbstractGeometricPath) and isinstance(query, np.ndarray):
            return tuple(_query_dtype(value, query) for value in jets)
        return jets
    if not hasattr(path, "path_interval"):
        return path(query)
    from inspect import signature

    try:
        signature(path).bind(query, 0)
    except (TypeError, ValueError):
        return path(query)
    return tuple(_order_value(path, query, order) for order in range(3))


def evaluate(path, s, profile, t):
    """Evaluate a clock profile at scalar or (..., Q) times.

    Paths expose jets(s, order) or return three or four query-leading jets.
    Invalid states are zero. Nonsmooth marks clock boundaries and switches.
    """
    xp = clock._namespace(profile)
    scalar = t.ndim == 0
    state = clock.evaluate(s, profile, t.reshape(1) if scalar else t)
    origin = xp.where(xp.isfinite(s[..., :1]), s[..., :1], 0.0)
    query = xp.where(state.valid, state.s, origin)
    if isinstance(path, DynamicNurbsPath):
        jets = path.jets(query, 2, valid=state.valid)
    else:
        jets = _path_jets(path, query)
    if not isinstance(jets, (tuple, list)) or len(jets) not in (3, 4):
        raise ValueError("expected a tuple of three or four path jets")
    q, first, second = jets[:3]
    if isinstance(path, PiecewisePolynomial) and path.axis:
        move = xp.movedim if xp.__name__ == "torch" else xp.moveaxis
        source = tuple(range(path.axis, path.axis + query.ndim))
        q, first, second = (move(a, source, tuple(range(query.ndim))) for a in jets[:3])
    if first.shape != q.shape or second.shape != q.shape:
        raise ValueError("expected matching jet shapes")
    for a in (q, first, second):
        if clock._namespace(a) is not xp or a.dtype != profile.dtype:
            raise TypeError("expected path jets matching the profile backend and dtype")

    ndim = q.ndim - 1 if isinstance(path, DynamicNurbsPath) else query.ndim
    if q.shape[ndim - 1 : ndim] != query.shape[-1:]:
        raise ValueError("expected a query dimension in the path jets")

    def finite_sample(a):
        finite = xp.isfinite(a)
        for _ in range(a.ndim - ndim):
            finite = finite.all(-1)
        return finite

    valid = (
        state.valid & finite_sample(q) & finite_sample(first) & finite_sample(second)
    )
    expand = (...,) + (None,) * (q.ndim - ndim)
    mask = valid[expand]
    q, first, second, v, u = (
        xp.where(mask, a, 0.0)
        for a in (q, first, second, state.w[expand], state.u[expand])
    )
    tangent, curvature, speed, accel = (
        clock._stop_gradient(xp, a) for a in (first, second, v, u)
    )
    valid = (
        valid
        & finite_sample(tangent * speed)
        & finite_sample(curvature * speed * speed + tangent * accel)
    )
    q, first, second, v, u = (
        xp.where(valid[expand], a, 0.0) for a in (q, first, second, v, u)
    )
    values = (q, first * v, second * v * v + first * u)
    nonsmooth = valid & state.nonsmooth
    if scalar:
        index = (slice(None),) * (valid.ndim - 1) + (0,)
        values = tuple(a[index] for a in values)
        valid, nonsmooth = valid[..., 0], nonsmooth[..., 0]
    return Trajectory(*values, valid, nonsmooth)
