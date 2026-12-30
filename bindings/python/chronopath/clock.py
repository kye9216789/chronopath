from math import prod
from typing import Any, NamedTuple

import numpy as np


class Clock(NamedTuple):
    s: Any
    w: Any
    u: Any
    T: Any
    prefix: Any
    nonsmooth: Any
    valid: Any
    profile_valid: Any


def _namespace(a):
    if isinstance(a, (np.ndarray, np.generic)):
        return np
    module = type(a).__module__.split(".")[0]
    if module == "torch":
        import torch

        return torch
    if module in ("jax", "jaxlib"):
        import jax.numpy as jnp

        return jnp
    raise TypeError("expected a NumPy, PyTorch or JAX array")


def _segments(xp, prefix, t):
    if xp.__name__ == "torch":
        right = xp.searchsorted(prefix.contiguous(), t.contiguous(), right=True)
    else:
        batch = prod(prefix.shape[:-1])
        rows = prefix.reshape(batch, prefix.shape[-1])
        queries = t.reshape(batch, t.shape[-1])
        if xp is np:
            right = np.empty_like(queries, dtype=np.intp)
            for i, (row, times) in enumerate(zip(rows, queries)):
                right[i] = np.searchsorted(row, times, side="right")
        else:
            import jax

            right = jax.vmap(lambda p, q: xp.searchsorted(p, q, side="right"))(
                rows, queries
            )
        right = right.reshape(t.shape)
    return (right - 1).clip(0, prefix.shape[-1] - 2)


def _stop_gradient(xp, a):
    if xp is np:
        return a
    if xp.__name__ == "torch":
        return a.detach()
    from jax import lax

    return lax.stop_gradient(a)


def _speeds(xp, x):
    moving = x > 0
    return xp.where(moving, xp.sqrt(xp.where(moving, x, 1.0)), 0.0)


def _prefix(xp, dt, profile):
    ends = xp.cumsum(dt, -1)
    if profile.shape[-1] != dt.shape[-1] + 1:
        ends = xp.concatenate((ends[..., :-1], profile[..., -1:]), -1)
    return xp.concatenate((xp.zeros_like(dt[..., :1]), ends), -1)


def _valid_profiles(xp, s, profile):
    s, profile = _stop_gradient(xp, s), _stop_gradient(xp, profile)
    k = s.shape[-1]
    x = profile[..., :k]
    ok = xp.isfinite(profile).all(-1) & xp.isfinite(s).all(-1) & (x >= 0).all(-1)
    s = xp.where(ok[..., None], s, 0.0)
    x = xp.where(ok[..., None], x, 0.0)
    ds = s[..., 1:] - s[..., :-1]
    v = _speeds(xp, x)
    speed = (v[..., :-1] + v[..., 1:]) * 0.5
    limit = xp.finfo(s.dtype).max
    time_limit = limit * speed.clip(0.0, 1.0)
    ok = ok & ((ds > 0) & (ds <= time_limit) & (speed > 0)).all(-1)
    dt = xp.where(ok[..., None], ds, 0.0) / xp.where(ok[..., None], speed, 1.0)
    ok = ok & ((dt > 0) & (dt <= time_limit)).all(-1)
    if profile.shape[-1] == k:
        delta = xp.abs(x[..., 1:] - x[..., :-1])
        ratio_limit = limit * ds.clip(0.0, 1.0)
        ok = ok & (delta <= ratio_limit).all(-1)
        ratio = xp.where(ok[..., None], delta, 0.0) / xp.where(ok[..., None], ds, 1.0)
        ok = ok & (ratio <= ratio_limit).all(-1)
    prefix = _prefix(xp, xp.where(ok[..., None], dt, 0.0), profile)
    return (
        ok & xp.isfinite(prefix[..., -1]) & (prefix[..., 1:] > prefix[..., :-1]).all(-1)
    )


def _stage_data(xp, s, profile, speeds=None):
    k = s.shape[-1]
    ok = _valid_profiles(xp, s, profile)
    s = xp.where(ok[..., None], s, 0.0)
    profile = xp.where(ok[..., None], profile, 0.0)
    x = profile[..., :k]
    x = xp.where(x > 0, x, 0.0)
    v = _speeds(xp, x) if speeds is None else xp.where(ok[..., None], speeds, 0.0)
    ds = s[..., 1:] - s[..., :-1]
    speed = (v[..., :-1] + v[..., 1:]) * 0.5
    dt = ds / xp.where(ok[..., None], speed, 1.0)
    prefix = _prefix(xp, dt, profile)
    if profile.shape[-1] == k:
        u = (x[..., 1:] - x[..., :-1]) / xp.where(ok[..., None], ds, 1.0) * 0.5
    else:
        u = profile[..., k:-1]
    return ok, v, prefix, u


def evaluate(s, profile, t, *, _speeds_override=None):
    """s[..., K], profile[..., K] = x or profile[..., 2K] = [x, u, T], t[..., Q] or scalar.
    Packed T defines the final knot. Packed u and T must be solver-consistent.
    Zero x denotes a fixed stop. Invalid outputs are zero with false validity masks.
    """
    xp = _namespace(profile)
    if any(_namespace(a) is not xp or a.dtype != profile.dtype for a in (s, t)):
        raise TypeError("expected matching array backends and dtypes")
    if profile.dtype not in (xp.float32, xp.float64):
        raise TypeError("expected float32 or float64")
    if xp.__name__ == "torch" and (
        s.device != profile.device or t.device != profile.device
    ):
        raise ValueError("expected arrays on the same device")
    if not s.ndim or s.shape[-1] < 2:
        raise ValueError("expected at least two grid nodes")
    k = s.shape[-1]
    if not profile.ndim or profile.shape[-1] not in (k, 2 * k):
        raise ValueError("expected squared speeds or packed solver output")
    scalar = t.ndim == 0
    if scalar:
        t = t.reshape(1)
    batch = np.broadcast_shapes(s.shape[:-1], profile.shape[:-1], t.shape[:-1])
    s, profile, t = (xp.broadcast_to(a, batch + a.shape[-1:]) for a in (s, profile, t))

    ok, v, prefix, u = _stage_data(xp, s, profile, _speeds_override)
    total = prefix[..., -1]
    valid = ok[..., None] & xp.isfinite(t) & (t >= 0) & (t <= total[..., None])
    t = xp.where(valid, t, 0.0)
    i = _segments(xp, prefix, t)

    take = xp.take_along_dim if xp.__name__ == "torch" else xp.take_along_axis

    def gather(a, index=i):
        return xp.where(valid, take(a, index, -1), 0.0)

    r = t - gather(prefix)
    a = gather(u)
    velocity = gather(v)
    final_stop = (i == k - 2) & (a < 0) & (r > 0) & (velocity + a * r <= 0)
    terminal = valid & ((t == total[..., None]) | final_stop)
    offset = xp.where(terminal, t - total[..., None], r)
    velocity = xp.where(terminal, v[..., -1:], velocity)
    origin = xp.where(terminal, s[..., -1:], gather(s))
    position = origin + (velocity + 0.5 * a * offset) * offset
    w = velocity + a * offset
    switch = (r == 0) & (a != gather(u, (i - 1).clip(0, k - 2)))
    nonsmooth = valid & ((t == 0) | (t == total[..., None]) | switch)
    if scalar:
        position, w, a, nonsmooth, valid = (
            z[..., 0] for z in (position, w, a, nonsmooth, valid)
        )
    return Clock(position, w, a, total, prefix, nonsmooth, valid, ok)
