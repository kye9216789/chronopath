from numbers import Real

from . import Problem


def _stop_gradient(value, xp):
    if xp.__name__ == "torch":
        return value.detach()
    if xp.__name__ == "jax.numpy":
        from jax import lax

        return lax.stop_gradient(value)
    return value


def _constant_rows(feasible, zero, xp):
    one = xp.ones_like(zero)
    return xp.stack((zero, zero, xp.where(feasible, -one, one), one + one), -1)


def velocity_rows(q_s, lo, hi, *, xp):
    zero = xp.zeros_like(q_s)
    lo, hi = (
        x if getattr(x, "shape", None) == q_s.shape else zero + x for x in (lo, hi)
    )
    if lo.shape != q_s.shape or hi.shape != q_s.shape:
        raise ValueError("velocity bounds must broadcast to the tangent shape")
    one = xp.ones_like(q_s)
    forward = q_s > 0
    lower = xp.maximum(zero, xp.where(forward, lo, -hi))
    upper = xp.where(forward, hi, -lo)
    finite = xp.isfinite(q_s) & xp.isfinite(lo) & xp.isfinite(hi)
    active = finite & (q_s != 0) & (lower <= upper) & (lo <= hi)
    scale = xp.maximum(xp.abs(q_s), xp.maximum(xp.abs(lo), xp.abs(hi)))
    effective = xp.maximum(xp.abs(q_s), upper)
    power = 63 if q_s.dtype == xp.float32 else 511
    tiny = 2.0**-power
    scale = xp.where(effective < scale * tiny, effective, scale)
    scale = _stop_gradient(xp.where(active, scale, one), xp)
    tangent, low, high = (
        xp.where(active, x, zero) / scale for x in (q_s, lower, upper)
    )
    boost = (
        (xp.abs(tangent) < tiny)
        | ((low > 0) & (low < tiny))
        | ((high > 0) & (high < tiny))
    )
    factor = xp.where(boost, one * 2.0 ** (power - 3), one)
    tangent, low, high = (x * factor for x in (tangent, low, high))
    coefficient = tangent * tangent
    lower_sq = low * low
    active = active & (coefficient > 0) & ((lower <= 0) | (lower_sq > 0))
    rows = xp.stack((zero, coefficient, lower_sq, high * high), -1)
    constant = _constant_rows(finite & (q_s == 0) & (lo <= 0) & (hi >= 0), zero, xp)
    return xp.where(active[..., None], rows, constant)


def linear_rows(a, b, c, lo, hi, *, xp):
    zero = xp.zeros_like(a)
    return xp.stack((a, zero + b, zero + (lo - c), zero + (hi - c)), -1)


def _endpoint(speed, zero, xp):
    if isinstance(speed, str):
        if speed not in ("stop", "free"):
            raise ValueError("expected 'stop', 'free' or a positive speed")
        return speed, zero
    if isinstance(speed, Real) and speed == 0:
        return "stop", zero
    speed = zero + speed
    if speed.shape != zero.shape:
        raise ValueError("expected one speed per batch lane")
    return "fixed", speed


def _velocity_nodes(velocity, endpoints, xp):
    q_s, lo, hi = velocity
    zero = xp.zeros_like(q_s)
    lo, hi = zero + lo, zero + hi
    limits = velocity_rows(q_s, lo, hi, xp=xp)

    def boundary(i, kind, speed):
        if kind == "free":
            return limits[..., i, :, :]
        value = q_s[..., i, :] * speed[..., None]
        lower, upper = lo[..., i, :], hi[..., i, :]
        valid = xp.isfinite(value) & xp.isfinite(lower) & xp.isfinite(upper)
        return _constant_rows(
            valid & (lower <= value) & (value <= upper), zero[..., i, :], xp
        )

    first = boundary(0, *endpoints[0])
    last = boundary(-1, *endpoints[1])
    return first, xp.concatenate((limits[..., 1:-1, :, :], last[..., None, :, :]), -3)


def _isolate_invalid(parameters, fixed_count, xp):
    fixed = parameters[..., :fixed_count]
    rows = parameters[..., fixed_count:].reshape((*parameters.shape[:-1], -1, 4))
    a, b, lo, hi = (rows[..., i] for i in range(4))
    impossible = (lo > hi) | ((a == 0) & (b == 0) & ((lo > 0) | (hi < 0)))
    invalid = xp.any(impossible, -1) | ~xp.all(xp.isfinite(parameters), -1)
    if fixed_count:
        invalid = invalid | xp.any(fixed <= 0, -1)
    return xp.where(invalid[..., None], _stop_gradient(parameters, xp), parameters)


def compile_constraints(
    nodes,
    *,
    velocity=None,
    linear=None,
    start="stop",
    end="stop",
    discretization="interpolation",
    xp,
    **options,
):
    nodes = tuple(nodes)
    if len(nodes) < 2 or (velocity is None and linear is None):
        raise ValueError("expected at least two nodes and one constraint family")
    if discretization not in ("collocation", "interpolation"):
        raise ValueError("expected collocation or interpolation")
    reference = (velocity if velocity is not None else linear)[0]
    if reference.dtype not in (xp.float32, xp.float64):
        raise TypeError("expected float32 or float64 coefficients")
    batch = reference.shape[:-2]
    for family in (velocity, linear):
        if family is not None:
            a = family[0]
            if a.ndim < 2 or a.shape[:-1] != (*batch, len(nodes)) or not a.shape[-1]:
                raise ValueError("expected (..., nodes, rows) coefficients")
    zero = xp.zeros_like(reference[..., 0, 0])
    endpoints = [_endpoint(speed, zero, xp) for speed in (start, end)]
    kinds = (endpoints[0][0],) + ("free",) * (len(nodes) - 2) + (endpoints[1][0],)
    prefix = []
    for kind, speed in endpoints:
        if kind == "fixed":
            safe = xp.where(xp.isfinite(speed) & (speed > 0), speed, zero)
            prefix.append((safe * safe)[..., None])
    stages = []
    sides = []
    rows = ()
    if linear is not None:
        affine = linear_rows(*linear, xp=xp)
        stages.append(affine[..., :-1, :, :])
        sides.extend([False] * affine.shape[-2])
        if discretization == "interpolation":
            stages.append(affine[..., 1:, :, :])
            sides.extend([True] * affine.shape[-2])
    if velocity is not None:
        first, rest = _velocity_nodes(velocity, endpoints, xp)
        prefix.append(first.reshape((*batch, -1)))
        rows = ((0, False),) * first.shape[-2]
        stages.append(rest)
        sides.extend([True] * first.shape[-2])
    rows += tuple((i, right) for i in range(len(nodes) - 1) for right in sides)
    spec = Problem(nodes, kinds, rows, **options)
    body = xp.concatenate(stages, -2).reshape((*batch, -1))
    parameters = xp.concatenate((*prefix, body), -1)
    if xp.__name__ == "jax.numpy" and spec.backend == "cpu":
        parameters = _isolate_invalid(parameters, kinds.count("fixed"), xp)
    return spec, parameters
