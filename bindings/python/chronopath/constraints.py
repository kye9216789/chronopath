from collections.abc import Sequence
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


def _broadcast(value, reference, xp):
    if isinstance(value, Real):
        return xp.full_like(reference, value)
    return xp.broadcast_to(value, reference.shape)


def _bits(value, xp):
    integer = xp.int32 if value.dtype == xp.float32 else xp.int64
    if xp.__name__ == "jax.numpy":
        from jax import lax

        return lax.bitcast_convert_type(value, integer)
    return value.view(integer)


def _decompose(values, precision, bias, xp):
    bits = _bits(values, xp)
    hidden = 1 << precision
    fraction = bits & (hidden - 1)
    exponent = (bits >> precision) & (2 * bias + 1)
    normalized = _bits(
        fraction.to(values.dtype)
        if xp.__name__ == "torch"
        else fraction.astype(values.dtype),
        xp,
    )
    mantissa = hidden | xp.where(exponent == 0, normalized & (hidden - 1), fraction)
    power = (
        xp.where(
            exponent == 0, (normalized >> precision) + 1 - precision - bias, exponent
        )
        - bias
    )
    unit = xp.ones_like(bits)
    sign = xp.where(bits < 0, -unit, unit)
    sign = xp.where((exponent == 0) & (fraction == 0), xp.zeros_like(bits), sign)
    return sign, power, mantissa, exponent <= 2 * bias


def _product_mantissa(a, b, precision, xp):
    half = precision // 2
    mask = (1 << half) - 1
    a_hi, a_lo = a >> half, a & mask
    b_hi, b_lo = b >> half, b & mask
    low = a_lo * b_lo
    middle = a_hi * b_lo + a_lo * b_hi + (low >> half)
    high = a_hi * b_hi + (middle >> half)
    aligned = high >> (precision % 2)
    carry = aligned >= (2 << precision)
    mantissa = xp.where(carry, aligned >> 1, aligned)
    discarded = ((low | middle) & mask) != 0
    if precision % 2:
        discarded = discarded | ((high & 1) != 0)
    discarded = discarded | (carry & ((aligned & 1) != 0))
    return xp.where(discarded, 2 * mantissa + 1, 2 * mantissa), carry


def _endpoint_feasible(tangent, speed, lower, upper, xp):
    speed = xp.broadcast_to(speed[..., None], tangent.shape)
    values = xp.stack((tangent, speed, lower, upper), -1)
    precision, bias = (23, 127) if values.dtype == xp.float32 else (52, 1023)
    sign, exponent, mantissa, finite = _decompose(values, precision, bias, xp)
    product, carry = _product_mantissa(
        mantissa[..., 0], mantissa[..., 1], precision, xp
    )
    product_sign = sign[..., 0] * sign[..., 1]
    power = exponent[..., 0] + exponent[..., 1]
    offset = 4 * bias
    key = product_sign * (xp.where(carry, power + 1, power) + offset)
    tail = product_sign * product
    bound_keys = sign[..., 2:] * (exponent[..., 2:] + offset)
    bound_tails = sign[..., 2:] * (2 * mantissa[..., 2:])
    lo, hi = bound_keys[..., 0], bound_keys[..., 1]
    above = (key > lo) | ((key == lo) & (tail >= bound_tails[..., 0]))
    below = (key < hi) | ((key == hi) & (tail <= bound_tails[..., 1]))
    return xp.all(finite, -1) & above & below


def velocity_rows(q_s, lo, hi, *, xp):
    if xp.__name__ == "numpy" and q_s.ndim == 3 and q_s.dtype == xp.float64 and hasattr(lo, "shape") and hasattr(hi, "shape"):
        bound = xp.where(q_s >= 0, hi, -lo)
        if ((lo <= 0).all() and (hi >= 0).all() and xp.isfinite(bound).all()
                and xp.max(xp.abs(q_s)) < 1e150 and xp.max(bound) < 1e150
                and ((q_s == 0) | (xp.abs(q_s) > 1e-150)).all()
                and ((bound == 0) | (bound > 1e-150)).all()):
            rows = xp.zeros((*q_s.shape, 4))
            rows[..., 1] = q_s * q_s
            rows[..., 3] = bound * bound
            return rows
    zero = xp.zeros_like(q_s)
    lo, hi = (_broadcast(x, q_s, xp) for x in (lo, hi))
    one = xp.ones_like(q_s)
    forward = q_s > 0
    lower = xp.maximum(zero, xp.where(forward, lo, -hi))
    upper = xp.where(forward, hi, -lo)
    finite = xp.isfinite(q_s) & xp.isfinite(lo) & xp.isfinite(hi)
    active = finite & (q_s != 0) & (lower <= upper) & (lo <= hi)
    scale = xp.maximum(xp.abs(q_s), upper)
    power = 63 if q_s.dtype == xp.float32 else 511
    tiny = 2.0**-power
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
    return xp.stack((a, *(_broadcast(x, a, xp) for x in (b, lo - c, hi - c))), -1)


def _endpoint(speed, zero, xp):
    if isinstance(speed, str):
        if speed not in ("stop", "free"):
            raise ValueError("expected 'stop', 'free' or a positive speed")
        return speed, zero
    if isinstance(speed, Real) and speed == 0:
        return "stop", zero
    return "fixed", _broadcast(speed, zero, xp)


def _velocity_nodes(velocity, endpoints, xp):
    q_s, lo, hi = velocity
    zero = xp.zeros_like(q_s)
    lo, hi = (_broadcast(x, q_s, xp) for x in (lo, hi))
    limits = velocity_rows(q_s, lo, hi, xp=xp)

    def boundary(i, kind, speed):
        if kind == "free":
            return limits[..., i, :, :]
        valid = _endpoint_feasible(
            q_s[..., i, :], speed, lo[..., i, :], hi[..., i, :], xp
        )
        return _constant_rows(valid, zero[..., i, :], xp)

    first = boundary(0, *endpoints[0])
    last = boundary(-1, *endpoints[1])
    return first, xp.concatenate((limits[..., 1:-1, :, :], last[..., None, :, :]), -3)


def compile_constraints(
    nodes,
    *,
    velocity=None,
    linear=None,
    start="stop",
    end="stop",
    discretization="interpolation",
    xp,
    check_terminal=False,
    _problem_points=False,
    **options,
):
    """Pack rows, optionally returning a third, terminal feasibility mask.

    Collocation alone samples left endpoints. With check_terminal=True the
    final linear rows must also admit one common independent acceleration
    at the prescribed end speed. Interpolation already includes those rows.
    """
    nodes = tuple(nodes)
    if len(nodes) < 2 or (velocity is None and linear is None):
        raise ValueError("expected at least two nodes and one constraint family")
    if discretization not in ("collocation", "interpolation"):
        raise ValueError("expected collocation or interpolation")
    reference = (velocity if velocity is not None else linear)[0]
    for v in (start, end):
        if isinstance(v, Sequence) and not isinstance(v, (str, tuple)):
            raise ValueError("expected a tuple of endpoint bounds")
    host_problem = xp.__name__ == "numpy" and "mu" not in options and not check_terminal
    mu = options.setdefault("mu", Problem.mu)
    if mu > 0 and any(
        isinstance(v, tuple)
        or isinstance(v, str) and v == "free" and not host_problem
        or hasattr(v, "ndim") and reference.dtype == xp.float64 and not _problem_points
        for v in (start, end)
    ):
        from ._smooth_v2 import pack, validate_arrays

        if options.pop("quadratic", False) is not False:
            raise ValueError("quadratic costs are unsupported with smooth endpoint bounds")
        if "iterations" in options:
            if "max_iterations" in options:
                raise ValueError("specify only one iteration limit")
            options["max_iterations"] = options.pop("iterations")
        validate_arrays(
            options.get("backend", "cpu"), reference, *(linear or ()), *(velocity or ())
        )
        blocks = []
        if linear is not None:
            blocks.append((discretization, linear_rows(*linear, xp=xp), None))
        if velocity is not None:
            blocks.append(("node", velocity_rows(*velocity, xp=xp), None))
        spec, p = pack(nodes, blocks, start, end, **options)
        return (spec, p, None) if check_terminal else (spec, p)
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
    packed = xp.concatenate((*prefix, body), -1)
    if not check_terminal:
        return spec, packed
    feasible = xp.ones_like(zero, dtype=xp.bool)
    if discretization == "collocation" and linear is not None:
        kind, speed = endpoints[1]
        if kind == "free":
            raise ValueError("terminal collocation requires a prescribed end speed")
        a, b, c, lo, hi = linear
        final = xp.stack(
            tuple(_broadcast(v, a, xp)[..., -1, :] for v in (a, b, lo, hi)), -1
        )
        feasible = terminal_feasible(
            final, speed * speed, xp=xp, c=_broadcast(c, a, xp)[..., -1, :]
        )
    return spec, packed, feasible


def _multiply_digits(digits, factor, width):
    """Error-free radix product with a two-digit significand, low digit first."""
    mask = (1 << width) - 1
    low, high = factor & mask, factor >> width
    carry = 0
    result = []
    for digit in digits:
        value = digit * low + carry
        result.append(value & mask)
        carry = digit * high + (value >> width)
    return (*result, carry & mask, carry >> width)


def _nonnegative_products(factors, xp):
    """Certify the sign of a sum of signed triple products.

    Integer expansions avoid fused multiply-add and reassociation. Each
    significand fits in two digits with room for carries in a signed word.
    Align six-digit products in ten digits. Charge one low unit for any
    negative term that could lose bits below this window, so an unresolved
    cancellation cannot certify feasibility.
    """
    precision, bias, width = (
        (23, 127, 14) if factors.dtype == xp.float32 else (52, 1023, 30)
    )
    signs, powers, mantissas, finite = _decompose(factors, precision, bias, xp)
    sign = signs[..., 0] * signs[..., 1] * signs[..., 2]
    power = powers[..., 0] + powers[..., 1] + powers[..., 2]
    mask = (1 << width) - 1
    first = mantissas[..., 0]
    digits = (first & mask, first >> width)
    for i in (1, 2):
        digits = _multiply_digits(digits, mantissas[..., i], width)

    zero = xp.zeros_like(sign)
    words = xp.stack((zero, *digits, zero), -1)
    cancel = (
        (sign[..., :3] == -sign[..., 3:])
        & (power[..., :3] == power[..., 3:])
        & (words[..., :3, :] == words[..., 3:, :]).all(-1)
    )
    sign = xp.where(xp.concatenate((cancel, cancel), -1), zero, sign)
    peak = xp.amax(xp.where(sign == 0, -4 * bias, power), -1)
    gap = peak[..., None] - power
    positions = xp.stack(tuple(zero + i for i in range(-4, 7)), -1)
    indices = xp.clip(positions + (gap // width)[..., None] + 1, 0, 7)
    if xp.__name__ == "torch":
        aligned = xp.gather(words, -1, indices.long())
    else:
        aligned = xp.take_along_axis(words, indices, -1)
    shift = (gap % width)[..., None]
    chunks = (aligned[..., :-1] >> shift) | (
        (aligned[..., 1:] << (width - shift)) & mask
    )
    totals = xp.sum(chunks * sign[..., None], -2, dtype=sign.dtype)
    carry = xp.sum(
        xp.where(gap > 4 * width, xp.minimum(sign, zero), zero), -1, dtype=sign.dtype
    )
    for i in range(10):
        carry = (totals[..., i] + carry) >> width
    return finite.all(-1).all(-1) & (carry >= 0)


def terminal_feasible(rows, x, *, xp, c=0.0):
    """Compare all lower and upper acceleration bounds before division.

    A zero coefficient paired with an active one tests the static residual.
    Supply a unit coefficient only in all-static lanes to cover that case.
    """
    if rows.ndim < 2 or rows.shape[-1] != 4 or not rows.shape[-2]:
        raise ValueError("expected (..., rows, 4) terminal coefficients")
    a, b, lo, hi = (rows[..., i] for i in range(4))
    c = _broadcast(c, a, xp)
    bits = _bits(a, xp)
    negative = bits < 0
    lower = xp.where(negative, -hi, lo)
    upper = xp.where(negative, -lo, hi)
    b, c = (xp.where(negative, -v, v) for v in (b, c))
    zero = xp.zeros_like(a[..., :1])
    magnitude = bits & xp.iinfo(bits.dtype).max
    unit = xp.where((magnitude == 0).all(-1)[..., None], 1.0, zero)
    a = xp.concatenate((magnitude.view(a.dtype), unit), -1)
    lower, upper, b, c = (xp.concatenate((v, zero), -1) for v in (lower, upper, b, c))
    one = xp.ones_like(a)
    x = xp.broadcast_to(_broadcast(x, a[..., 0], xp)[..., None], a.shape)
    scale = xp.stack((one, one, x), -1)

    def products(bound, offset, slope):
        terms = xp.stack((bound, offset, slope), -1)
        broadcast = (
            xp.broadcast_tensors if xp.__name__ == "torch" else xp.broadcast_arrays
        )
        return xp.stack(
            broadcast(
                terms[..., :, None, :], scale[..., :, None, :], a[..., None, :, None]
            ),
            -1,
        )

    positive = products(upper, -c, -b)
    negative = xp.swapaxes(products(-lower, c, b), -4, -3)
    factors = xp.concatenate((positive, negative), -2)
    return _nonnegative_products(factors, xp).all(-1).all(-1)
