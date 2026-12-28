from fractions import Fraction
from math import inf, isqrt, isfinite

import numpy as np


def _sqrt_bounds(value, bits):
    n, d = value.as_integer_ratio()
    root = isqrt(n * d)
    if root * root == n * d:
        exact = Fraction(root, d)
        return exact, exact
    scale = 1 << max(0, bits + (d.bit_length() - n.bit_length()) // 2)
    floor = isqrt(n * scale**2 // d)
    return Fraction(floor, scale), Fraction(floor + 1, scale)


def _clip(interval, a, rhs):
    lo, hi = interval
    if a > 0:
        hi = min(hi, rhs / a)
    elif a < 0:
        lo = max(lo, rhs / a)
    elif rhs < 0:
        return inf, -inf
    return lo, hi


def _quadratic_intervals(a, b, c, bits):
    if not a:
        return [_clip((-inf, inf), -b, c)]
    disc = b * b - 4 * a * c
    if disc < 0 or (disc == 0 and a > 0):
        return [(-inf, inf)] if a > 0 else []
    low, high = _sqrt_bounds(disc, bits)
    center = -b / (2 * a)
    if a < 0:
        radius = high / (-2 * a)
        return [(center - radius, center + radius)]
    radius = low / (2 * a)
    return [(-inf, center - radius), (center + radius, inf)]


def _nonneg_quad(alpha, beta, d):
    if beta >= 0:
        return alpha >= 0 or beta * beta * d >= alpha * alpha
    return alpha >= 0 and alpha * alpha >= beta * beta * d


def _quadratic_witness(bounds, quadratics):
    lo, hi = bounds
    for a, b, c in quadratics:
        if not a:
            continue
        p = -b / (2 * a)
        d = p * p - c / a
        if d <= 0:
            continue
        for sign in (-1, 1):
            if lo != -inf and not _nonneg_quad(p - lo, sign, d):
                continue
            if hi != inf and not _nonneg_quad(hi - p, -sign, d):
                continue
            if all(
                _nonneg_quad(A * (p * p + d) + B * p + C, sign * (2 * A * p + B), d)
                for A, B, C in quadratics
            ):
                return True
    return None


def _linear_slice(x, terminal_linear):
    bounds = (-inf, inf)
    for a, b, lo, hi in terminal_linear:
        a, offset = Fraction(a), Fraction(b) * x
        if hi != inf:
            bounds = _clip(bounds, a, Fraction(hi) - offset)
        if lo != -inf:
            bounds = _clip(bounds, -a, offset - Fraction(lo))
    return bounds


def _certify_terminal_u(x_val, terminal_linear, terminal_cones):
    x = Fraction(x_val)
    bounds = _linear_slice(x, terminal_linear)
    quadratics = []
    for a, b, rhs, matrix in terminal_cones:
        a, slack = Fraction(a), Fraction(rhs) - Fraction(b) * x
        bounds = _clip(bounds, a, slack)
        A, B, C = a * a, -2 * a * slack, slack * slack
        for u, v, w in matrix:
            u, q = Fraction(u), Fraction(v) * x + Fraction(w)
            A -= u * u
            B -= 2 * u * q
            C -= q * q
        quadratics.append((A, B, C))
    if bounds[0] > bounds[1]:
        return False
    for bits in (128, 512, 2048, 8192):
        intervals = [bounds]
        for polynomial in quadratics:
            allowed = _quadratic_intervals(*polynomial, bits)
            intervals = [
                (max(lo, left), min(hi, right))
                for lo, hi in intervals
                for left, right in allowed
                if max(lo, left) <= min(hi, right)
            ]
            if not intervals:
                return False
        for lo, hi in intervals:
            if lo == -inf:
                witness = min(Fraction(0), hi - 1)
            elif hi == inf:
                witness = max(Fraction(0), lo + 1)
            else:
                witness = (lo + hi) / 2
            if all((a * witness + b) * witness + c >= 0 for a, b, c in quadratics):
                return True
    return _quadratic_witness(bounds, quadratics)


def _linear_projection(rows):
    lower, upper = [], []
    bounds = (Fraction(0), inf)
    for a, b, lo, hi in rows:
        a, b = Fraction(a), Fraction(b)
        for sign, rhs in ((1, hi), (-1, -lo)):
            if rhs == inf:
                continue
            rhs = Fraction(rhs)
            if not a:
                bounds = _clip(bounds, sign * b, rhs)
            else:
                target = upper if sign * a > 0 else lower
                target.append((-b / a, rhs / (sign * a)))
    for slope, offset in lower:
        for m, k in upper:
            bounds = _clip(bounds, slope - m, k - offset)
    return bounds


def _recession(linear, cones):
    homogeneous = [
        (a, b, -inf if lo == -inf else 0, inf if hi == inf else 0)
        for a, b, lo, hi in linear
    ]
    directions = [
        (a, b, 0, [(u, v, 0) for u, v, _ in matrix]) for a, b, _, matrix in cones
    ]
    return _certify_terminal_u(1, homogeneous, directions)


def _cone_polynomial(row):
    a, b, rhs, matrix = row
    a, b, rhs = map(Fraction, (a, b, rhs))
    A, B, C = a * a, 2 * a * b, b * b
    D, E = -2 * a * rhs, -2 * b * rhs
    for column in matrix:
        u, v, w = map(Fraction, column)
        A -= u * u
        B -= 2 * u * v
        C -= v * v
        D -= 2 * u * w
        E -= 2 * v * w
    return A, B, C, D, E


def _limiting_rays(polynomials):
    for A, B, C, _, _ in polynomials:
        if not A:
            if B:
                yield -C / B, 0, 0
            continue
        p = -B / (2 * A)
        d = p * p - C / A
        if d >= 0:
            lo, hi = _sqrt_bounds(d, 128)
            for sign in (-1, 1):
                if lo == hi:
                    yield p + sign * lo, 0, 0
                else:
                    yield p, sign, d


def _parallel_empty(necessary, cones):
    polynomials = list(map(_cone_polynomial, cones))
    for p, sign, d in set(_limiting_rays(polynomials)):
        lower, upper = [], []
        for a, b, lo, hi in necessary:
            a, b = Fraction(a), Fraction(b)
            if sign or not a or a * p + b:
                continue
            if hi != inf:
                (upper if a > 0 else lower).append((Fraction(hi) / a, 0))
            if lo != -inf:
                (lower if a > 0 else upper).append((Fraction(lo) / a, 0))
        for (a, b, _, _), (A, B, C, D, E) in zip(cones, polynomials):
            if _nonneg_quad(Fraction(a) * p + Fraction(b), Fraction(a) * sign, d):
                continue
            slope = 2 * A * p + B
            if A * (p * p + d) + B * p + C or sign * slope:
                continue
            if sign and A:
                intercept = (-D / (2 * A), -sign * (D * p + E) / (2 * A * d))
                positive = sign * A > 0
            elif slope:
                intercept = (-(D * p + E) / slope, 0)
                positive = slope > 0
            else:
                continue
            (lower if positive else upper).append(intercept)
        if any(
            not _nonneg_quad(hi - lo, b - a, d) for lo, a in lower for hi, b in upper
        ):
            return True
    return False


def _unbounded_acceleration(linear, cones, sign):
    for a, _, lo, hi in linear:
        if (sign * a > 0 and hi != inf) or (sign * a < 0 and lo != -inf):
            return False
    for row in cones:
        A, B, _, D, _ = _cone_polynomial(row)
        if sign * row[0] >= 0 or A < 0:
            return False
        if not A and (sign * B < 0 or (not B and sign * D <= 0)):
            return False
    return True


def _anchor_probes(lo, hi, unbounded, dtype):
    if unbounded:
        while lo < hi:
            lo = float(dtype(min(hi, lo + max(lo, 1.0))))
            yield lo
    else:
        subdivisions = 16
        for i in range(1, subdivisions):
            yield float(dtype(lo + (hi - lo) * (i / subdivisions)))


def _trial(lo, hi):
    if lo != -inf and hi != inf:
        return (lo + hi) / 2
    if lo <= 0 <= hi:
        return Fraction(0)
    if hi == inf:
        return lo + max(abs(lo), 1)
    return hi - max(abs(hi), 1)


def _separating_cut(u, x, cones):
    largest = 0
    cut = None
    scale = 1 << 128
    for a, b, rhs, matrix in cones:
        a, b, rhs = Fraction(a), Fraction(b), Fraction(rhs)
        columns = [tuple(map(Fraction, row)) for row in matrix]
        q = [v * u + w * x + z for v, w, z in columns]
        _, radius = _sqrt_bounds(sum(t * t for t in q), 128)
        for t, (v, w, z) in zip(q, columns):
            weight = Fraction(int(scale * t / radius), scale) if radius else 0
            a += weight * v
            b += weight * w
            rhs -= weight * z
        violation = a * u + b * x - rhs
        if violation > largest:
            largest = violation
            cut = (a, b, -inf, rhs)
    return cut


def _refine_projection(projection, necessary, linear, cones, dtype):
    rows = list(necessary)
    maximum = float(np.finfo(dtype).max)
    lo, hi = projection
    for _ in range(64):
        x = (lo + hi) / 2 if hi != inf else lo + max(lo, 1)
        if x <= maximum:
            rounded = float(dtype(x))
            if _certify_terminal_u(rounded, linear, cones):
                return rounded
            if rounded != x and _certify_terminal_u(x, linear, cones):
                toward = maximum if rounded < x else 0
                neighbor = float(np.nextafter(dtype(rounded), dtype(toward)))
                if _certify_terminal_u(neighbor, linear, cones):
                    return neighbor
                break
        left, right = _linear_slice(x, rows)
        cut = _separating_cut(_trial(left, right), x, cones)
        if cut is None:
            break
        rows.append(cut)
        lo, hi = _linear_projection(rows)
        if lo > hi:
            return None
    if lo <= maximum:
        for probe in _anchor_probes(
            float(dtype(lo)), float(dtype(min(hi, maximum))), hi == inf, dtype
        ):
            if _certify_terminal_u(probe, linear, cones):
                return probe
    raise ArithmeticError("unresolved terminal projection")


def _certified_projection(projection, linear, cones, dtype, hints, necessary, endpoint):
    outer_lo, outer_hi = projection
    maximum = float(np.finfo(dtype).max)
    if outer_lo > maximum:
        raise ArithmeticError("terminal speed exceeds representable range")
    lo = float(dtype(outer_lo))
    hi = float(dtype(min(outer_hi, maximum)))
    scalar = np.dtype(dtype).type

    def certified(value):
        result = _certify_terminal_u(value, linear, cones)
        if result is None:
            raise ArithmeticError("unresolved terminal acceleration")
        return result

    def adjacent(x, toward):
        return float(np.nextafter(scalar(x), scalar(toward)))

    def seeds():
        yield from hints
        yield lo
        yield adjacent(lo, hi)
        if outer_hi != inf:
            yield hi
            yield adjacent(hi, lo)
            yield lo / 2 + hi / 2

    points = {
        float(dtype(max(0.0, x))) for x in seeds() if isfinite(x) and lo <= x <= hi
    }
    inside = [x for x in points if certified(x)]
    if not inside:
        independent = [row for row in linear if not row[1]]
        constant = [row for row in cones if not row[1] and not row[3][:, 1].any()]
        if _certify_terminal_u(0, independent, constant) is False:
            return None
        if outer_hi == inf and _parallel_empty(necessary, cones):
            return None
        anchor = _refine_projection(projection, necessary, linear, cones, dtype)
        if anchor is None:
            return None
        inside.append(anchor)

    def boundary(x, edge):
        unsigned = np.uint32 if dtype == np.float32 else np.uint64
        if x == edge or certified(edge):
            return edge
        neighbor = adjacent(edge, x)
        if certified(neighbor):
            return neighbor
        outside = adjacent(x, edge)
        while certified(outside):
            x = outside
            if edge > x:
                outside = float(dtype(min(edge, x + max(x, 1.0))))
            else:
                outside = float(dtype(max(edge, x / 2)))
        good = int(scalar(x).view(unsigned))
        bad = int(scalar(outside).view(unsigned))
        while abs(good - bad) > 1:
            mid = (good + bad) // 2
            if certified(float(unsigned(mid).view(scalar))):
                good = mid
            else:
                bad = mid
        return float(unsigned(good).view(scalar))

    lower = boundary(min(inside), lo)
    if outer_hi == inf:
        unbounded = _recession(linear, cones)
        if unbounded is None:
            if endpoint is not None:
                return endpoint, endpoint
            raise ArithmeticError("unresolved terminal recession")
        if unbounded or any(
            _unbounded_acceleration(linear, cones, sign) for sign in (-1, 1)
        ):
            return lower, inf
    return lower, boundary(max(inside), hi)
