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


def _certify_terminal_u(x_val, terminal_linear, terminal_cones):
    x = Fraction(x_val)
    bounds = (-inf, inf)
    for a, b, lo, hi in terminal_linear:
        a, offset = Fraction(a), Fraction(b) * x
        if hi != inf:
            bounds = _clip(bounds, a, Fraction(hi) - offset)
        if lo != -inf:
            bounds = _clip(bounds, -a, offset - Fraction(lo))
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
    return None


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
        (a, b, 0, [(u, v, 0) for u, v, _ in matrix])
        for a, b, _, matrix in cones
    ]
    return _certify_terminal_u(1, homogeneous, directions)


def _anchor_probes(lo, hi, unbounded, dtype):
    if unbounded:
        while lo < hi:
            lo = float(dtype(min(hi, lo + max(lo, 1.0))))
            yield lo
    else:
        subdivisions = 16
        for i in range(1, subdivisions):
            yield float(dtype(lo + (hi - lo) * (i / subdivisions)))


def _certified_projection(projection, linear, cones, dtype, hints):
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

    points = {float(dtype(max(0.0, x))) for x in seeds() if isfinite(x) and lo <= x <= hi}
    inside = [x for x in points if certified(x)]
    if not inside:
        independent = [row for row in linear if not row[1]]
        constant = [row for row in cones if not row[1] and not row[3][:, 1].any()]
        if _certify_terminal_u(0, independent, constant) is False:
            return None
        for x in _anchor_probes(lo, hi, outer_hi == inf, dtype):
            if certified(x):
                inside.append(x)
                break
        else:
            raise ArithmeticError("unresolved terminal projection")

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
            raise ArithmeticError("unresolved terminal recession")
        if unbounded:
            return lower, inf
    return lower, boundary(max(inside), hi)
