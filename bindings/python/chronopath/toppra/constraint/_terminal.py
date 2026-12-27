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


def _certified_projection(projection, linear, cones, dtype):
    lo, hi = map(dtype, projection)
    if lo > hi:
        return None

    def certified(value):
        return _certify_terminal_u(float(value), linear, cones)

    mid = dtype(lo / 2 + hi / 2) if isfinite(hi) else max(lo, dtype(1))
    anchor = next((v for v in (mid, lo, hi) if isfinite(v) and certified(v)), None)
    if anchor is None:
        raise ArithmeticError("unresolved terminal projection")

    def inward(edge):
        if not isfinite(edge) or certified(edge):
            return edge
        adjacent = np.nextafter(edge, anchor)
        if certified(adjacent):
            return adjacent
        inside = anchor
        while True:
            candidate = dtype(edge / 2 + inside / 2)
            if candidate == edge or candidate == inside:
                return inside
            if certified(candidate):
                inside = candidate
            else:
                edge = candidate

    return float(inward(lo)), float(inward(hi))
