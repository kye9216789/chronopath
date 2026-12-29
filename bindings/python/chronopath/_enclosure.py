"""Outward binary64 boxes for offline continuous checks."""

import numpy as np

from ._continuous import boxes, checked_box


def point(v):
    return v, v


def add(a, b):
    def endpoint(x, y, d):
        value = x + y
        return np.where((x == 0) | (y == 0), value, np.nextafter(value, d))

    return endpoint(a[0], b[0], -np.inf), endpoint(a[1], b[1], np.inf)


def neg(a):
    return -a[1], -a[0]


def mul(a, b):
    products = [x * y for x in a for y in b]
    exact = [(x == 0) | (y == 0) | (abs(x) == 1) | (abs(y) == 1) for x in a for y in b]

    def extrema(direction, reduce):
        return reduce(
            [
                np.where(e, p, np.nextafter(p, direction))
                for p, e in zip(products, exact)
            ],
            axis=0,
        )

    return extrema(-np.inf, np.min), extrema(np.inf, np.max)


def total(a):
    lo, hi = a
    result = point(0.0)
    for x, y in zip(np.moveaxis(lo, -1, 0), np.moveaxis(hi, -1, 0)):
        result = add(result, (x, y))
    return result


def inside(value, band):
    lo, hi = value
    return np.all(lo >= band[1][..., 0]) and np.all(hi <= band[0][..., 1])


def canonical(fields, u, x, conic):
    a, b, c, matrix, *rest = fields
    if any(
        band is not None and not inside(v, band) for v, band in zip((u, x), fields[-2:])
    ):
        return False
    if a is None:
        return True
    y = add(add(mul(a, u), mul(b, x)), c)
    if not conic:
        lhs = total(mul(matrix, tuple(v[None, :] for v in y)))
        return np.all(lhs[1] <= rest[0][0])
    t = neg(y)
    if np.any(t[0] < 0):
        return False
    p, q, r = [(matrix[0][:, j], matrix[1][:, j]) for j in range(3)]
    z = add(add(mul(p, u), mul(q, x)), r)
    return np.all(total(mul(z, z))[1] <= mul(t, t)[0])


def tangent(poly, left, right):
    knots, p = poly
    first = np.searchsorted(knots[1:-1], left, side="right")
    last = np.searchsorted(knots[1:-1], right, side="right")
    slopes = []
    for j in range(first, last + 1):
        t = add((max(left, knots[j]), min(right, knots[j + 1])), point(-knots[j]))
        acc = point(0.0)
        for power in range(4, 0, -1):
            acc = add(mul(acc, t), mul(point(power), point(p[j, :, power - 1])))
        slopes.append(acc)
    return np.min([v[0] for v in slopes], axis=0), np.max(
        [v[1] for v in slopes], axis=0
    )


def state(grid, values, u, execution, left, right):
    start, end = grid
    x0, x1 = values
    x = min(x0, x1), max(x0, x1)
    offset = add((left, right), point(-start))
    if x0 != x1:
        span = add(point(end), point(-start))
        if span[0] <= 0:
            raise FloatingPointError
        ratio = mul(
            offset,
            (np.nextafter(1 / span[1], -np.inf), np.nextafter(1 / span[0], np.inf)),
        )
        nominal = add(point(x0), mul(ratio, add(point(x1), point(-x0))))
        if left <= end:
            x = max(x[0], nominal[0]), min(x[1], nominal[1])
    if execution is not None:
        clock = add(execution, mul(mul(point(2.0), u), offset))
        x = min(x[0], clock[0]), max(x[1], clock[1])
    if not np.isfinite(x).all() or x[1] < max(0, x[0]):
        raise FloatingPointError
    return max(0, x[0]), x[1]


def prove(path, poly, grid, values, rate, execution, right, z, fields, row, depth):
    def visit(left, right, remaining):
        selection = slice(z.searchsorted(left), z.searchsorted(right, side="right"))
        if row.conic is None:
            band = checked_box(row.bounds(left, right), fields[selection], bound=True)
        else:
            raw = boxes(row, path, left, right, fields, selection)
        u = point(rate)
        x = state(grid, values, u, execution, left, right)
        if row.conic is None:
            speed = (
                max(0, np.nextafter(np.sqrt(x[0]), -np.inf)),
                np.nextafter(np.sqrt(x[1]), np.inf),
            )
            safe = inside(mul(tangent(poly, left, right), speed), band)
        elif row.constant:
            safe = all(canonical(raw, u, point(endpoint), row.conic) for endpoint in x)
        else:
            safe = canonical(raw, u, x, row.conic)
        if safe:
            return True
        mid = left + (right - left) / 2
        return (
            remaining > 0
            and left < mid < right
            and visit(left, mid, remaining - 1)
            and visit(mid, right, remaining - 1)
        )

    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        try:
            return visit(grid[0], right, depth)
        except (FloatingPointError, OverflowError):
            return False
