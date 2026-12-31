"""Outward binary64 boxes for offline continuous checks."""

from bisect import bisect_left, bisect_right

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


def reciprocal(interval):
    lo, hi = interval
    if not 0 < lo <= hi or not np.isfinite(hi):
        raise FloatingPointError
    return np.nextafter(1 / hi, -np.inf), np.nextafter(1 / lo, np.inf)


def total(a):
    lo, hi = a
    result = point(0.0)
    for x, y in zip(np.moveaxis(lo, -1, 0), np.moveaxis(hi, -1, 0)):
        result = add(result, (x, y))
    return result


def inside(value, band):
    lo, hi = value
    return np.all(lo >= band[1][..., 0]) and np.all(hi <= band[0][..., 1])


def linear(y, matrix, rhs, u, x, axes):
    lhs = total(mul(matrix, tuple(v[None, :] for v in y)))
    if axes is None:
        return np.all(lhs[1] <= rhs[0])
    t = add(rhs, neg(lhs))
    if np.any(t[0] < 0):
        return False
    z = mul(point(axes), tuple(np.array([a, b, 1.0]) for a, b in zip(u, x)))
    return np.all(total(mul(z, z))[1] <= mul(t, t)[0])


def canonical(fields, u, x, conic, axes=None):
    a, b, c, matrix, *rest = fields
    if any(
        band is not None and not inside(v, band) for v, band in zip((u, x), fields[-2:])
    ):
        return False
    if a is None:
        return True
    y = add(add(mul(a, u), mul(b, x)), c)
    if not conic:
        return linear(y, matrix, rest[0], u, x, axes)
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


def prove_enclosed(
    path, grid, values, rate, execution, right, z, jets, limits, extended, depth
):
    """Return the first unresolved leaf’s sources, () on proof or None on arithmetic failure."""

    def visit(left, right, remaining):
        selection = slice(z.searchsorted(left), z.searchsorted(right, side="right"))
        d, c = path._boxes(left, right, (jet[selection] for jet in jets))
        x = state(grid, values, u, execution, left, right)
        w = (
            max(0.0, np.nextafter(np.sqrt(x[0]), -np.inf)),
            np.nextafter(np.sqrt(x[1]), np.inf),
        )
        velocity = mul(d, w)
        du = mul(d, u)
        accelerations = add(mul(c, x), du), add(mul(mul(c, w), w), du)
        failed = []
        if "vlim" in limits and not inside(velocity, point(limits["vlim"])):
            failed.append("vlim")
        if "alim" in limits and not all(
            inside(y, point(limits["alim"])) for y in accelerations
        ):
            failed.append("alim")
        for row, fields, _ in extended:
            if row.conic is None:
                band = checked_box(
                    row.bounds(left, right), fields[selection], bound=True, strict=True
                )
                safe = inside(velocity, band)
            elif row.acceleration:
                matrix, rhs = point(fields[3][0]), point(fields[4][0])
                safe = all(
                    linear(y, matrix, rhs, u, x, row.axes) for y in accelerations
                )
            else:
                raw = boxes(row, path, left, right, fields, selection)
                safe = canonical(raw, u, x, row.conic, row.axes)
            if not safe:
                failed.append(row.index)
        if not failed:
            return ()
        mid = left + (right - left) / 2
        if remaining > 0 and left < mid < right:
            return visit(left, mid, remaining - 1) or visit(mid, right, remaining - 1)
        return tuple(failed)

    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        try:
            u = point(rate)
            if values[0] != values[1]:
                span = add(point(grid[1]), point(-grid[0]))
                delta = add(point(values[1]), point(-values[0]))
                nominal = mul(delta, reciprocal(mul(point(2.0), span)))
                u = min(nominal[0], rate), max(nominal[1], rate)
            elif rate != 0:
                u = min(0.0, rate), max(0.0, rate)
            if not np.isfinite(u).all():
                return None
            first = bisect_right(path.breaks, grid[0])
            last = bisect_left(path.breaks, right)
            knots = [grid[0], *path.breaks[first:last], right]
            for a, b in zip(knots, knots[1:]):
                if failed := visit(a, b, depth):
                    return failed
            return ()
        except (FloatingPointError, OverflowError):
            return None
