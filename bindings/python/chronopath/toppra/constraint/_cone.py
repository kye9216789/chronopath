from fractions import Fraction
from math import frexp, ldexp
from sys import float_info

import numpy as np

from ...cone import solve_cone_reachability
from ...paths import _namespace
from ...retime import _node_rows, _sample
from ._terminal import (
    _certified_projection,
    _certify_terminal_u,
    _linear_projection,
    _sqrt_bounds,
)
from .constraint import DiscretizationType, _is_conic
from .linear_constraint import LinearConstraint


def _fixed_cone_satisfied(b, rhs, matrix, x):
    x = Fraction(x)
    slack = Fraction(rhs) - Fraction(b) * x
    norm_sq = sum((Fraction(v) * x + Fraction(w)) ** 2 for _, v, w in matrix)
    return slack >= 0 and slack**2 >= norm_sq


def _append_linear(linear, cones, i, a, b, lo, hi):
    if np.isfinite([lo, hi]).all():
        linear.append((i, "left", a, b, lo, hi))
        return
    if lo == np.inf or hi == -np.inf:
        raise ValueError("invalid infinite constraint bound")
    for sign, limit in ((1, hi), (-1, lo)):
        if np.isfinite(limit):
            cones.append(
                (i, "left", sign * a, sign * b, sign * limit, [[0.0, 0.0, 0.0]])
            )


def _hint_bound(value):
    if abs(value) == np.inf:
        return value
    return float(max(-float_info.max, min(float_info.max, value)))


def _project_terminal(rows, cones, dtype, endpoint):
    reduced = list(rows)
    general = []
    for a, b, rhs, matrix in cones:
        if matrix[:, :2].any():
            general.append((a, b, rhs, matrix))
        else:
            norm_sq = sum(Fraction(w) ** 2 for w in matrix[:, 2])
            lower, _ = _sqrt_bounds(norm_sq, 128)
            reduced.append((a, b, -np.inf, Fraction(rhs) - lower))

    necessary = list(reduced)
    for a, b, rhs, matrix in general:
        for u, v, w in matrix:
            for sign in (-1, 1):
                necessary.append(
                    (
                        Fraction(a) + sign * Fraction(u),
                        Fraction(b) + sign * Fraction(v),
                        -np.inf,
                        Fraction(rhs) - sign * Fraction(w),
                    )
                )
    lo, hi = _linear_projection(necessary)
    if lo > hi:
        return None
    if lo == hi and _certify_terminal_u(lo, rows, cones) is False:
        return None
    hints = [] if endpoint is None else [endpoint]
    if general and lo < hi:
        magnitude = max(max(abs(a), max(abs(p[:, 0]))) for a, _, _, p in general)
        magnitude = max(magnitude, max((abs(row[0]) for row in reduced), default=0))
        span = ldexp(1.0, min(500, max(0, frexp(magnitude)[1] - 1)))
        auxiliary = [(0, "left", *row) for row in general]
        linear = []
        for a, b, left, right in reduced:
            _append_linear(
                linear, auxiliary, 0, a, b, _hint_bound(left), _hint_bound(right)
            )
        for step in dict.fromkeys((1.0, span)):
            try:
                candidate = solve_cone_reachability(
                    [0.0, step], linear, auxiliary, 0.0, 0.0
                ).feasible[0]
            except ValueError as error:
                if str(error) != "cone: Numerical":
                    raise
                continue
            if candidate is not None:
                left, right = candidate
                hints.extend((left, right, left / 2 + right / 2))
    return _certified_projection(
        (lo, hi), rows, cones, dtype, hints, necessary, endpoint
    )


def cone_rows(path, constraints, grid, *, fixed=None, endpoint=None, dtype=float):
    ordinary, linear, cones = [], [], []
    terminal_rows, terminal_cones = [], []
    last = len(grid) - 1
    twice_step = 2 * Fraction(grid[-1] - grid[-2])

    def paired(i, a, b):
        return (
            fixed is not None
            and i == last - 1
            and Fraction(a) == twice_step * Fraction(b)
        )

    if _namespace(_sample(path, grid)[1][0]) is not np:
        raise NotImplementedError("conic constraints require host geometry")
    for constraint in constraints:
        if not _is_conic(constraint):
            ordinary.append(constraint)
            continue
        a, b, c, P, ub, xb = constraint.compute_constraint_params(path, grid)
        if ub is not None or xb is not None:
            ordinary.append(LinearConstraint(ubound=ub, xbound=xb))
        a, b, c, P = (np.asarray(v, dtype=float) for v in (a, b, c, P))
        if (
            a.ndim != 2
            or len(a) != len(grid)
            or b.shape != a.shape
            or c.shape != a.shape
            or P.ndim != 4
            or P.shape[0] != len(grid)
            or P.shape[1] < a.shape[1]
            or P.shape[2] != 3
            or not P.shape[3]
        ):
            raise ValueError(
                "expected node-by-row cone coefficients and (nodes, rows, 3, k) matrices"
            )
        if not all(np.isfinite(data).all() for data in (a, b, c, P)):
            raise ValueError("expected finite cone coefficients")
        interpolate_nodes = (
            constraint.get_discretization_type() == DiscretizationType.Interpolation
            and not getattr(constraint, "interpolation_rows_paired", False)
        )
        for i, j in np.ndindex(a.shape):
            matrix = P[i, j].T
            row = (a[i, j], b[i, j], -c[i, j], matrix)
            if i == last:
                if matrix.any():
                    terminal_cones.append(row)
                else:
                    terminal_rows.append((row[0], row[1], -np.inf, row[2]))
            if (
                fixed is not None
                and i in fixed
                and not a[i, j]
                and not matrix[:, 0].any()
            ):
                if not _fixed_cone_satisfied(*row[1:], fixed[i]):
                    return None
                continue
            if interpolate_nodes and i:
                cones.append((i - 1, "right", *row))
            if paired(i, *row[:2]) and all(
                Fraction(u) == twice_step * Fraction(v) for u, v, _ in matrix
            ):
                if not _fixed_cone_satisfied(*row[1:], fixed[last]):
                    return None
            elif i != last:
                cones.append((i, "left", *row))

    if ordinary:
        for i, rows in enumerate(_node_rows(path, ordinary, grid)):
            for a, b, lo, hi in rows:
                if lo == np.inf or hi == -np.inf:
                    raise ValueError("invalid infinite constraint bound")
                if i == last:
                    terminal_rows.append((a, b, lo, hi))
                elif paired(i, a, b):
                    if not lo <= Fraction(b) * Fraction(fixed[last]) <= hi:
                        return None
                elif fixed is not None and i in fixed and a == 0:
                    if not lo <= Fraction(b) * Fraction(fixed[i]) <= hi:
                        return None
                else:
                    _append_linear(linear, cones, i, a, b, lo, hi)

    if endpoint is not None:
        feasible = _certify_terminal_u(endpoint, terminal_rows, terminal_cones)
        if feasible is None:
            raise ArithmeticError("unresolved terminal acceleration")
        if not feasible:
            return None
    if fixed is None:
        projection = _project_terminal(terminal_rows, terminal_cones, dtype, endpoint)
        if projection is None:
            _append_linear(linear, cones, last, 0.0, 1.0, -np.inf, -1.0)
        elif projection != (0.0, np.inf):
            _append_linear(linear, cones, last, 0.0, 1.0, *projection)
    return linear, cones, terminal_rows, terminal_cones
