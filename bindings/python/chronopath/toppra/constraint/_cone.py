from fractions import Fraction

import numpy as np

from ...cone import solve_cone_reachability
from ...paths import _namespace
from ...retime import _node_rows, _sample, _terminal, _terminal_feasible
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


def cone_rows(path, constraints, grid, *, fixed=None):
    ordinary, linear, cones = [], [], []
    terminal_rows, terminal_cones = [], []
    last = len(grid) - 1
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
        interpolate_nodes = (
            constraint.get_discretization_type() == DiscretizationType.Interpolation
            and not getattr(constraint, "interpolation_rows_paired", False)
        )
        for i, j in np.ndindex(a.shape):
            matrix = P[i, j].T
            row = (a[i, j], b[i, j], -c[i, j], matrix)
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
            if i == last:
                if matrix.any():
                    terminal_cones.append((0, "left", *row))
                else:
                    terminal_rows.append((a[i, j], b[i, j], -np.inf, -c[i, j]))
            else:
                cones.append((i, "left", *row))

    if ordinary:
        for i, rows in enumerate(_node_rows(path, ordinary, grid)):
            for a, b, lo, hi in rows:
                if fixed is not None and i in fixed and a == 0:
                    if not lo <= Fraction(b) * Fraction(fixed[i]) <= hi:
                        return None
                elif i == last:
                    terminal_rows.append((a, b, lo, hi))
                else:
                    _append_linear(linear, cones, i, a, b, lo, hi)

    if fixed is not None and not _terminal_feasible(
        np.asarray(terminal_rows), fixed[last], np
    ):
        return None
    if not terminal_cones:
        if fixed is None:
            for row in _terminal(terminal_rows):
                _append_linear(linear, cones, last, *row)
    else:
        terminal_linear = []
        for row in terminal_rows:
            _append_linear(terminal_linear, terminal_cones, 0, *row)
        projection = solve_cone_reachability(
            [0.0, 1.0], terminal_linear, terminal_cones, 0.0, 0.0
        ).feasible[0]
        if fixed is not None:
            if projection is None or not projection[0] <= fixed[last] <= projection[1]:
                return None
        elif projection is None:
            _append_linear(linear, cones, last, 0.0, 1.0, -np.inf, -1.0)
        elif projection != (0.0, np.inf):
            _append_linear(linear, cones, last, 0.0, 1.0, *projection)
    return linear, cones
