from fractions import Fraction

import numpy as np

from ...paths import _namespace
from ...retime import _sample, _stages
from .conic_constraint import RobustLinearConstraint
from .constraint import DiscretizationType, _is_conic
from .linear_constraint import LinearConstraint


def cone_rows(path, constraints, grid, *, fixed=None):
    """Use the incoming segment acceleration for acceleration-dependent terminal rows."""
    ordinary, cones = [], []
    last = len(grid) - 1
    for constraint in constraints:
        if not _is_conic(constraint):
            ordinary.append(constraint)
            continue
        if _namespace(_sample(path, grid)[1][0]) is not np:
            raise NotImplementedError("conic constraints require host geometry")
        if isinstance(constraint, RobustLinearConstraint):
            params = constraint._params(path, grid, False)
        else:
            params = constraint.compute_constraint_params(path, grid)
        a, b, c, P, ub, xb = params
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
        interpolate = (
            constraint.get_discretization_type() == DiscretizationType.Interpolation
        )
        for i, j in np.ndindex(a.shape):
            matrix = P[i, j].T
            row = (a[i, j], b[i, j], -c[i, j], matrix)
            if i < last:
                cones.append((i, "left", *row))
            if i and interpolate:
                cones.append((i - 1, "right", *row))
            elif i == last:
                stage = last - 1 if a[i, j] or matrix[:, 0].any() else last
                cones.append((stage, "right", *row))

    linear = []
    if ordinary:
        for i, rows in enumerate(_stages(path, ordinary, grid)):
            for a, b, lo, hi in rows:
                if fixed is not None and i in fixed and a == 0:
                    if lo <= Fraction(b) * Fraction(fixed[i]) <= hi:
                        continue
                if not np.isfinite([lo, hi]).all():
                    if lo == np.inf or hi == -np.inf:
                        raise ValueError("invalid infinite constraint bound")
                    for sign, limit in ((1, hi), (-1, lo)):
                        if np.isfinite(limit):
                            cones.append(
                                (
                                    i,
                                    "left",
                                    sign * a,
                                    sign * b,
                                    sign * limit,
                                    [[0.0, 0.0, 0.0]],
                                )
                            )
                else:
                    linear.append((i, "left", a, b, lo, hi))
    return linear, cones
