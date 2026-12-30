from copy import copy

import numpy as np

from .constraint import (
    ConicConstraint,
    ConstraintType,
    DiscretizationType,
    _validate_constraints,
)
from .linear_constraint import _fp64_inputs, _linear_blocks, _tensor_array


class RobustLinearConstraint(ConicConstraint):
    interpolation_rows_paired = True

    def __init__(
        self,
        cnst,
        ellipsoid_axes_lengths,
        discretization_scheme=DiscretizationType.Collocation,
    ):
        _validate_constraints([cnst])
        if cnst.get_constraint_type() != ConstraintType.CanonicalLinear:
            raise ValueError("expected a canonical linear constraint")
        from ...paths import _namespace

        self._fp64_inputs = _fp64_inputs(ellipsoid_axes_lengths)
        axes = _tensor_array(ellipsoid_axes_lengths)
        if _namespace(axes) is np:
            axes = np.array(axes, dtype=float, copy=True)
            if not np.isfinite(axes).all():
                raise ValueError("expected three finite nonnegative ellipsoid axes")
            if np.any(axes < 0):
                raise ValueError(
                    f"Perturbation must be non-negative. Input {ellipsoid_axes_lengths}"
                )
        if axes.shape != (3,):
            raise ValueError("expected three finite nonnegative ellipsoid axes")
        self.ellipsoid_axes_lengths = axes
        self.base_constraint = cnst
        self.dof = cnst.get_dof()
        self.set_discretization_type(discretization_scheme)

    @staticmethod
    def _base_params(base, path, grid):
        return base.compute_constraint_params(path, grid)

    def _params(self, path, grid, interpolate):
        base = copy(self.base_constraint)
        base.set_discretization_type(DiscretizationType.Collocation)
        params = self._base_params(base, path, grid)
        if params[0] is None:
            raise ValueError("robust constraints require canonical inequality rows")
        _, block = next(_linear_blocks(params, grid, self.discretization_type))
        a, b, _, rhs = np.moveaxis(block, -1, 0)
        if interpolate:

            def pair(v):
                return np.concatenate((v, np.concatenate((v[1:], v[-1:]))), axis=1)

            a = pair(a)
            a[:-1, b.shape[1] :] += 2 * np.diff(grid)[:, None] * b[1:]
            b, rhs = pair(b), pair(rhs)
        P = np.broadcast_to(
            np.diag(self.ellipsoid_axes_lengths), (len(grid), a.shape[1] + 2, 3, 3)
        ).copy()
        return a, b, -rhs, P, *params[5:]

    def compute_constraint_params(self, path, gridpoints):
        return self._params(
            path,
            gridpoints,
            self.discretization_type == DiscretizationType.Interpolation,
        )


RobustLinear = RobustLinearConstraint
