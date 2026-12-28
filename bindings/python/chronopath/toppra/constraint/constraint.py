from enum import IntEnum
from inspect import signature


class ConstraintType(IntEnum):
    Unknown = -1
    CanonicalLinear = 0
    CanonicalConic = 1


class DiscretizationType(IntEnum):
    Collocation = 0
    Interpolation = 1


class Constraint:
    constraint_type = ConstraintType.Unknown
    discretization_type = DiscretizationType.Collocation
    n_extra_vars = 0
    identical = False
    dof = None

    def set_discretization_type(self, scheme):
        self.discretization_type = DiscretizationType(scheme)

    def get_discretization_type(self):
        return self.discretization_type

    def get_dof(self):
        return self.dof

    def get_constraint_type(self):
        return self.constraint_type

    def get_no_extra_vars(self):
        return self.n_extra_vars

    def compute_constraint_params(self, path, gridpoints):
        raise NotImplementedError


def _canonical_params(callback, path, grid):
    """Bind legacy required scaling before calling user code exactly once."""
    try:
        parameters = signature(callback).parameters
    except (TypeError, ValueError):
        return callback(path, grid)
    scaling = parameters.get("scaling")
    if scaling is not None and scaling.default is scaling.empty:
        if scaling.kind is scaling.POSITIONAL_ONLY:
            return callback(path, grid, -1)
        if scaling.kind in (scaling.POSITIONAL_OR_KEYWORD, scaling.KEYWORD_ONLY):
            return callback(path, grid, scaling=-1)
    return callback(path, grid)


def _validate_constraints(constraints):
    for constraint in constraints:
        if hasattr(constraint, "get_no_extra_vars") and constraint.get_no_extra_vars():
            raise NotImplementedError(
                "auxiliary variables are not supported by ChronoPath"
            )


def _is_conic(constraint):
    return isinstance(constraint, ConicConstraint) or (
        hasattr(constraint, "get_constraint_type")
        and constraint.get_constraint_type() == ConstraintType.CanonicalConic
    )


class ConicConstraint(Constraint):
    interpolation_rows_paired = False
    constraint_type = ConstraintType.CanonicalConic
