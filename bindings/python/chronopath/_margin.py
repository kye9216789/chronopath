from math import isfinite
from numbers import Real

import numpy as np


class MarginError(ValueError):
    pass


def validate_margin(value, mu):
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value < 1:
        raise MarginError("expected 0 <= safety_margin < 1")
    margin = float(value)
    if not isfinite(margin) or margin >= 1:
        raise MarginError("expected 0 <= safety_margin < 1")
    if margin and mu:
        raise MarginError("safety_margin requires mu=0")
    return margin


def tighten(constraints, margin):
    from .toppra.constraint import (
        JointAccelerationConstraint,
        JointVelocityConstraint,
        JointVelocityConstraintVarying,
    )
    from .toppra.constraint.linear_constraint import _canonical_override, _limits

    supported = (
        JointVelocityConstraint,
        JointVelocityConstraintVarying,
        JointAccelerationConstraint,
    )
    if any(
        type(c) not in supported or _canonical_override(c) is not None
        for c in constraints
    ):
        raise MarginError(
            "safety_margin requires unmodified joint velocity and acceleration limits"
        )

    def scaled(values):
        bounds = np.asarray(_limits(values), dtype=float)
        if (bounds[:, 0] > 0).any() or (bounds[:, 1] < 0).any():
            raise MarginError("safety_margin requires joint limits containing zero")
        return bounds * (1.0 - margin)

    def clone(c):
        if type(c) is JointVelocityConstraintVarying:
            result = JointVelocityConstraintVarying(lambda s: scaled(c.vlim_func(s)))
        elif type(c) is JointVelocityConstraint:
            result = JointVelocityConstraint(scaled(c.vlim))
        else:
            result = JointAccelerationConstraint(scaled(c.alim))
        result.set_discretization_type(c.discretization_type)
        return result

    return tuple(map(clone, constraints))
