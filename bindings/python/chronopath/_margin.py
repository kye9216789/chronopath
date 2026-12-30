from numbers import Real

import numpy as np


class MarginError(ValueError):
    pass


def validate_margin(value, mu):
    if not isinstance(value, Real) or isinstance(
        value, (bool, np.bool_, np.timedelta64, np.datetime64)
    ):
        raise MarginError("expected 0 <= safety_margin < 1")
    try:
        margin = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise MarginError("expected 0 <= safety_margin < 1") from error
    if not 0 <= margin < 1 or not 0 <= value < 1:
        raise MarginError("expected 0 <= safety_margin < 1")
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
        from .paths import _namespace

        xp = _namespace(values)
        if xp is not np:
            bounds = _limits(values)
            valid = (
                (bounds[:, 0] <= 0) & (bounds[:, 1] >= 0) & xp.isfinite(bounds).all(-1)
            )
            return xp.where(valid[:, None], bounds * (1.0 - margin), xp.nan)
        bounds = np.asarray(_limits(values), dtype=float)
        if (bounds[:, 0] > 0).any() or (bounds[:, 1] < 0).any():
            raise MarginError("safety_margin requires joint limits containing zero")
        return bounds * (1.0 - margin)

    def clone(c):
        if type(c) is JointVelocityConstraintVarying:
            result = JointVelocityConstraintVarying(c.vlim_func)
            result._limit_transform = scaled
        elif type(c) is JointVelocityConstraint:
            result = JointVelocityConstraint(scaled(c.vlim))
        else:
            result = JointAccelerationConstraint(scaled(c.alim))
        result.set_discretization_type(c.discretization_type)
        return result

    return tuple(map(clone, constraints))
