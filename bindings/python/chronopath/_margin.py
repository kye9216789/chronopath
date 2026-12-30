from numbers import Real

import numpy as np

from .paths import _order_key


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


def validate_policy(policy, *, torque=False):
    allowed = ("reject", "keep") if torque else ("reject", "keep", "speed_cap")
    if type(policy) is not str or policy not in allowed:
        raise MarginError(f"expected margin_policy in {allowed}")
    return policy


def _joint_band(lo, hi, m, *, xp):
    valid = (
        xp.isfinite(lo)
        & xp.isfinite(hi)
        & (_order_key(lo, xp) <= 0)
        & (_order_key(hi, xp) >= 0)
    )
    return lo * (1 - m), hi * (1 - m), valid


def _x_band(lo, hi, m, policy, *, xp):
    """Use working precision. Tiny margins may round away, lost caps fail closed."""
    upper = hi * ((1 - m) ** 2) if policy == "speed_cap" and m else hi
    original, scaled = _order_key(hi, xp), _order_key(upper, xp)
    valid = (
        xp.isfinite(lo)
        & xp.isfinite(hi)
        & (original >= 0)
        & (_order_key(lo, xp) <= scaled)
        & ((original == 0) | (scaled > 0))
    )
    return lo, upper, valid


def _pure_cap(params):
    return (
        len(params) == 7
        and all(v is None for v in params[:6])
        and params[6] is not None
    )


def preflight(constraints, margin, ref, gridpoints):
    from .paths import _namespace
    from .toppra.constraint import (
        ConstraintType,
        JointAccelerationConstraint,
        JointTorqueConstraint,
        JointVelocityConstraint,
        JointVelocityConstraintVarying,
        LinearConstraint,
    )
    from .toppra.constraint.linear_constraint import (
        _canonical_override,
        _cap_sides,
        _require_host,
    )

    joints = (
        JointVelocityConstraint,
        JointVelocityConstraintVarying,
        JointAccelerationConstraint,
    )
    methods = (
        "blocks",
        "_raw_params",
        "_sample_limit",
        "_limit_transform",
        "limits",
        "compute_constraint_params",
        "get_no_extra_vars",
        "get_constraint_type",
    )
    tensor_cap = False
    cap_nodes = None
    for c in constraints:
        kind = type(c)
        if margin and (
            kind not in (*joints, LinearConstraint, JointTorqueConstraint)
            or any(name in vars(c) for name in methods)
            or _canonical_override(c) is not None
            or c.n_extra_vars
            or c.constraint_type != ConstraintType.CanonicalLinear
        ):
            raise MarginError("safety_margin requires unmodified native constraints")
        if kind not in (LinearConstraint, JointTorqueConstraint):
            continue
        torque = kind is JointTorqueConstraint
        policy = validate_policy(getattr(c, "margin_policy", "reject"), torque=torque)
        if policy == "reject":
            if margin:
                raise MarginError("safety_margin requires an explicit margin_policy")
            continue
        if torque:
            if margin and (
                _namespace(ref) is not np or _namespace(c.tau_lim) is not np
            ):
                raise MarginError("kept torque requires host geometry and limits")
            continue
        params = c.params
        is_tensor_cap = _pure_cap(params) and _namespace(params[-1]) is not np
        if params[-1] is not None and (margin or is_tensor_cap):
            sides = _cap_sides(params[-1], _namespace(ref))
            if sides.ndim == 2:
                if cap_nodes is not None and cap_nodes != sides.shape[0]:
                    raise MarginError("expected matching xbound node counts")
                cap_nodes = sides.shape[0]
        if is_tensor_cap:
            if (
                _namespace(ref) is np
                or gridpoints is None
                or _namespace(gridpoints) is not np
            ):
                raise MarginError(
                    "tensor xbound requires a tensor path and static host grid"
                )
            _require_host(gridpoints)
            tensor_cap = True
            continue
        if not margin:
            continue
        if _namespace(ref) is not np:
            raise MarginError("expected a pure tensor xbound on tensor geometry")
        if policy == "speed_cap" and not _pure_cap(params):
            if not callable(params[0]) or any(v is not None for v in params[1:]):
                raise MarginError("speed_cap requires only xbound or a raw callback")
        if policy == "keep":
            present = [v is not None for v in params[:5]]
            if (
                any(callable(v) for v in params)
                or (any(present) and not all(present))
                or all(v is None for v in params)
            ):
                raise MarginError("keep requires declarative linear parameters")
        try:
            _require_host(params)
        except NotImplementedError as error:
            raise MarginError("expected host linear parameters") from error
    return tensor_cap, cap_nodes


def tighten(constraints, margin):
    from copy import copy

    from .paths import _namespace
    from .toppra.constraint import (
        JointAccelerationConstraint,
        JointVelocityConstraint,
        JointVelocityConstraintVarying,
    )
    from .toppra.constraint.linear_constraint import _check_host_cap, _limits

    def scaled(values):
        try:
            bounds = _limits(values)
        except ValueError as error:
            raise MarginError("safety_margin requires finite joint limits") from error
        xp = _namespace(bounds)
        lo, hi, valid = _joint_band(bounds[:, 0], bounds[:, 1], margin, xp=xp)
        if xp is np and not valid.all():
            raise MarginError("safety_margin requires joint limits containing zero")
        return xp.where(valid[:, None], xp.stack((lo, hi), -1), xp.nan)

    def clone(c):
        result = copy(c)
        if type(c) is JointVelocityConstraintVarying:
            result._limit_transform = scaled
        elif type(c) is JointVelocityConstraint:
            result.vlim = scaled(c.vlim)
        elif type(c) is JointAccelerationConstraint:
            result.alim = scaled(c.alim)
        else:
            result._solve_margin = margin
            if c.margin_policy == "speed_cap" and callable(c.params[0]):
                callback = c.params[0]

                def raw(path, grid):
                    fields = callback(path, grid)
                    if not isinstance(fields, tuple) or not _pure_cap(fields):
                        raise MarginError(
                            "speed_cap requires a seven-tuple with only xbound"
                        )
                    _check_host_cap(fields[-1])
                    return fields

                result.params = (raw, *c.params[1:])
        return result

    return tuple(map(clone, constraints))
