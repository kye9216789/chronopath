"""Pointwise canonical constraints and their optional interval contracts."""

from copy import copy
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .toppra.constraint import (
    ConicConstraint,
    Constraint,
    DiscretizationType,
    JointAccelerationConstraint,
    JointTorqueConstraint,
    JointVelocityConstraint,
    LinearConstraint,
    RobustLinearConstraint,
    SecondOrderConstraint,
)
from .toppra.constraint.linear_constraint import _canonical_override, _require_host

UNSUPPORTED = (
    "expected one constraint per joint limit type or continuous canonical rows"
)


def _unmodified(c, name):
    return getattr(getattr(c, name), "__self__", None) is c and name not in vars(c)


def _constant(params):
    if callable(params[0]):
        if any(v is not None for v in params[1:5]):
            raise ValueError(UNSUPPORTED)
        if any(v is not None and np.ndim(v) != 1 for v in params[5:]):
            raise ValueError(UNSUPPORTED)
        return False
    if any(
        v is not None and np.ndim(v) > rank
        for v, rank in zip(params, (1, 1, 1, 2, 1, 1, 1))
    ):
        raise ValueError(UNSUPPORTED)
    if all(v is None for v in params):
        raise ValueError(UNSUPPORTED)
    normalize(params, 1, False)
    return True


@dataclass(frozen=True)
class Checker:
    name: str
    evaluate: object
    bounds: object
    constant: bool
    conic: bool | None
    second_order: bool = False
    axes: object = None
    strict: bool = False
    acceleration: bool = False
    index: int = 0

    @property
    def missing_contract(self):
        if not self.constant and not self.acceleration and self.bounds is None:
            return "vlim_interval" if self.conic is None else "continuous_bounds"
        return None


def strict_params(constraint):
    from .enclosed import _finite
    from .robot import RobotModel

    if not isinstance(constraint, SecondOrderConstraint):
        return constraint._raw_params

    def checked(callback, name):
        def evaluate(*args):
            result = callback(*args)
            _finite(result, name)
            return result

        return evaluate

    local = copy(constraint)
    for name in ("inv_dyn", "constraint_F", "constraint_g", "custom_term"):
        callback = getattr(local, name)
        if callback is not None and not isinstance(callback, RobotModel):
            setattr(local, name, checked(callback, name))
    return local._raw_params


def checker(c, index, *, strict=False):
    axes = None
    acceleration = False
    conic = isinstance(c, ConicConstraint)
    if not isinstance(c, (LinearConstraint, ConicConstraint)) or isinstance(
        c, (JointVelocityConstraint, SecondOrderConstraint, JointAccelerationConstraint)
    ):
        raise ValueError(UNSUPPORTED)
    if not _unmodified(c, "compute_constraint_params") or "blocks" in vars(c):
        raise ValueError(UNSUPPORTED)
    evaluate = getattr(c, "continuous_params", None)
    provider = getattr(c, "continuous_bounds", None)
    constant = False
    if type(c) is RobustLinearConstraint:
        base = c.base_constraint
        if (
            not _unmodified(c, "_params")
            or evaluate is not None
            or type(base)
            not in (
                LinearConstraint,
                JointAccelerationConstraint,
                JointTorqueConstraint,
            )
            or base.get_no_extra_vars()
            or _canonical_override(base) is not None
            or not _unmodified(base, "_raw_params")
        ):
            raise ValueError(UNSUPPORTED)
        if type(base) is LinearConstraint:
            constant = _constant(base.params)
            if base.params[0] is None:
                raise ValueError(UNSUPPORTED)

        def evaluate(path, z):
            return c._params(path, z, False)

        if strict:
            axes = c.ellipsoid_axes_lengths
            acceleration = type(base) is JointAccelerationConstraint
            evaluate = strict_params(base)
            provider = getattr(base, "continuous_bounds", None)
            conic = False
    elif type(c) is LinearConstraint:
        if (
            _canonical_override(c) is not None
            or not _unmodified(c, "_raw_params")
            or evaluate is not None
        ):
            raise ValueError(UNSUPPORTED)
        constant = _constant(c.params)
        evaluate = c._raw_params
    elif conic:
        if type(c).compute_constraint_params is Constraint.compute_constraint_params:
            raise ValueError(UNSUPPORTED)
        if (
            evaluate is None
            and not c.interpolation_rows_paired
            and c.discretization_type == DiscretizationType.Collocation
        ):
            evaluate = c.compute_constraint_params
    if not callable(evaluate) or provider is not None and not callable(provider):
        raise ValueError(UNSUPPORTED)
    second_order = type(c) is RobustLinearConstraint and isinstance(
        c.base_constraint, (JointAccelerationConstraint, JointTorqueConstraint)
    )
    return Checker(
        f"{type(c).__name__}[{index}]",
        evaluate,
        provider,
        constant,
        conic,
        second_order,
        axes,
        strict,
        acceleration,
        index,
    )


def array(value):
    _require_host(value)
    if np.asarray(value).dtype.kind not in "iuf":
        raise ValueError("expected real canonical parameters")
    return np.asarray(value, dtype=float)


def sides(value):
    if (
        np.isnan(value).any()
        or np.isposinf(value[..., 0]).any()
        or np.isneginf(value[..., 1]).any()
        or (value[..., 0] > value[..., 1]).any()
    ):
        raise ValueError("invalid bound sides")


def normalize(raw, n, conic):
    values = tuple(None if v is None else array(v) for v in raw)
    if len(values) != (6 if conic else 7):
        raise ValueError("wrong number of continuous fields")
    a, b, c, matrix, *rest = values
    fields = []
    if a is None:
        if (
            conic
            or any(v is not None for v in values[1:-2])
            or all(v is None for v in values[-2:])
        ):
            raise ValueError("incomplete canonical constraint")
        fields = [None] * 5
    else:
        if any(
            v is None or not v.size or not np.isfinite(v).all() for v in values[:-2]
        ):
            raise ValueError("expected finite continuous rows")
        if conic:
            if (
                a.ndim != 2
                or len(a) != n
                or b.shape != a.shape
                or c.shape != a.shape
                or matrix.ndim != 4
                or matrix.shape[0] != n
                or matrix.shape[1] < a.shape[1]
                or matrix.shape[2] != 3
            ):
                raise ValueError(
                    "expected node-by-row cone coefficients and (nodes, rows, 3, k) matrices"
                )
            fields = [a, b, c, matrix[:, : a.shape[1]]]
        else:
            if matrix.ndim not in (2, 3):
                raise ValueError("invalid continuous F")
            m, d = matrix.shape[-2:]

            def nodes(v, width):
                if width == 1 and v.shape == (n,):
                    return v[:, None]
                return np.broadcast_to(v, (n, width))

            fields = [nodes(v, d) for v in (a, b, c)] + [
                np.broadcast_to(matrix, (n, m, d)),
                nodes(rest[0], m),
            ]
    for v in values[-2:]:
        if v is not None:
            v = np.broadcast_to(v, (n, 2))
            sides(v)
        fields.append(v)
    return tuple(fields)


def violates(row, fields, i, j, u, x):
    if isinstance(j, tuple):
        index, side = j
        value = (u, x)[index]
        bound = fields[-2 + index][i, side]
        return value < bound if side == 0 else value > bound

    a, b, c, matrix, *rest = fields

    def affine(p, q, r):
        return Fraction(p) * u + Fraction(q) * x + Fraction(r)

    if row.conic:
        slack = -affine(a[i, j], b[i, j], c[i, j])
        projection = (affine(*column) for column in matrix[i, j].T)
    else:
        slack = Fraction(rest[0][i, j]) - sum(
            Fraction(weight) * affine(p, q, r)
            for weight, p, q, r in zip(matrix[i, j], a[i], b[i], c[i])
        )
        if row.axes is None:
            return slack < 0
        projection = (Fraction(v) * t for v, t in zip(row.axes, (u, x, 1)))
    return slack < 0 or slack**2 < sum(v**2 for v in projection)


def sample_rows(row, path, z, u, x):
    raw = tuple(row.evaluate(path, z))
    if row.strict:
        from .enclosed import _finite

        for field in raw:
            if field is not None:
                _finite(field, "continuous field")
    fields = normalize(raw, len(z), row.conic)
    if row.axes is not None and fields[0] is None:
        raise ValueError("robust constraints require canonical inequality rows")
    a, b, c, matrix, *rest = fields
    gaps = []
    with np.errstate(over="ignore", invalid="ignore"):
        if a is not None:
            y = a * u[:, None] + b * x[:, None] + c
            if row.conic:
                projection = (
                    matrix[:, :, 0] * u[:, None, None]
                    + matrix[:, :, 1] * x[:, None, None]
                    + matrix[:, :, 2]
                )
                gap = -y - np.hypot.reduce(projection, axis=-1)
            else:
                gap = rest[0] - (matrix @ y[..., None])[..., 0]
                if row.axes is not None:
                    radius = np.hypot(
                        np.hypot(row.axes[0] * u, row.axes[1] * x), row.axes[2]
                    )
                    gap -= radius[:, None]
            gap = np.where(np.isfinite(gap), gap, np.nan)
            for j, values in enumerate(gap.T):
                gaps.append((f"{row.name} row {j} (raw residual units)", values, j))
        for index, (label, v, bound) in enumerate(
            zip(("u (d²s/dt²)", "x ((ds/dt)²)"), (u, x), fields[-2:])
        ):
            if bound is not None:
                for side, (name, values) in enumerate(
                    (
                        ("lower", v - bound[:, 0]),
                        ("upper", bound[:, 1] - v),
                    )
                ):
                    gaps.append((f"{row.name} {label} {name}", values, (index, side)))
    return fields, gaps


def checked_box(pair, samples, *, bound=False, strict=False):
    if (
        not isinstance(pair, (tuple, list, np.ndarray))
        or (isinstance(pair, np.ndarray) and pair.ndim == 0)
        or len(pair) != 2
    ):
        raise ValueError("expected lower and upper envelope")
    if strict:
        from .enclosed import _finite

        for side in pair:
            if type(side) is not np.ndarray:
                raise ValueError("expected ndarray envelope")
            _finite(side, "envelope")
    lo, hi = map(array, pair)
    if lo.shape != samples.shape[1:] or hi.shape != lo.shape or not np.all(lo <= hi):
        raise ValueError("invalid envelope shape or order")
    if bound:
        sides(lo)
        sides(hi)
    elif not np.isfinite([lo, hi]).all():
        raise ValueError("expected finite coefficient envelope")
    if not np.all((lo <= samples) & (samples <= hi)):
        raise ValueError("envelope inconsistent with point samples")
    return lo, hi


def boxes(row, path, left, right, fields, selection):
    if row.bounds is None:
        return [None if v is None else (v[0], v[0]) for v in fields]
    supplied = tuple(row.bounds(path, left, right))
    if len(supplied) != len(fields):
        raise ValueError("wrong number of continuous bounds")
    result = []
    for j, (pair, v) in enumerate(zip(supplied, fields)):
        if (pair is None) != (v is None):
            raise ValueError("continuous bounds must cover exactly the raw fields")
        result.append(
            None
            if v is None
            else checked_box(
                pair, v[selection], bound=j >= len(fields) - 2, strict=row.strict
            )
        )
    return result
