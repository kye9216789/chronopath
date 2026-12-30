from collections.abc import Sequence

import numpy as np

from ..._margin import MarginError, _pure_cap, _x_band, validate_policy
from ...constraints import linear_rows
from ...dynamics import torque_coefficients, torque_rows
from ...paths import _namespace
from ...robot import RobotModel
from .constraint import Constraint, ConstraintType, DiscretizationType


def _like(value, ref):
    xp = _namespace(ref)
    if xp.__name__ == "torch":
        if ref.is_cuda and isinstance(value, np.ndarray):
            from ..._smooth_v2_torch import constant, _retain

            with xp.cuda.device(ref.device):
                result = constant(
                    tuple(map(float, value.flat)), value.shape, ref.device, ref.dtype
                )
                _retain(result)
                return result
        return xp.as_tensor(value, dtype=ref.dtype, device=ref.device)
    return xp.asarray(value, dtype=ref.dtype)


def _leaves(value):
    if isinstance(value, np.ndarray) and value.dtype.hasobject:
        for item in value.flat:
            yield from _leaves(item)
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for item in value:
            yield from _leaves(item)
    else:
        yield value


def _fp64_inputs(values):
    return all(
        type(v) in (float, int) or getattr(v, "dtype", None) == _namespace(v).float64
        for v in _leaves(values)
    )


def _tensor_array(values):
    leaves = tuple(_leaves(values))
    ref = next((v for v in leaves if _namespace(v) is not np), None)
    if ref is None:
        return values
    xp = _namespace(ref)
    for v in leaves:
        if type(v) in (float, int):
            continue
        if _namespace(v) is not xp or v.dtype != ref.dtype:
            raise ValueError("expected matching constraint tensors")
        if xp.__name__ == "torch" and v.device != ref.device:
            raise ValueError("expected constraint tensors on one device")
        if xp.__name__ == "jax.numpy":
            from jax.core import Tracer

            if (
                not isinstance(v, Tracer)
                and not isinstance(ref, Tracer)
                and v.devices() != ref.devices()
            ):
                raise ValueError("expected constraint tensors on one device")

    def stack(v):
        if isinstance(v, np.ndarray) and v.dtype.hasobject:
            return stack(v.tolist())
        if isinstance(v, Sequence) and not isinstance(v, (str, bytes)):
            return xp.stack(tuple(stack(x) for x in v))
        if _namespace(v) is xp:
            return v
        return xp.zeros_like(ref, shape=()) + v if xp.__name__ == "jax.numpy" else ref.new_zeros(()) + v

    return stack(values)


def _limits(values, *, one_sided=False):
    values = _tensor_array(values)
    xp = _namespace(values)
    if xp is np:
        values = np.asarray(values, dtype=float)
    elif values.dtype == xp.bool:
        raise ValueError("expected numeric joint limits")
    if values.ndim == 1:
        values = xp.stack((-values, values), -1)
    if values.ndim != 2 or values.shape[1] != 2 or not len(values):
        raise ValueError("expected limits (dof,) or (dof, 2)")
    if xp is np and (
        (not one_sided and not np.isfinite(values).all())
        or np.isnan(values).any()
        or np.isposinf(values[:, 0]).any()
        or np.isneginf(values[:, 1]).any()
        or (values[:, 0] > values[:, 1]).any()
    ):
        raise ValueError("invalid joint limits")
    return values


class LinearConstraint(Constraint):
    """Canonical F(a u + b x + c) <= g, with optional simple bounds.

    Parameters can be constant or node-leading arrays. A callable first
    argument supplies raw node data like the array constructor. Subclass
    overrides of compute_constraint_params supply final discretized rows.
    """

    constraint_type = ConstraintType.CanonicalLinear

    def __init__(
        self,
        a=None,
        b=None,
        c=None,
        F=None,
        g=None,
        ubound=None,
        xbound=None,
        discretization_scheme=DiscretizationType.Collocation,
        *,
        margin_policy="reject",
    ):
        """With safety_margin, keep preserves all rows and speed_cap tightens
        only the upper side of a standalone squared-speed bound. A raw
        speed_cap callback must return six None fields followed by xbound.
        The default rejects positive margins.
        """
        self.margin_policy = validate_policy(margin_policy)
        self.dof = None
        self.identical = F is not None and np.ndim(F) == 2
        self.params = a, b, c, F, g, ubound, xbound
        self.set_discretization_type(discretization_scheme)

    def compute_constraint_params(self, path, gridpoints, scaling=-1):
        params = self._raw_params(path, gridpoints)
        if self.discretization_type == DiscretizationType.Interpolation:
            return canlinear_colloc_to_interpolate(*params, gridpoints, self.identical)
        return params

    def _raw_params(self, path, gridpoints):
        if callable(self.params[0]):
            result = tuple(self.params[0](path, gridpoints))
            return result + self.params[5:] if len(result) == 5 else result
        return self.params

    def _check_dimension(self, path):
        if self.dof is not None and path.dof != self.dof:
            raise ValueError(
                f"Wrong dimension: constraint dof ({self.dof}) not equal to path dof ({path.dof})"
            )

    def blocks(self, path, grid, jets):
        xp = _namespace(jets[0])
        margin = getattr(self, "_solve_margin", 0.0)
        policy = getattr(self, "margin_policy", "reject")
        if type(self) is LinearConstraint and (
            (margin and (policy == "speed_cap" or _pure_cap(self.params)))
            or (xp is not np and policy != "reject" and _pure_cap(self.params))
        ):
            params = self._raw_params(path, grid)
            yield "node", _cap_rows(params[-1], len(grid), margin, policy, xp)
            return
        if xp is not np:
            raise NotImplementedError("canonical callbacks require host geometry")
        yield from _linear_blocks(
            self._raw_params(path, grid), grid, self.discretization_type
        )


def _require_host(value):
    if any(
        cls.__module__.split(".")[0] in ("torch", "jax", "jaxlib")
        for cls in type(value).__mro__
    ):
        raise NotImplementedError("canonical callbacks must return host arrays")
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for item in value:
            _require_host(item)
    elif isinstance(value, np.ndarray) and value.dtype.hasobject:
        for item in value.flat:
            _require_host(item)


def _check_host_cap(value):
    if callable(value) or isinstance(value, (bool, np.ma.MaskedArray)):
        raise MarginError("expected real host xbound")
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for item in value:
            _check_host_cap(item)
    elif isinstance(value, (np.ndarray, np.generic)):
        if value.dtype.kind not in "iuf":
            raise MarginError("expected real host xbound")
    elif not isinstance(value, (float, int)):
        raise MarginError("expected real host xbound")


def _cap_sides(bounds, xp):
    if xp is np:
        _check_host_cap(bounds)
        try:
            sides = np.asarray(bounds, dtype=float)
        except (TypeError, ValueError, OverflowError) as error:
            raise MarginError("expected real host xbound") from error
    else:
        if _namespace(bounds) is not xp or bounds.dtype != xp.float64:
            raise MarginError("expected matching FP64 tensor xbound")
        sides = bounds
    if sides.ndim not in (1, 2) or sides.shape[-1] != 2:
        raise MarginError("expected xbound shape (2,) or (K, 2)")
    return sides


def _cap_rows(bounds, n, margin, policy, xp):
    sides = _cap_sides(bounds, xp)
    if sides.ndim == 2 and sides.shape[0] != n:
        raise MarginError("expected xbound shape (2,) or (K, 2)")
    sides = xp.broadcast_to(sides, (n, 2))
    lo, hi = sides[:, 0], sides[:, 1]
    if xp is np and (not np.isfinite(sides).all() or (lo > hi).any()):
        raise MarginError("expected finite ordered xbound")
    lo, upper, valid = _x_band(lo, hi, margin, policy, xp=xp)
    zero, one = xp.zeros_like(lo), xp.ones_like(lo)
    rows = xp.stack((zero, one, lo, upper), -1)
    impossible = xp.stack((zero, zero, one, one + one), -1)
    return xp.where(valid[:, None], rows, impossible)[:, None, :]


def _node_values(value, n, width):
    values = np.asarray(value, dtype=float)
    if width == 1 and values.shape == (n,):
        values = values[:, None]
    return np.broadcast_to(values, (n, width))


def _linear_blocks(params, grid, scheme):
    a, b, c, F, g, ub, xb = params
    _require_host((a, b, c, F, g, ub, xb))
    n = len(grid)
    if a is not None:
        F = np.asarray(F, dtype=float)
        if F.ndim not in (2, 3) or not F.size:
            raise ValueError("expected F with shape (..., rows, outputs)")
        m, d = F.shape[-2:]

        def project(v):
            v = _node_values(v, n, d)
            return (F @ v[..., None])[..., 0]

        if any(v is None for v in (b, c, g)) or not all(
            np.isfinite(v).all() for v in (a, b, c, F, g)
        ):
            raise ValueError("expected finite canonical parameters")
        rhs = _node_values(g, n, m) - project(c)
        yield (
            scheme,
            np.stack((project(a), project(b), np.full_like(rhs, -np.inf), rhs), -1),
        )
    elif any(v is not None for v in (b, c, F, g)) or (ub is None and xb is None):
        raise ValueError("incomplete canonical constraint")
    for bounds, u in ((ub, True), (xb, False)):
        if bounds is not None:
            sides = np.asarray(np.broadcast_to(bounds, (n, 2)), dtype=float)
            if np.isnan(sides).any():
                raise ValueError("invalid linear row")
            lo, hi = sides.T
            empty = (lo > hi) | (lo == np.inf) | (hi == -np.inf)
            coefficients = np.broadcast_to([float(u), float(not u)], (n, 2))
            rows = np.concatenate((coefficients, sides), -1)
            rows[empty] = [0.0, 0.0, 1.0, 2.0]
            yield (DiscretizationType.Collocation if u else "node"), rows[:, None, :]


class JointVelocityConstraint(LinearConstraint):
    def __init__(self, vlim):
        super().__init__()
        self._fp64_inputs = _fp64_inputs(vlim)
        self.vlim = _limits(vlim)
        self.dof = len(self.vlim)

    def compute_constraint_params(self, path, gridpoints, scaling=-1):
        from ...constraints import velocity_rows

        self._check_dimension(path)
        tangent = np.asarray(path(gridpoints, 1)).reshape(len(gridpoints), -1)
        rows = velocity_rows(*self.limits(gridpoints, tangent), xp=np)
        _, b, lo, hi = np.moveaxis(rows, -1, 0)
        with np.errstate(divide="ignore"):
            lower = np.max(
                np.where(b > 0, lo / b, np.where(lo <= 0, 0.0, np.inf)), axis=1
            )
            upper = np.min(
                np.where(b > 0, hi / b, np.where(lo <= 0, np.inf, -np.inf)), axis=1
            )
        return None, None, None, None, None, None, np.stack((lower, upper), -1)

    def limits(self, grid, tangent):
        if self.dof != tangent.shape[-1]:
            raise ValueError("velocity limit dimension mismatch")
        limits = _like(self.vlim, tangent)
        return tangent, limits[:, 0], limits[:, 1]


class JointVelocityConstraintVarying(JointVelocityConstraint):
    """Pointwise limits and optional certified closed-interval envelopes.

    vlim_interval(a, b) returns (L, U), each (dof, 2). The caller guarantees
    L <= vlim_func(s) <= U by column throughout [a, b], including jump limits.
    Use extrema over all touched cells, polynomial hulls or outward bounds
    from a certified Lipschitz constant. Samples alone cannot certify a band.
    Offline checks retain one-sided limits. Host solves can discard an infinite
    side only where the tangent sign and nonnegative path speed imply it.
    """

    def __init__(self, vlim_func, *, vlim_interval=None):
        if vlim_interval is not None and not callable(vlim_interval):
            raise ValueError("expected callable vlim_interval")
        self.vlim_interval = vlim_interval
        LinearConstraint.__init__(self)
        self.vlim_func = vlim_func

    _limit_transform = None

    def _sample_limit(self, s):
        value = self.vlim_func(s)
        return value if self._limit_transform is None else self._limit_transform(value)

    def get_dof(self):
        """Use sampled limits when available, or probe zero if in domain."""
        if self.dof is None:
            try:
                limits = self._sample_limit(0.0)
            except ValueError:
                return None
            return len(_limits(limits))
        return self.dof

    def limits(self, grid, tangent, *, one_sided=False):
        host = _namespace(tangent) is np
        values = [_limits(self._sample_limit(s), one_sided=one_sided or host) for s in grid]
        bounds = _tensor_array(values)
        if _namespace(bounds) is np:
            bounds = np.stack(values)
        elif host or _namespace(bounds) is not _namespace(tangent) or bounds.dtype != tangent.dtype:
            raise ValueError("expected varying limits matching the path")
        elif _namespace(bounds).__name__ == "torch" and bounds.device != tangent.device:
            raise ValueError("expected varying limits on the path device")
        if bounds.shape[:-1] != tangent.shape:
            raise ValueError("varying velocity limit dimension mismatch")
        self.dof = bounds.shape[1]
        if host:
            tangent = np.asarray(tangent, dtype=float)
            bounds = np.asarray(bounds, dtype=float)
            if not one_sided and not np.isfinite(bounds).all():
                lo, hi = bounds[..., 0], bounds[..., 1]
                lo[np.isneginf(lo) & (tangent >= 0)] = 0.0
                hi[np.isposinf(hi) & (tangent <= 0)] = 0.0
                if not np.isfinite(bounds).all():
                    raise ValueError("invalid joint limits")
        else:
            bounds = _like(bounds, tangent)
        return tangent, bounds[..., 0], bounds[..., 1]


class _SecondOrderRows(LinearConstraint):
    def compute_constraint_params(self, path, gridpoints, scaling=-1):
        self._check_dimension(path)
        return super().compute_constraint_params(path, gridpoints, scaling)


def canlinear_colloc_to_interpolate(
    a, b, c, F, g, xbound, ubound, gridpoints, identical=False
):
    _require_host((a, b, c, F, g, xbound, ubound))
    if a is None:
        return a, b, c, F, g, xbound, ubound
    F, g = np.asarray(F), np.asarray(g)
    if F.ndim not in (2, 3) or not F.size:
        raise ValueError("expected F with shape (..., rows, outputs)")
    rows, outputs = F.shape[-2:]
    n = len(gridpoints)
    a, b, c = (_node_values(v, n, outputs) for v in (a, b, c))
    if g.shape != (rows,):
        g = _node_values(g, n, rows)

    def successor(values):
        return np.concatenate((values[1:], values[-1:]))

    right = successor(a).astype(float, copy=False)
    right[:-1] += 2 * np.diff(gridpoints)[:, None] * b[1:]
    blocks = np.zeros((*F.shape[:-2], 2 * rows, 2 * outputs))
    blocks[..., :rows, :outputs] = F
    blocks[..., rows:, outputs:] = F if F.ndim == 2 else successor(F)
    return (
        np.concatenate((a, right), -1),
        np.concatenate((b, successor(b)), -1),
        np.concatenate((c, successor(c)), -1),
        blocks,
        np.concatenate((g, g if g.ndim == 1 else successor(g)), -1),
        xbound,
        ubound,
    )


class JointAccelerationConstraint(_SecondOrderRows):
    def __init__(self, alim, discretization_scheme=DiscretizationType.Interpolation):
        super().__init__(discretization_scheme=discretization_scheme)
        self.identical = True
        self._fp64_inputs = _fp64_inputs(alim)
        self.alim = _limits(alim)
        self.dof = len(self.alim)

    def _raw_params(self, path, gridpoints):
        tangent, curvature = (
            np.asarray(path(gridpoints, i)).reshape(len(gridpoints), self.dof)
            for i in (1, 2)
        )
        eye = np.eye(self.dof)
        return (
            tangent,
            curvature,
            np.zeros_like(tangent),
            np.vstack((eye, -eye)),
            np.r_[self.alim[:, 1], -self.alim[:, 0]],
            None,
            None,
        )

    def blocks(self, path, grid, jets):
        _, tangent, curvature = jets
        if self.dof != tangent.shape[-1]:
            raise ValueError("acceleration limit dimension mismatch")
        limits = _like(self.alim, tangent)
        yield (
            self.discretization_type,
            linear_rows(
                tangent,
                curvature,
                0.0,
                limits[:, 0],
                limits[:, 1],
                xp=_namespace(tangent),
            ),
        )


class SecondOrderConstraint(_SecondOrderRows):
    def __init__(
        self,
        inv_dyn,
        constraint_F,
        constraint_g,
        dof,
        custom_term=None,
        discretization_scheme=DiscretizationType.Interpolation,
        *,
        coefficients=False,
    ):
        super().__init__(discretization_scheme=discretization_scheme)
        self.inv_dyn, self.constraint_F, self.constraint_g = (
            inv_dyn,
            constraint_F,
            constraint_g,
        )
        self.dof, self.custom_term, self.coefficients = dof, custom_term, coefficients

    def _raw_params(self, path, gridpoints):
        q, qs, qss = [
            np.asarray(path(gridpoints, i)).reshape(len(gridpoints), self.dof)
            for i in range(3)
        ]
        zero = np.zeros(self.dof)

        def terms(p, v, a):
            if self.coefficients:
                return self.inv_dyn(p, v, a)
            c = np.asarray(self.inv_dyn(p, zero, zero))
            return self.inv_dyn(p, zero, v) - c, self.inv_dyn(p, v, a) - c, c

        if isinstance(self.inv_dyn, RobotModel):
            a, b, c = torque_coefficients(self.inv_dyn, q, qs, qss)
        else:
            a, b, c = (
                np.asarray(v).reshape(len(q), -1)
                for v in zip(*(terms(*values) for values in zip(q, qs, qss)))
            )
        if self.custom_term is not None:
            bias = np.stack([self.custom_term(path, s) for s in gridpoints])
            c = c + bias.reshape(len(q), -1)
        F, g = (
            np.stack([f(p) for p in q]) for f in (self.constraint_F, self.constraint_g)
        )
        return a, b, c, F, g, None, None

    @classmethod
    def joint_torque_constraint(
        cls, inv_dyn, taulim, joint_friction, discretization_scheme=1
    ):
        limits = np.asarray(taulim, dtype=float)
        if limits.ndim == 1:
            limits = _limits(limits)
        if limits.ndim != 2 or limits.shape[1] != 2 or not len(limits) or not np.isfinite(limits).all():
            raise ValueError("expected finite torque limits (dof, 2)")
        friction = np.asarray(joint_friction, dtype=float)
        if not np.isfinite(friction).all() or (friction < 0).any():
            raise ValueError("invalid Coulomb friction")
        eye = np.eye(len(limits))
        return cls(
            inv_dyn,
            lambda q: np.vstack((eye, -eye)),
            lambda q: np.r_[limits[:, 1], -limits[:, 0]],
            len(eye),
            lambda path, s: np.sign(path(s, 1)) * friction,
            discretization_scheme,
        )


class JointTorqueConstraint(SecondOrderConstraint):
    def __init__(
        self,
        inv_dyn,
        tau_lim,
        fs_coef=0.0,
        discretization_scheme=DiscretizationType.Collocation,
        *,
        margin_policy="reject",
    ):
        """Use margin_policy="keep" to retain all torque limits, bias and
        friction unchanged. The default rejects positive safety margins.
        """
        policy = validate_policy(margin_policy, torque=True)
        self._fp64_inputs = _fp64_inputs(tau_lim)
        self.tau_lim = _limits(tau_lim)
        self.fs_coef = np.asarray(fs_coef)
        if not np.isfinite(self.fs_coef).all() or (self.fs_coef < 0).any():
            raise ValueError("invalid Coulomb friction")
        eye = np.eye(len(self.tau_lim))
        super().__init__(
            inv_dyn,
            lambda q: np.vstack([eye, -eye]),
            lambda q: np.r_[self.tau_lim[:, 1], -self.tau_lim[:, 0]],
            len(eye),
            lambda path, s: np.sign(path(s, 1)) * self.fs_coef,
            discretization_scheme,
        )

        self.margin_policy = policy
        self.identical = True

    def _raw_params(self, path, gridpoints):
        a, b, c, F, g, ub, xb = super()._raw_params(path, gridpoints)
        return a, b, c, F[0], g[0], ub, xb

    def blocks(self, path, grid, jets):
        if _namespace(jets[0]) is not np:
            raise NotImplementedError("torque dynamics require host geometry")
        if self.dof != jets[0].shape[1]:
            raise ValueError("torque limit dimension mismatch")
        if isinstance(self.inv_dyn, RobotModel):
            rows = torque_rows(
                self.inv_dyn,
                *jets,
                *self.tau_lim.T,
                coulomb=self.fs_coef,
                reversal="zero",
                stops=np.zeros(len(grid), bool),
            )
        else:
            a, b, c, *_ = self._raw_params(path, grid)
            rows = linear_rows(a, b, c, *self.tau_lim.T, xp=np)
        yield self.discretization_type, rows


_NATIVE_CALLBACKS = (
    (JointVelocityConstraint, JointVelocityConstraint.compute_constraint_params),
    (_SecondOrderRows, _SecondOrderRows.compute_constraint_params),
    (LinearConstraint, LinearConstraint.compute_constraint_params),
)


def _canonical_override(constraint):
    """Keep native tensor and two-sided rows only for unmodified implementations."""
    if not isinstance(constraint, LinearConstraint) and not (
        hasattr(constraint, "get_constraint_type")
        and constraint.get_constraint_type() == ConstraintType.CanonicalLinear
    ):
        return None
    callback = constraint.compute_constraint_params
    if getattr(callback, "__self__", None) is constraint:
        implementation = getattr(callback, "__func__", None)
        for family, expected in _NATIVE_CALLBACKS:
            if isinstance(constraint, family):
                return None if implementation is expected else callback
    return callback
