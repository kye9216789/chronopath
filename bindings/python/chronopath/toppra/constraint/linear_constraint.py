import numpy as np

from ...constraints import linear_rows
from ...dynamics import torque_coefficients, torque_rows
from ...paths import _namespace
from ...robot import RobotModel
from .constraint import Constraint, ConstraintType, DiscretizationType


def _like(value, ref):
    xp = _namespace(ref)
    if xp.__name__ == "torch":
        return xp.as_tensor(value, dtype=ref.dtype, device=ref.device)
    return xp.asarray(value, dtype=ref.dtype)


def _limits(values):
    xp = _namespace(values)
    if xp is np:
        values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = xp.stack((-values, values), -1)
    if values.ndim != 2 or values.shape[1] != 2 or not len(values):
        raise ValueError("expected limits (dof,) or (dof, 2)")
    if xp is np and (
        not np.isfinite(values).all() or (values[:, 0] > values[:, 1]).any()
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
    ):
        self.dof = None
        self.identical = F is not None and np.ndim(F) == 2
        self.params = a, b, c, F, g, ubound, xbound
        self.set_discretization_type(discretization_scheme)

    def compute_constraint_params(self, path, gridpoints, scaling=-1):
        if callable(self.params[0]):
            result = tuple(self.params[0](path, gridpoints))
            return result + self.params[5:] if len(result) == 5 else result
        return self.params

    def _check_dimension(self, path):
        if self.dof is not None and path.dof != self.dof:
            raise ValueError(
                f"Wrong dimension: constraint dof ({self.dof}) not equal to path dof ({path.dof})"
            )

    def _raw_params(self, path, grid):
        return self.compute_constraint_params(path, grid)

    def blocks(self, path, grid, jets):
        if _namespace(jets[0]) is not np:
            raise NotImplementedError("canonical callbacks require host geometry")
        yield from _linear_blocks(
            self._raw_params(path, grid), grid, self.discretization_type
        )


def _linear_blocks(params, grid, scheme):
    a, b, c, F, g, ub, xb = params
    if any(_namespace(v) is not np for v in (a, b, c, F, g, ub, xb)):
        raise NotImplementedError("canonical callbacks must return host arrays")
    n = len(grid)
    if a is not None:
        F = np.asarray(F, dtype=float)
        if F.ndim not in (2, 3) or not F.size:
            raise ValueError("expected F with shape (..., rows, outputs)")
        m, d = F.shape[-2:]

        def project(v):
            v = np.asarray(v, dtype=float)
            if d == 1 and v.shape == (n,):
                v = v[:, None]
            v = np.broadcast_to(v, (n, d))
            return (F @ v[..., None])[..., 0]

        if any(v is None for v in (b, c, g)) or not all(
            np.isfinite(v).all() for v in (a, b, c, F, g)
        ):
            raise ValueError("expected finite canonical parameters")
        if m == 1 and np.shape(g) == (n,):
            g = np.asarray(g)[:, None]
        rhs = np.broadcast_to(g, (n, m)) - project(c)
        yield (
            scheme,
            np.stack((project(a), project(b), np.full_like(rhs, -np.inf), rhs), -1),
        )
    elif any(v is not None for v in (b, c, F, g)) or (ub is None and xb is None):
        raise ValueError("incomplete canonical constraint")
    for bounds, u in ((ub, True), (xb, False)):
        if bounds is not None:
            sides = np.broadcast_to(bounds, (n, 2))
            coefficients = np.broadcast_to([float(u), float(not u)], (n, 2))
            yield (
                (DiscretizationType.Collocation if u else "node"),
                np.concatenate((coefficients, sides), -1)[:, None, :],
            )


class JointVelocityConstraint(LinearConstraint):
    def __init__(self, vlim):
        super().__init__()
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
    def __init__(self, vlim_func):
        LinearConstraint.__init__(self)
        self.vlim_func = vlim_func
        self.dof = len(_limits(vlim_func(0)))

    def limits(self, grid, tangent):
        bounds = np.stack([_limits(self.vlim_func(s)) for s in grid])
        if bounds.shape[:-1] != tangent.shape:
            raise ValueError("varying velocity limit dimension mismatch")
        bounds = _like(bounds, tangent)
        return tangent, bounds[..., 0], bounds[..., 1]


class _SecondOrderRows(LinearConstraint):
    def compute_constraint_params(self, path, gridpoints, scaling=-1):
        self._check_dimension(path)
        params = self._raw_params(path, gridpoints)
        if self.discretization_type == DiscretizationType.Collocation:
            return params
        return canlinear_colloc_to_interpolate(*params, gridpoints, self.identical)


def canlinear_colloc_to_interpolate(
    a, b, c, F, g, xbound, ubound, gridpoints, identical=False
):
    if a is None:
        return a, b, c, F, g, xbound, ubound
    a, b, c, F, g = map(np.asarray, (a, b, c, F, g))

    def successor(values):
        return np.concatenate((values[1:], values[-1:]))

    right = successor(a).astype(float, copy=False)
    right[:-1] += 2 * np.diff(gridpoints)[:, None] * b[1:]
    rows, outputs = F.shape[-2:]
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
    ):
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
    LinearConstraint.compute_constraint_params,
    JointVelocityConstraint.compute_constraint_params,
    _SecondOrderRows.compute_constraint_params,
)


def _canonical_override(constraint):
    """Keep native tensor and two-sided rows only for unmodified implementations."""
    if not isinstance(constraint, LinearConstraint) and not (
        hasattr(constraint, "get_constraint_type")
        and constraint.get_constraint_type() == ConstraintType.CanonicalLinear
    ):
        return None
    callback = constraint.compute_constraint_params
    if getattr(callback, "__func__", None) in _NATIVE_CALLBACKS:
        return None
    return callback
