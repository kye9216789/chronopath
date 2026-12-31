"""Host binary64 certificates for piecewise smooth vector and twist paths."""

from dataclasses import dataclass, field
from operator import index

import numpy as np

from .paths import AbstractGeometricPath, PiecewisePolynomial, UnivariateSpline


def _require_binary64():
    """Check gradual underflow and both sides of a nearest-even midpoint."""
    tiny = np.float64(float.fromhex("0x1p-1022"))
    half_ulp = np.float64(float.fromhex("0x1p-53"))
    with np.errstate(under="ignore"):
        half_tiny = tiny * 0.5
        if (
            half_tiny + half_tiny != tiny
            or 1.0 + half_ulp != 1.0
            or 1.0 + 1.5 * half_ulp == 1.0
        ):
            raise ValueError(
                "certification requires gradual underflow and round-to-nearest binary64"
            )


def _finite(value, name, shape=None):
    if isinstance(value, (tuple, list)):
        for item in value:
            _finite(item, name)
    elif type(value) not in (float, np.float64, np.ndarray):
        raise ValueError(f"expected host float64 {name}")
    value = np.asarray(value)
    if value.dtype != np.float64 or not np.isfinite(value).all():
        raise ValueError(f"expected finite host float64 {name}")
    if shape is not None and value.shape != shape:
        raise ValueError(f"expected {name} shape {shape}")
    return value


def _band(value, d):
    if type(value) is not np.ndarray:
        raise ValueError("expected ndarray jet bounds")
    value = _finite(value, "jet bounds", (d, 2))
    if np.any(value[:, 0] > value[:, 1]):
        raise ValueError("reversed jet bounds")
    return value[:, 0], value[:, 1]


@dataclass(frozen=True, eq=False)
class EnclosedPath(AbstractGeometricPath):
    """Attach closed derivative boxes and exact join declarations to a path.

    The caller guarantees pure, immutable providers and a complete list of
    breaks between C² pieces. bounds(a,b) returns two float64 (d,2) arrays
    enclosing all real and evaluated first and second derivatives, including
    both incident limits. Each internal join declares (position, tangent)
    equality using True, False or None for unknown. Sampling can disprove
    these contracts but cannot establish them.

    Joint paths supply q, D=q', C=D'. For body or spatial paths, pose(s)
    returns SO(3) or SE(3), and D is the angular or linear-then-angular
    twist in radians and metres per path unit, from G⁻¹G' or G'G⁻¹
    respectively. Supply a vector primitive q of D. Position equality
    includes both q and G. Evaluate pose at clock.s separately. The second
    trajectory derivative is the twist rate, not origin acceleration.
    Group membership, frame consistency and derivative identities are
    provider obligations.

    To refine, start with grid = np.union1d(grid, path.breaks) and call
    retime(path, constraints, gridpoints=grid, certify="enclose", **options).
    After each successful solve, bisect only stages whose verdict in
    result.diagnostics.internode.stages is sampled or violated. Re-solve
    with the same endpoints, mu and safety margin and fresh bounds. Stop
    on proof, missing contracts, failure, no progress or the node/round cap.
    Inspect report.unproven_constraints for missing row providers, path
    and clock blockers. A short-circuited check leaves other rows unassessed.
    Use strict_enclose=True to require proof for each available trajectory.
    """

    path: object
    breaks: object = field(kw_only=True)
    bounds: object = field(kw_only=True)
    joins: object = field(kw_only=True)
    frame: str = field(default="joint", kw_only=True)
    pose: object = field(default=None, kw_only=True)

    def __post_init__(self):
        if isinstance(
            self.path, (PiecewisePolynomial, UnivariateSpline, EnclosedPath)
        ) or any(
            cls.__module__.startswith("scipy.interpolate")
            for cls in type(self.path).__mro__
        ):
            raise ValueError("cannot wrap polynomial, spline or already enclosed paths")
        if not callable(self.path) or not callable(self.bounds):
            raise ValueError("expected callable path and bounds")
        d = self.path.dof
        if isinstance(d, (bool, np.bool_)) or index(d) <= 0:
            raise ValueError("expected positive path dimension")
        if type(self.frame) is not str:
            raise ValueError("expected a plain string frame")
        if getattr(self.path, "frame", self.frame) != self.frame:
            raise ValueError("path and certificate frames must agree")
        if self.frame == "joint":
            if self.pose is not None:
                raise ValueError("pose requires a body or spatial frame")
        elif (
            self.frame not in ("body", "spatial")
            or d not in (3, 6)
            or not callable(self.pose)
        ):
            raise ValueError("expected body or spatial pose with dimension 3 or 6")
        knots = _finite(self.breaks, "breaks")
        domain = _finite(self.path.path_interval, "domain", (2,))
        if (
            knots.ndim != 1
            or knots.size < 2
            or not np.all(knots[1:] > knots[:-1])
            or not np.array_equal(knots[[0, -1]], domain)
        ):
            raise ValueError("increasing breaks must span the path domain")
        joins = tuple(tuple(pair) for pair in self.joins)
        if len(joins) != len(knots) - 2 or any(
            len(pair) != 2 or any(v is not None and type(v) is not bool for v in pair)
            for pair in joins
        ):
            raise ValueError(
                "expected a pair of equality declarations per internal join"
            )
        object.__setattr__(self, "breaks", tuple(knots))
        object.__setattr__(self, "joins", joins)
        self.jets(knots[0])
        if self.pose is not None:
            n = 3 if d == 3 else 4
            for knot in knots:
                matrix = _finite(self.pose(knot), "pose", (n, n))
                if n == 4 and not np.array_equal(matrix[3], [0.0, 0.0, 0.0, 1.0]):
                    raise ValueError("expected homogeneous pose")
                if not np.linalg.det(matrix[:3, :3]) > 0:
                    raise ValueError("expected orientation-preserving pose")

    @property
    def path_interval(self):
        return self.breaks[0], self.breaks[-1]

    @property
    def dof(self):
        return self.path.dof

    def __call__(self, s, order=0):
        query = _finite(s, "path query")
        if (
            isinstance(order, (bool, np.bool_))
            or order not in (0, 1, 2)
            or np.any(query < self.breaks[0])
            or np.any(query > self.breaks[-1])
        ):
            raise ValueError("expected order 0..2 inside path domain")
        return _finite(self.path(query, order), "path jet", query.shape + (self.dof,))

    def _boxes(self, left, right, jets):
        if not self.breaks[0] <= left <= right <= self.breaks[-1]:
            raise ValueError("interval outside path domain")
        first, second = self.bounds(left, right)
        boxes = _band(first, self.dof), _band(second, self.dof)
        for (lo, hi), samples in zip(boxes, jets):
            if not np.all((lo <= samples) & (samples <= hi)):
                raise ValueError("jet bounds inconsistent with point samples")
        return boxes


def taylor_bounds(a, b, coefficients, tangent_error, curvature_error):
    """Build a single-piece bounds callback from ascending (degree+1,d) powers.

    For z=(s-a)/(b-a), supply independent (d,2) remainder bands for
    D-P(z) and C-P'(z)/(b-a), including coefficient and evaluation errors.
    """
    from ._enclosure import add, mul, point, reciprocal

    a, b = map(float, _finite((a, b), "Taylor domain", (2,)))
    p = _finite(coefficients, "coefficients").copy()
    if not a < b or p.ndim != 2 or not p.size:
        raise ValueError("expected nonempty Taylor polynomial and increasing domain")
    errors = [
        tuple(v.copy() for v in _band(e, p.shape[1]))
        for e in (tangent_error, curvature_error)
    ]

    def bounds(left, right):
        _require_binary64()
        _finite((left, right), "Taylor query", (2,))
        if not a <= left <= right <= b:
            raise ValueError("interval outside Taylor domain")
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            scale = reciprocal(add(point(b), point(-a)))
            z = mul(add((left, right), point(-a)), scale)
            value = point(p[-1])
            derivative = point(np.zeros_like(p[-1]))
            for c in p[-2::-1]:
                derivative = add(mul(derivative, z), value)
                value = add(mul(value, z), point(c))
            return tuple(
                np.stack(add(v, e), axis=-1)
                for v, e in zip((value, mul(derivative, scale)), errors)
            )

    return bounds
