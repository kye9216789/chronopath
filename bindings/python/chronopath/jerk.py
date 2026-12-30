from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple
from enum import Enum
from numbers import Real
from importlib.util import find_spec
import sys
import numpy as np
from . import _native
from .paths import PiecewisePolynomial
from .nurbs import DynamicNurbsPath


_NO_AD = 'mu="auto" is inference only. Choose a positive fixed mu for derivatives.'
_FP64 = 'mu="auto" requires float64 inputs'


def _backward(mu, backward):
    if isinstance(mu, str) and mu == "auto":
        if backward:
            raise ValueError(_NO_AD)
        return False
    if isinstance(mu, bool) or not isinstance(mu, Real) or not 0 < mu < np.inf:
        raise ValueError('expected positive finite mu or "auto"')
    return True if backward is None else backward


def _framework(value):
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and isinstance(value, torch_mod.Tensor):
        return "torch"
    if any(
        c.__module__.split(".")[0] in ("jax", "jaxlib") for c in type(value).__mro__
    ):
        return "jax"
    return None


def _guard(value, *, static=False):
    if isinstance(value, (tuple, list)):
        items = (_guard(a, static=static) for a in value)
        if isinstance(value, tuple) and hasattr(value, "_fields"):
            return type(value)(*items)
        return type(value)(items)
    framework = _framework(value)
    if framework == "torch":
        from ._jerk_torch import guard

        guard(value, static=static)
    elif framework == "jax":
        if static:
            from jax.core import Tracer

            if isinstance(value, Tracer):
                raise ValueError(_NO_AD)
            return value
        from ._jerk_jax import guard

        return guard(value)
    return value


class Status(str, Enum):
    Ok = "Ok"
    InvalidInput = "InvalidInput"
    Infeasible = "Infeasible"
    Unresolved = "Unresolved"
    InsufficientAccuracy = "InsufficientAccuracy"


@dataclass(frozen=True)
class JerkConstraint:
    v_lim: object
    a_lim: object
    j_lim: object


@lru_cache(maxsize=64)
def _validated_grid(data):
    grid = np.frombuffer(data, dtype=float)
    if grid.size < 3 or grid[0] != 0 or grid[-1] != 1 or not np.all(np.diff(grid) > 0):
        raise ValueError("expected strictly increasing grid from 0 to 1")
    return tuple(grid.tolist())


@dataclass(frozen=True)
class Spec:
    gridpoints: tuple
    d: int
    stops: tuple = ()
    model: str = "A"
    mu: float | str = 0.01
    fraction: float = 0.37
    backend: str = "cpu"
    beta: float = 0.05
    c2: bool = True

    def __post_init__(self):
        _backward(self.mu, None)
        self._guard_auto_options()
        if self.auto:
            _guard(self.gridpoints, static=True)
        grid = np.asarray(self.gridpoints, float)
        if grid.ndim != 1:
            raise ValueError("expected strictly increasing grid from 0 to 1")
        object.__setattr__(self, "gridpoints", _validated_grid(grid.tobytes()))
        object.__setattr__(self, "stops", tuple(self.stops))
        if (
            any(
                type(i) is bool
                or not isinstance(i, (int, np.integer))
                or not 0 < i < len(grid) - 1
                for i in self.stops
            )
            or tuple(sorted(set(self.stops))) != self.stops
        ):
            raise ValueError("expected sorted distinct interior stops")
        if (
            type(self.d) is bool
            or not isinstance(self.d, (int, np.integer))
            or self.d < 1
            or self.model not in ("A", "B", "C->B")
            or not 0 <= self.fraction <= 1
            or not 0 < self.beta < np.inf
        ):
            raise ValueError("invalid jerk settings")
        if self.backend not in ("cpu", "cuda") or (
            self.backend == "cuda" and not hasattr(_native, "jerk_cuda_launch")
        ):
            raise ValueError("unsupported jerk backend")

    @property
    def auto(self):
        return self.mu == "auto"

    @property
    def mode(self):
        return 4 if self.auto else 0

    @property
    def diagnostics_width(self):
        return 24 if self.auto else 16

    def _guard_auto_options(self):
        if self.auto:
            _guard((self.fraction, self.beta), static=True)

    @property
    def settings(self):
        self._guard_auto_options()
        return (
            self.d,
            ("A", "B", "C->B").index(self.model),
            0.01 if self.auto else self.mu,
            self.fraction,
            self.beta,
        )

    @property
    def n(self):
        return len(self.gridpoints)

    @property
    def p(self):
        return 3 * self.d * (self.n + 1) + 2

    @property
    def y(self):
        return 2 * self.n + 1 + (self.n - 2) * self.d

    @property
    def fixed(self):
        return tuple(int(i in (0, *self.stops, self.n - 1)) for i in range(self.n))


class TensorResult(NamedTuple):
    values: object
    status: object
    diagnostics: object
    duration: object
    x: object
    u: object
    j: object
    sigma: object

    @property
    def feasible(self):
        return self.status == 0


def solve(spec, params):
    spec._guard_auto_options()
    if (
        params.ndim < 1
        or params.shape[-1] != spec.p
        or 0 in params.shape
        or spec.c2 is not True
    ):
        raise ValueError("expected nonempty packed parameters and declared C2 geometry")
    framework = _framework(params)
    if framework == "torch":
        from ._jerk_torch import apply
    elif framework == "jax":
        from ._jerk_jax import apply
    elif isinstance(params, np.ndarray) and spec.backend == "cpu":
        apply = _numpy
    else:
        raise TypeError("expected a supported array on the selected backend")
    y, status, diag = apply(spec, params)
    n = spec.n
    return TensorResult(
        y,
        status,
        diag,
        y[..., 0],
        y[..., 1 : n + 1],
        y[..., n + 1 : 2 * n],
        y[..., 2 * n : -1].reshape((*y.shape[:-1], n - 2, spec.d)),
        y[..., -1],
    )


def _numpy(spec, params):
    if spec.auto and params.dtype != np.float64:
        raise ValueError(_FP64)
    if params.dtype not in (np.float32, np.float64):
        raise TypeError("expected floating-point jerk parameters")
    shape = params.shape[:-1]
    batch = _CPU(spec, params.reshape(-1, spec.p))
    return (
        batch.y.astype(params.dtype).reshape(*shape, spec.y),
        batch.status.reshape(shape),
        batch.diag.reshape(*shape, spec.diagnostics_width),
    )


class _CPU:
    def __init__(self, spec, params, acc=(0.0, 0.0)):
        prepare = _native.jerk_prepare_auto if spec.auto else _native.jerk_prepare
        self.native = prepare(
            spec.gridpoints,
            spec.stops,
            spec.settings,
            np.ascontiguousarray(params, np.float64),
            spec.c2,
            acc,
        )
        data, self.info = self.native.result()
        self.y = np.frombuffer(data).reshape(-1, spec.y)
        self.status = np.array(
            [list(Status).index(Status(row[0])) for row in self.info], np.int32
        )
        self.diag = np.array([row[2] for row in self.info])

    def product(self, mode, seed):
        buf = getattr(self.native, mode)(np.ascontiguousarray(seed, np.float64))
        return np.frombuffer(buf).reshape(
            1 if mode == "batch_reduce" else len(seed), -1
        )


@dataclass(frozen=True)
class JerkResult:
    status: Status
    diagnostics: dict
    duration: float = 0.0
    x: object = None
    u: object = None
    j: object = None
    sample: object = None
    sensitivities: object = None

    @property
    def feasible(self):
        return self.status is Status.Ok


def _regular(path):
    if isinstance(path, PiecewisePolynomial):
        if not np.isfinite(path.c).all():
            raise ValueError("nonfinite path")
        coeff = np.asarray(path.c, float)
        for i, h in enumerate(np.diff(path.x)[:-1]):
            for r in range(3):
                poly = np.polynomial.polynomial.polyder(coeff[::-1], r)
                if np.any(
                    abs(
                        np.polynomial.polynomial.polyval(h, poly[:, i]) - poly[0, i + 1]
                    )
                    > 1e-10
                ):
                    return False
        return True
    if isinstance(path, DynamicNurbsPath):
        return np.all(
            np.unique(
                path.knots[1 + path.degree : -1 - path.degree], return_counts=True
            )[1]
            <= path.degree - 2
        )
    raise TypeError("expected PiecewisePolynomial or DynamicNurbsPath")


def _bezier(s):
    t = np.asarray(s)[..., None]
    c = np.array([[1, 0, 0, 0], [-3, 3, 0, 0], [3, -6, 3, 0], [-1, 3, -3, 1]], float)
    return np.stack(
        [
            np.polynomial.polynomial.polyval(
                t[..., 0], np.polynomial.polynomial.polyder(c, r)
            ).T
            for r in range(4)
        ]
    )


class TensorPathResult(NamedTuple):
    status: object
    duration: object
    x: object
    u: object
    j: object
    sample: object
    diagnostics: object

    @property
    def feasible(self):
        return self.status == 0


def _tensor_path(
    path,
    constraint,
    gridpoints,
    boundary,
    stops,
    model,
    mu,
    fraction,
    backend,
    backward,
):
    from .paths import _namespace
    from .clock import _stop_gradient

    rational = isinstance(path, DynamicNurbsPath)
    ref = path.ctrlpts if rational else path.c
    xp = _namespace(ref)
    torch = xp.__name__ == "torch"

    def array(a):
        if torch:
            if ref.is_cuda and isinstance(a, (int, float)):
                return xp.full((), a, device=ref.device, dtype=ref.dtype)
            return xp.as_tensor(a, device=ref.device, dtype=ref.dtype)
        return xp.asarray(a, dtype=ref.dtype)

    d = ref.shape[-1] if rational or ref.ndim > 2 else 1
    spec = Spec(gridpoints, d, stops, model, mu, fraction, backend)
    if torch and ref.is_cuda:
        from ._jerk_torch import _path_grid

        grid = _path_grid(spec.gridpoints, ref.device, ref.dtype)
    else:
        grid = array(gridpoints)
    if rational:
        k = path.knots[path.degree + 1 : -path.degree - 1]
        gap = path.degree - 2
        regular = (
            (k[gap:] > k[:-gap]).all() if gap > 0 else array(float(not len(k))) > 0
        )
    else:
        if path.axis != 0:
            raise ValueError("expected path axis zero")
        c = path.c
        h = (path.x[1:-1] - path.x[:-2]).reshape((-1,) + (1,) * (c.ndim - 2))
        regular = xp.isfinite(c).all()
        for order in range(min(len(c), 3)):
            left = c[0, :-1]
            for a in c[1:]:
                left = left * h + a[:-1]
            regular = regular & (xp.abs(left - c[-1, 1:]) <= 1e-10).all()
            c = (
                xp.stack([v * (len(c) - 1 - i) for i, v in enumerate(c[:-1])])
                if len(c) > 1
                else c
            )
    jets = path.jets(grid, 3)[1:]
    if jets[0].ndim == 1:
        jets = tuple(a[..., None] for a in jets)
    shape = jets[0].shape
    batch = shape[:-2]
    limits = [
        xp.broadcast_to(array(a), batch + (spec.d,))
        for a in (constraint.v_lim, constraint.a_lim, constraint.j_lim)
    ]
    ends = xp.stack([xp.broadcast_to(array(v), batch) for v in boundary], -1)
    if ends.shape[-1] != 4:
        raise ValueError("expected four boundary entries")
    supported = regular & (ends[..., 1::2] == 0).all(-1)
    params = xp.concatenate(
        (*limits, ends[..., ::2], *(a.reshape(batch + (-1,)) for a in jets)), -1
    )
    raw = solve(spec, xp.where(supported[..., None], params, 0.0))
    status = xp.where(supported, raw.status, 3)
    valid = status == 0
    if rational:
        sample = path.jets(raw.sigma[..., None], 0, valid=valid[..., None])[0][
            ..., 0, :
        ]
    else:
        sample = path(raw.sigma).reshape(batch + (spec.d,))
    result = TensorPathResult(
        status,
        raw.duration,
        raw.x,
        raw.u,
        raw.j,
        xp.where(valid[..., None], sample, 0.0),
        xp.where(supported[..., None], raw.diagnostics, 0.0)
        if spec.auto
        else raw.diagnostics,
    )
    if not backward and not spec.auto:
        return TensorPathResult(*(_stop_gradient(xp, a) for a in result))
    return result


def _rational_basis(path, s):
    from .nurbs import _basis, _local_data, _weighted_basis, _quotients

    k, p, c, w = path.knots, path.degree, path.ctrlpts, path.weights
    s = np.atleast_1d(s)
    valid = np.ones(s.shape, bool)
    window, _, weights = _local_data(np, k, p, c, w, s, valid)
    basis = _basis(np, window, p, s[:, None], 3)
    if w is not None:
        basis, _ = _weighted_basis(np, basis, weights, valid)
        basis = np.stack(_quotients(np, basis, basis.sum(-1)), axis=1)
    span = np.clip(np.searchsorted(k, s, side="right") - 1, p, len(c) - 1)
    return basis.transpose(1, 0, 2), span[:, None] - p + np.arange(p + 1)


class Geometry:
    def __init__(self, path, constraint, grid, boundary, controls=None):
        self.path = path
        self.c2 = bool(_regular(path))
        jets = np.array(path.jets(np.asarray(grid, float), 3), float).reshape(
            4, len(grid), -1
        )
        self.d = d = jets.shape[-1]
        if not np.isfinite(jets).all():
            raise ValueError("nonfinite geometry")
        self.basis = None if controls is None else _bezier(grid)
        self.control_count = 0 if controls is None else 4
        self.local = None
        if isinstance(path, DynamicNurbsPath):
            if path.ctrlpts.ndim != 2:
                raise ValueError("host path must be unbatched")
            self.control_count = len(path.ctrlpts)
            self.basis, self.local = _rational_basis(path, grid)
        if controls is not None:
            jets = self.basis @ np.asarray(controls, float)
        limits = [
            np.asarray(a, float)
            for a in (constraint.v_lim, constraint.a_lim, constraint.j_lim)
        ]
        if any(
            a.shape not in ((), (d,)) or not np.all(a > 0) for a in limits
        ) or np.shape(boundary) != (4,):
            raise ValueError(
                "expected positive scalar or joint limits and four boundary entries"
            )
        self.acc = tuple(boundary[1::2])
        self.indices = np.concatenate(
            [
                np.full(d, i, int) if a.ndim == 0 else i + np.arange(d)
                for a, i in zip(limits, np.cumsum([0] + [a.size for a in limits[:-1]]))
            ]
        )
        self.offset = sum(a.size for a in limits)
        self.width = self.offset + 4 + self.control_count * d
        self.params = np.r_[
            np.concatenate([np.broadcast_to(a, d) for a in limits]),
            boundary[::2],
            jets[1:].ravel(),
        ]
        if not np.isfinite(self.params).all() or not np.isfinite(self.acc).all():
            raise ValueError("nonfinite jerk data")

    def at(self, sigma):
        q, v = self.path.jets(np.asarray(sigma), 1)
        return np.atleast_1d(q), np.atleast_1d(v)


class Sensitivities:
    def __init__(self, batch, i, g):
        self.batch, self.i, self.g = batch, i, g
        sigma = batch.y[i, -1]
        self.velocity = g.at(sigma)[1]
        self.sample_basis = None if g.basis is None else _bezier(sigma)[0]
        if g.local is not None:
            basis, indices = _rational_basis(g.path, sigma)
            self.sample_basis = np.zeros(g.control_count)
            self.sample_basis[indices[0]] = basis[0, 0]

    def jvp(self, direction):
        g = self.g
        v = np.asarray(direction, float)
        if v.shape != (g.width,) or not np.isfinite(v).all():
            raise ValueError("invalid tangent")
        seed = np.zeros((len(self.batch.y), len(g.params)))
        row = seed[self.i]
        row[: 3 * g.d] = v[g.indices]
        row[3 * g.d : 3 * g.d + 2] = v[g.offset : g.offset + 4 : 2]
        direct = 0.0
        if g.basis is not None:
            dc = v[g.offset + 4 :].reshape(-1, g.d)
            jets = (
                g.basis[1:] @ dc
                if g.local is None
                else np.einsum("rnc,ncd->rnd", g.basis[1:], dc[g.local])
            )
            row[3 * g.d + 2 :] = jets.ravel()
            direct = self.sample_basis @ dc
        dy = self.batch.product("jvp", seed)[self.i]
        return np.r_[dy[:-1], direct + self.velocity * dy[-1]]

    def seed(self, w):
        if (
            np.shape(w) != (self.batch.y.shape[1] - 1 + self.g.d,)
            or not np.isfinite(w).all()
        ):
            raise ValueError("invalid cotangent")
        return np.r_[w[: -self.g.d], self.velocity @ w[-self.g.d :]]

    def pull(self, row, w):
        g = self.g
        result = np.zeros(g.width)
        np.add.at(result, g.indices, row[: 3 * g.d])
        result[g.offset : g.offset + 4 : 2] = row[3 * g.d : 3 * g.d + 2]
        if g.basis is not None:
            jets = row[3 * g.d + 2 :].reshape(3, -1, g.d)
            controls = np.outer(self.sample_basis, w[-g.d :])
            if g.local is None:
                controls += np.einsum("rnc,rnd->cd", g.basis[1:], jets)
            else:
                np.add.at(
                    controls, g.local, np.einsum("rnc,rnd->ncd", g.basis[1:], jets)
                )
            result[g.offset + 4 :] = controls.ravel()
        return result

    def vjp(self, w):
        seeds = np.zeros_like(self.batch.y)
        seeds[self.i] = self.seed(w)
        return self.pull(self.batch.product("vjp", seeds)[self.i], w)


_FIELDS = "iterations warm_iterations anchors inexact_anchors restoration_iterations shifts backtracks residual scaled_residual linear_residual min_slack min_pivot condition scaled_condition objective withheld".split()


_AUTO_FIELDS = (
    _FIELDS
    + "mu_final continuation_steps attempts gap_ratio last_rel_dt min_physical_margin converged stop_code".split()
)


class PathBatch:
    def __init__(self, spec, geometries, framework="numpy", backward=None):
        spec._guard_auto_options()
        backward = _backward(spec.mu, backward)
        self.spec = spec
        if not geometries or any(
            g.d != spec.d or g.c2 != spec.c2 or g.acc != geometries[0].acc
            for g in geometries
        ):
            raise ValueError("expected homogeneous geometry and acceleration contract")
        self.geometry = geometries
        params = np.stack([g.params for g in geometries])
        if framework == "numpy":
            if spec.backend != "cpu":
                raise ValueError("NumPy requires CPU")
            batch = _CPU(spec, params, geometries[0].acc)
        else:
            if framework == "torch":
                from ._jerk_torch import Products
            elif framework == "jax":
                from ._jerk_jax import Products
            else:
                raise ValueError("unsupported framework")
            if spec.auto and (not spec.c2 or any(geometries[0].acc)):
                params.fill(0)
            batch = Products(spec, params)
        self.batch = batch
        self.results = []
        n = spec.n
        for i, (g, y, code, diag) in enumerate(
            zip(geometries, batch.y, batch.status, batch.diag, strict=True)
        ):
            status = list(Status)[code]
            reason = batch.info[i][1] if hasattr(batch, "info") else status.value
            info = dict(
                zip(_AUTO_FIELDS if spec.auto else _FIELDS, diag, strict=True),
                reason=reason,
                model=spec.model,
                mu=spec.mu,
            )
            if hasattr(batch, "info") and batch.info[i][3]:
                info["sensitivity_error"] = batch.info[i][3]
            if not g.c2 or any(g.acc):
                status = Status.Unresolved
                if spec.auto:
                    info.update(dict.fromkeys(_AUTO_FIELDS, 0.0))
                info["reason"] = (
                    "path is not C2" if not g.c2 else "endpoint acceleration"
                )
            if status is Status.InvalidInput:
                raise ValueError(reason)
            if status is Status.Ok:
                result = JerkResult(
                    status,
                    info,
                    y[0],
                    y[1 : n + 1].copy(),
                    y[n + 1 : 2 * n].copy(),
                    y[2 * n : -1].reshape(n - 2, g.d).copy(),
                    g.at(y[-1])[0],
                    Sensitivities(batch, i, g) if backward and not diag[15] else None,
                )
            else:
                result = JerkResult(status, info)
            self.results.append(result)

    def reduce(self, weights):
        if self.spec.auto:
            raise ValueError(_NO_AD)
        g = self.geometry[0]
        if any(
            a.width != g.width
            or a.offset != g.offset
            or not np.array_equal(a.indices, g.indices)
            for a in self.geometry
        ) or np.shape(weights) != (len(self.results), self.batch.y.shape[1] - 1 + g.d):
            raise ValueError("incompatible reduction layout")
        seeds = np.zeros_like(self.batch.y)
        for i, r in enumerate(self.results):
            if r.feasible:
                if r.sensitivities is None:
                    raise ValueError("sensitivities unavailable")
                seeds[i] = r.sensitivities.seed(weights[i])
        products = self.batch.product("vjp", seeds)
        out = np.zeros(g.width)
        for i, r in enumerate(self.results):
            if r.feasible:
                out += r.sensitivities.pull(products[i], weights[i])
        return out


def retime_jerk(
    path,
    constraint,
    *,
    gridpoints,
    boundary=(0, 0, 0, 0),
    stops=(),
    model="A",
    mu=0.01,
    fraction=0.37,
    backend="cpu",
    backward=None,
):
    from .paths import _namespace

    backward = _backward(mu, backward)
    if not isinstance(path, (PiecewisePolynomial, DynamicNurbsPath)):
        raise TypeError("expected PiecewisePolynomial or DynamicNurbsPath")
    if mu == "auto":
        _guard((fraction, gridpoints), static=True)
        if isinstance(path, PiecewisePolynomial):
            path = PiecewisePolynomial(_guard(path.x), _guard(path.c), axis=path.axis)
        else:
            path = DynamicNurbsPath(
                _guard(path.knots),
                path.degree,
                _guard(path.ctrlpts),
                _guard(path.weights),
            )
        constraint = JerkConstraint(
            *_guard((constraint.v_lim, constraint.a_lim, constraint.j_lim))
        )
        boundary = _guard(boundary)
    if (
        _namespace(path.c if isinstance(path, PiecewisePolynomial) else path.ctrlpts)
        is not np
    ):
        return _tensor_path(
            path,
            constraint,
            gridpoints,
            boundary,
            stops,
            model,
            mu,
            fraction,
            backend,
            backward,
        )
    if isinstance(path, PiecewisePolynomial):
        path = PiecewisePolynomial(np.array(path.x, float), np.array(path.c, float))
    else:
        path = DynamicNurbsPath(
            np.array(path.knots, float),
            path.degree,
            np.array(path.ctrlpts, float),
            None if path.weights is None else np.array(path.weights, float),
        )
    g = Geometry(path, constraint, gridpoints, boundary)
    spec = Spec(gridpoints, g.d, stops, model, mu, fraction, backend, c2=g.c2)
    framework = "numpy"
    if backend == "cuda":
        framework = "jax" if spec.auto and find_spec("torch") is None else "torch"
    return PathBatch(spec, [g], framework, backward).results[0]
