from collections import deque
from collections.abc import Buffer, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import NamedTuple
from enum import Enum, IntEnum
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


def _sequence(value):
    return isinstance(value, Sequence) and not isinstance(value, (str, Buffer))


def _host_buffer(value):
    return (
        isinstance(value, Buffer)
        and not isinstance(value, (np.ndarray, np.generic))
        and _framework(value) is None
    )


def _guard(value, *, static=False):
    if _sequence(value):
        items = (_guard(a, static=static) for a in value)
        if isinstance(value, tuple) and hasattr(value, "_fields"):
            return type(value)(*items)
        return tuple(items) if isinstance(value, tuple) else list(items)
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
    velocity_layout: str = field(default="auto", kw_only=True)

    def __post_init__(self):
        if self.velocity_layout not in ("auto", "constant", "node"):
            raise ValueError("invalid velocity layout")


_KINDS = ("fixed", "box", "lower", "free")
_WIDTH = dict(zip(_KINDS, (1, 2, 1, 0)))


def _speed(value):
    from ._endpoints import parse_speed

    if isinstance(value, str):
        parse_speed(value)
        return "free", ()
    if not isinstance(value, tuple):
        if value is None:
            raise ValueError("expected a speed")
        return "fixed", (value,)
    if len(value) != 2:
        raise ValueError("expected a speed pair")
    lo, hi = value
    if lo is None:
        raise ValueError("expected a lower bound")
    if all(isinstance(a, Real) or a is None for a in value):
        parse_speed(value)
    if hi is None or isinstance(hi, Real) and hi == np.inf:
        return "lower", (lo,)
    return "box", value


def _fp64(*values, grid=False):
    for value in values:
        if _sequence(value):
            _fp64(*value, grid=grid)
        elif grid and type(value) is int:
            continue
        elif value is not None and not (isinstance(value, str) and value == "free"):
            if _host_buffer(value):
                with memoryview(value) as view:
                    valid = view.format in ("d", "=d", "<d", ">d", "@d")
            elif _framework(value) == "torch":
                import torch

                tangent = torch.autograd.forward_ad.unpack_dual(value).tangent
                valid = value.dtype == torch.float64 and (
                    tangent is None or tangent.dtype == torch.float64
                )
            else:
                valid = (
                    type(value) is float or getattr(value, "dtype", None) == np.float64
                )
            if not valid:
                raise TypeError("sampled jerk bounds require float64 inputs")


def _shape(value):
    if _host_buffer(value):
        return np.shape(value)
    if _sequence(value):
        return (len(value),) + (_shape(value[0]) if len(value) else ())
    return tuple(getattr(value, "shape", ()))


def _layout(constraint, boundary, batch, d):
    if len(boundary) != 4:
        raise ValueError("expected four boundary entries")
    kinds = tuple(_speed(a)[0] for a in boundary[::2])
    layout = constraint.velocity_layout
    if layout == "auto":
        v = constraint.v_lim
        shape = _shape(v)
        try:
            constant = np.broadcast_shapes(shape, batch + (d,)) == batch + (d,)
        except ValueError:
            constant = False
        layout = "constant" if constant else "node"
    return kinds, layout


def _array_like(ref, a):
    from .paths import _namespace

    xp = _namespace(ref)
    if xp is not np and _host_buffer(a):
        a = np.asarray(a, dtype=float)
    if xp is not np and _sequence(a) and len(a):
        return xp.stack([_array_like(ref, item) for item in a])
    if xp.__name__ == "torch":
        if isinstance(a, xp.Tensor) and a.device != ref.device:
            raise ValueError("expected tensors on the path device")
        if ref.is_cuda and isinstance(a, Real):
            return xp.full((), a, device=ref.device, dtype=ref.dtype)
        return xp.as_tensor(a, device=ref.device, dtype=ref.dtype)
    return xp.asarray(a, dtype=ref.dtype)


def _boundary_tuple(boundary):
    if _host_buffer(boundary):
        boundary = np.asarray(memoryview(boundary))
    return tuple(boundary)


def _check_path(path, boundary, controls=None):
    if isinstance(path, PiecewisePolynomial):
        _fp64(path.c, path.x)
    else:
        _fp64(path.ctrlpts, path.knots, path.weights)
    _fp64(controls, *(v for v in boundary[1::2] if type(v) is not int))


@lru_cache(maxsize=64)
def _validated_grid(data):
    grid = np.frombuffer(data, dtype=float)
    if grid.size < 3 or grid[0] != 0 or grid[-1] != 1 or not np.all(np.diff(grid) > 0):
        raise ValueError("expected strictly increasing grid from 0 to 1")
    return tuple(grid.tolist())


class _DefaultBackward(IntEnum):
    AUTO = 0
    FIXED = 1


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
    breaks: tuple = ()
    degree: int = 3
    backward: bool | None = None
    dynamic_breaks: int = 0
    endpoint_kinds: tuple = ("fixed", "fixed")
    velocity_layout: str = "constant"

    def __post_init__(self):
        kinds = tuple(self.endpoint_kinds)
        if (
            len(kinds) != 2
            or any(k not in _KINDS for k in kinds)
            or self.velocity_layout not in ("constant", "node")
        ):
            raise ValueError("invalid jerk layout")
        object.__setattr__(self, "endpoint_kinds", kinds)
        if self.model == "D" and self.flags:
            raise ValueError("model D requires fixed speeds and constant limits")
        if self.model == "D" and (self.backend != "cpu" or self.auto):
            raise ValueError("model D requires CPU and fixed positive mu")
        if self.backward is None or isinstance(self.backward, _DefaultBackward):
            default = _DefaultBackward(_backward(self.mu, None))
            object.__setattr__(self, "backward", default)
        else:
            _backward(self.mu, self.backward)
        self._guard_auto_options()
        if self.auto:
            _guard(self.gridpoints, static=True)
        if self.flags:
            _fp64(self.gridpoints, grid=True)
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
            or self.model not in ("A", "B", "C->B", "D")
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
        if self.model == "D":
            return 16 + self.n + 6 * (self.n - 1) + self.samples + 1
        return 24 if self.auto else 16

    @property
    def samples(self):
        return 2 * (self.n // 2 + 1)

    @property
    def config(self):
        return (
            self.n,
            self.d,
            self.degree,
            self.mu,
            self.fraction,
            *self.gridpoints,
            *self.stops,
        )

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
        if self.model == "D":
            k = self.dynamic_breaks or len(self.breaks)
            return 3 * self.d + 4 + 4 * self.d * (k - 1) + self.dynamic_breaks
        m = self.n if self.velocity_layout == "node" else 1
        return (m + 2 + 3 * self.n) * self.d + sum(
            _WIDTH[k] for k in self.endpoint_kinds
        )

    @property
    def flags(self):
        left, right = map(_KINDS.index, self.endpoint_kinds)
        return left | (right << 2) | ((self.velocity_layout == "node") << 4)

    @property
    def limit_shapes(self):
        vector = (self.d,)
        velocity = (self.n, self.d) if self.velocity_layout == "node" else vector
        return velocity, vector, vector

    def pack(self, constraint, start, end, jets):
        from .paths import _namespace

        if self.model == "D":
            raise ValueError("model D requires polynomial geometry")
        self._guard_auto_options()
        limits = (constraint.v_lim, constraint.a_lim, constraint.j_lim)
        if self.auto:
            limits, start, end, jets = _guard((limits, start, end, tuple(jets)))
        if len(jets) != 3 or any(
            a.shape != jets[0].shape or a.shape[-2:] != (self.n, self.d) for a in jets
        ):
            raise ValueError("expected three matching path derivative arrays")
        ref = jets[0]
        xp = _namespace(ref)
        batch = tuple(ref.shape[:-2])
        if constraint.velocity_layout not in ("auto", self.velocity_layout):
            raise ValueError("incompatible velocity layout")
        if self.flags:
            _fp64(
                limits,
                *jets,
                *(v for v in (start, end) if type(v) is not int or v != 0),
            )

        def expand(value, shape):
            return xp.broadcast_to(_array_like(ref, value), batch + shape).reshape(
                batch + (-1,)
            )

        pieces = [expand(a, shape) for a, shape in zip(limits, self.limit_shapes)]
        for value, kind in zip((start, end), self.endpoint_kinds):
            actual, payload = _speed(value)
            if actual != kind:
                raise ValueError("incompatible endpoint kind")
            for v in payload:
                column = expand(v, ())
                if type(v) not in (int, float) or not np.isfinite(v):
                    finite = xp.isfinite(column)
                    pieces[0] = xp.where(finite, pieces[0], 0.0)
                    column = xp.where(finite, column, 0.0)
                pieces.append(column)
        pieces.extend(a.reshape(batch + (-1,)) for a in jets)
        return xp.concatenate(pieces, -1)

    @property
    def y(self):
        if self.model == "D":
            return 1 + (2 + self.d) * self.samples + self.d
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
    if spec.model == "D":
        raise ValueError("use retime_jerk with polynomial geometry for model D")
    spec._guard_auto_options()
    if (
        params.ndim < 1
        or params.shape[-1] != spec.p
        or 0 in params.shape
        or spec.c2 is not True
    ):
        raise ValueError("expected nonempty packed parameters and declared C2 geometry")
    if spec.flags:
        _fp64(params)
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
        self.spec = spec
        if spec.flags:
            _fp64(params)
        if spec.model == "D":
            prepare = (
                _native.continuous_prepare
                if len(params) == 1
                else _native.continuous_prepare_batch
            )
            self.native = prepare(
                spec.config,
                spec.breaks,
                np.ascontiguousarray(params, np.float64),
                bool(spec.backward),
            )
        else:
            prepare = _native.jerk_prepare_auto if spec.auto else _native.jerk_prepare
            self.native = prepare(
                spec.gridpoints,
                spec.stops,
                spec.settings,
                np.ascontiguousarray(params, np.float64),
                spec.c2,
                acc,
                spec.flags,
            )
        data, self.info = self.native.result()
        self.y = np.frombuffer(data).reshape(-1, spec.y)
        self.status = np.array(
            [list(Status).index(Status(row[0])) for row in self.info], np.int32
        )
        self.diag = np.array([row[2] for row in self.info])

    def product(self, mode, seed):
        if self.spec.auto:
            raise ValueError(_NO_AD)
        if self.spec.flags:
            _fp64(seed)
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
    traj: object = None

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
        return _array_like(ref, a)

    d = ref.shape[-1] if rational or ref.ndim > 2 else 1
    batch = tuple(ref.shape[:-2]) if rational else ()
    if rational and path.weights is not None:
        batch = np.broadcast_shapes(batch, path.weights.shape[:-1])
    kinds, layout = _layout(constraint, boundary, batch, d)
    spec = Spec(
        gridpoints,
        d,
        stops,
        model,
        mu,
        fraction,
        backend,
        endpoint_kinds=kinds,
        velocity_layout=layout,
    )
    if spec.flags:
        _check_path(path, boundary)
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
    params = spec.pack(constraint, boundary[0], boundary[2], jets)
    supported = regular
    for acc in boundary[1::2]:
        supported = supported & (xp.broadcast_to(array(acc), batch) == 0)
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
        from .toppra.constraint import JointVelocityConstraintVarying

        path_data = (
            (path.x, path.c)
            if isinstance(path, PiecewisePolynomial)
            else (path.knots, path.ctrlpts, path.weights)
        )
        boundary = _boundary_tuple(boundary)
        self._sources = _guard(
            (
                path_data,
                grid,
                controls,
                boundary,
                constraint.v_lim,
                constraint.a_lim,
                constraint.j_lim,
            ),
            static=True,
        )
        varying = isinstance(constraint.v_lim, JointVelocityConstraintVarying)
        d = (
            path.dof
            if isinstance(path, PiecewisePolynomial)
            else path.ctrlpts.shape[-1]
        )
        if varying:
            constraint = replace(constraint, velocity_layout="node")
        self.kinds, self.layout = _layout(constraint, boundary, (), d)
        spec = Spec(grid, d, endpoint_kinds=self.kinds, velocity_layout=self.layout)
        if spec.flags:
            _check_path(path, boundary, controls)
        if isinstance(path, PiecewisePolynomial):
            path = PiecewisePolynomial(np.array(path.x, float), np.array(path.c, float))
        else:
            path = DynamicNurbsPath(
                np.array(path.knots, float),
                path.degree,
                np.array(path.ctrlpts, float),
                None if path.weights is None else np.array(path.weights, float),
            )
        self.controls = controls
        self.boundary = boundary
        self.path = path
        self.c2 = bool(_regular(path))
        jets = np.array(path.jets(np.asarray(grid, float), 3), float).reshape(
            4, len(grid), -1
        )
        self.d = d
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
        if varying:
            from copy import copy

            def checked_sample(s):
                sample = constraint.v_lim.vlim_func(s)
                _fp64(sample)
                return sample

            varying_limit = copy(constraint.v_lim)
            varying_limit.vlim_func = checked_sample
            _, lower, v = varying_limit.limits(
                np.asarray(grid, float), jets[1], one_sided=True
            )
            if not (np.isfinite(v).all() and (v > 0).all() and (lower == -v).all()):
                raise ValueError("expected finite symmetric positive velocity limits")
            constraint = replace(constraint, v_lim=v, velocity_layout="node")
        self.params = spec.pack(constraint, boundary[0], boundary[2], jets[1:])
        limits = tuple(
            np.asarray(a)
            for a in (constraint.v_lim, constraint.a_lim, constraint.j_lim)
        )
        self.acc = tuple(boundary[1::2])
        if any(not np.all(a > 0) for a in limits) or np.shape(self.acc) != (2,):
            raise ValueError("expected positive limits and scalar acceleration entries")
        indices = []
        offset = 0
        for a, shape in zip(limits, spec.limit_shapes):
            indices.append(
                np.broadcast_to(
                    np.arange(a.size).reshape(a.shape) + offset, shape
                ).ravel()
            )
            offset += a.size
        self.indices = np.concatenate(indices)
        self.offset = offset
        for kind in self.kinds:
            width = _WIDTH[kind]
            indices.append(np.arange(offset, offset + width))
            offset += width + 1
        self.columns = np.concatenate(indices)
        self.control_offset = offset
        self.width = offset + self.control_count * d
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
        if self.batch.spec.flags:
            _fp64(direction)
        v = np.asarray(direction, float)
        if v.shape != (g.width,) or not np.isfinite(v).all():
            raise ValueError("invalid tangent")
        seed = np.zeros((len(self.batch.y), len(g.params)))
        row = seed[self.i]
        row[: len(g.columns)] = v[g.columns]
        direct = 0.0
        if g.basis is not None:
            dc = v[g.control_offset :].reshape(-1, g.d)
            jets = (
                g.basis[1:] @ dc
                if g.local is None
                else np.einsum("rnc,ncd->rnd", g.basis[1:], dc[g.local])
            )
            row[len(g.columns) :] = jets.ravel()
            direct = self.sample_basis @ dc
        dy = self.batch.product("jvp", seed)[self.i]
        return np.r_[dy[:-1], direct + self.velocity * dy[-1]]

    def seed(self, w):
        if self.batch.spec.flags:
            _fp64(w)
            w = np.asarray(w, float)
        if (
            np.shape(w) != (self.batch.y.shape[1] - 1 + self.g.d,)
            or not np.isfinite(w).all()
        ):
            raise ValueError("invalid cotangent")
        return np.r_[w[: -self.g.d], self.velocity @ w[-self.g.d :]]

    def pull(self, row, w):
        g = self.g
        result = np.zeros(g.width)
        np.add.at(result, g.columns, row[: len(g.columns)])
        if g.basis is not None:
            jets = row[len(g.columns) :].reshape(3, -1, g.d)
            controls = np.outer(self.sample_basis, w[-g.d :])
            if g.local is None:
                controls += np.einsum("rnc,rnd->cd", g.basis[1:], jets)
            else:
                np.add.at(
                    controls, g.local, np.einsum("rnc,rnd->ncd", g.basis[1:], jets)
                )
            result[g.control_offset :] = controls.ravel()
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


@dataclass(frozen=True)
class Trajectory:
    knots_t: np.ndarray
    local_seconds: tuple
    sides: tuple

    def __call__(self, t, order=0, side="right"):
        t = np.asarray(t, float)
        if not np.all((0 <= t) & (t <= self.knots_t[-1])):
            raise ValueError("time outside trajectory")
        i = np.searchsorted(self.knots_t, t, side).clip(1, len(self.local_seconds)) - 1
        out = np.empty_like(t)
        for k in np.unique(i):
            mask = i == k
            out[mask] = self.local_seconds[k].deriv(order)(t[mask] - self.knots_t[k])
        return out[()]


def _continuous_geometry(g):
    from copy import copy

    g = copy(g)
    path = g.path
    if isinstance(path, DynamicNurbsPath):
        _check_spline(path)
        breaks = np.unique(path.knots)
        basis, g.local = _rational_basis(path, breaks[:-1])
        g.basis = basis.transpose(1, 0, 2) / np.array([1, 1, 2, 6])[None, :, None]
        coeff = np.einsum("kic,kcd->kid", g.basis, path.ctrlpts[g.local])
        degree = path.degree
    elif g.controls is not None:
        breaks = (0.0, 1.0)
        degree = 3
        g.basis = _bezier([0.0])[:, 0, :][None] / np.array([1, 1, 2, 6])[None, :, None]
        g.local = np.arange(4)[None]
        coeff = g.basis @ np.asarray(g.controls)
    else:
        degree = len(path.c) - 1
        if path.axis or not 1 <= degree <= 3:
            raise ValueError("expected polynomial of degree one through three")
        breaks = path.x
        coeff = np.zeros((len(breaks) - 1, 4, g.d))
        coeff[:, : degree + 1] = (
            path.c[::-1].reshape(degree + 1, -1, g.d).swapaxes(0, 1)
        )
    g.breaks = tuple(breaks)
    g.degree = degree
    g.params = np.r_[g.params[: 3 * g.d], g.boundary, coeff.ravel()]
    g.acc = (0.0, 0.0)
    return g


class ContinuousSensitivities(Sensitivities):
    def __init__(self, batch, i, g):
        self.batch, self.i, self.g = batch, i, g

    def jvp(self, direction):
        g = self.g
        v = np.asarray(direction, float)
        if v.shape != (g.width,) or not np.isfinite(v).all():
            raise ValueError("invalid tangent")
        seed = np.zeros((len(self.batch.y), len(g.params)))
        row = seed[self.i]
        row[: 3 * g.d] = v[g.indices]
        row[3 * g.d : 3 * g.d + 4] = v[g.offset : g.offset + 4]
        if g.basis is not None:
            dc = v[g.offset + 4 :].reshape(-1, g.d)
            row[3 * g.d + 4 :] = (g.basis @ dc[g.local]).ravel()
        return self.batch.product("jvp", seed)[self.i]

    def seed(self, w):
        if np.shape(w) != self.batch.y.shape[1:] or not np.isfinite(w).all():
            raise ValueError("invalid cotangent")
        return w

    def pull(self, row, w):
        g = self.g
        result = np.zeros(g.width)
        np.add.at(result, g.indices, row[: 3 * g.d])
        result[g.offset : g.offset + 4] = row[3 * g.d : 3 * g.d + 4]
        if g.basis is not None:
            dc = row[3 * g.d + 4 :].reshape(-1, 4, g.d)
            np.add.at(
                result[g.offset + 4 :].reshape(-1, g.d),
                g.local,
                g.basis.swapaxes(1, 2) @ dc,
            )
        return result


def _trajectory(spec, diag):
    n = spec.n
    end = 16 + n + 6 * (n - 1)
    return Trajectory(
        diag[16 : 16 + n].copy(),
        tuple(np.polynomial.Polynomial(c) for c in diag[16 + n : end].reshape(-1, 6)),
        tuple({-1: "left", 0: "interior", 1: "right"}[v] for v in diag[end:]),
    )


def _check_spline(path):
    if not 1 <= path.degree <= 3:
        raise ValueError("expected polynomial spline through degree three")
    if path.weights is not None:
        _guard(path.weights, static=True)
        if not bool((path.weights == 1).all()):
            raise ValueError("rational geometry is unsupported")


class PathBatch:
    def __init__(self, spec, geometries, framework="numpy", backward=None):
        spec._guard_auto_options()
        backward = _backward(spec.mu, backward)
        if spec.auto:
            for g in geometries:
                _guard(g._sources, static=True)
        if any(
            g.kinds != spec.endpoint_kinds or g.layout != spec.velocity_layout
            for g in geometries
        ):
            raise ValueError("incompatible jerk layout")
        if spec.model == "D" and geometries:
            geometries = [_continuous_geometry(g) for g in geometries]
            first = geometries[0]
            if not spec.c2 or any(
                g.breaks != first.breaks or g.degree != first.degree for g in geometries
            ):
                raise ValueError("expected common C2 polynomial topology")
            spec = replace(
                spec, breaks=first.breaks, degree=first.degree, backward=backward
            )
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
                zip(
                    _AUTO_FIELDS if spec.auto else _FIELDS,
                    diag[: 24 if spec.auto else 16],
                    strict=True,
                ),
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
            if status is Status.Ok and spec.model == "D":
                m = spec.samples
                result = JerkResult(
                    status,
                    info,
                    y[0],
                    y[1 : 1 + m].copy(),
                    y[1 + m : 1 + 2 * m].copy(),
                    y[1 + 2 * m : -g.d].reshape(m, g.d).copy(),
                    y[-g.d :].copy(),
                    ContinuousSensitivities(batch, i, g)
                    if backward and not diag[15]
                    else None,
                    _trajectory(spec, diag),
                )
            elif status is Status.Ok:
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
        if self.spec.flags:
            _fp64(weights)
            weights = np.asarray(weights, float)
        g = self.geometry[0]
        if any(
            a.width != g.width
            or a.offset != g.offset
            or not np.array_equal(a.indices, g.indices)
            for a in self.geometry
        ) or np.shape(weights) != (
            len(self.results),
            self.batch.y.shape[1] + (0 if self.spec.model == "D" else g.d - 1),
        ):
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
    torque_limits=None,
    rnea=None,
):
    from .paths import _namespace

    if torque_limits is not None or rnea is not None:
        raise ValueError("jerk retiming does not support torque limits or RNEA")
    from .toppra.constraint import JointVelocityConstraintVarying

    varying = isinstance(constraint, JerkConstraint) and isinstance(
        constraint.v_lim, JointVelocityConstraintVarying
    )
    if not isinstance(path, (PiecewisePolynomial, DynamicNurbsPath)):
        if model == "D":
            raise ValueError("model D requires polynomial geometry")
        raise TypeError("expected PiecewisePolynomial or DynamicNurbsPath")
    if varying and (
        backend != "cpu"
        or _namespace(path.c if isinstance(path, PiecewisePolynomial) else path.ctrlpts)
        is not np
    ):
        raise ValueError("varying callbacks require a host path")
    if model == "D":
        if isinstance(constraint, JerkConstraint) and (
            varying
            or constraint.velocity_layout == "node"
            or any(isinstance(v, (tuple, str)) for v in boundary[::2])
        ):
            raise ValueError("model D requires fixed speeds and constant limits")
        if (
            backend != "cpu"
            or isinstance(mu, str)
            or not isinstance(constraint, JerkConstraint)
        ):
            raise ValueError(
                "model D requires CPU, fixed positive mu, polynomial geometry and joint limits"
            )
        if isinstance(path, PiecewisePolynomial) and (
            path.axis or not 2 <= len(path.c) <= 4
        ):
            raise ValueError("expected polynomial through degree three")
        constraint = JerkConstraint(
            *_continuous_value((constraint.v_lim, constraint.a_lim, constraint.j_lim))
        )
        if getattr(constraint.v_lim, "ndim", 0) >= 2 and (
            isinstance(path, PiecewisePolynomial) or path.ctrlpts.ndim == 2
        ):
            raise ValueError("model D requires constant limits")
        boundary = _continuous_value(boundary)
        constraint = replace(constraint, velocity_layout="constant")
        gridpoints = _continuous_value(gridpoints)
        fraction = _continuous_value(fraction)
        tensor = _continuous_tensor(
            path,
            constraint,
            gridpoints,
            boundary,
            stops,
            mu,
            fraction,
            _backward(mu, backward),
        )
        if tensor is not None:
            return tensor
    backward = _backward(mu, backward)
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
            *_guard((constraint.v_lim, constraint.a_lim, constraint.j_lim)),
            velocity_layout=constraint.velocity_layout,
        )
        boundary = _guard(_boundary_tuple(boundary))
    elif _host_buffer(boundary):
        boundary = _boundary_tuple(boundary)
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
    g = Geometry(path, constraint, gridpoints, boundary)
    spec = Spec(
        gridpoints,
        g.d,
        stops,
        model,
        mu,
        fraction,
        backend,
        c2=g.c2,
        endpoint_kinds=g.kinds,
        velocity_layout=g.layout,
    )
    framework = "numpy"
    if backend == "cuda":
        framework = "jax" if find_spec("torch") is None else "torch"
    return PathBatch(spec, [g], framework, backward).results[0]


class TensorTrajectory(NamedTuple):
    knots_t: object
    local_seconds: object
    sides: object

    def __call__(self, t, order=0, side="right"):
        from .paths import _namespace

        xp = _namespace(self.knots_t)
        if side not in ("left", "right") or order not in range(6):
            raise ValueError("expected left or right and order zero through five")
        t = (
            xp.asarray(t, dtype=xp.float64)
            if xp.__name__ != "torch"
            else xp.as_tensor(t, dtype=xp.float64, device="cpu")
        )
        knots = self.knots_t
        value = 0.0
        for i in range(knots.shape[-1] - 1):
            local = t - knots[..., i]
            piece = 0.0
            for power in range(5, order - 1, -1):
                term = self.local_seconds[..., i, power]
                for j in range(order):
                    term = term * (power - j)
                piece = piece * local + term
            value = xp.where(
                (local >= 0) if side == "right" or i == 0 else (local > 0), piece, value
            )
        return value


class ContinuousTensorResult(NamedTuple):
    status: object
    duration: object
    x: object
    u: object
    j: object
    sample: object
    diagnostics: object
    traj: TensorTrajectory

    @property
    def feasible(self):
        return self.status == 0


def _continuous_value(value):
    if _framework(value) or isinstance(value, Real):
        return value
    if not isinstance(value, np.ndarray):
        if isinstance(value, (str, bytes, bytearray)) or hasattr(
            value, "__cuda_array_interface__"
        ):
            raise ValueError("model D requires CPU numeric inputs")
        try:
            view = memoryview(value)
        except TypeError:
            if isinstance(value, (Sequence, deque)):
                return tuple(_continuous_value(item) for item in value)
            if str(getattr(value, "device", "cpu")) != "cpu" or not (
                hasattr(value, "__array__") or hasattr(value, "__array_interface__")
            ):
                raise ValueError("model D requires CPU numeric inputs")
            value = np.asarray(value)
        else:
            if view.format.lstrip("@=<>!") in ("e", "f"):
                raise ValueError("model D requires float64")
            value = np.asarray(view)
    if value.dtype == object:
        if not value.ndim:
            return _continuous_value(value.item())
        return tuple(_continuous_value(item) for item in value)
    return value


def _continuous_leaves(value):
    if isinstance(value, tuple):
        for item in value:
            yield from _continuous_leaves(item)
    else:
        yield value


def _continuous_inputs(dynamic, knots, weights, grid, fraction):
    frameworks = set()
    for name, group in (
        (None, dynamic),
        ("knots/breaks", knots),
        ("weights", weights),
        ("gridpoints", grid),
        ("fraction", fraction),
    ):
        for a in _continuous_leaves(group):
            framework = _framework(a)
            if framework == "torch":
                import torch

                if a.device.type != "cpu" or a.dtype != torch.float64:
                    raise ValueError("model D requires CPU float64")
            elif framework == "jax":
                import jax

                if a.dtype != np.float64 or (
                    not isinstance(a, jax.core.Tracer)
                    and any(d.platform != "cpu" for d in a.devices())
                ):
                    raise ValueError("model D requires CPU float64")
                if name == "knots/breaks":
                    continue
            else:
                if (
                    isinstance(a, (np.ndarray, np.floating))
                    and a.dtype.kind == "f"
                    and a.dtype.itemsize != 8
                ):
                    raise ValueError("model D requires float64")
                continue
            if name:
                try:
                    _guard(a, static=True)
                except ValueError:
                    raise ValueError(f"model D requires fixed {name}") from None
            if name is None or name == "gridpoints":
                frameworks.add(framework)
    return frameworks


def _continuous_tensor(path, constraint, grid, boundary, stops, mu, fraction, backward):
    from .clock import _stop_gradient

    spline = isinstance(path, DynamicNurbsPath)
    ref = path.ctrlpts if spline else path.c
    knots = path.knots if spline else path.x
    limits = (constraint.v_lim, constraint.a_lim, constraint.j_lim)
    if len(boundary) != 4:
        raise ValueError("expected four boundary entries")
    frameworks = _continuous_inputs(
        (ref, limits, boundary), knots, path.weights if spline else None, grid, fraction
    )
    if spline:
        _check_spline(path)
    if not frameworks:
        return None
    if len(frameworks) != 1:
        raise ValueError("expected one tensor framework")
    torch = "torch" in frameworks
    if torch:
        import torch as xp
        from ._jerk_torch import apply
    else:
        import jax
        import jax.numpy as xp
        from ._jerk_jax import apply

        if not jax.config.x64_enabled:
            raise ValueError("model D requires JAX_ENABLE_X64=1")

        @jax.custom_jvp
        def fixed_breaks(x):
            return x

        @fixed_breaks.defjvp
        def reject_break_ad(primals, tangents):
            raise ValueError("model D requires fixed knots/breaks")

        knots = fixed_breaks(xp.asarray(knots))

    def array(a):
        if isinstance(a, tuple) and a:
            return xp.stack([array(item) for item in a])
        if torch:
            return xp.as_tensor(a, dtype=xp.float64, device="cpu")
        return xp.asarray(a, dtype=xp.float64)

    if spline:
        degree = path.degree
        breaks = knots[degree:-degree]
        jets = path.jets(breaks[:-1], 3)
        coeff = xp.stack(
            [array(jet) / scale for jet, scale in zip(jets, (1, 1, 2, 6))], -2
        )
    else:
        if ref.ndim not in (2, 3):
            raise ValueError("expected scalar or vector polynomial")
        degree = len(ref) - 1
        breaks = knots
        rows = [array(c).reshape(len(breaks) - 1, -1) for c in reversed(ref)]
        coeff = xp.stack(rows + [xp.zeros_like(rows[0])] * (4 - len(rows)), -2)
    batch = coeff.shape[:-3]
    d = coeff.shape[-1]
    spec = Spec(
        grid, d, stops, "D", mu, float(fraction), degree=degree, backward=backward
    )
    vectors = [array(a) for a in limits]
    if any(a.shape not in ((), (d,), batch + (d,)) for a in vectors):
        raise ValueError("expected scalar or per-axis limits")
    pieces = [xp.broadcast_to(a, batch + (d,)) for a in vectors]
    pieces.append(xp.stack([xp.broadcast_to(array(a), batch) for a in boundary], -1))
    pieces.append(coeff.reshape(batch + (-1,)))
    if torch:
        spec = replace(spec, breaks=tuple(np.asarray(breaks, float)))
    else:
        spec = replace(spec, dynamic_breaks=len(breaks))
        pieces.append(xp.broadcast_to(array(breaks), batch + (len(breaks),)))
    params = xp.concatenate(pieces, -1)
    if not backward:
        params = _stop_gradient(xp, params)
    y, status, diag = apply(spec, params)
    n, m = spec.n, spec.samples
    end = 16 + n + 6 * (n - 1)
    traj = TensorTrajectory(
        diag[..., 16 : 16 + n],
        diag[..., 16 + n : end].reshape(batch + (n - 1, 6)),
        diag[..., end:],
    )
    return ContinuousTensorResult(
        status,
        y[..., 0],
        y[..., 1 : 1 + m],
        y[..., 1 + m : 1 + 2 * m],
        y[..., 1 + 2 * m : -d].reshape(batch + (m, d)),
        y[..., -d:],
        diag[..., :16],
        traj,
    )
