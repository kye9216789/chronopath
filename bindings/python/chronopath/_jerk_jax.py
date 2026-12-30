from functools import partial
from dataclasses import replace
from math import prod
import numpy as np
import jax
import jax.numpy as jnp
from jax.extend import core
from jax.interpreters import ad, batching, mlir
from . import _native
from .jerk import _FP64, _NO_AD, _fp64


@jax.custom_jvp
def guard(value):
    if not jax.config.x64_enabled or value.dtype != jnp.float64:
        raise ValueError(_FP64 + " and JAX_ENABLE_X64=1")
    return value


@guard.defjvp
def _reject_ad(primals, tangents):
    raise ValueError(_NO_AD)


def _target(backend):
    return f"chronopath_jerk_{backend}_v1"


for backend in ("cpu", "cuda"):
    if backend == "cpu" or hasattr(_native, "jerk_cuda_launch"):
        jax.ffi.register_ffi_target(
            _target(backend),
            _native.jerk_ffi_handler(backend == "cuda"),
            platform=backend.upper() if backend == "cuda" else backend,
            api_version=1,
        )


def _width(spec):
    return spec.p + (7 * spec.n + 1 if spec.backend == "cuda" else 0)


def _call(seed, *state, spec, mode):
    if spec.flags:
        _fp64(seed)
    if spec.auto and mode != 4:
        raise ValueError(_NO_AD)
    leading = seed.shape[:-1]
    b = prod(leading)
    cuda = spec.backend == "cuda"
    ty = seed.dtype if cuda else jnp.float64
    args = [seed.astype(ty).reshape(b, -1)]
    operation = 0 if mode == 3 else mode
    if spec.model == "D":
        settings = [
            -1,
            1,
            operation,
            spec.dynamic_breaks,
            int(spec.backward),
            *spec.config,
        ]
    else:
        settings = [-2, 2, spec.flags, operation, spec.n, *spec.settings]
    product = mode in (1, 2)
    if not cuda and spec.model != "D":
        settings.extend((*spec.gridpoints, *spec.stops))
    if product:
        args.extend(a.reshape(b, -1) for a in state)
    elif cuda:
        args.extend(
            (
                jnp.asarray(spec.gridpoints, jnp.float64)[None],
                jnp.asarray(spec.fixed, jnp.int32)[None],
            )
        )
    width = spec.p if mode == 2 else spec.y
    outputs = [(width, ty)]
    if not product:
        outputs.append((_width(spec), jnp.float64))
    outputs.extend(
        ((1, jnp.int32), (1 if product else spec.diagnostics_width, jnp.float64))
    )
    if cuda:
        outputs.append((14 * spec.n + 2 * spec.p, jnp.float64))
    shapes = [jax.ShapeDtypeStruct((b, w), t) for w, t in outputs]
    values = jax.ffi.ffi_call(_target(spec.backend), shapes)(
        *args, config=np.asarray(settings, np.float64)
    )
    y = values[0].astype(seed.dtype)
    if product:
        return jnp.where(values[1] == 0, y, jnp.nan).reshape(*leading, width)
    return (
        y.reshape(*leading, width),
        values[1].reshape(*leading, _width(spec)),
        values[2].reshape(leading),
        values[3].reshape(*leading, spec.diagnostics_width),
    )


_forward = core.Primitive("chronopath_jerk_forward")
_forward.multiple_results = True
_product = core.Primitive("chronopath_jerk_product")


def _abstract(seed, *args, spec, mode):
    if spec.flags:
        _fp64(seed)
    shape = seed.shape[:-1]
    y = seed.update(shape=shape + (spec.p if mode == 2 else spec.y,))
    if mode in (1, 2):
        return y

    def doubles(w):
        return seed.update(shape=shape + (w,), dtype=np.dtype("float64"))

    return (
        y,
        doubles(_width(spec)),
        seed.update(shape=shape, dtype=np.dtype("int32")),
        doubles(spec.diagnostics_width),
    )


def _lower(ctx, *args, spec, mode):
    platform = "cuda" if spec.backend == "cuda" else "cpu"
    if tuple(ctx.module_context.platforms) != (platform,):
        raise ValueError("jerk backend mismatch")
    return mlir.lower_fun(
        partial(_call, spec=spec, mode=mode), multiple_results=mode in (0, 3, 4)
    )(ctx, *args)


def _batch(args, dims, *, spec, mode):
    size = next(a.shape[d] for a, d in zip(args, dims) if d is not None)
    inputs = [batching.bdim_at_front(a, d, size) for a, d in zip(args, dims)]
    if mode in (1, 2):
        return _product.bind(*inputs, spec=spec, mode=mode), 0
    return _forward.bind(*inputs, spec=spec, mode=mode), (0, 0, 0, 0)


def _higher(*args, **kwargs):
    raise NotImplementedError("jerk supports first-order differentiation only")


def _jvp(primals, tangents, *, spec, mode):
    if spec.auto:
        raise ValueError(_NO_AD)
    if mode == 3:
        _higher()
    values = _forward.bind(*primals, spec=spec, mode=3)
    tangent = _product.bind(
        ad.instantiate_zeros(tangents[0]), *values[1:3], spec=spec, mode=1
    )
    return values, (
        tangent,
        *(ad.Zero(jax.typeof(v).to_tangent_aval()) for v in values[1:]),
    )


def _transpose(ct, tangent, state, status, *, spec, mode):
    if (
        mode != 1
        or not ad.is_undefined_primal(tangent)
        or any(ad.is_undefined_primal(a) for a in (state, status))
    ):
        _higher()
    return (
        _product.bind(ad.instantiate_zeros(ct), state, status, spec=spec, mode=2),
        None,
        None,
    )


for primitive in (_forward, _product):
    primitive.def_impl(jax.jit(_call, static_argnames=("spec", "mode")))
    primitive.def_abstract_eval(_abstract)
    mlir.register_lowering(primitive, _lower)
    batching.primitive_batchers[primitive] = _batch
_compiled_product = jax.jit(_call, static_argnames=("spec", "mode"))


def _eager_product(*args, spec, mode):
    value = _compiled_product(*args, spec=spec, mode=mode)
    if spec.backend == "cuda" and not bool(jnp.isfinite(value).all()):
        raise ValueError("invalid jerk product or unavailable sensitivities")
    return value


_product.def_impl(_eager_product)
ad.primitive_jvps[_forward] = _jvp
ad.primitive_jvps[_product] = _higher
ad.primitive_transposes[_product] = _transpose


def apply(spec, params):
    spec._guard_auto_options()
    if spec.flags:
        _fp64(params)
    if spec.auto and (not jax.config.x64_enabled or params.dtype != jnp.float64):
        raise ValueError(_FP64 + " and JAX_ENABLE_X64=1")
    if not jax.config.x64_enabled or params.dtype not in (jnp.float32, jnp.float64):
        raise ValueError("jerk requires JAX_ENABLE_X64=1 and float32 or float64 inputs")
    if spec.backend == "cuda":
        from . import has_cuda

        if not has_cuda():
            raise RuntimeError("jerk CUDA requires NVRTC")
    y, _, status, diag = _forward.bind(params, spec=spec, mode=spec.mode)
    return y, status, diag


@partial(jax.jit, static_argnums=(0,))
def _run(spec, p):
    return apply(spec, p)


@partial(jax.jit, static_argnums=(0, 1))
def _transform(spec, mode, p, w):
    def fn(x):
        return apply(spec, x)[0]

    if mode == "jvp":
        return jax.jvp(fn, (p,), (w,))[1]
    return jax.vjp(fn, p)[1](w)[0]


class Products:
    def __init__(self, spec, params):
        spec._guard_auto_options()
        if spec.model == "D":
            breaks = np.broadcast_to(spec.breaks, (len(params), len(spec.breaks)))
            params = np.concatenate((params, breaks), -1)
            spec = replace(spec, dynamic_breaks=len(spec.breaks))
        self.spec = spec
        self.params = jax.device_put(
            params, jax.devices("gpu" if spec.backend == "cuda" else "cpu")[0]
        )
        self.y, self.status, self.diag = map(np.asarray, _run(spec, self.params))

    def product(self, mode, seed):
        if self.spec.auto:
            raise ValueError(_NO_AD)
        if self.spec.flags:
            _fp64(seed)
        if self.spec.model == "D" and mode == "jvp":
            seed = np.pad(seed, ((0, 0), (0, self.spec.dynamic_breaks)))
        out = np.asarray(
            _transform(
                self.spec, mode, self.params, jax.device_put(seed, self.params.device)
            )
        )
        if not np.isfinite(out).all():
            raise ValueError("invalid jerk product")
        if self.spec.model == "D" and mode == "vjp":
            return out[:, : -self.spec.dynamic_breaks]
        return out
