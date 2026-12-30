from functools import partial
from math import prod
import numpy as np
import jax
import jax.numpy as jnp
from jax.extend import core
from jax.interpreters import ad, batching, mlir
from . import _native


def _target(backend):
    return "chronopath_cuda_smooth_v2" if backend == "cuda" else "chronopath_smooth_v2"


for backend in ("cpu", "cuda"):
    if backend == "cpu" or hasattr(_native, "smooth_v2_cuda_forward_raw"):
        jax.ffi.register_ffi_target(
            _target(backend),
            _native.smooth_ffi_handler(backend == "cuda"),
            platform="CUDA" if backend == "cuda" else "cpu",
            api_version=1,
        )


def _call(p, *saved, spec, mode):
    leading = p.shape[:-1]
    b = prod(leading)
    op = 0 if mode == 3 else mode
    settings, options, h, rows = spec.meta(op, b)
    width = spec.inputs if op == 2 else spec.outputs
    args = [
        jnp.asarray(h, jnp.float64),
        jnp.asarray(rows, jnp.int32).reshape(-1, 4),
        p.reshape(b, -1),
    ]
    shapes = [
        jax.ShapeDtypeStruct((b, width), jnp.float64),
        jax.ShapeDtypeStruct((b,), jnp.int32),
    ]
    if op:
        state, code, seed = saved
        ok = code[..., None] == 0
        args.extend(
            (
                state.reshape(b, -1),
                code.reshape(b),
                jnp.where(ok, seed, 0.0).reshape(b, -1),
            )
        )
    else:
        shapes.append(jax.ShapeDtypeStruct((b, 5 * spec.n - 1), jnp.float64))
    if spec.backend == "cuda":
        shapes.append(jax.ShapeDtypeStruct((spec.scratch(op, b),), jnp.uint8))
    values = jax.ffi.ffi_call(_target(spec.backend), shapes)(
        *args,
        settings=np.asarray(settings, np.int64),
        options=np.asarray(options, np.float64),
        grid=np.asarray(h, np.float64),
        rows=np.asarray(rows, np.int32),
    )
    y = values[0].reshape(*leading, width)
    status = values[1].reshape(leading)
    if op:
        return jnp.where(ok, jnp.where(status[..., None] == 0, y, jnp.nan), 0.0)
    return y, status, values[2].reshape(*leading, 5 * spec.n - 1)


_forward = core.Primitive("chronopath_smooth_v2_forward")
_forward.multiple_results = True
_product = core.Primitive("chronopath_smooth_v2_product")


def _abstract(p, *args, spec, mode):
    leading = p.shape[:-1]
    y = p.update(shape=leading + (spec.inputs if mode == 2 else spec.outputs,))
    if mode in (1, 2):
        return y
    return (
        y,
        p.update(shape=leading, dtype=np.dtype("int32")),
        p.update(shape=leading + (5 * spec.n - 1,)),
    )


def _lower(ctx, *args, spec, mode):
    if tuple(ctx.module_context.platforms) != (spec.backend,):
        raise ValueError("smooth backend mismatch")
    return mlir.lower_fun(
        partial(_call, spec=spec, mode=mode), multiple_results=mode in (0, 3)
    )(ctx, *args)


def _batch(args, dims, *, spec, mode):
    size = next(a.shape[d] for a, d in zip(args, dims) if d is not None)
    inputs = [batching.bdim_at_front(a, d, size) for a, d in zip(args, dims)]
    if mode in (1, 2):
        return _product.bind(*inputs, spec=spec, mode=mode), 0
    return _forward.bind(*inputs, spec=spec, mode=mode), (0, 0, 0)


def _higher(*args, **kwargs):
    raise NotImplementedError(
        "smooth endpoints support first-order differentiation only"
    )


def _jvp(primals, tangents, *, spec, mode):
    if mode == 3:
        _higher()
    y, status, state = _forward.bind(*primals, spec=spec, mode=3)
    dy = _product.bind(
        *primals, state, status, ad.instantiate_zeros(tangents[0]), spec=spec, mode=1
    )
    return (y, status, state), (
        dy,
        *(ad.Zero(jax.typeof(a).to_tangent_aval()) for a in (status, state)),
    )


def _transpose(ct, p, state, status, seed, *, spec, mode):
    if (
        mode != 1
        or not ad.is_undefined_primal(seed)
        or any(ad.is_undefined_primal(a) for a in (p, state, status))
    ):
        _higher()
    return (
        None,
        None,
        None,
        _product.bind(p, state, status, ad.instantiate_zeros(ct), spec=spec, mode=2),
    )


for primitive in (_forward, _product):
    primitive.def_impl(jax.jit(_call, static_argnames=("spec", "mode")))
    primitive.def_abstract_eval(_abstract)
    mlir.register_lowering(primitive, _lower)
    batching.primitive_batchers[primitive] = _batch
ad.primitive_jvps[_forward] = _jvp
ad.primitive_jvps[_product] = _higher
ad.primitive_transposes[_product] = _transpose


def apply(spec, p):
    from ._smooth_v2 import validate_arrays

    validate_arrays(spec.backend, p)
    if not jax.config.x64_enabled:
        raise ValueError("smooth endpoints require JAX_ENABLE_X64=1")
    y, status, _ = _forward.bind(p, spec=spec, mode=0)
    return y, status
