"""First-order JAX transforms on CPU and CUDA PJRT via native XLA FFI.

On macOS with JAX 0.12.2, backend="metal" dispatches the native Metal
solver from CPU FFI. JAX arrays remain on CPU and require no Metal plugin.
"""

from functools import partial
from math import prod
from types import SimpleNamespace
import numpy as np
import jax
import jax.numpy as jnp
from jax.extend import core
from jax.interpreters import ad, batching, mlir

from . import Problem, _native, has_cuda
from ._torch_layout import cuda_row_settings, cuda_stride, layout_data

_TARGET = "chronopath_solve_v1"
jax.ffi.register_ffi_target(
    _TARGET, _native.ffi_handler(), platform="cpu", api_version=1
)
_lower_ffi = jax.ffi.ffi_lowering(_TARGET)

_op = core.Primitive("chronopath_solve")
_product = core.Primitive("chronopath_product")


def _shape(p, *args, spec, mode):
    return p.shape[:-1] + (spec.inputs if mode == 2 else spec.outputs,)


_CAPACITY = 16


_prepared = SimpleNamespace(cache_clear=_native.clear_jax_cache)


def _attributes(spec, mode, dtype=None):
    return dict(
        nodes=np.asarray(spec.nodes, dtype=np.float64),
        kinds=np.asarray(
            [("free", "stop", "fixed").index(k) for k in spec.kinds], dtype=np.uint8
        ),
        rows=np.asarray(spec.rows, dtype=np.int64).ravel(),
        options=np.asarray([spec.mu, spec.tolerance], dtype=np.float64),
        settings=np.asarray(
            [mode, (2 + int(dtype == np.float32)) if spec.quadratic else spec.backend == "metal", spec.iterations], dtype=np.uint64
        ),
    )


def _call(*args, spec, mode):
    shape = _shape(*args, spec=spec, mode=mode)
    call = jax.ffi.ffi_call(_TARGET, jax.ShapeDtypeStruct(shape, args[0].dtype))
    return call(*args, **_attributes(spec, mode, args[0].dtype))


def _lower(ctx, *args, spec, mode):
    return _lower_ffi(ctx, *args, **_attributes(spec, mode, ctx.avals_in[0].dtype))


def _abstract(p, *args, spec, mode):
    return p.update(shape=_shape(p, *args, spec=spec, mode=mode))


def _batch(args, dims, *, spec, mode):
    if dims[0] is None:
        return jax.lax.map(
            lambda seed: _product.bind(args[0], seed, spec=spec, mode=mode),
            jnp.moveaxis(args[1], dims[1], 0),
        ), 0
    size = next(a.shape[d] for a, d in zip(args, dims) if d is not None)
    inputs = [batching.bdim_at_front(a, d, size) for a, d in zip(args, dims)]
    return (_op if mode in (0, 3) else _product).bind(*inputs, spec=spec, mode=mode), 0


def _jvp(primals, tangents, *, spec, mode):
    (p,) = primals
    (t,) = tangents
    if mode == 3:
        _higher()
    return (
        _op.bind(p, spec=spec, mode=3),
        _product.bind(p, ad.instantiate_zeros(t), spec=spec, mode=1),
    )


def _transpose(ct, p, tangent, *, spec, mode):
    if mode != 1 or ad.is_undefined_primal(p) or not ad.is_undefined_primal(tangent):
        raise NotImplementedError("only first-order ChronoPath pullbacks are supported")
    return None, _product.bind(p, ad.instantiate_zeros(ct), spec=spec, mode=2)


def _higher(*args, **kwargs):
    raise NotImplementedError("ChronoPath supports first-order derivatives only")


for primitive in (_op, _product):
    primitive.def_impl(_call)
    primitive.def_abstract_eval(_abstract)
    mlir.register_lowering(primitive, _lower, platform="cpu")
    batching.primitive_batchers[primitive] = _batch
ad.primitive_jvps[_op] = _jvp
ad.primitive_jvps[_product] = _higher
ad.primitive_transposes[_product] = _transpose


_CUDA_TARGET = "chronopath_cuda_v1"
if hasattr(_native, "ffi_cuda_handler"):
    jax.ffi.register_ffi_target(
        _CUDA_TARGET, _native.ffi_cuda_handler(), platform="CUDA", api_version=1
    )


def _device_call(seed, *residual, spec, mode):
    if mode == 3:
        mode = 0
    n, m = len(spec.nodes), len(spec.rows)
    batch = prod(seed.shape[:-1])
    double = seed.dtype == np.float64
    stride = cuda_stride(spec, double)
    if not spec.inputs or n > 1024 or m > 8192 or not 1 <= batch <= 65536:
        raise ValueError("invalid CUDA problem dimensions")
    data, k = layout_data(spec, double)
    width = (
        max(n + 4, k)
        if not mode
        else 1 + 3 * n + (6 if mode == 1 and not double else 4) * m
    )
    if mode:
        width += spec.cost_inputs
    if batch * (stride + max(width, 1 + 3 * n + 4 * m + spec.cost_inputs)) > 1 << (25 if double else 26):
        raise ValueError("CUDA allocation limit exceeded")
    result = spec.inputs if mode == 2 else spec.outputs
    shapes = [
        jax.ShapeDtypeStruct((batch, size), seed.dtype)
        for size in (result, stride, width)
    ]
    if mode:
        state, mask = residual
    packed = double and mode == 1
    leading = seed.shape[:-1]
    seed = seed.reshape(batch, -1)
    if packed:
        shapes = shapes[1:]
        fixed = [i for i, kind in enumerate(spec.kinds) if kind == "fixed"]
        nodes = jnp.zeros((batch, n), seed.dtype)
        if fixed:
            nodes = nodes.at[:, np.array(fixed)].set(seed[:, : len(fixed)])
        seed = jnp.concatenate(
            (
                mask.reshape(batch, 1).astype(seed.dtype),
                nodes,
                seed[:, len(fixed) :],
                jnp.zeros((batch, 2 * n), seed.dtype),
            ),
            axis=1,
        )
    args = [seed, jnp.asarray(np.asarray(data, seed.dtype))]
    if mode:
        args.extend((state.reshape(batch, stride), mask.reshape(batch)))
    else:
        shapes.append(jax.ShapeDtypeStruct((batch,), jnp.bool_))
    settings = np.array([mode, n, m, spec.kinds.count("fixed"), cuda_row_settings(spec, k)], np.uint32)
    outputs = jax.ffi.ffi_call(_CUDA_TARGET, shapes, vmap_method="broadcast_all")(
        *args, settings=settings
    )
    if packed:
        io = outputs[1]
        return jnp.where(io[:, :1] == 1, io[:, -2 * n :], jnp.nan).reshape(
            *leading, result
        )
    y = outputs[0].reshape(*leading, result)
    if mode:
        return y
    return y, outputs[1].reshape(*leading, stride), outputs[3].reshape(leading)


_cuda_forward = core.Primitive("chronopath_cuda_forward")
_cuda_forward.multiple_results = True
_cuda_product = core.Primitive("chronopath_cuda_product")


def _cuda_abstract(seed, *args, spec, mode):
    y = _abstract(seed, spec=spec, mode=mode)
    if mode in (1, 2):
        return y
    stride = cuda_stride(spec, seed.dtype == np.float64)
    return (
        y,
        seed.update(shape=seed.shape[:-1] + (stride,)),
        seed.update(shape=seed.shape[:-1], dtype=np.dtype("bool")),
    )


def _cuda_lower(ctx, *args, spec, mode):
    fn = partial(_device_call, spec=spec, mode=mode)
    return mlir.lower_fun(fn, multiple_results=mode in (0, 3))(ctx, *args)


def _cuda_batch(args, dims, *, spec, mode):
    product = mode in (1, 2)
    if product and all(d is None for d in dims[1:]):
        return jax.lax.map(
            lambda seed: _cuda_product.bind(seed, *args[1:], spec=spec, mode=mode),
            jnp.moveaxis(args[0], dims[0], 0),
        ), 0
    size = next(a.shape[d] for a, d in zip(args, dims) if d is not None)
    inputs = [batching.bdim_at_front(a, d, size) for a, d in zip(args, dims)]
    primitive = _cuda_product if product else _cuda_forward
    return primitive.bind(*inputs, spec=spec, mode=mode), 0 if product else (0, 0, 0)


def _cuda_jvp(primals, tangents, *, spec, mode):
    if mode == 3:
        _higher()
    y, state, mask = _cuda_forward.bind(*primals, spec=spec, mode=3)
    dy = _cuda_product.bind(
        ad.instantiate_zeros(tangents[0]), state, mask, spec=spec, mode=1
    )
    return (y, state, mask), (
        dy,
        ad.Zero(jax.typeof(state).to_tangent_aval()),
        ad.Zero(jax.typeof(mask).to_tangent_aval()),
    )


def _cuda_transpose(ct, tangent, state, mask, *, spec, mode):
    if (
        mode != 1
        or not ad.is_undefined_primal(tangent)
        or any(ad.is_undefined_primal(a) for a in (state, mask))
    ):
        _higher()
    grad = _cuda_product.bind(ad.instantiate_zeros(ct), state, mask, spec=spec, mode=2)
    return grad, None, None


for primitive in (_cuda_forward, _cuda_product):
    primitive.def_impl(jax.jit(_device_call, static_argnames=("spec", "mode")))
    primitive.def_abstract_eval(_cuda_abstract)
    mlir.register_lowering(primitive, _cuda_lower, platform="cuda")
    batching.primitive_batchers[primitive] = _cuda_batch
ad.primitive_jvps[_cuda_forward] = _cuda_jvp
ad.primitive_jvps[_cuda_product] = _higher
ad.primitive_transposes[_cuda_product] = _cuda_transpose


def solve(spec, p):
    """Return x,u,T. Failed forward or product lanes return NaNs."""
    if not isinstance(spec, Problem) or not isinstance(p, (jax.Array, jax.core.Tracer)):
        raise TypeError("expected Problem and a JAX array")
    if spec.backend == "cuda":
        if p.dtype not in (np.float32, np.float64) or (
            p.dtype == np.float64 and not jax.config.x64_enabled
        ):
            raise TypeError("CUDA JAX requires float32 or x64-enabled float64")
    elif p.dtype != spec.dtype and not (spec.quadratic and p.dtype == np.float32):
        raise TypeError("JAX dtype must match the backend, enable x64 for CPU")
    if p.ndim < 1 or p.shape[-1] != spec.inputs or 0 in p.shape[:-1]:
        raise ValueError("invalid parameter layout")
    if spec.backend == "cuda":
        if not has_cuda() or not any(d.platform == "gpu" for d in jax.devices()):
            raise RuntimeError("CUDA PJRT unavailable")
        if not isinstance(p, jax.core.Tracer) and any(
            d.platform != "gpu" for d in p.devices()
        ):
            raise TypeError("expected a CUDA JAX array")
        return _cuda_forward.bind(p, spec=spec, mode=0)[0]
    if not isinstance(p, jax.core.Tracer) and any(
        d.platform != "cpu" for d in p.devices()
    ):
        raise TypeError("only CPU JAX arrays are supported")
    if spec.backend == "metal":
        from . import has_metal

        if not has_metal():
            raise RuntimeError("Metal not compiled")
    return _op.bind(p, spec=spec, mode=0)


def solve_with_status(spec, p):
    y = solve(spec, p)
    return y, jnp.isfinite(y).all(axis=-1)
