"""First-order JAX transforms on CPU PJRT via native XLA FFI.

On macOS with JAX 0.12.2, backend="metal" dispatches the native Metal
solver from CPU FFI. JAX arrays remain on CPU and require no Metal plugin.
"""

from types import SimpleNamespace
import numpy as np
import jax
import jax.numpy as jnp
from jax.extend import core
from jax.interpreters import ad, batching, mlir

from . import Problem, _native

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


def _attributes(spec, mode):
    return dict(
        nodes=np.asarray(spec.nodes, dtype=np.float64),
        kinds=np.asarray(
            [("free", "stop", "fixed").index(k) for k in spec.kinds], dtype=np.uint8
        ),
        rows=np.asarray(spec.rows, dtype=np.int64).ravel(),
        options=np.asarray([spec.mu, spec.tolerance], dtype=np.float64),
        settings=np.asarray(
            [mode, spec.backend == "metal", spec.iterations], dtype=np.uint64
        ),
    )


def _call(*args, spec, mode):
    shape = _shape(*args, spec=spec, mode=mode)
    call = jax.ffi.ffi_call(_TARGET, jax.ShapeDtypeStruct(shape, spec.dtype))
    return call(*args, **_attributes(spec, mode))


def _lower(ctx, *args, spec, mode):
    return _lower_ffi(ctx, *args, **_attributes(spec, mode))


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


def solve(spec, p):
    """Return x,u,T. Failed forward or product lanes return NaNs."""
    if not isinstance(spec, Problem) or not isinstance(p, (jax.Array, jax.core.Tracer)):
        raise TypeError("expected Problem and a JAX array")
    if p.dtype != spec.dtype:
        raise TypeError("JAX dtype must match the backend, enable x64 for CPU")
    if p.ndim < 1 or p.shape[-1] != spec.inputs or 0 in p.shape[:-1]:
        raise ValueError("invalid parameter layout")
    if jax.default_backend() != "cpu" or (
        not isinstance(p, jax.core.Tracer)
        and any(d.platform != "cpu" for d in p.devices())
    ):
        raise TypeError("only CPU JAX arrays are supported")
    if spec.backend == "cuda":
        raise TypeError("CUDA JAX arrays are unsupported")
    if spec.backend == "metal":
        from . import has_metal

        if not has_metal():
            raise RuntimeError("Metal not compiled")
    return _op.bind(p, spec=spec, mode=0)


def solve_with_status(spec, p):
    y = solve(spec, p)
    return y, jnp.isfinite(y).all(axis=-1)
