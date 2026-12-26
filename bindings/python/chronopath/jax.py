"""First-order CPU JAX transforms with an explicit host callback."""

from functools import lru_cache
import math
import numpy as np
import jax
import jax.numpy as jnp
from jax.extend import core
from jax.interpreters import ad, batching, mlir

from . import Problem

_op = core.Primitive("chronopath_solve")
_product = core.Primitive("chronopath_product")


def _shape(p, *args, spec, mode):
    return p.shape[:-1] + (spec.inputs if mode == 2 else spec.outputs,)


_CAPACITY = 16


@lru_cache(maxsize=_CAPACITY)
def _prepared(spec, count, packed):
    """Exact primal bytes serve as a replayable token across callback boundaries."""
    params = np.frombuffer(packed, dtype=spec.dtype).reshape(count, spec.inputs)
    return spec.prepare(params)


def _call(*args, spec, mode):
    shape = _shape(*args, spec=spec, mode=mode)
    count = math.prod(shape[:-1])

    def host(p, *seeds):
        params = np.asarray(p).reshape(count, spec.inputs)
        if mode == 0:
            result = spec.solve(params)
        else:
            state = _prepared(spec, count, params.tobytes())
            if seeds:
                seed = np.asarray(seeds[0]).reshape(count, seeds[0].shape[-1])
                result = state.jvp(seed) if mode == 1 else state.vjp(seed)
            else:
                result = state.result
        expected = "Ok" if seeds else "Converged"
        values = result.values.copy() if mode == 3 else result.values
        for i, status in enumerate(result.status):
            if status != expected:
                values[i] = np.nan
        return values.reshape(shape)

    return jax.pure_callback(
        host, jax.ShapeDtypeStruct(shape, spec.dtype), *args, vmap_method="sequential"
    )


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
    mlir.register_lowering(
        primitive, mlir.lower_fun(_call, multiple_results=False), platform="cpu"
    )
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
    if (
        p.ndim not in (1, 2)
        or p.shape[-1] != spec.inputs
        or (p.ndim == 2 and not len(p))
    ):
        raise ValueError("invalid parameter layout")
    if jax.default_backend() != "cpu" or (
        not isinstance(p, jax.core.Tracer)
        and any(d.platform != "cpu" for d in p.devices())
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
