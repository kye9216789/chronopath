"""First-order CPU JAX transforms with an explicit host callback."""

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


def _call(*args, spec, mode):
    shape = _shape(*args, spec=spec, mode=mode)
    count = math.prod(shape[:-1])

    def host(*values):
        arrays = [np.asarray(a).reshape((count, a.shape[-1])) for a in values]
        result = (spec.solve, spec.jvp, spec.vjp)[mode](*arrays)
        expected = "Converged" if mode == 0 else "Ok"
        for i, status in enumerate(result.status):
            if status != expected:
                result.values[i] = np.nan
        return result.values.reshape(shape)

    return jax.pure_callback(
        host, jax.ShapeDtypeStruct(shape, spec.dtype), *args, vmap_method="sequential"
    )


def _abstract(p, *args, spec, mode):
    return p.update(shape=_shape(p, *args, spec=spec, mode=mode))


def _batch(args, dims, *, spec, mode):
    size = next(a.shape[d] for a, d in zip(args, dims) if d is not None)
    inputs = [batching.bdim_at_front(a, d, size) for a, d in zip(args, dims)]
    return (_op if mode == 0 else _product).bind(*inputs, spec=spec, mode=mode), 0


def _jvp(primals, tangents, *, spec, mode):
    (p,) = primals
    (t,) = tangents
    return (
        _op.bind(p, spec=spec, mode=0),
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
