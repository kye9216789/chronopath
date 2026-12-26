import numpy as np
import pytest
import chronopath as cp
from chronopath.kinematics import joint_parameters
from test_kinematics import (
    CASES,
    KNOTS,
    RATE,
    STEPS,
    check_gradients,
    check_training,
    curve_case,
)

if not cp.has_cuda():
    pytest.skip("requires ChronoPath CUDA", allow_module_level=True)
jax = pytest.importorskip("jax")
if not any(device.platform == "gpu" for device in jax.devices()):
    pytest.skip("requires JAX CUDA", allow_module_level=True)
rt = pytest.importorskip("rtgeomdl.jax")
cj = pytest.importorskip("chronopath.jax")
jnp = jax.numpy


def setup_curve(case):
    spec, *data = case
    p, w, v, a = map(jnp.asarray, data)
    layer = rt.make_curve_eval_fn(KNOTS, 3, spec.nodes, deriv_order=2)

    def solve(jet):
        return cj.solve(
            spec, joint_parameters(jet[..., 1, :], jet[..., 2, :], v, a, xp=jnp)
        )

    return p, w, layer, solve


@pytest.mark.parametrize("d,b,n", CASES)
def test_gradient(d, b, n):
    case = curve_case(d, b, n)
    p, w, layer, solve = setup_curve(case)

    def objective(p, w):
        times = solve(layer(p, w))[..., -1]
        return times.sum(), times

    with jax.default_matmul_precision("highest"):
        compiled = jax.jit(jax.value_and_grad(objective, (0, 1), has_aux=True)).lower(
            p, w
        )
        ir = compiled.as_text().lower()
        assert "callback" not in ir and ir.count("@chronopath_cuda_v1") == 2
        (_, times), grads = compiled.compile()(p, w)
        assert all(x.devices() == {jax.devices("gpu")[0]} for x in (times, *grads))
        check_gradients(case, *map(np.asarray, (times, *grads)))
        if (d, b, n) == (3, 8, 16):

            def dynamic(p, w, u):
                return solve(rt.eval_curve_ders(u, p, KNOTS, 3, order=2, weights=w))[
                    ..., -1
                ].sum()

            g = jax.jit(jax.grad(dynamic, (0, 1)))(
                p, w, jnp.asarray(case[0].nodes, dtype=p.dtype)
            )
            for actual, expected in zip(g, grads):
                np.testing.assert_allclose(actual, expected, atol=3e-4, rtol=3e-4)


def training_step(layer, solve):
    def objective(p, w):
        times = solve(layer(p, w))[..., -1]
        return times.sum() + 0.01 * ((w - 1) ** 2).sum(), times

    def step(p, w):
        (_, times), (gp, gw) = jax.value_and_grad(objective, (0, 1), has_aux=True)(p, w)
        return p.at[:, 1:-1].add(-RATE * gp[:, 1:-1]), w - RATE * gw, times

    return jax.jit(step)


@pytest.mark.parametrize("d", [2, 3, 6])
def test_training(d):
    case = curve_case(d, 8, 32)
    p, w, layer, solve = setup_curve(case)
    with jax.default_matmul_precision("highest"):
        lowered = training_step(layer, solve).lower(p, w)
        assert "callback" not in lowered.as_text().lower()
        step = lowered.compile()
        history = []
        for _ in range(STEPS):
            p, w, times = step(p, w)
            history.append(times)
        trajectory = jax.jit(lambda p, w: solve(layer(p, w)))(p, w)
        check_training(case, *map(np.asarray, (p, w, trajectory, jnp.stack(history))))
