import numpy as np
import pytest
import test_resident_torch as cases
from chronopath import resident, trajectory
from chronopath.constraints import terminal_feasible

jax = pytest.importorskip("jax")
jnp = jax.numpy
backend = "cuda" if jax.default_backend() == "gpu" else "cpu"


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_steps(dtype):
    with jax.enable_x64():
        grid = jnp.array(cases.NODES, dtype)
        z = jnp.linspace(0.82, 0.92, 6, dtype=dtype).reshape(2, 3)

        def run(x):
            return cases.objective(x, grid, jnp, backend)

        @jax.jit
        def products(x):
            return jax.grad(run)(x), jax.jvp(run, (x,), (jnp.ones_like(x),))[1]

        np.testing.assert_allclose(jax.jit(jax.vmap(run))(z).mean(), run(z), rtol=1e-5)
        cases.check_steps(z, jax.jit(run), products, dtype == jnp.float32)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_mixed(dtype):
    with jax.enable_x64():
        spec, p, mask = cases.mixed(lambda a: jnp.array(a, dtype), jnp, backend)

        @jax.jit
        def run(x):
            return resident.solve(spec, x, mask)

        result, tangent = jax.jvp(run, (p,), (jnp.ones_like(p),))
        grad = jax.grad(lambda x: run(x).profile.sum())(p)
        flat = p.reshape(4, -1).astype(jnp.float64 if backend == "cpu" else dtype)
        _, raw = jax.jvp(
            lambda x: trajectory.solve_with_status(spec, x)[0],
            (flat,),
            (jnp.ones_like(flat),),
        )
        cases.check_mixed(
            *map(np.asarray, (p, mask, result.feasible, tangent.profile, grad, raw))
        )


def test_terminal_vmap():
    with jax.enable_x64():
        rows = jnp.array(cases.terminal_rows(), dtype=jnp.float64)

        def run(r):
            return cases.collocate(r, backend)

        out = jax.jit(jax.vmap(run))(rows)
        cases.check_terminal(*map(np.asarray, out))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_terminal_boundaries(dtype):
    with jax.enable_x64():
        rows, expected = cases.boundary_rows(dtype == jnp.float32)

        def run(data):
            return cases.boundary_mask(data, backend)

        for check in (run, jax.jit(run)):
            np.testing.assert_array_equal(check(jnp.asarray(rows)), expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_terminal_subnormal_coefficients(dtype):
    t = np.finfo(dtype).smallest_subnormal
    m = np.finfo(dtype).smallest_normal
    scales = [t, -t, m - t, t - m, m, -m, 0.0, -0.0]
    expected = [True] * 6 + [False, False]
    rows = np.tile(
        np.array([1, 0, -2, 2], dtype), (len(scales), len(cases.NODES), 1, 1)
    )
    rows[:, -1, 0, 0] = scales
    rows[:, -1, 0, 2:] = [t, 2 * t]

    def run(data):
        direct = terminal_feasible(data[:, -1], 0.25, xp=jnp)
        return direct, cases.collocate(data, backend)[0]

    with jax.enable_x64():
        for check in (run, jax.jit(run)):
            for mask in check(jnp.asarray(rows)):
                np.testing.assert_array_equal(mask, expected)
