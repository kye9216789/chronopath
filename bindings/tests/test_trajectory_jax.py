import numpy as np
import pytest

from chronopath.nurbs import DynamicNurbsPath
import test_trajectory_torch as cases

jax = pytest.importorskip("jax")
jnp = jax.numpy


@pytest.fixture(autouse=True)
def x64():
    with jax.enable_x64():
        yield


@pytest.mark.parametrize("degree", range(1, 6))
@pytest.mark.parametrize("rational", [False, True])
def test_jets(degree, rational):
    k, c, w, s, ref = cases.jet_case(degree, rational)

    def sample(c, w, s):
        path = DynamicNurbsPath(jnp.asarray(k), degree, c, w)
        return path.jets(s)

    args = (jnp.asarray(c), None if w is None else jnp.asarray(w), jnp.asarray(s))
    f = jax.jit(jax.vmap(sample))
    jets, tangent = jax.jvp(
        lambda t: f(*args[:2], t), (args[2],), (jnp.ones_like(args[2]),)
    )
    np.testing.assert_allclose(np.stack(jets), ref, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(tangent[2], ref[3], atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_isolation(dtype):
    args = cases.mixed(lambda a: jnp.asarray(a, dtype))
    f = jax.jit(jax.value_and_grad(cases.mixed_loss, (1, 2, 3), has_aux=True))
    (_, y), grads = f(*args)
    cases.check_mixed(jax.tree.map(np.asarray, y), list(map(np.asarray, grads)))


def test_polynomial():
    args = tuple(map(jnp.asarray, cases.poly_inputs()))

    def loss(c, t):
        return cases.polynomial(c, t, jnp.asarray)

    cases.check_poly(jax.jit(jax.grad(loss, (0, 1)))(*args))


def test_solver():
    from chronopath.jax import solve

    cuda = jax.devices()[0].platform == "gpu"

    def array(x):
        return jnp.asarray(x, dtype=jnp.float32 if cuda else jnp.float64)

    loss = cases.problem(jnp, array, solve, "cuda" if cuda else "cpu")
    args = tuple(map(array, (cases.CONTROLS, cases.WEIGHTS, cases.TIMES)))
    fn = jax.jit(jax.value_and_grad(loss, (0, 1, 2)))
    ir = str(fn.lower(*args).compiler_ir("stablehlo")).lower()
    assert "callback" not in ir and "chronopath" in ir
    value, grads = fn(*args)
    assert all(a.devices() == args[0].devices() for a in (value, *grads))
    batch = tuple(jnp.stack((a, a * 1.01)) for a in args)

    def products(*xs):
        direction = tuple(0.01 * a for a in xs)
        _, jv = jax.jvp(loss, xs, direction)
        val, pullback = jax.vjp(loss, *xs)
        return val, jv, pullback(jnp.ones_like(val))

    values, jv, vjp = jax.jit(jax.vmap(products))(*batch)
    assert jnp.isfinite(values).all()
    np.testing.assert_allclose(
        jv,
        sum((a * b * 0.01).reshape(2, -1).sum(-1) for a, b in zip(batch, vjp)),
        atol=1e-5,
    )
    cases.check_solver(value, grads, cuda)


def test_failed_solver():
    from chronopath.trajectory import solve_with_status

    cuda = jax.devices()[0].platform == "gpu"

    def array(x):
        return jnp.asarray(x, dtype=jnp.float32 if cuda else jnp.float64)

    loss, p = cases.failed_batch(array, solve_with_status, "cuda" if cuda else "cpu")
    (value, status), gradient = jax.jit(jax.value_and_grad(loss, has_aux=True))(p)
    cases.check_failed(
        np.asarray(value), tuple(map(np.asarray, status)), np.asarray(gradient)
    )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_dynamic_domain(dtype):
    k = jnp.array([-2.0, -2.0, 0.0, 0.0], dtype)
    c = jnp.array([[1.0], [3.0]], dtype)
    w = jnp.array([1.0, 2.0], dtype)
    s = jnp.array([-2.0, -1.0, 0.0, 1.0, jnp.nan], dtype)

    def loss(c, w, s):
        q = DynamicNurbsPath(k, 1, c, w)(s)
        return q[:3].sum(), q

    (_, q), grads = jax.jit(jax.value_and_grad(loss, (0, 1, 2), has_aux=True))(c, w, s)
    np.testing.assert_allclose(q[:3, 0], [1.0, 7 / 3, 3.0], rtol=2e-7)
    assert jnp.isnan(q[3:]).all()
    assert all(jnp.isfinite(g).all() for g in grads) and not grads[-1][3:].any()


@pytest.mark.parametrize(
    "case", ["rational", "jets", "trajectory", "spacing", "extreme"]
)
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_rejected_samples(dtype, case):
    def differentiate(fn, *args):
        f = jax.jit(jax.value_and_grad(fn, tuple(range(len(args))), has_aux=True))
        (value, aux), grads = f(*args)
        return np.asarray(value), np.asarray(aux), tuple(map(np.asarray, grads))

    cases.check_rejected_samples(
        jnp,
        lambda x: jnp.asarray(x, dtype),
        differentiate,
        dtype == jnp.float32,
        case=case,
    )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("degree", [3, 4, 5])
def test_tight_span(dtype, degree):
    def array(a):
        return jnp.asarray(a, dtype)

    k, c = cases.tight_curve(array, degree, dtype == jnp.float32)
    jets = jax.jit(jax.grad(cases.tight_jets, 2))
    clock = jax.jit(jax.value_and_grad(cases.tight_trajectory, (3, 4), has_aux=True))
    rejected = [-1.0, np.nan, 0.0] if degree == 3 else [-1.0, np.nan]
    for times in ([0.75], [0.75, *rejected]):
        t = array(times)
        ds = jets(k, c, t)
        if degree != 3:
            np.testing.assert_allclose(ds, [degree] + [0.0] * (len(t) - 1), rtol=2e-6)
            continue
        np.testing.assert_array_equal(ds, [3.0] + [0.0] * (len(t) - 1))
        (value, valid), (dx, dt) = clock(
            k, c, array([0.0, 0.5, 1.0]), array([1.0, 1.0, 1.0]), t
        )
        cases.check_tight_clock(value, valid, dx, dt)


@pytest.mark.parametrize("dtype,small", [(jnp.float32, 1e-25), (jnp.float64, 1e-180)])
def test_jit_tiny_endpoint(dtype, small):
    knots = jnp.array([0.0, 0.0, 1.0, 1.0], dtype)

    @jax.jit
    def sample(c, w, s):
        return DynamicNurbsPath(knots, 1, c, w).jets(s, 1)

    q, v = sample(
        jnp.array([[1.0], [3.0]], dtype),
        jnp.array([small, 1.0], dtype),
        jnp.array([0.3, 0.0], dtype),
    )
    np.testing.assert_allclose(q[:, 0], [3.0, 1.0], rtol=2e-6)
    np.testing.assert_allclose(v[1, 0], 2.0 / small, rtol=2e-6)
