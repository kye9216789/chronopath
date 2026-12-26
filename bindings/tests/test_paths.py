from importlib.util import find_spec

import numpy as np
import pytest
from chronopath.grid import propose_gridpoints
from chronopath.paths import PiecewisePolynomial, quintic_hermite

X = np.array([-0.5, 0.25, 1.5, 2.0])
S = np.array([[0.07, 0.83], [1.72, -0.24]])
C = np.random.default_rng(56).normal(size=(6, 3, 2))
W = np.random.default_rng(57).normal(size=(3, 4, 2))


@pytest.mark.parametrize("degree", [0, 1, 2, 3, 5, 8])
def test_ppoly(degree):
    scipy = pytest.importorskip("scipy.interpolate")
    c = np.random.default_rng(56).normal(size=(degree + 1, 3, 2, 3))
    ref = scipy.PPoly(c, X)
    path = PiecewisePolynomial.from_scipy(ref)
    queries = np.stack([X, np.nextafter(X, X[0]), np.nextafter(X, X[-1])])
    for order, value in enumerate(path.jets(queries)):
        np.testing.assert_allclose(value, ref(queries, order), atol=3e-13, rtol=3e-14)
        np.testing.assert_array_equal(path(X[1], order), value[0, 1])
    assert path(np.empty(0)).shape == (0, 2, 3)


@pytest.mark.parametrize("bc", ["natural", "clamped", "not-a-knot", "periodic"])
def test_cubic(bc):
    scipy = pytest.importorskip("scipy.interpolate")
    q = W[0].T.copy()
    q[:, -1] = q[:, 0]
    ref = scipy.CubicSpline(X, q, axis=1, bc_type=bc)
    path = PiecewisePolynomial.from_scipy(ref)
    for order, value in enumerate(path.jets(S)):
        np.testing.assert_allclose(value, ref(S, order), atol=3e-14, rtol=3e-14)


def test_quintic():
    path = quintic_hermite(X, *W)
    for k in range(3):
        np.testing.assert_allclose(path(X, k), W[k], atol=5e-13, rtol=0)
        np.testing.assert_allclose(
            path(np.nextafter(X, X[0]), k), W[k], atol=5e-13, rtol=0
        )


def test_shapes_and_mask():
    path = PiecewisePolynomial(X, np.array([[1, 2, 3]]))
    np.testing.assert_array_equal(path(X), [1, 2, 3, 3])
    for jet in path.jets([np.nan, np.inf, -1, 2.1]):
        assert np.isnan(jet).all()
    with pytest.raises(ValueError):
        path(S, 4)
    with pytest.raises(ValueError):
        PiecewisePolynomial(X, C[:, :-1])
    with pytest.raises(ValueError):
        quintic_hermite(X, W[0], W[1], W[2, :-1])


def test_shared_grid_batch():
    batch = np.stack([C, 2 * C, -C], axis=2).astype(np.float32)
    path = PiecewisePolynomial(X.astype(np.float32), batch, axis=1)
    for k, jet in enumerate(path.jets(S.astype(np.float32))):
        assert jet.shape == (3, 2, 2, 2)
        assert jet.dtype == np.float32
        for i in range(3):
            single = PiecewisePolynomial(path.x, batch[:, :, i])
            np.testing.assert_array_equal(jet[i], single(S.astype(np.float32), k))


@pytest.mark.parametrize("x", [[1], [0, 0], [1, 0], [0, np.inf], [0, np.nan], [[0, 1]]])
def test_bad_knots(x):
    with pytest.raises(ValueError):
        PiecewisePolynomial(x, np.ones((2, 1)))


def test_grid():
    path = PiecewisePolynomial([0, 1], [[1], [0], [0], [0]])
    grid = propose_gridpoints(
        path, max_err_threshold=0.5, max_seg_length=1, min_nb_points=2
    )
    np.testing.assert_array_equal(grid, [0, 0.5, 0.75, 1])
    line = PiecewisePolynomial([0, 0.25, 1], [[1, 1]])
    assert propose_gridpoints(line, min_nb_points=2, max_seg_length=1).tolist() == [
        0,
        0.25,
        1,
    ]
    seed = [0, 0.5, 1]
    for length, count in [(0.25, 2), (1, 4)]:
        result = propose_gridpoints(
            line, max_seg_length=length, min_nb_points=count, gridpoints=seed
        )
        assert result.dtype == np.float64
        np.testing.assert_array_equal(result, np.linspace(0, 1, 5))
    assert seed == [0, 0.5, 1]
    with pytest.raises(ValueError):
        propose_gridpoints(line, max_iteration=1, max_seg_length=1, min_nb_points=2)
    adjacent = PiecewisePolynomial([1, np.nextafter(1.0, 2.0)], [[1]])
    with pytest.raises(ValueError, match="representable"):
        propose_gridpoints(adjacent)


@pytest.mark.parametrize(
    "options",
    [
        {"max_err_threshold": 0},
        {"max_seg_length": -1},
        {"max_iteration": 0},
        {"min_nb_points": 1},
        {"max_err_threshold": np.nan},
        {"max_seg_length": np.inf},
        {"gridpoints": [0, 1, 1]},
        {"gridpoints": [0, 0.5]},
        {"gridpoints": [0, np.nan, 1]},
        {"max_iteration": 1},
        {"min_nb_points": 2.5},
    ],
)
def test_bad_grid(options):
    with pytest.raises(ValueError):
        propose_gridpoints(PiecewisePolynomial([0, 1], [[1]]), **options)


def objective(x, data, s, hermite):
    path = quintic_hermite(x, *data) if hermite else PiecewisePolynomial(x, data)
    return sum(jet.sum() for jet in path.jets(s))


def reference_jet(coefficients, order):
    if find_spec("scipy"):
        from scipy.interpolate import PPoly

        return PPoly(coefficients, X)(S, order)
    from numpy.polynomial.polynomial import polyder, polyval

    indices = np.searchsorted(X[1:-1], S, side="right")
    derivative = polyder(coefficients[::-1], m=order)
    return polyval((S - X[indices])[..., None], derivative[:, indices], tensor=False)


def finite_difference(data, s, hermite):
    gradients = []
    for arg in (data, s):
        g = np.empty_like(arg)
        for i in np.ndindex(arg.shape):
            h = 2**-17
            old = arg[i]
            arg[i] = old + h
            plus = objective(X, data, s, hermite)
            arg[i] = old - h
            minus = objective(X, data, s, hermite)
            arg[i] = old
            g[i] = (plus - minus) / (2 * h)
        gradients.append(g)
    return gradients


if find_spec("torch"):
    import torch

    @pytest.mark.parametrize(
        "device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    )
    @pytest.mark.parametrize("knots64", [True, False])
    def test_torch_mixed_domain(device, knots64):
        x_dtype, s_dtype = (
            (torch.float64, torch.float32)
            if knots64
            else (torch.float32, torch.float64)
        )
        offset = 2**-28
        knots = [1 + offset, 2 - offset] if knots64 else [1, 2]
        queries = [1, 1.5, 2] if knots64 else [1 - offset, 1.5, 2 + offset]
        x = torch.tensor(knots, dtype=x_dtype, device=device)
        c = torch.ones(2, 1, dtype=x_dtype, device=device, requires_grad=True)
        s = torch.tensor(queries, dtype=s_dtype, device=device, requires_grad=True)
        values = PiecewisePolynomial(x, c)(s)
        dc, ds = torch.autograd.grad(values.nansum(), (c, s))
        np.testing.assert_array_equal(
            values.detach().cpu(), [np.nan, 2.5 - knots[0], np.nan]
        )
        np.testing.assert_array_equal(dc.cpu(), [[1.5 - knots[0]], [1]])
        np.testing.assert_array_equal(ds.cpu(), [0, 1, 0])

        path = PiecewisePolynomial(
            torch.tensor([1, 2], dtype=x_dtype, device=device), c
        )
        endpoints = torch.tensor([1, 2], dtype=s_dtype, device=device)
        exterior = torch.nextafter(endpoints, endpoints.new_tensor([0, 3]))
        np.testing.assert_array_equal(path(endpoints).detach().cpu(), [1, 2])
        assert path(exterior).isnan().all()

    @pytest.mark.parametrize("axis", [0, 1])
    def test_torch_paired_batch(axis):
        x = torch.tensor(X)
        coefficients = torch.tensor(np.stack([C, -C]))
        queries = torch.tensor(S)

        def evaluate(c, s):
            return PiecewisePolynomial(x, c, axis=axis).jets(s)

        batch = torch.vmap(evaluate)(coefficients, queries)
        for i in range(2):
            for values, ref in zip(batch, evaluate(coefficients[i], queries[i])):
                torch.testing.assert_close(values[i], ref)

    @pytest.mark.parametrize(
        "device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    )
    @pytest.mark.parametrize("hermite", [False, True])
    def test_torch(device, hermite):
        data = W if hermite else C
        x = torch.tensor(X, device=device)
        a, s = [torch.tensor(v, device=device, requires_grad=True) for v in (data, S)]
        grads = torch.autograd.grad(objective(x, a, s, hermite), (a, s))
        for g, ref in zip(grads, finite_difference(data.copy(), S.copy(), hermite)):
            np.testing.assert_allclose(g.cpu().numpy(), ref, rtol=2e-7, atol=2e-7)
        bad = torch.tensor(
            [0.07, np.nan, -1, np.inf], dtype=s.dtype, device=device, requires_grad=True
        )
        path = quintic_hermite(x, *a) if hermite else PiecewisePolynomial(x, a)
        values = path(bad)
        assert values[1:].isnan().all()
        da, ds = torch.autograd.grad(values[0].sum(), (a, bad))
        assert da.isfinite().all() and (ds[1:] == 0).all()
        coefficients = path.c.detach().cpu().numpy()
        for k, jet in enumerate(path.jets(s)):
            assert jet.device == s.device
            np.testing.assert_allclose(
                jet.detach().cpu().numpy(),
                reference_jet(coefficients, k),
                atol=2e-12,
                rtol=2e-13,
            )

    if torch.cuda.is_available():

        def test_cuda_graph():
            x, c, s = [torch.tensor(v, device="cuda") for v in (X, C, S)]
            c.requires_grad_()
            s.requires_grad_()

            def run():
                jets = PiecewisePolynomial(x, c).jets(s)
                return jets + torch.autograd.grad(sum(j.sum() for j in jets), (c, s))

            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                run()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    captured = run()
                with torch.no_grad():
                    s.fill_(1.6)
                    c.mul_(2)
                graph.replay()
                for actual, expected in zip(captured, run()):
                    torch.testing.assert_close(actual, expected)
            torch.cuda.current_stream().wait_stream(stream)


if find_spec("jax"):
    import jax
    import jax.numpy as jnp

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    @pytest.mark.parametrize("compiled", [False, True])
    def test_jax_subnormal_boundaries(dtype, compiled):
        def evaluate(x, c, s):
            def loss(c, s):
                values = PiecewisePolynomial(x, c)(s)
                return jnp.nansum(values), values

            return jax.grad(loss, (0, 1), has_aux=True)(c, s)

        run = jax.jit(evaluate) if compiled else evaluate
        with jax.enable_x64():
            tiny = np.nextafter(dtype(0), dtype(1))
            c = jnp.array([[1], [3]], dtype=dtype)
            x = jnp.array([0, 1], dtype=dtype)
            s = jnp.array([-tiny, 0.5], dtype=dtype)
            (dc, ds), values = run(x, c, s)
            np.testing.assert_array_equal(values, [np.nan, 3.5])
            np.testing.assert_array_equal(dc, [[0.5], [1]])
            np.testing.assert_array_equal(ds, [0, 1])

            s = jnp.array([-tiny, -0.0, 0.0, tiny], dtype=dtype)
            (_, ds), values = run(jnp.array([-1, 0], dtype=dtype), c, s)
            np.testing.assert_array_equal(values, [4, 4, 4, np.nan])
            np.testing.assert_array_equal(ds, [1, 1, 1, 0])
            x = jnp.array([-1, 0, 1], dtype=dtype)
            c = jnp.array([[1, 2], [3, 5]], dtype=dtype)
            (_, ds), values = run(x, c, s)
            np.testing.assert_array_equal(values, [4, 5, 5, 5])
            np.testing.assert_array_equal(ds, [1, 2, 2, 2])
            mixed_x = x.astype(jnp.float64 if dtype == np.float32 else jnp.float32)
            (_, ds), values = run(mixed_x, c, s)
            np.testing.assert_array_equal(values, [4, 5, 5, 5])
            np.testing.assert_array_equal(ds, [1, 2, 2, 2])
            narrow = jnp.array([-tiny, 0, tiny], dtype=dtype)
            (_, ds), values = run(narrow, c, s)
            np.testing.assert_array_equal(values, [3, 5, 5, 5])
            np.testing.assert_array_equal(ds, [1, 2, 2, 2])

    @pytest.mark.parametrize("hermite", [False, True])
    def test_jax(hermite):
        with jax.enable_x64():
            data = W if hermite else C
            x, a, s = map(jnp.asarray, (X, data, S))

            def loss(a, s):
                return objective(x, a, s, hermite)

            grad = jax.jit(jax.grad(loss, (0, 1)))
            assert "callback" not in grad.lower(a, s).as_text().lower()
            ref = finite_difference(data.copy(), S.copy(), hermite)
            with jax.transfer_guard("disallow"):
                grads = grad(a, s)
            _, pullback = jax.vjp(loss, a, s)
            for g, v, fd in zip(grads, pullback(1.0), ref):
                assert g.device == a.device
                np.testing.assert_allclose(g, fd, rtol=2e-7, atol=2e-7)
                np.testing.assert_allclose(g, v, atol=1e-10)
            _, tangent = jax.jvp(loss, (a, s), (jnp.ones_like(a), jnp.ones_like(s)))
            np.testing.assert_allclose(tangent, sum(g.sum() for g in ref), atol=2e-6)
            path = quintic_hermite(x, *a) if hermite else PiecewisePolynomial(x, a)
            for k, value in enumerate(jax.jit(jax.vmap(path.jets))(s)):
                expected = reference_jet(np.asarray(path.c), k)
                np.testing.assert_allclose(value, expected, atol=2e-12, rtol=2e-13)
            bad = jnp.array([0.07, jnp.nan, -1, jnp.inf])
            assert jnp.isnan(path(bad)[1:]).all()
            ds = jax.grad(lambda t: path(t)[0].sum())(bad)
            np.testing.assert_array_equal(ds[1:], 0.0)
