from dataclasses import replace
from decimal import Decimal as D, localcontext
from functools import lru_cache
from math import fsum
import os
import numpy as np
import pytest
import chronopath as cp

SPEC = cp.Problem(
    (0, 0.5, 1, 1.5),
    ("fixed", "free", "free", "fixed"),
    ((0, True), (1, False), (2, False)),
    0.0625,
    tolerance=1e-13,
    quadratic=True,
)
P = np.array(
    [
        0.5,
        0.75,
        1,
        0.25,
        -2,
        2,
        1,
        0.125,
        -2,
        2,
        1,
        0.125,
        -2,
        2,
        0.75,
        1,
        0.25,
        1,
        -0.25,
        -0.5,
        2,
        -0.25,
        1,
        0.25,
        -0.75,
        1,
        0.125,
        1,
        -0.125,
        -0.625,
    ]
)
W = np.arange(8) / 8 - 0.25
V = np.linspace(-0.25, 0.5, P.size)
MU = D(1) / 16


def evaluate(p, z):
    x = [p[0], *z, p[1]]
    t = D(0)
    value = D(0)
    g = [-MU / v for v in x]
    h = [[D(0)] * 4 for _ in x]
    for i in range(4):
        h[i][i] = MU / x[i] ** 2
    u = []
    for i in range(3):
        a, b, lo, hi = p[2 + 4 * i : 6 + 4 * i]
        A, B, C, d, e = p[15 + 5 * i : 20 + 5 * i]
        v = x[i + 1] - x[i]
        u.append(v)
        y = a * v + b * x[i + (i == 0)]
        assert lo < y < hi
        r = [x[i].sqrt(), x[i + 1].sqrt()]
        s = sum(r)
        t += 1 / s
        value += (A * v * v + 2 * B * v * x[i] + C * x[i] ** 2) / 2 + d * v + e * x[i]
        for k, dv in enumerate((-1, 1)):
            dx = int(k == 0)
            dy = a * dv + b * (k == (i == 0))
            g[i + k] += (
                dv * (A * v + B * x[i] + d)
                + dx * (B * v + C * x[i] + e)
                - p[14] / (2 * r[k] * s**2)
                + MU * dy * (1 / (hi - y) - 1 / (y - lo))
            )
            for col, dw in enumerate((-1, 1)):
                dz = int(col == 0)
                dr = a * dw + b * (col == (i == 0))
                h[i + k][i + col] += (
                    A * dv * dw
                    + B * (dx * dw + dv * dz)
                    + C * dx * dz
                    + MU * dy * dr * (1 / (hi - y) ** 2 + 1 / (y - lo) ** 2)
                    + p[14]
                    * (
                        1 / (2 * r[k] * r[col] * s**3)
                        + (k == col) / (4 * r[k] ** 3 * s**2)
                    )
                )
    return x + u + [t], value + p[14] * t, g[1:3], h


def root(p):
    z = [D(1), D(1)]
    for _ in range(20):
        y, obj, (a, b), h = evaluate(p, z)
        if max(abs(a), abs(b)) < D("1e-65"):
            return y, obj
        det = h[1][1] * h[2][2] - h[1][2] ** 2
        z[0] -= (h[2][2] * a - h[1][2] * b) / det
        z[1] -= (h[1][1] * b - h[1][2] * a) / det
    raise AssertionError("Decimal Newton did not converge")


@lru_cache
def oracle():
    with localcontext() as ctx:
        ctx.prec = 80
        p = list(map(D, P))
        y, obj = root(p)
        step = D("1e-20")
        columns = []
        for i in range(len(p)):
            a, b = p.copy(), p.copy()
            a[i] += step
            b[i] -= step
            columns.append(
                [(col - r) / (2 * step) for col, r in zip(root(a)[0], root(b)[0])]
            )
        return np.array(y, float), float(obj), np.array(columns, float).T


def check(y, j, g, dtype):
    ref, obj, jac = oracle()
    tol = 3e-5 if dtype == np.float32 else 1e-12
    _, value, residual, _ = evaluate(
        list(map(D, P)), list(map(D, y[1:3].astype(float)))
    )
    errors = [
        np.max(abs(y - ref)),
        abs(float(value) - obj),
        max(map(float, map(abs, residual))),
        np.max(abs(j - jac @ V)),
        np.max(abs(g - W @ jac)),
        abs(j @ W - g @ V),
    ]
    print(dtype, "profile objective KKT JVP VJP adjoint", *errors)
    assert max(errors) < tol


def test_decimal_and_fd():
    y, obj, jac = oracle()
    state = SPEC.prepare(P)
    np.testing.assert_allclose(state.result.require(), y, atol=1e-13, rtol=0)
    assert abs(state.result.diagnostics[0]["objective"] - obj) < 1e-13
    check(state.result.values, state.jvp(V).require(), state.vjp(W).require(), float)
    basis = np.eye(len(P))
    h = 1e-5
    fd = (SPEC.solve(P + h * basis).require() - SPEC.solve(P - h * basis).require()) / (
        2 * h
    )
    print("FD", np.max(abs(fd - jac.T)))
    np.testing.assert_allclose(fd, jac.T, atol=2e-9, rtol=0)
    for c in ([1, 0.5, 0.25, 0, 0], [1, 0, 1, -0.25, -0.5]):
        p = P.copy()
        p[14] = 0
        p[20:25] = c
        with localcontext() as ctx:
            ctx.prec = 80
            ref = root(list(map(D, p)))[0]
        np.testing.assert_allclose(
            SPEC.solve(p).require(), np.array(ref, float), atol=1e-12, rtol=0
        )
    base = replace(SPEC, quadratic=False)
    np.testing.assert_array_equal(
        base.solve(P[:14]).require(),
        SPEC.solve(np.r_[P[:14], 1.0, np.zeros(15)]).require(),
    )


def test_invalid_and_budget():
    for i, v in [
        (14, -1),
        (15, -1),
        (17, -1),
        (16, np.nextafter(1.0, 2.0)),
        (19, np.inf),
        (20, np.nan),
        (14, np.inf),
    ]:
        p = P.copy()
        p[i] = v
        assert SPEC.solve(p).status == ("InvalidInput",)
    with pytest.raises(ValueError, match="time budget"):
        SPEC.solve_budget(P, target=0.2)
    with pytest.raises(ValueError, match="time budget"):
        SPEC.solve(P, budget=0.2)


DEVICES = ["cpu", "cuda"] if cp.has_cuda() else ["cpu"]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_transforms(device, dtype):
    spec = SPEC if device == "cpu" else replace(SPEC, backend="cuda", tolerance=1e-9)
    p, v, w = [a.astype(dtype) for a in (P, V, W)]
    if device == "cuda":
        state = spec.prepare(p)
        check(
            state.result.require(),
            state.jvp(v).require(),
            state.vjp(w).require(),
            dtype,
        )
        assert abs(state.result.diagnostics[0]["objective"] - oracle()[1]) < (
            1e-6 if dtype == np.float32 else 1e-12
        )
        directions = np.eye(len(p), dtype=dtype)
        seeds = np.broadcast_to(p, directions.shape)
        columns = spec.jvp(seeds, directions).require()
        np.testing.assert_allclose(
            columns, oracle()[2].T, rtol=0, atol=3e-6 if dtype == np.float32 else 1e-12
        )
    batch = np.tile(p, (8, 1))
    batch[1, 16] = np.nextafter(dtype(1), dtype(2))
    batch[2, 14] = -1
    batch[3, 15] = -1
    batch[4, 17] = -1
    batch[5, 21] = np.nan
    batch[6, 14] = np.inf
    batch[7, 14] = 0
    batch[7, 20:25] = [1, 0.5, 0.25, 0, 0]
    valid = [True] + [False] * 6 + [True]
    with localcontext() as ctx:
        ctx.prec = 80
        boundary = np.array(root(list(map(D, batch[7].astype(float))))[0], float)
    tol = 3e-5 if dtype == np.float32 else 1e-12
    if os.environ.get("CP_COST_FRAMEWORK") != "jax":
        try:
            import torch
            import chronopath.torch as ct
        except ImportError:
            if os.environ.get("CP_COST_FRAMEWORK"):
                raise
        else:
            x, t, loss, both = [
                torch.tensor(a, device=device) for a in (p, v, w, batch)
            ]
            x.requires_grad_()
            both.requires_grad_()
            with torch.autograd.forward_ad.dual_level():
                y, j = torch.autograd.forward_ad.unpack_dual(
                    ct.solve(spec, torch.autograd.forward_ad.make_dual(x, t))
                )
            (g,) = torch.autograd.grad(y, x, loss)
            check(*(a.detach().cpu().numpy() for a in (y, j, g)), dtype)
            out, mask = ct.solve_with_status(spec, both)
            assert mask.tolist() == valid
            np.testing.assert_allclose(
                out[-1].detach().cpu().numpy(), boundary, rtol=0, atol=tol
            )
            (grad,) = torch.autograd.grad(out[0].sum(), both)
            assert torch.isfinite(grad).all() and not grad[1:].any()
            if device == "cuda":
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    x = x.detach().clone().requires_grad_()

                    def step():
                        out = ct.solve(spec, x)
                        return out, torch.autograd.grad(out, x, loss)[0]

                    for _ in range(3):
                        step()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        replay = step()
                    for weight in (0.0, 0.75):
                        with torch.no_grad():
                            x[14].fill_(weight)
                        for _ in range(8):
                            graph.replay()
                        for actual, expected in zip(replay, step()):
                            assert torch.isfinite(expected).all() and torch.equal(
                                actual, expected
                            )
                torch.cuda.current_stream().wait_stream(stream)
    if os.environ.get("CP_COST_FRAMEWORK") != "torch":
        try:
            import jax
            import chronopath.jax as cj
        except ImportError:
            if os.environ.get("CP_COST_FRAMEWORK"):
                raise
            return
        with jax.enable_x64(True), jax.default_device(
            jax.devices("gpu" if device == "cuda" else "cpu")[0]
        ):

            def f(x):
                return cj.solve(spec, x)

            @jax.jit
            def run(x, t, loss):
                y, j = jax.jvp(f, (x,), (t,))
                return y, j, jax.vjp(f, x)[1](loss)[0]

            args = tuple(map(jax.numpy.asarray, (p, v, w)))
            assert "callback" not in str(run.lower(*args).compiler_ir()).lower()
            result = run(*args)
            check(*map(np.asarray, result), dtype)
            for a, b in zip(result, run(*args)):
                np.testing.assert_array_equal(a, b)
            out, mask = jax.jit(jax.vmap(lambda x: cj.solve_with_status(spec, x)))(
                jax.numpy.asarray(batch)
            )
            np.testing.assert_array_equal(mask, valid)
            np.testing.assert_allclose(out[-1], boundary, rtol=0, atol=tol)
            grad = jax.jit(jax.grad(lambda x: jax.vmap(f)(x)[0].sum()))(
                jax.numpy.asarray(batch)
            )
            assert np.isfinite(grad).all() and not np.any(grad[1:])


def cancellation_case(device, dtype):
    spec = cp.Problem(
        (0, 0.5, 1),
        ("fixed", "free", "fixed"),
        ((0, False), (1, False)),
        0.0625,
        backend=device,
        quadratic=True,
    )
    p = np.array(
        [1, 1, 1, 0, -3, 3, 1, 0, -3, 3, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, -1], dtype
    )
    seed = np.zeros_like(p)
    seed[16:19] = 2 ** (26 if dtype == np.float32 else 55)
    seed[-1] = -1
    shifted = p.copy()
    shifted[16:19] = seed[16:19]
    return spec, p, seed, shifted


HOSTS = [("cpu", np.float64)] + (
    [("cuda", np.float32), ("cuda", np.float64)] if cp.has_cuda() else []
)


@pytest.mark.parametrize("device,dtype", HOSTS)
def test_constant_rank_one_shift_and_identity_budget(device, dtype):
    spec, p, seed, shifted = cancellation_case(device, dtype)
    tol = 2e-6 if dtype == np.float32 else 1e-12
    assert abs(spec.solve(shifted).require()[1] - 2) < tol
    assert abs(spec.jvp(p, seed).require()[1] - 128 / 135) < tol
    pair = replace(spec, nodes=(0, 0.5), kinds=("fixed", "fixed"), rows=())
    result = pair.solve(np.array([2**30, 1, 0, 1, 1, 1, 0, 0], dtype))
    result.require()
    assert result.diagnostics[0]["objective"] == 0.5
    identity = p.copy()
    identity[10:] = 0
    identity[10] = 1
    changed = identity.copy()
    changed[10] = np.nextafter(dtype(1), dtype(2))
    batch = np.stack((identity, p, changed))
    for result in (spec.solve(batch, budget=1.0), spec.solve_budget(batch, target=0.2)):
        assert result.budget == ("Met", "Unverified", "Unverified")
    plain = replace(spec, quadratic=False)
    np.testing.assert_array_equal(
        spec.solve_budget(identity, target=0.2).require(),
        plain.solve_budget(identity[:10], target=0.2).require(),
    )


@pytest.mark.parametrize("device,dtype", HOSTS)
def test_uneven_stop_tracking(device, dtype):
    spec = cp.Problem(
        (0, 0.25, 1),
        ("stop", "free", "stop"),
        ((0, False), (1, False)),
        0.0625,
        backend=device,
        quadratic=True,
        tolerance=1e-9 if device == "cuda" else 1e-13,
    )
    p = np.array([1, 0, -3, 3] * 2 + [0, 1, 0, 0, -0.5, 0, 1, 0, 1, 0.25, -0.5], dtype)
    with localcontext() as ctx:
        ctx.prec = 80

        def root(cx):
            low, high = D(0), D("1.5")
            for _ in range(260):
                z = (low + high) / 2
                g = z + cx - MU / z
                for slope, cu in ((D(2), D("-.5")), (-D(2) / 3, D(".25"))):
                    u = slope * z
                    g += slope * (u + cu + MU * (1 / (3 - u) - 1 / (3 + u)))
                if g < 0:
                    low = z
                else:
                    high = z
            return z

        cx, step = D("-.5"), D("1e-20")
        z = float(root(cx))
        dz = float((root(cx + step) - root(cx - step)) / (2 * step))
    state = spec.prepare(p)
    tol = 2e-5 if dtype == np.float32 else 1e-12
    assert abs(state.result.require()[1] - z) < tol
    assert abs(state.jvp(np.eye(len(p), dtype=dtype)[-1]).require()[1] - dz) < tol
    assert abs(state.vjp(np.eye(6, dtype=dtype)[1]).require()[-1] - dz) < tol


@pytest.mark.parametrize("stop", [False, True])
def test_invalid_eliminated_tangents(stop):
    spec, p, _, _ = cancellation_case("cpu", np.float64)
    if stop:
        spec = replace(spec, kinds=("stop", "free", "fixed"))
        p = p[1:]
    state = spec.prepare(p)
    state.result.require()
    for index in (-8, -6):
        for value in (np.nan, np.inf, np.nextafter(0.0, 1.0)):
            seed = np.zeros_like(p)
            seed[index] = value
            assert state.jvp(seed).status == ("Range",)


def torch_jvp(ct, spec, x, t):
    import torch

    ad = torch.autograd.forward_ad
    with ad.dual_level():
        return ad.unpack_dual(ct.solve(spec, ad.make_dual(x, t))).tangent


def test_torch_cost_admission_and_overflow():
    if os.environ.get("CP_COST_FRAMEWORK") == "jax":
        return
    try:
        import torch
    except ImportError:
        return
    import chronopath.torch as ct

    spec, p, _, _ = cancellation_case("cpu", np.float64)
    x = torch.tensor(p)
    seed = torch.zeros_like(x)
    seed[13] = torch.nan
    assert torch_jvp(ct, spec, x.float(), seed.float()).isnan().all()
    seed.zero_()
    seed[-1] = 1e40
    for a, b in ((x.float(), seed), (x, seed.float())):
        with pytest.raises(TypeError, match="dtype"):
            torch_jvp(ct, spec, a, b)
    fixed = replace(spec, nodes=(0, 0.125), kinds=("fixed", "fixed"), rows=())
    p = torch.tensor([1, 2.0**127, 1, 0, 0, 0, 0, 0], dtype=torch.float32)
    y, ok = ct.solve_with_status(fixed, p)
    assert not ok and y.isnan().all()
    with pytest.raises(RuntimeError, match="range"):
        ct.solve(fixed, p)
    p[1] = 1
    p.requires_grad_()
    t = torch.zeros_like(p)
    t[0] = 2.0**127
    with pytest.raises(RuntimeError, match="range"):
        torch_jvp(ct, fixed, p, t)
    ad = torch.autograd.forward_ad
    with ad.dual_level():
        y, ok = ct.solve_with_status(fixed, ad.make_dual(p, t))
        assert not ok and y.isnan().all() and ad.unpack_dual(y).tangent.isnan().all()
    with pytest.raises(RuntimeError, match="range"):
        torch.autograd.grad(ct.solve(fixed, p)[2], p, p.new_tensor(2.0**127))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cost_dual_contract(device, dtype):
    spec, p, seed, shifted = cancellation_case(device, dtype)
    tangent = np.zeros_like(seed)
    tangent[[14, 19]] = seed[16]
    tangent[-1] = -1
    tol = 2e-6 if dtype == np.float32 else 1e-12
    if os.environ.get("CP_COST_FRAMEWORK") != "jax":
        try:
            import torch
        except ImportError:
            pass
        else:
            import chronopath.torch as ct

            x, t, z = [torch.tensor(a, device=device) for a in (p, seed, shifted)]
            assert abs(ct.solve(spec, z)[1].item() - 2) < tol
            assert abs(torch_jvp(ct, spec, x, t)[1].item() - 128 / 135) < tol
            direction = torch.tensor(tangent, device=device)
            j = torch_jvp(ct, spec, x, direction)[1]
            z = x.clone().requires_grad_()
            g = torch.autograd.grad(ct.solve(spec, z)[1], z)[0]
            assert abs(j.item() - 128 / 135) < tol
            assert abs(j.item() - fsum(g.cpu().numpy() * tangent)) < tol
            x[10:] = 0
            x[10] = 1
            t.zero_()
            t[10] = 1
            x.requires_grad_()
            t.requires_grad_()
            j = torch_jvp(ct, spec, x, t)
            with pytest.raises(RuntimeError, match="first-order"):
                torch.autograd.grad(j.sum(), t)
            with pytest.raises(RuntimeError, match="first-order"):
                torch.autograd.grad(j[1] + x[0], x)
            with torch.no_grad():
                detached = torch_jvp(ct, spec, x, t)
                assert not detached.requires_grad and torch.equal(j, detached)
    if os.environ.get("CP_COST_FRAMEWORK") != "torch":
        try:
            import jax
        except ImportError:
            return
        import chronopath.jax as cj

        with jax.enable_x64(True), jax.default_device(
            jax.devices("gpu" if device == "cuda" else "cpu")[0]
        ):

            @jax.jit
            def run(a, b):
                return jax.jvp(lambda q: cj.solve(spec, q), (a,), (b,))

            y, j = run(shifted, seed)
            assert abs(float(y[1]) - 2) < tol and abs(float(j[1]) - 128 / 135) < tol
            j = run(p, tangent)[1][1]
            g = jax.grad(lambda a: cj.solve(spec, a)[1])(p)
            assert abs(float(j) - 128 / 135) < tol
            assert abs(float(j) - fsum(np.asarray(g) * tangent)) < tol
            seed[13] = np.nan
            assert np.isnan(run(p, seed)[1]).all()


def test_cuda_audit_zero_seed_condition():
    if not cp.has_cuda() or os.environ.get("CP_COST_FRAMEWORK") == "jax":
        return
    import torch
    import chronopath.torch as ct
    from test_cuda import chain

    spec, row = chain(3)
    spec = replace(spec, quadratic=True)
    rows = np.tile(np.r_[row, 1.0, np.zeros(15)].astype("f"), (2, 1))
    rows[1, 6:8] *= 0.001
    state = spec.prepare(rows)
    assert state.result.status == ("Converged", "Converged")
    assert state.vjp(np.zeros_like(state.result.values)).status == (
        "Ok",
        "IllConditioned",
    )
    p = torch.tensor(rows, device="cuda", requires_grad=True)
    y = ct.solve(spec, p, audit=True)
    with pytest.raises(RuntimeError, match="IllConditioned"):
        torch.autograd.grad(y, p, torch.zeros_like(y))


@pytest.mark.parametrize("device,dtype", HOSTS)
def test_telescoping_cost_and_tangent(device, dtype):
    spec, p, seed, _ = cancellation_case(device, dtype)
    tol = 2e-6 if dtype == np.float32 else 1e-12
    w = np.array([0, 1, 0, 0, 0, 0], dtype)
    for k in (14, 26, 29, 45, 55):
        for h, root in ((1, 1.057503548642828), (2, 1.0580619259512616)):
            grid = replace(spec, nodes=(0, 0.5, 0.5 + h / 2))
            shifted = p.copy()
            shifted[14], shifted[19], shifted[20] = 2**k, h * 2**k, 0
            assert abs(grid.solve(shifted).require()[1] - root) < tol
        seed[:] = 0
        seed[[14, 19]] = 2**k
        seed[-1] = -1
        j = spec.jvp(p, seed).require()[1]
        assert abs(j - 128 / 135) < tol
        assert abs(j - fsum(spec.vjp(p, w).require() * seed)) < tol


@pytest.mark.parametrize("device,dtype", HOSTS)
def test_zero_stage_gradient_and_mixed_cotangent(device, dtype):
    spec, p, seed, _ = cancellation_case(device, dtype)
    tol = 2e-6 if dtype == np.float32 else 1e-9
    p[:2] = 0.3, 0.9
    p[11:] = [1, 0, 0, -0.3, 0, 1, 0, 0, -0.3, 0.0625 / 0.6]
    seed[:] = 0
    seed[11:16] = [0.7, -0.7, 1, 0, 0]
    assert abs(spec.jvp(p, seed).require()[1]) < tol
    p[11:16] = seed[11:16]
    result = spec.solve(p)
    assert abs(result.require()[1] - 0.6) < tol
    assert abs(result.diagnostics[0]["objective"] - 0.031) < tol

    p[:2] = 0.1, 0.6
    u, v = 0.2, 0.3
    bias = 0.0625 * (1 / v - (1 / (3 - u) - 1 / (3 + u)) + (1 / (3 - v) - 1 / (3 + v)))
    p[11:] = [1, 0, 0, -u, 0, 1, 0, 0, -v, bias]
    w = np.array([0, 1, 0, 0, 0, 0], dtype)
    g = spec.vjp(p, w).require()
    assert np.isfinite(g).all() and abs(g[17]) < tol
    if os.environ.get("CP_COST_FRAMEWORK") != "jax":
        try:
            import torch
        except ImportError:
            pass
        else:
            import chronopath.torch as ct

            x = torch.tensor(p, device=device, requires_grad=True)
            grad = torch.autograd.grad(ct.solve(spec, x)[1], x)[0]
            np.testing.assert_allclose(grad.cpu().numpy(), g, atol=tol, rtol=0)

    h = float(np.float32(0.3))
    grid = replace(spec, nodes=(0, h / 2, h))
    p[:2] = 0.25, 0.75
    p[11:] = [h, 0, 0, -0.25, 0, h, 0, 0, -0.25, 0.125]
    seed[11:] = p[11:]
    seed[-1] = 0
    assert abs(grid.solve(p).require()[1] - 0.5) < tol
    assert abs(grid.jvp(p, seed).require()[1]) < tol
