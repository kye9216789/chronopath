from dataclasses import replace
from decimal import Decimal as D, localcontext
from functools import lru_cache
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
