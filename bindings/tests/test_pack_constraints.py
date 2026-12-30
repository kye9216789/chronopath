from dataclasses import replace
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np
import pytest

import chronopath as cp
from chronopath import constraints
from chronopath._margin import MarginError
from chronopath.constraints import compile_constraints

GRID = (0.0, 0.375, 1.0)
Q = np.ones((3, 1))
CAP = np.array([0.0, 4.0])


def setup(**fields):
    return compile_constraints(GRID, xp=np, check_terminal=True, mu=0.004, **fields)


@pytest.mark.parametrize("scheme", ["collocation", "interpolation"])
@pytest.mark.parametrize("batch,k", [((), 3), ((2, 3), 17), ((1024,), 3)])
def test_payload(batch, k, scheme):
    nodes = tuple(np.linspace(0, 1, k) ** 2)
    grid = np.array(nodes)[:, None]
    q = np.broadcast_to((1 + grid) * np.array([1.0, -1.0, 0.0]), (*batch, k, 3))
    cap = np.column_stack((-grid, 4 + grid))
    fields = dict(
        velocity=(q, -2 - grid, 1 + grid),
        acceleration=(q, grid, -3.0, 4.0),
        linear=(q[..., :1], 0.5, grid, -5.0, 6.0),
        xbound=cap,
        start=0.5,
        end=0,
        safety_margin=0.03,
        linear_margin="keep",
        xbound_margin="speed_cap",
        discretization=scheme,
    )
    spec, original, ok = compile_constraints(
        nodes, xp=np, check_terminal=True, **fields
    )
    packed = cp.pack_constraints(spec, **fields)
    assert isinstance(packed, cp.PackedConstraints)
    assert (
        ok.shape == packed.terminal.shape == batch
        and ok.all()
        and packed.terminal.all()
    )
    np.testing.assert_array_equal(original, packed.params)
    payload, rows = [0.25], []

    def emit(stage, right, *values):
        rows.append((stage, right))
        payload.extend(values)

    def node(i):
        stage, right = max(0, i - 1), i > 0
        if i in (0, k - 1):
            for _ in range(4):
                emit(stage, right, 0, 0, -1, 2)
            return
        s = nodes[i]
        for v, limit in zip((1 + s, -1 - s, 0.0), (1 + s, 2 + s, 1 + s)):
            bound = limit * 0.97
            if len(batch) == 1:
                emit(stage, right, 0, v * v, 0, bound * bound)
            elif v == 0:
                emit(stage, right, 0, 0, -1, 2)
            else:
                scale = max(abs(v), bound)
                emit(stage, right, 0, (v / scale) ** 2, 0, (bound / scale) ** 2)
        emit(stage, right, 0, 1, -s, (4 + s) * 0.97**2)

    node(0)
    for i in range(k - 1):
        for right in [False, True] if scheme == "interpolation" else [False]:
            s = nodes[i + right]
            for a in (1 + s, -1 - s, 0.0):
                emit(i, right, a, s, -3 * 0.97, 4 * 0.97)
            emit(i, right, 1 + s, 0.5, -5 - s, 6 - s)
        node(i + 1)
    assert tuple(rows) == spec.rows
    np.testing.assert_allclose(
        packed.params, np.broadcast_to(payload, original.shape), atol=0, rtol=3e-16
    )
    assert not np.shares_memory(packed.params, q)


def test_legacy_and_layout():
    fields = dict(velocity=(Q, -1.0, 2.0), linear=(Q, 0.0, 1.0, -2.0, 3.0))
    spec, p = compile_constraints(GRID, xp=np, **fields)
    for policy in ("keep", "reject"):
        np.testing.assert_array_equal(
            cp.pack_constraints(spec, **fields, linear_margin=policy).params, p
        )
    rows = list(spec.rows)
    rows[1] = (0, True)
    for other in (
        replace(spec, rows=rows),
        replace(spec, kinds=("stop", "stop", "stop")),
        replace(spec, quadratic=True),
        replace(spec, backend="metal"),
    ):
        with pytest.raises(ValueError):
            cp.pack_constraints(other, **fields)
    smooth, _, _ = setup(**fields, end="free")
    with pytest.raises(TypeError):
        cp.pack_constraints(smooth, **fields)
    for option in (dict(end="free"), dict(start=(0.0, 1.0)), dict(quadratic=True)):
        with pytest.raises(ValueError):
            setup(xbound=CAP, **option)
    with pytest.raises(ValueError):
        compile_constraints(GRID, xp=np, acceleration=(Q, 0.0, -1.0, 1.0))
    free = replace(spec, kinds=("free", "free", "free"))
    assert cp.pack_constraints(free, start="free", end="free", **fields).terminal
    with pytest.raises(ValueError, match="prescribed"):
        cp.pack_constraints(
            free, start="free", end="free", discretization="collocation", **fields
        )


def test_collocation_common_control():
    a = np.ones((2, 3, 1))
    lo = np.array([[-1.0, -1.0, 1.0], [-1.0, -1.0, 1.1]])[..., None]
    fields = dict(
        acceleration=(a, 0.0, -1.0, 1.0),
        linear=(a, 0.0, 0.0, lo, 2.0),
        discretization="collocation",
    )
    spec, p, ok = setup(**fields)
    np.testing.assert_array_equal(ok, [True, False])
    np.testing.assert_array_equal(p[0], p[1])
    np.testing.assert_array_equal(cp.pack_constraints(spec, **fields).terminal, ok)
    bias = np.full_like(a, 2.0**60)
    fields.update(linear=(a, 1.0, bias, bias, bias), end=2.0)
    assert not setup(**fields)[2].any()


@pytest.mark.parametrize(
    "bad",
    [
        dict(linear_margin="speed_cap"),
        dict(xbound_margin=None),
        dict(safety_margin=True),
        dict(safety_margin=0.03),
        dict(safety_margin=0.03, linear_margin="keep"),
        dict(safety_margin=0.03, xbound_margin="keep"),
    ],
)
def test_policies(bad):
    with pytest.raises(MarginError):
        setup(xbound=CAP, linear=(Q, 0.0, 0.0, -1.0, 1.0), **bad)


def test_cap_and_speed_boundaries():
    spec, p, ok = setup(xbound=CAP, start=2.0)
    assert ok and p[3] == -1
    for policy in ("reject", "keep", "speed_cap"):
        np.testing.assert_array_equal(
            cp.pack_constraints(
                spec, start=2.0, xbound=CAP, xbound_margin=policy
            ).params,
            p,
        )
    speeds = np.array([2.0, np.nextafter(2.0, 3.0), np.inf, 0.0, 1e-300, 1e300, -1.0])
    caps = np.broadcast_to(CAP, (len(speeds), 3, 2))
    with np.errstate(over="ignore"):
        params, ok = cp.pack_constraints(spec, start=speeds, xbound=caps)
    np.testing.assert_array_equal(ok, [True, True, False, False, False, False, False])
    np.testing.assert_array_equal(params[:2, 3], [-1, 1])
    assert np.isfinite(params).all()
    caps = np.tile(CAP, (7, 3, 1))
    caps[:, 1] = [
        [0, 0],
        [2.25, 4],
        [2.26, 4],
        [-1, 4],
        [0, -1],
        [0, np.nan],
        [0, np.nextafter(0.0, 1.0)],
    ]
    _, p, ok = setup(xbound=caps, safety_margin=0.75, xbound_margin="speed_cap")
    np.testing.assert_array_equal(ok, [True, False, False, True, False, False, False])
    assert p[3, 6] == -1 and p[3, 7] == 0.25
    _, _, ok = setup(xbound=caps, safety_margin=0.25, xbound_margin="speed_cap")
    np.testing.assert_array_equal(ok[:3], [True, True, False])


def test_bad_fields():
    spec, _, _ = setup(xbound=CAP)
    for bad in (
        dict(xbound=CAP.astype("f")),
        dict(xbound=lambda: CAP),
        dict(velocity=object()),
        dict(linear=(Q, 0.0, False, -1.0, 1.0)),
        dict(acceleration=(Q, Q.astype("f"), -1.0, 1.0)),
        dict(xbound=CAP, start=True),
    ):
        with pytest.raises(TypeError):
            cp.pack_constraints(spec, **bad)
    for bad in (
        {},
        dict(xbound=np.ones((1, 2))),
        dict(xbound=CAP, start=(0.0, 1.0)),
        dict(velocity=(Q, np.ones(2), 1.0)),
        dict(velocity=(Q[:, :0], 0.0, 1.0)),
        dict(xbound=np.empty((0, 3, 2))),
        dict(xbound=CAP, discretization="left"),
        dict(velocity=(Q, 0.0, 1.0), acceleration=(Q[None], 0.0, -1.0, 1.0)),
    ):
        with pytest.raises(ValueError):
            cp.pack_constraints(spec, **bad)
    a = np.ones((4, 3, 1))
    c = np.array([0.0, np.nan, -1e308, 0.0])[:, None, None]
    lo = np.array([-1.0, -1.0, -1.0, 2.0])[:, None, None]
    with np.errstate(over="ignore"):
        linear_spec, _, _ = setup(linear=(a, 0.0, 0.0, -1.0, 1.0))
        p, ok = cp.pack_constraints(
            linear_spec,
            linear=(a, 0.0, c, lo, np.array([1.0, 1.0, 1e308, 1.0])[:, None, None]),
        )
    np.testing.assert_array_equal(ok, [True, False, False, False])
    assert np.isfinite(p).all()


def check_integer_scalars(xp, backend, q):
    def check(fields, value, reference, valid):
        spec, _, _ = compile_constraints(
            GRID, xp=xp, backend=backend, check_terminal=True, mu=0.004, **fields(1.0)
        )
        actual = cp.pack_constraints(spec, **fields(value))
        expected = cp.pack_constraints(spec, **fields(reference))
        assert bool(actual.terminal) == bool(expected.terminal) == valid
        assert xp.isfinite(actual.params).all()
        params = actual.params
        baseline = expected.params
        if xp.__name__ == "torch":
            params, baseline = params.cpu(), baseline.cpu()
        assert np.asarray(params).tobytes() == np.asarray(baseline).tobytes()

    cap = xp.stack((q[:, 0] * 0, q[:, 0] * 4), -1)
    for fields in (
        lambda x: dict(acceleration=(q, 0.0, -1.0, x)),
        lambda x: dict(velocity=(q, -x, x)),
        lambda x: dict(linear=(q, x, -x, -x, x)),
    ):
        check(fields, 2**64, float(2**64), True)
        check(fields, 10**400, np.inf, False)
    for fields in (
        lambda x: dict(acceleration=(q, x, -1.0, 1.0)),
        lambda x: dict(linear=(q, 0.0, x, -1.0, 1.0)),
    ):
        check(fields, -(2**64), -float(2**64), True)
        check(fields, -(10**400), -np.inf, False)
    for fields in (
        lambda x: dict(xbound=cap, start=x),
        lambda x: dict(xbound=cap, end=x),
    ):
        check(fields, 2**64, float(2**64), q.dtype == xp.float64)
        check(fields, -(2**64), -float(2**64), False)
        check(fields, 10**400, np.inf, False)
        check(fields, -(10**400), -np.inf, False)


def test_numpy_integer_scalars():
    check_integer_scalars(np, "cpu", Q)


def dynamic(z, xp):
    q = z[..., None, None]
    q = xp.broadcast_to(q, (*z.shape, 3, 1))
    cap = xp.concatenate((xp.zeros_like(q), q + 3), -1)
    return dict(
        velocity=(q, -1.5, 1.5),
        acceleration=(q, 0.1, -2.0, 2.0),
        xbound=cap,
        safety_margin=0.03,
        xbound_margin="speed_cap",
    )


def check_products(run, z, push, grad, single):
    h, tol = (0.001, 0.005) if single else (1e-5, 1e-5)
    fd = float((run(z + h) - run(z - h)) / (2 * h))
    errors = [abs(float(v) - fd) / max(1.0, abs(fd)) for v in (push, grad.sum())]
    print("scaled FD errors", errors)
    assert abs(fd) > 0.1 and max(errors) <= tol
    assert abs(float(push - grad.sum())) < tol


if find_spec("torch"):
    import torch

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_torch_integer_scalars(dtype):
        device = "cuda" if cp.has_cuda() and torch.cuda.is_available() else "cpu"
        q = torch.ones((3, 1), device=device, dtype=dtype)
        check_integer_scalars(torch, device, q)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_torch(dtype):
        device = "cuda" if cp.has_cuda() and torch.cuda.is_available() else "cpu"
        z = torch.linspace(0.85, 0.95, 6, device=device, dtype=dtype).reshape(2, 3)
        with patch.object(
            cp.Problem,
            "__post_init__",
            autospec=True,
            side_effect=cp.Problem.__post_init__,
        ) as builds:
            spec, _, _ = compile_constraints(
                GRID,
                xp=torch,
                backend=device,
                mu=0.004,
                check_terminal=True,
                **dynamic(z, torch),
            )

            def run(x):
                return cp.resident.solve(
                    spec, *cp.pack_constraints(spec, **dynamic(x, torch))
                ).duration.mean()

            with patch.object(
                constraints, "compile_constraints", side_effect=AssertionError
            ):
                with torch.autograd.forward_ad.dual_level():
                    dual = torch.autograd.forward_ad.make_dual(z, torch.ones_like(z))
                    _, push = torch.autograd.forward_ad.unpack_dual(run(dual))
                leaf = torch.nn.Parameter(z)
                (grad,) = torch.autograd.grad(run(leaf), leaf)
                check_products(run, z, push, grad, dtype == torch.float32)
                torch.testing.assert_close(
                    run(z), torch.stack([run(x) for x in z.flatten()]).mean()
                )
            assert builds.call_count == 1
        with pytest.raises(ValueError):
            cp.pack_constraints(spec, xbound=torch.empty(2, device="meta", dtype=dtype))
        with pytest.raises(TypeError):
            cp.pack_constraints(spec, velocity=(z[..., None], CAP, 1.0))
        x = torch.tensor(
            [1.0, float("nan")], device=device, dtype=dtype, requires_grad=True
        )
        q = x[:, None, None].expand(2, 3, 1)
        shared = torch.nn.Parameter(torch.ones((), dtype=dtype, device=device))
        result = cp.resident.retime(
            GRID,
            backend=device,
            mu=0.004,
            acceleration=(q, 0.0, -2.0, 2.0),
            velocity=(q, -shared, shared),
        )
        assert (
            result.feasible.tolist() == [True, False]
            and result.profile[1].isnan().all()
        )
        assert result.duration[1] == 0
        dx, ds = torch.autograd.grad(result.duration.sum(), (x, shared))
        assert dx.isfinite().all() and dx[1] == 0 and ds.isfinite()


if find_spec("jax"):
    import jax
    import jax.numpy as jnp

    @pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
    def test_jax_integer_scalars(dtype):
        with jax.enable_x64():
            backend = "cuda" if jax.default_backend() == "gpu" else "cpu"
            check_integer_scalars(jnp, backend, jnp.ones((3, 1), dtype=dtype))

    @pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
    def test_jax(dtype):
        with jax.enable_x64():
            backend = "cuda" if jax.default_backend() == "gpu" else "cpu"
            z = jnp.linspace(0.85, 0.95, 6, dtype=dtype).reshape(2, 3)
            spec, _, _ = compile_constraints(
                GRID,
                xp=jnp,
                backend=backend,
                mu=0.004,
                check_terminal=True,
                **dynamic(z, jnp),
            )

            def run(x):
                return cp.resident.solve(
                    spec, *cp.pack_constraints(spec, **dynamic(x, jnp))
                ).duration.mean()

            push = jax.jit(lambda x: jax.jvp(run, (x,), (jnp.ones_like(x),))[1])(z)
            grad = jax.jit(jax.grad(run))(z)
            check_products(jax.jit(run), z, push, grad, dtype == jnp.float32)
            np.testing.assert_allclose(
                jax.jit(jax.vmap(run))(z).mean(), run(z), rtol=1e-5
            )

            def loss(x, limit):
                q = jnp.broadcast_to(x[:, None, None], (2, 3, 1))
                return cp.resident.retime(
                    GRID,
                    backend=backend,
                    mu=0.004,
                    acceleration=(q, 0.0, -2.0, 2.0),
                    velocity=(q, -limit, limit),
                ).duration.sum()

            dx, ds = jax.jit(jax.grad(loss, (0, 1)))(
                jnp.array([1.0, jnp.nan], dtype), jnp.array(1.0, dtype)
            )
            assert jnp.isfinite(dx).all() and dx[1] == 0 and jnp.isfinite(ds)
