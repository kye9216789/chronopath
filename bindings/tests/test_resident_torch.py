from importlib.util import find_spec

import numpy as np
import pytest
from chronopath import Problem, has_metal, resident, trajectory
from chronopath.constraints import compile_constraints

NODES = tuple(i / 8 for i in range(9))


def objective(z, grid, xp, backend):
    scale = z[..., None, None]

    def path(s):
        u = s[..., None]
        return (
            scale * (u + 0.08 * u**3),
            scale * (1 + 0.24 * u**2),
            scale * 0.48 * u,
        )

    q, v, a = path(grid)
    speed = 1.3 + 0.1 * scale
    bound = 2.3 + 0.2 * scale
    result = resident.retime(
        NODES,
        velocity=(v, -speed, speed),
        linear=(v, a, 0.1 * q, -bound, bound),
        backend=backend,
        mu=0.004,
    )
    times = result.duration[..., None] * 0.317
    sample = result.evaluate(path, grid, times)
    return (
        result.duration
        + (sample.q + 0.2 * sample.q_dot + 0.01 * sample.q_ddot)[..., 0, 0]
    ).mean()


def check_steps(z, run, products, single):
    h, tol = (0.001, 0.005) if single else (1e-5, 1e-5)
    for _ in range(3):
        before = run(z)
        grad, push = products(z)
        fd = (run(z + h) - run(z - h)) / (2 * h)
        errors = [
            float(abs(x - fd)) / max(1, abs(float(fd))) for x in (push, grad.sum())
        ]
        print("JVP/VJP scaled errors", errors)
        assert max(errors) <= tol and float(fd) > 0.1
        z = z - 0.01 * grad
        assert run(z) < before


def mixed(array, xp, backend):
    rows = np.tile([1.0, 0.0, -2.0, 2.0], (2, 2, 9, 2, 1))
    rows[0, 1, -1, :, 2:] = [[1, 2], [-2, -1]]
    rows[1, 0, 0, 0, 3] = -3
    rows[1, 1, -1, 1] = [0, 1, 1, 2]
    a, b, lo, hi = (array(rows[..., i]) for i in range(4))
    return compile_constraints(
        NODES,
        linear=(a, b, 0.0, lo, hi),
        discretization="collocation",
        check_terminal=True,
        backend=backend,
        xp=xp,
        mu=0.004,
    )


def check_mixed(p, terminal, ok, push, grad, raw_push):
    np.testing.assert_array_equal(p[0, 0], p[0, 1])
    np.testing.assert_array_equal(terminal, [[True, False], [True, False]])
    np.testing.assert_array_equal(ok, [[True, False], [False, False]])
    assert not raw_push[2].any()
    for x in (push, grad):
        assert np.isfinite(x).all() and not x[~ok].any() and x[ok].any()


def terminal_rows():
    rows = np.tile([1.0, 0.0, -2.0, 2.0], (4, len(NODES), 2, 1))
    rows[:, -1, 0] = [1.0, 4.0, 2.0, 3.0]
    rows[0, -1, 1] = [-1.0, 0.0, -1.0, 0.0]
    rows[1, -1, 1] = [-1.0, 0.0, 1.0, 2.0]
    rows[2, -1, 1] = [0.0, 4.0, 1.0, 1.0]
    rows[3, -1, 1] = [0.0, 4.0, -1.0, 0.0]
    return rows


def collocate(rows, backend):
    a, b, lo, hi = (rows[..., i] for i in range(4))
    result = resident.retime(
        NODES,
        linear=(a, b, 0.0, lo, hi),
        end=0.5,
        discretization="collocation",
        backend=backend,
        mu=0.004,
    )
    return result.feasible, result.duration


def check_terminal(ok, duration):
    np.testing.assert_array_equal(ok, [True, False, True, False])
    assert (duration[ok] > 0).all() and not duration[~ok].any()


def boundary_rows(single):
    dtype = np.float32 if single else np.float64
    eps = np.finfo(dtype).eps
    x = 9 / 16
    limit = x + eps / 2
    rows = np.tile(np.array([1, 0, 0, -2, 2], dtype), (8, len(NODES), 2, 1))
    final = rows[:, -1]
    final[:2, 0] = [eps, 1 + eps, 0, limit, limit]
    final[0, 1] = [1, 0, 0, 0, 1]
    final[1, 1] = [1, 0, 0, -1 / 16, -1 / 16]
    final[2, 0] = [0, 1 + eps, 0, x, limit]
    final[3:6, 0] = [3, 0, 0, 1, 2]
    final[3, 1] = [1, 0, 0, 0, 1 / 3]
    final[4, 1] = [1, 0, 0, 0, np.nextafter(dtype(1 / 3), dtype(0))]
    final[5, 1] = [-6, 0, 0, -2, -2]
    final[6:, 0] = [0, 1, eps / 8, x, x]
    final[6:, 1] = [0, 0, 0, 0, 0]
    final[7, 0, -1] = limit
    return rows, [False, True, False, single, False, True, False, True]


def boundary_mask(rows, backend):
    return resident.retime(
        NODES,
        linear=tuple(rows[..., i] for i in range(5)),
        end=0.75,
        discretization="collocation",
        backend=backend,
        mu=0.004,
    ).feasible


def test_empty_spec():
    spec = Problem((0.0, 1.0), ("stop", "stop"), ())
    with pytest.raises(ValueError, match="nonempty"):
        resident.solve(spec, np.empty((2, 1, 3, 0)))


if find_spec("torch"):
    import torch

    devices = [("cpu", torch.float64), ("cpu", torch.float32)]
    if torch.cuda.is_available():
        devices.extend([("cuda", torch.float32), ("cuda", torch.float64)])
    if has_metal() and torch.backends.mps.is_available():
        devices.append(("mps", torch.float32))

    def products(run, z):
        with torch.autograd.forward_ad.dual_level():
            dual = torch.autograd.forward_ad.make_dual(z, torch.ones_like(z))
            push = torch.autograd.forward_ad.unpack_dual(run(dual)).tangent
        z = z.detach().requires_grad_()
        return torch.autograd.grad(run(z).sum(), z)[0], push

    @pytest.mark.parametrize("device,dtype", devices)
    def test_steps(device, dtype):
        grid = torch.tensor(NODES, device=device, dtype=dtype)
        z = torch.linspace(0.82, 0.92, 6, device=device, dtype=dtype).reshape(2, 3)

        def run(x):
            return objective(x, grid, torch, "metal" if device == "mps" else device)

        check_steps(z, run, lambda x: products(run, x), dtype == torch.float32)

    @pytest.mark.parametrize("device,dtype", devices)
    def test_mixed(device, dtype):
        def array(x):
            return torch.tensor(x, device=device, dtype=dtype)

        spec, p, mask = mixed(array, torch, "metal" if device == "mps" else device)
        result = resident.solve(spec, p, mask)
        grad, push = products(lambda x: resident.solve(spec, x, mask).profile, p)
        flat = p.reshape(4, -1)
        if device == "cpu":
            flat = flat.double()
        _, raw = products(lambda x: trajectory.solve_with_status(spec, x)[0], flat)
        check_mixed(
            *(
                x.detach().cpu().numpy()
                for x in (p, mask, result.feasible, push, grad, raw)
            )
        )

    @pytest.mark.parametrize(
        "device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
    )
    def test_compile(device):
        z = torch.tensor(
            [0.84, 0.91], dtype=torch.float64, device=device, requires_grad=True
        )
        grid = torch.tensor(NODES, dtype=z.dtype, device=device)

        def run(x):
            return objective(x, grid, torch, device)

        compiled = torch.compile(run, backend="eager")
        torch.testing.assert_close(compiled(z), run(z))
        torch.testing.assert_close(
            torch.autograd.grad(compiled(z), z), torch.autograd.grad(run(z), z)
        )

    if torch.cuda.is_available():

        def test_capture():
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                grid = torch.tensor(NODES, device="cuda")
                x = torch.full((2, 3), 0.84, device="cuda", requires_grad=True)

                def step():
                    loss = objective(x, grid, torch, "cuda")
                    return loss, torch.autograd.grad(loss, x)[0]

                for _ in range(3):
                    step()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    captured = step()
                with torch.no_grad():
                    x.add_(0.01)
                graph.replay()
                torch.testing.assert_close(captured, step())

    @pytest.mark.parametrize("device,dtype", devices)
    def test_terminal(device, dtype):
        rows = torch.tensor(terminal_rows(), device=device, dtype=dtype)
        out = collocate(rows, "metal" if device == "mps" else device)
        check_terminal(*(x.cpu().numpy() for x in out))

    @pytest.mark.parametrize("device,dtype", devices)
    def test_terminal_boundaries(device, dtype):
        rows, expected = boundary_rows(dtype == torch.float32)
        data = torch.tensor(rows, device=device)
        backend = "metal" if device == "mps" else device
        for run in (boundary_mask, torch.compile(boundary_mask, backend="eager")):
            np.testing.assert_array_equal(run(data, backend).cpu().numpy(), expected)
