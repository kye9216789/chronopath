from pathlib import Path
import runpy
from unittest.mock import patch

import pytest

import chronopath as cp
from chronopath import constraints
from chronopath.kinematics import joint_parameters, rest_to_rest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[2]
prepare = runpy.run_path(str(ROOT / "examples/batched_policy.py"))["prepare"]
DEVICES = ["cpu", "cuda"] if torch.cuda.is_available() and cp.has_cuda() else ["cpu"]


def test_cached_problem_and_lane_parity():
    solve = cp.resident.solve

    def compare_lanes(spec, packed):
        assert packed.dtype == torch.float64
        batched = solve(spec, packed)
        single = [solve(spec, row) for row in packed]
        assert all(r.feasible for r in single)
        times = torch.stack([r.duration for r in single])
        torch.testing.assert_close(batched.duration, times, atol=1e-12, rtol=0)
        (expected,) = torch.autograd.grad(times.mean(), w, retain_graph=True)
        reference.append(expected)
        return batched

    reference = []
    with (
        patch.object(
            cp.Problem,
            "__post_init__",
            autospec=True,
            side_effect=cp.Problem.__post_init__,
        ) as init,
        patch.object(
            constraints, "compile_constraints", wraps=constraints.compile_constraints
        ) as compile_rows,
        patch.object(cp.resident, "solve", side_effect=compare_lanes) as calls,
    ):
        step, _, w, healthy = prepare("cpu", 4)
        previous = float("inf")
        for _ in range(3):
            before = w.detach().clone()
            loss, mask, grad = step()
            spec = calls.call_args.args[0]
            assert spec is calls.call_args_list[0].args[0]
            assert healthy and mask.all() and loss < previous
            assert not torch.equal(before, w)
            torch.testing.assert_close(w, before - 0.01 * grad)
            torch.testing.assert_close(grad, reference[-1], atol=1e-12, rtol=0)
            previous = loss
        init.assert_called_once()
        compile_rows.assert_not_called()


def test_policy_derivatives():
    step, obs, w, healthy = prepare("cpu", 4)
    with torch.no_grad():
        w.copy_(torch.linspace(-0.1, 0.1, 14, dtype=w.dtype))
    initial = w.detach().clone()
    loss, mask, grad = step()
    assert healthy and mask.all()
    nodes = tuple(i / 16 for i in range(17))
    spec = rest_to_rest(nodes, 7, backend="cpu", mu=0.004)
    s = w.new_tensor(nodes)[:, None]
    v, a = w.new_full((7,), 2.0), w.new_full((7,), 3.0)

    def duration(weights):
        x = obs.expand(-1, 7)
        left, right = (0.05 * torch.tanh(obs * weights)).chunk(2, dim=1)
        controls = torch.stack((0 * x, 0.17 * x + left, 0.43 * x + right, 0.6 * x), 1)
        u, t, z = controls.diff(dim=1).unbind(1)
        qs = 3 * (
            (1 - s) ** 2 * u[:, None] + 2 * s * (1 - s) * t[:, None] + s**2 * z[:, None]
        )
        qss = 6 * ((1 - s) * (t - u)[:, None] + s * (z - t)[:, None])
        result = cp.resident.solve(spec, joint_parameters(qs, qss, v, a, xp=torch))
        assert torch.equal(result.feasible, mask)
        return result.duration.mean()

    torch.testing.assert_close(duration(initial), loss, atol=1e-12, rtol=0)
    mixed = torch.randn(
        3, 14, dtype=w.dtype, generator=torch.Generator().manual_seed(42)
    )
    directions = torch.cat(
        (torch.eye(14, dtype=w.dtype), torch.nn.functional.normalize(mixed))
    )
    for h in (1e-4, 1e-5, 1e-6):
        fd = torch.stack(
            [
                (duration(initial + h * d) - duration(initial - h * d)) / (2 * h)
                for d in directions
            ]
        )
        predicted = directions @ grad.flatten()
        print(h, "max absolute error", (fd - predicted).abs().max().item())
        torch.testing.assert_close(fd, predicted, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_training_and_latched_failure(device):
    state = prepare(device)
    step, obs, w, healthy = state
    if device == "cuda":
        bench = runpy.run_path(str(ROOT / "validation/bench_batched_policy.py"))
        bench["check_replay"](state)
    previous = float("inf")
    for _ in range(3):
        loss, mask, grad = step()
        assert mask.shape == (1024,) and mask.all() and healthy
        assert grad.isfinite().all() and grad.norm() > 0
        assert loss.isfinite() and loss < previous
        previous = loss.clone()
    frozen = w.detach().clone()
    assert frozen.norm() > 0
    obs[1] = 0.0
    _, mask, _ = step()
    assert not mask[1] and mask.sum() == 1023
    assert not healthy and torch.equal(w, frozen)
    obs[1] = 1.0
    assert step()[1].all()
    assert not healthy and torch.equal(w, frozen)
