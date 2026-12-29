from pathlib import Path
from importlib import import_module
import runpy
from unittest.mock import patch

import numpy as np
import pytest

import chronopath as cp
from chronopath import constraints, resident
from chronopath.nurbs import DynamicNurbsPath

torch = pytest.importorskip("torch")
ct = import_module("chronopath.torch")
example = runpy.run_path(
    str(Path(__file__).resolve().parents[2] / "examples/cached_training.py")
)
devices = ["cpu", "cuda"] if cp.has_cuda() and torch.cuda.is_available() else ["cpu"]
pytestmark = pytest.mark.parametrize("device", devices)
nodes = tuple(np.linspace(0.0, 1.0, 29))


def cubic(ctrl):
    return DynamicNurbsPath(ctrl.new_tensor([0.0] * 4 + [1.0] * 4), 3, ctrl)


def test_training(device):
    solves, updates = [], []
    solve = ct.solve_with_status
    step = torch.optim.SGD.step

    def record_solve(spec, p):
        y, ok = solve(spec, p)
        solves.append((spec, p.detach(), y.detach(), ok))
        return y, ok

    def record_step(optimizer):
        (ctrl,) = optimizer.param_groups[0]["params"]
        updates.append((ctrl.detach().clone(), ctrl.grad.clone()))
        return step(optimizer)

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
        patch.object(ct, "solve_with_status", record_solve),
        patch.object(torch.optim.SGD, "step", record_step),
    ):
        final = example["train"](device)
    init.assert_called_once()
    compile_rows.assert_not_called()
    assert len(solves) == len(updates) == 50
    expected = torch.linspace(
        0.05, 0.85, 24, device=device, dtype=torch.float64
    ).reshape(4, 6)
    for (spec, p, y, ok), (ctrl, grad) in zip(solves, updates, strict=True):
        torch.testing.assert_close(ctrl, expected, atol=1e-12, rtol=0)
        ctrl.requires_grad_()
        _, a, b = cubic(ctrl).jets(ctrl.new_tensor(nodes), 2)
        with patch.object(resident, "solve", wraps=resident.solve) as reference:
            result = resident.retime(
                nodes, linear=(a, b, 0.0, -2.0, 2.0), mu=0.004, backend=device
            )
        ref_spec, packed, _ = reference.call_args.args
        assert spec == ref_spec
        torch.testing.assert_close(p, packed, atol=1e-12, rtol=0)
        assert torch.equal(ok, result.feasible) and ok.item()
        torch.testing.assert_close(y, result.profile, atol=1e-12, rtol=0)
        result.duration.backward()
        torch.testing.assert_close(grad, ctrl.grad, atol=1e-12, rtol=0)
        expected = torch.add(ctrl.detach(), ctrl.grad, alpha=-1e-4)
    torch.testing.assert_close(final, expected, atol=1e-12, rtol=0)


def test_failed_lane(device):
    spec = cp.Problem(
        (0.0, 0.5, 1.0),
        ("stop", "free", "stop"),
        ((0, False), (1, False)),
        backend=device,
    )
    p = torch.tensor(
        [
            [1.0, 0.0, -2.0, 2.0, 1.0, 0.0, -2.0, 2.0],
            [1.0, 0.0, -2.0, -1.0, 1.0, 0.0, -2.0, 2.0],
        ],
        dtype=torch.float64,
        device=device,
        requires_grad=True,
    )
    y, ok = ct.solve_with_status(spec, p)
    assert ok.tolist() == [True, False]
    y.retain_grad()
    torch.where(ok, y[..., -1], 0.0).square().sum().backward()
    assert torch.count_nonzero(y.grad[1]) == torch.count_nonzero(p.grad[1]) == 0
    assert torch.isfinite(p.grad[0]).all() and p.grad[0].abs().max() > 0


def test_control_derivatives(device):
    ctrl = torch.linspace(0.05, 0.85, 24, dtype=torch.float64, device=device).reshape(
        4, 6
    )
    ctrl[1, 0] += 0.03
    grid = ctrl.new_tensor(nodes)
    _, a, b = cubic(ctrl).jets(grid, 2)
    spec, _ = constraints.compile_constraints(
        nodes, linear=(a, b, 0.0, -2.0, 2.0), xp=torch, backend=device, mu=0.004
    )

    def duration(c):
        p = example["acceleration_params"](cubic(c), grid)
        y, ok = ct.solve_with_status(spec, p)
        assert ok.item()
        return y[-1]

    duration(ctrl.requires_grad_()).backward()
    with torch.no_grad():
        for direction in torch.eye(24, dtype=ctrl.dtype, device=device).reshape(
            24, 4, 6
        ):
            h = 1e-5
            fd = (duration(ctrl + h * direction) - duration(ctrl - h * direction)) / (
                2 * h
            )
            torch.testing.assert_close(
                (ctrl.grad * direction).sum(), fd, atol=1e-6, rtol=1e-5
            )
