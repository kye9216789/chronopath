"""Train a six-axis cubic with fixed endpoint speeds and cached interpolation rows."""

import numpy as np
import torch

import chronopath as cp
import chronopath.torch as ct
from chronopath.nurbs import DynamicNurbsPath


def acceleration_params(path, grid):
    _, a, b = path.jets(grid, 2)
    rows = torch.stack((a, b, torch.full_like(a, -2.), torch.full_like(a, 2.)), -1)
    return torch.cat((rows[:-1], rows[1:]), 1).reshape(-1)


def train(device):
    ctrl = torch.nn.Parameter(
        torch.linspace(.05, .85, 24, device=device, dtype=torch.float64).reshape(4, 6)
    )
    knots = ctrl.new_tensor([0.] * 4 + [1.] * 4)
    path = DynamicNurbsPath(knots, 3, ctrl)
    optimizer = torch.optim.SGD([ctrl], lr=1e-4)
    nodes = tuple(np.linspace(0., 1., 29))
    grid = ctrl.new_tensor(nodes)
    kinds = ("stop",) + ("free",) * 27 + ("stop",)
    rows = tuple((i, right) for i in range(28) for right in (False, True) for _ in range(6))
    spec = cp.Problem(nodes, kinds, rows, mu=.004, backend=grid.device.type)

    for _ in range(50):
        optimizer.zero_grad(set_to_none=True)
        p = acceleration_params(path, grid)
        y, ok = ct.solve_with_status(spec, p)
        loss = torch.where(ok, y[..., -1], 0.).sum()
        loss.backward()
        if ok.item():
            optimizer.step()
    return ctrl.detach()


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() and cp.has_cuda() else "cpu"
    print(train(device))
