import torch

import chronopath as cp
from chronopath.kinematics import joint_parameters, rest_to_rest
from chronopath.nurbs import DynamicNurbsPath


def eager(device, batch):
    nodes = tuple(i / 16 for i in range(17))
    spec = rest_to_rest(nodes, 7, backend=device, mu=0.004)
    grid = torch.tensor(nodes, device=device, dtype=torch.float64)
    knots = grid.new_tensor([0.] * 4 + [1.] * 4)
    v, a = grid.new_full((7,), 2.), grid.new_full((7,), 3.)
    obs = torch.linspace(.9, 1.1, batch, device=device, dtype=grid.dtype)[:, None]
    base = grid.new_tensor([0., .17, .43, .6])[None, :, None]
    w = grid.new_zeros((1, 14), requires_grad=True)
    healthy = torch.ones((), device=device, dtype=torch.bool)

    def step():
        delta = .05 * (obs @ w).tanh().reshape(batch, 2, 7)
        ctrl = obs[:, :, None] * base + torch.nn.functional.pad(delta, (0, 0, 1, 1))
        _, qs, qss = DynamicNurbsPath(knots, 3, ctrl).jets(grid, 2)
        r = cp.resident.solve(spec, joint_parameters(qs, qss, v, a, xp=torch))
        loss = r.duration.mean()
        grad, = torch.autograd.grad(loss, w)
        with torch.no_grad():
            candidate = w - .01 * grad
            healthy.logical_and_(r.feasible.all() & loss.isfinite() & candidate.isfinite().all())
            w.copy_(torch.where(healthy, candidate, w))
        return loss.detach(), r.feasible, grad

    return step, obs, w, healthy


def prepare(device, batch=1024, inspect_graph=None):
    if device != "cuda":
        return eager(device, batch)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        step, obs, w, healthy = eager(device, batch)
        for _ in range(3):
            step()
        with torch.no_grad():
            w.zero_()
        graph = torch.cuda.CUDAGraph(keep_graph=True) if inspect_graph else torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = step()
        if inspect_graph:
            inspect_graph(graph)
            graph.instantiate()
    torch.cuda.current_stream().wait_stream(stream)

    def replay(_keepalive=step):
        graph.replay()
        return out

    return replay, obs, w, healthy


def main():
    device = "cuda" if torch.cuda.is_available() and cp.has_cuda() else "cpu"
    step, obs, w, healthy = prepare(device)
    initial = step()[0].clone()
    for _ in range(19):
        final, _, _ = step()
    if not healthy:
        raise RuntimeError("Invalid policy update")
    print(device, len(obs), "initial", initial.item(), "final", final.item(), "healthy", healthy.item())


if __name__ == "__main__":
    main()
