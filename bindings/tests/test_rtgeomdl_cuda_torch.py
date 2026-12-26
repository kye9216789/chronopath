import pytest
import chronopath as cp
from chronopath.kinematics import joint_parameters
from test_kinematics import (
    CASES,
    KNOTS,
    RATE,
    STEPS,
    VELOCITY_CASES,
    check_velocity_torch,
    check_gradients,
    check_training,
    curve_case,
    planar_case,
)

if not cp.has_cuda():
    pytest.skip("requires ChronoPath CUDA", allow_module_level=True)
torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("requires PyTorch CUDA", allow_module_level=True)
rt = pytest.importorskip("rtgeomdl.torch")
ct = pytest.importorskip("chronopath.torch")


def setup_curve(case):
    spec, *data = case
    p, w, v, a = (torch.tensor(x, device="cuda") for x in data)
    layer = rt.NurbsCurveLayer(
        KNOTS, 3, spec.nodes, deriv_order=2, dtype=torch.float32, device="cuda"
    )

    def solve(jet):
        return ct.solve(
            spec, joint_parameters(jet[..., 1, :], jet[..., 2, :], v, a, xp=torch)
        )

    return p.requires_grad_(), w.requires_grad_(), layer, solve


@pytest.mark.parametrize("d,b,n", CASES)
def test_gradient(d, b, n):
    check_curve(curve_case(d, b, n))


@pytest.mark.parametrize("d", [3, 6])
def test_planar(d):
    check_curve(planar_case(d))


def check_curve(case):
    d, b, n = case[1].shape[-1], len(case[1]), len(case[0].nodes)
    p, w, layer, solve = setup_curve(case)
    jet = layer(p, w)
    assert not jet[..., 1, :].is_contiguous()
    times = solve(jet)[..., -1]
    grads = torch.autograd.grad(times.sum(), (p, w))
    check_gradients(case, *(x.detach().cpu().numpy() for x in (times, *grads)))
    if (d, b, n) == (3, 8, 16):
        u = torch.tensor(case[0].nodes, device="cuda")
        dynamic = solve(rt.eval_curve_ders(u, p, KNOTS, 3, order=2, weights=w))
        for actual, expected in zip(
            torch.autograd.grad(dynamic[..., -1].sum(), (p, w)), grads
        ):
            torch.testing.assert_close(actual, expected, atol=3e-4, rtol=3e-4)


class DeviceOnly(torch.utils._python_dispatch.TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        assert func != torch.ops.aten._local_scalar_dense.default
        if func == torch.ops.aten.copy_.default:
            assert args[0].device == args[1].device
        if func == torch.ops.aten._to_copy.default:
            assert kwargs.get("device", args[0].device) == args[0].device
        return func(*args, **kwargs)


def training_step(layer, solve):
    def step(p, w):
        times = solve(layer(p, w))[..., -1]
        loss = times.sum() + 0.01 * ((w - 1) ** 2).sum()
        gp, gw = torch.autograd.grad(loss, (p, w))
        with torch.no_grad():
            p[:, 1:-1].add_(gp[:, 1:-1], alpha=-RATE)
            w.add_(gw, alpha=-RATE)
        return times.detach()

    return step


@pytest.mark.parametrize("d", [2, 3, 6])
def test_training(d):
    case = curve_case(d, 8, 32)
    p, w, layer, solve = setup_curve(case)
    step = training_step(layer, solve)
    history = p.new_empty((STEPS, len(p)))
    step(p.clone(), w.clone())
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    with DeviceOnly():
        for i in range(STEPS):
            history[i].copy_(step(p, w))
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() == before
    with torch.no_grad():
        trajectory = solve(layer(p, w))
    check_training(
        case, *(x.detach().cpu().numpy() for x in (p, w, trajectory, history))
    )


def test_graph_replay():
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        p, w, layer, solve = setup_curve(curve_case(3, 8, 16))
        step = training_step(layer, solve)
        for _ in range(3):
            step(p, w)
        expected_p, expected_w = (
            p.detach().clone().requires_grad_(),
            w.detach().clone().requires_grad_(),
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            times = step(p, w)
        for _ in range(3):
            graph.replay()
            torch.testing.assert_close(times, step(expected_p, expected_w))
            torch.testing.assert_close(p, expected_p)
            torch.testing.assert_close(w, expected_w)


@pytest.mark.parametrize("e,f", VELOCITY_CASES)
def test_velocity(e, f):
    check_velocity_torch("cuda", "cuda", e, f)
