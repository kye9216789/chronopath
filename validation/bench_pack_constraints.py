"""Trace warmed dynamic constraints, a cached solve and duration gradients."""

import argparse
from dataclasses import replace
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np

import chronopath as cp
from chronopath.constraints import compile_constraints

HERE = Path(__file__).resolve().parent
workflow = runpy.run_path(str(HERE / "bench_cuda_workflow.py"))
B, K, D, STEPS = 1024, 17, 7, 20
MU, MARGIN, STEP = 0.004, 0.03, 0.001
NODES = tuple(i / (K - 1) for i in range(K))


def fields(z, grid, xp):
    scale = z[:, None, None]
    tangent = scale * grid
    curvature = 0.1 * tangent
    velocity = 1.45 + 0.05 * tangent
    acceleration = 2.0 + 0.1 * tangent
    upper = 1.9 + 0.2 * tangent[..., 0]
    cap = xp.stack((xp.zeros_like(upper), upper), -1)
    torque = (1.2 * tangent, 0.15 * tangent, 0.3 * scale, -3.0, 3.0)
    return dict(
        velocity=(tangent, -velocity, velocity),
        acceleration=(tangent, curvature, -acceleration, acceleration),
        linear=torque,
        xbound=cap,
        safety_margin=MARGIN,
        linear_margin="keep",
        xbound_margin="speed_cap",
    )


def objective(spec, z, grid, xp):
    packed = cp.pack_constraints(spec, **fields(z, grid, xp))
    result = cp.resident.solve(spec, *packed)
    return result.duration.sum(), (result.profile, result.feasible)


def setup(xp, initial, grid):
    spec, _, _ = compile_constraints(
        NODES,
        xp=xp,
        backend="cuda",
        mu=MU,
        check_terminal=True,
        **fields(initial, grid, xp),
    )
    return spec


def trace(library, run, wait, control=None):
    driver = workflow["Driver"](library)
    baseline = 0
    try:
        if control is not None:
            wait(control())
            with driver.trace() as events:
                plain = control()
            wait(plain)
            workflow["counters"](events)
            interleaved, baseline = workflow["callback_counts"](
                events, driver.trailing_callbacks
            )
            assert not interleaved and baseline <= 1
        wait(run())
        start = perf_counter()
        with driver.trace() as events:
            out = run()
        wait(out)
        elapsed = perf_counter() - start
        stats = workflow["counters"](events, require_no_alloc=True)
        interleaved, trailing = workflow["callback_counts"](
            events, driver.trailing_callbacks
        )
        assert not interleaved and trailing <= baseline, events
        return out, dict(
            **stats,
            ms_per_step=1000 * elapsed / STEPS,
            interleaved=interleaved,
            trailing=trailing,
            plain_jit_trailing=baseline,
        )
    finally:
        driver.close()


def check(samples, reference):
    maxima = np.zeros(3)
    losses = []
    for i, (loss, profile, mask, gradient) in samples:
        assert mask.all() and np.isfinite(profile).all() and np.isfinite(gradient).all()
        assert np.linalg.norm(gradient) > 0
        losses.append(float(loss))
        for expected in reference(i):
            np.testing.assert_array_equal(mask, expected[2])
            for j, (a, b) in enumerate(
                zip((loss, profile, gradient), (expected[0], expected[1], expected[3]))
            ):
                np.testing.assert_allclose(a, b, rtol=1e-8, atol=1e-10)
                maxima[j] = max(maxima[j], np.max(np.abs(a - b)))
    assert losses[0] != losses[-1]
    return dict(losses=losses, max_abs_loss_profile_gradient=maxima.tolist())


def torch_run(initial, grid):
    import torch

    graph_nodes = runpy.run_path(str(HERE / "bench_batched_policy.py"))["graph_nodes"]
    stream = torch.cuda.Stream()
    cpu_z, cpu_grid = map(torch.from_numpy, (initial, grid))
    with torch.cuda.stream(stream):
        base, data = cpu_z.cuda(), cpu_grid.cuda()
        z = base.clone().requires_grad_()
        spec = setup(torch, z, data)

        def evaluate(problem, x, g):
            loss, (profile, mask) = objective(problem, x, g, torch)
            (grad,) = torch.autograd.grad(loss, x)
            return loss.detach(), profile.detach(), mask, grad

        def step():
            out = evaluate(spec, z, data)
            with torch.no_grad():
                z.add_(STEP)
            return out

        for _ in range(3):
            step()
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph, stream=stream):
            out = step()
        nodes = graph_nodes(graph)
        graph.instantiate()
    torch.cuda.current_stream().wait_stream(stream)

    def replay():
        for _ in range(STEPS):
            graph.replay()
        return out

    def host(items):
        return tuple(x.cpu().numpy() for x in items)

    def reference(i):
        for device, source, g in (("cuda", base, data), ("cpu", cpu_z, cpu_grid)):
            x = (source + i * STEP).requires_grad_()
            yield host(evaluate(replace(spec, backend=device), x, g))

    with torch.no_grad():
        z.copy_(base)
    graph.replay()
    first = host(out)
    torch.cuda.reset_peak_memory_stats()
    last, stats = trace(
        "cu13/lib/libcupti.so.13", replay, lambda _: torch.cuda.synchronize()
    )
    launches = sum(
        v for k, v in stats["driver"].items() if k.startswith("cuGraphLaunch")
    )
    assert launches == STEPS
    peak = torch.cuda.max_memory_allocated()
    final_index = 2 * STEPS
    torch.testing.assert_close(z, base + (final_index + 1) * STEP)
    return dict(
        **stats,
        version=torch.__version__,
        gpu=torch.cuda.get_device_name(),
        peak_bytes=peak,
        nodes=nodes,
        **check([(0, first), (final_index, host(last))], reference),
    )


def jax_run(initial, grid):
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    gpu = jax.devices("gpu")[0]
    z, data = jax.device_put((initial, grid), gpu)
    spec = setup(jnp, z, data)

    def evaluate(problem, x, g):
        def loss(t):
            return objective(problem, t, g, jnp)

        (value, (profile, mask)), grad = jax.value_and_grad(loss, has_aux=True)(x)
        return value, profile, mask, grad

    def loop(x, g):
        def step(v, _):
            return v + STEP, evaluate(spec, v, g)

        return jax.lax.scan(step, x, None, length=STEPS)

    lowered = jax.jit(loop).lower(z, data)
    ir = lowered.as_text().lower()
    calls = ir.count("@chronopath_cuda_v1")
    assert calls == 2 and "callback" not in ir
    run = lowered.compile()
    control = jax.jit(lambda x: x + 1)
    (end, history), stats = trace(
        "cuda_cupti/lib/libcupti.so.12",
        lambda: run(z, data),
        jax.block_until_ready,
        lambda: control(z),
    )
    peak = gpu.memory_stats()["peak_bytes_in_use"]
    np.testing.assert_allclose(end, initial + STEPS * STEP)
    assert np.asarray(history[2]).all() and np.isfinite(np.asarray(history[3])).all()

    def reference(i):
        for device, backend in ((gpu, "cuda"), (jax.devices("cpu")[0], "cpu")):
            with jax.default_device(device):
                x, g = jax.device_put((initial + i * STEP, grid), device)
                yield jax.device_get(evaluate(replace(spec, backend=backend), x, g))

    samples = [(i, tuple(np.asarray(x[i]) for x in history)) for i in (0, STEPS - 1)]
    return dict(
        **stats,
        version=jax.__version__,
        gpu=gpu.device_kind,
        peak_bytes=peak,
        ffi_calls=calls,
        ir_callbacks=0,
        **check(samples, reference),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("framework", choices=("torch", "jax"))
    framework = parser.parse_args().framework
    assert cp.has_cuda()
    initial = np.linspace(0.85, 0.95, B)
    grid = (1 + 0.1 * np.array(NODES)[:, None]) * np.linspace(0.7, 1.0, D)
    run = torch_run if framework == "torch" else jax_run
    workflow["emit"](
        "pack_constraints",
        framework=framework,
        dtype="float64",
        b=B,
        k=K,
        d=D,
        steps=STEPS,
        mu=MU,
        margin=MARGIN,
        **run(initial, grid),
    )


if __name__ == "__main__":
    main()
