"""Paired resident-input loss and gradient benchmark. Run with jax-cpu, jax-gpu or torch-cuda.

Each variant has a fresh process. Peaks include setup, warmup and compilation
or capture. RSS includes the runtime. GPU peaks are framework allocator bytes.
Times include dispatch and synchronization, exclude IPC and host copies.
"""

import argparse
import multiprocessing
import resource
import sys
from time import perf_counter

import numpy as np

from chronopath import rnea
from chronopath.robot import RobotModel, example_urdf


ROBOT = RobotModel.from_urdf_string(example_urdf("serial7"))
NAMES = tuple(link.name for link in ROBOT.links)
POINT = (0.2, 0.1, 0.3)


def objective(q, xp, many, combined):
    if combined:
        frames = None if many else NAMES[-1]
        (R, t), J = rnea.kinematics_and_jacobian(ROBOT, q, frames, p_local=POINT)
    else:

        def separate(name):
            R, t = rnea.forward_kinematics(ROBOT, q, name)
            J = rnea.frame_jacobian(ROBOT, q, name, p_local=POINT)
            return R, t, J

        if many:
            R, t, J = (
                xp.stack(items, 2) for items in zip(*(separate(name) for name in NAMES))
            )
        else:
            R, t, J = separate(NAMES[-1])
    distance = t[..., 2] + 0.2 * R[..., 2, 0] - 0.4
    return (
        ((t - 0.5) ** 2).mean()
        + ((R - 0.1) ** 2).mean()
        + (distance.clip(max=0) ** 2).mean()
        + 0.1 * ((J - 0.2) ** 2).mean()
    )


def jax_runner(device, q, loss, compiled):
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    if jax.default_backend() != device:
        raise RuntimeError(f"expected JAX {device}, found {jax.devices()}")
    q = jax.device_put(q)
    fn = jax.value_and_grad(lambda x: loss(x, jnp))
    if compiled:
        fn = jax.jit(fn)

    def run():
        return jax.block_until_ready(fn(q))

    def peak():
        return q.device.memory_stats()["peak_bytes_in_use"] if device == "gpu" else None

    return run, peak, f"jax {jax.__version__} {q.device.device_kind}"


def torch_runner(q, loss, compiled):
    import torch

    torch.set_num_threads(1)
    q = torch.tensor(q, device="cuda", requires_grad=True)

    def evaluate():
        value = loss(q, torch)
        return value.detach(), torch.autograd.grad(value, q)[0]

    if compiled:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                evaluate()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs = evaluate()

    def run():
        if compiled:
            graph.replay()
            result = outputs
        else:
            result = evaluate()
        torch.cuda.synchronize()
        return result

    return (
        run,
        torch.cuda.max_memory_allocated,
        f"torch {torch.__version__} {torch.cuda.get_device_name()}",
    )


def worker(pipe, backend, many, compiled, combined):
    q = np.random.default_rng(124).normal(size=(8, 96, 7))

    def loss(x, xp):
        return objective(x, xp, many, combined)

    start = perf_counter()
    if backend == "torch-cuda":
        run, peak, info = torch_runner(q, loss, compiled)
    else:
        run, peak, info = jax_runner(backend.split("-")[1], q, loss, compiled)
    value, gradient = run()
    setup = perf_counter() - start
    if backend == "torch-cuda":
        value, gradient = value.cpu(), gradient.cpu()
    pipe.send((info, setup, np.asarray(value), np.asarray(gradient)))
    del value, gradient
    for _ in range(3):
        run()
    pipe.send("ready")
    while pipe.recv():
        start = perf_counter()
        run()
        pipe.send((perf_counter() - start) * 1000)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    pipe.send((rss if sys.platform == "darwin" else rss * 1024, peak()))


def paired(backend, many, compiled, repeats):
    ctx = multiprocessing.get_context("spawn")
    pipes = []
    processes = []
    initial = []
    try:
        for combined in (False, True):
            parent, child = ctx.Pipe()
            process = ctx.Process(
                target=worker, args=(child, backend, many, compiled, combined)
            )
            process.start()
            child.close()
            processes.append(process)
            pipes.append(parent)
            initial.append(parent.recv())
            if parent.recv() != "ready":
                raise RuntimeError("worker warmup failed")
        errors = []
        for a, b in zip(initial[0][2:], initial[1][2:]):
            np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-13, equal_nan=False)
            errors.append(float(np.max(np.abs(a - b))))
        samples = np.empty((repeats, 2))
        for i, row in enumerate(samples):
            for j in (i % 2, 1 - i % 2):
                pipes[j].send(True)
                row[j] = pipes[j].recv()
        peaks = []
        for pipe in pipes:
            pipe.send(False)
            peaks.append(pipe.recv())
        for process in processes:
            process.join()
            if process.exitcode:
                raise RuntimeError(f"worker exited with {process.exitcode}")
    finally:
        for pipe in pipes:
            pipe.close()
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join()
    ratios = samples[:, 1] / samples[:, 0]
    bootstrap = np.random.default_rng(124).choice(ratios, (5000, repeats))
    interval = np.percentile(np.median(bootstrap, axis=1), [2.5, 97.5])
    print(
        initial[0][0],
        "frames",
        len(NAMES) if many else 1,
        "mode",
        ("cuda-graph" if backend == "torch-cuda" else "jit") if compiled else "eager",
        "loss/gradient max abs",
        errors,
        "combined/separate paired median",
        np.median(ratios),
        "bootstrap 95% CI",
        interval,
        flush=True,
    )
    for i, name in enumerate(("separate", "combined")):
        print(
            name,
            "setup+first s",
            round(initial[i][1], 4),
            "median/p95 ms",
            np.percentile(samples[:, i], [50, 95]),
            "peak RSS/GPU bytes",
            peaks[i],
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("jax-cpu", "jax-gpu", "torch-cuda"))
    parser.add_argument("--repeats", type=int, default=30)
    args = parser.parse_args()
    if args.repeats < 2 or args.repeats % 2:
        parser.error("provide a positive even repeat count for balanced order")
    print(args.backend, "FP64 8x96x7 seed 124 pairs", args.repeats, flush=True)
    for compiled in (True, False):
        for many in (False, True):
            paired(args.backend, many, compiled, args.repeats)
