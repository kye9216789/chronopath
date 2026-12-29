import argparse
import itertools
import time
import numpy as np
from chronopath import jerk, _native, has_cuda


def inputs(n, b):
    row = np.r_[2.0, 3.0, 1e5, 0.1, 0.1, np.ones(n), np.zeros(2 * n)]
    return np.tile(row, (b, 1))


def cpu(spec, p):
    batch = jerk._CPU(spec, p)
    v = np.ones_like(p)
    w = np.ones_like(batch.y)
    return (
        batch.status,
        batch.diag,
        (
            lambda: jerk._CPU(spec, p),
            lambda: batch.product("jvp", v),
            lambda: batch.product("vjp", w),
        ),
        lambda: None,
    )


def graph(spec, p):
    import torch
    from chronopath._jerk_torch import _launch

    data = torch.tensor(p, device="cuda")
    y, state, status, diag = _launch(spec, 0, data)
    v, w = torch.ones_like(data), torch.ones_like(y)

    def capture(fn):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            fn()
        torch.cuda.current_stream().wait_stream(stream)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            out = fn()

        def replay():
            g.replay()
            return out

        return replay

    calls = tuple(
        capture(fn)
        for fn in (
            lambda: _launch(spec, 0, data),
            lambda: _launch(spec, 1, v, state, status),
            lambda: _launch(spec, 2, w, state, status),
        )
    )
    return status.cpu().numpy(), diag.cpu().numpy(), calls, torch.cuda.synchronize


def compiled(spec, p):
    import jax
    import jax.numpy as jnp
    from chronopath._jerk_jax import _forward, _product

    data = jax.device_put(p, jax.devices("gpu")[0])
    forward = jax.jit(lambda a: _forward.bind(a, spec=spec, mode=0))
    y, state, status, diag = forward(data)
    v, w = jnp.ones_like(data), jnp.ones_like(y)
    push = jax.jit(lambda a, b, c: _product.bind(a, b, c, spec=spec, mode=1))
    pull = jax.jit(lambda a, b, c: _product.bind(a, b, c, spec=spec, mode=2))
    calls = (
        lambda: forward(data),
        lambda: push(v, state, status),
        lambda: pull(w, state, status),
    )
    return np.asarray(status), np.asarray(diag), calls, jax.effects_barrier


def trace_driver(backend):
    import importlib.util
    from pathlib import Path

    source = Path(__file__).with_name("bench_cuda_workflow.py")
    module = importlib.util.spec_from_file_location("bench_cuda_workflow", source)
    workflow = importlib.util.module_from_spec(module)
    module.loader.exec_module(workflow)
    library = (
        "cu13/lib/libcupti.so.13"
        if backend == "torch"
        else "cuda_cupti/lib/libcupti.so.12"
    )
    return workflow.Driver(library), workflow.counters


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("backend", choices=("cpu", "torch", "jax"))
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    if args.repeat < 1 or (args.trace and args.backend == "cpu"):
        parser.error("expected positive repetitions and CUDA for tracing")
    build = {"cpu": cpu, "torch": graph, "jax": compiled}[args.backend]
    if args.backend != "cpu" and not has_cuda():
        raise RuntimeError("CUDA unavailable")
    before = _native.jerk_counts()
    if args.trace:
        driver, counters = trace_driver(args.backend)
        traced = 0
    print(
        "model n batch failures max_iter max_condition scratch_bytes forward_ms_p50 p95 jvp_ms_p50 p95 vjp_ms_p50 p95"
    )
    for model, n, b in itertools.product(
        ("A", "C->B"), (13, 49, 256), (1, 32, 256, 1024)
    ):
        spec = jerk.Spec(
            np.linspace(0, 1, n),
            1,
            model=model,
            backend="cpu" if args.backend == "cpu" else "cuda",
        )
        status, diag, calls, sync = build(spec, inputs(n, b))
        metrics = []
        for i, call in enumerate(calls):
            out = call()
            sync()
            if i:
                host = out.cpu().numpy() if args.backend == "torch" else np.asarray(out)
                if not np.isfinite(host).all():
                    raise ValueError("nonfinite product")
            if args.trace:
                with driver.trace() as events:
                    out = call()
                counters(events)
                traced += 1
                sync()
            samples = []
            for _ in range(args.repeat):
                start = time.perf_counter()
                out = call()
                if args.backend == "jax":
                    import jax

                    jax.block_until_ready(out)
                sync()
                samples.append((time.perf_counter() - start) * 1e3)
            metrics.extend(f"{value:.5f}" for value in np.percentile(samples, [50, 95]))
        print(
            model,
            n,
            b,
            np.count_nonzero(status),
            int(diag[:, :2].sum(1).max()),
            f"{diag[:,12].max():.4g}",
            8 * b * (14 * n + 2 * spec.p) if spec.backend == "cuda" else "-",
            *metrics,
            flush=True,
        )
    if args.trace:
        driver.close()
        print(
            f"CUPTI verified {traced} submissions without host copies or synchronization"
        )
    if args.backend != "cpu" and _native.jerk_counts()[0] != before[0]:
        raise RuntimeError("CPU fallback")


if __name__ == "__main__":
    main()
