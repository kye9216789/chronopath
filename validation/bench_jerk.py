import argparse
import itertools
import json
import time
import numpy as np
from chronopath import jerk, _native, has_cuda


def inputs(n, b, limit=1e5):
    row = np.r_[2.0, 3.0, limit, 0.1, 0.1, np.ones(n), np.zeros(2 * n)]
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
    y, state, status, diag = _launch(spec, spec.mode, data)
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
            lambda: _launch(spec, spec.mode, data),
            lambda: _launch(spec, 1, v, state, status),
            lambda: _launch(spec, 2, w, state, status),
        )[: 1 if spec.auto else 3]
    )
    return status.cpu().numpy(), diag.cpu().numpy(), calls, torch.cuda.synchronize


def compiled(spec, p):
    import jax
    import jax.numpy as jnp
    from chronopath._jerk_jax import _forward, _product

    data = jax.device_put(p, jax.devices("gpu")[0])
    forward = jax.jit(lambda a: _forward.bind(a, spec=spec, mode=spec.mode))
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


def field_inputs(backend, case, dip):
    grid = np.linspace(0.0, 1.0, 25)
    s = grid[:, None]
    a = np.array([0.86, 0.22, -0.12, 0.24, -0.16, 0.11])
    b = np.array([0.19, -0.74, 0.14, -0.27, 0.25, 0.13])
    c = np.array([-0.27, 1.13, 0.36, 0.18, -0.22, -0.38])
    q = a + b * s + c * s * s / 2
    jets = (
        q + np.arange(32)[:, None, None] * 0.0001,
        np.broadcast_to(b + c * s, (32, 25, 6)),
        np.broadcast_to(c, (32, 25, 6)),
    )
    velocity = np.full_like(q, 1.6)
    velocity[:, 0] = 1.48 - dip * np.exp(-(((grid - 0.5) / 0.112) ** 2))
    limits = jerk.JerkConstraint(
        velocity, 4.0 + np.arange(6), 40.0 + np.arange(6), velocity_layout="node"
    )
    kinds, start, end = {
        "rest": (("fixed", "fixed"), 0.0, 0.0),
        "launch": (("fixed", "fixed"), 0.0, 1.333),
        "moving": (("fixed", "fixed"), 1.333, 1.333),
        "free": (("fixed", "free"), 0.6, "free"),
        "box": (("fixed", "box"), 0.6, (0.28, 1.18)),
    }[case]
    spec = jerk.Spec(
        grid,
        6,
        model="B",
        mu=0.002,
        backend=backend,
        endpoint_kinds=kinds,
        velocity_layout="node",
    )
    return spec, spec.pack(limits, start, end, jets)


def field(args, build, trace):
    def host(out):
        return out.cpu().numpy() if args.backend == "torch" else np.asarray(out)

    def ready(out):
        if args.backend == "jax":
            import jax

            jax.block_until_ready(out)
        else:
            sync()

    for case, dip in itertools.product(
        ("rest", "moving", "launch", "free", "box"), (0.0, 0.78)
    ):
        spec, p = field_inputs("cuda" if args.backend != "cpu" else "cpu", case, dip)
        status, diag, calls, sync = build(spec, p)
        good = status.reshape(-1) == 0
        metrics = dict(
            case=case,
            dip=dip,
            feasible=float(good.mean()),
            failures=np.bincount(status.ravel(), minlength=5)[1:].tolist(),
            input_bytes=p.nbytes,
            state_scratch_bytes=8 * len(p) * (3 * spec.p + 21 * spec.n + 1),
        )
        products = []
        for name, call in zip(("forward", "jvp", "vjp"), calls, strict=True):
            out = call()
            if args.backend != "cpu":
                ready(out)
            if trace:
                driver, counters = trace
                with driver.trace() as events:
                    out = call()
                ready(out)
                metrics[name + "_trace"] = counters(events, require_no_alloc=True)
            times = []
            for _ in range(args.repeat):
                start = time.perf_counter()
                out = call()
                ready(out)
                times.append(1000 * (time.perf_counter() - start))
            metrics[name + "_ms_p50_p95"] = np.percentile(times, [50, 95]).tolist()
            if name == "forward":
                y = out.y if args.backend == "cpu" else host(out[0])
                if good.any():
                    metrics["T_min_p50_max"] = np.percentile(
                        y[good, 0], [0, 50, 100]
                    ).tolist()
                    metrics["min_slack"] = float(diag[good, 10].min())
                    n, d = spec.n, spec.d
                    q, r, _ = (
                        p[good, -3 * n * d :].reshape(-1, 3, n, d).transpose(1, 0, 2, 3)
                    )
                    x = y[good, 1 : n + 1, None]
                    u = y[good, n + 1 : 2 * n, None]
                    j = y[good, 2 * n : -1].reshape(-1, n - 2, d)
                    vlim = p[good, : n * d].reshape(-1, n, d)
                    alim, jlim = (
                        p[good, n * d : (n + 2) * d]
                        .reshape(-1, 2, 1, d)
                        .transpose(1, 0, 2, 3)
                    )
                    metrics["min_velocity_margin"] = float(
                        (vlim - np.abs(q) * np.sqrt(x)).min()
                    )
                    metrics["min_acceleration_margin"] = min(
                        float(
                            (
                                alim
                                - np.abs(
                                    q[:, k : k + n - 1] * u + (r * x)[:, k : k + n - 1]
                                )
                            ).min()
                        )
                        for k in (0, 1)
                    )
                    metrics["min_jerk_margin"] = float((jlim - np.abs(j)).min())
            else:
                products.append(host(out))
        push, pull = products
        if not all(
            np.isfinite(x).all() and not x[~good].any() for x in (y, push, pull)
        ):
            raise ValueError("invalid field output")
        metrics["vjp_norm"] = float(np.linalg.norm(pull))
        metrics["max_adjoint_error"] = float(
            np.max(np.abs(push.sum(-1) - pull.sum(-1)))
        )
        np.testing.assert_allclose(push.sum(-1), pull.sum(-1), rtol=1e-9, atol=1e-8)
        print(json.dumps(metrics, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("backend", choices=("cpu", "torch", "jax"))
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--auto", action="store_true")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--field", action="store_true")
    args = parser.parse_args()
    if args.field and args.auto:
        parser.error("field requires fixed mu")
    if args.repeat < 1 or (args.trace and args.backend == "cpu"):
        parser.error("expected positive repetitions and CUDA for tracing")
    build = {"cpu": cpu, "torch": graph, "jax": compiled}[args.backend]
    if args.backend != "cpu" and not has_cuda():
        raise RuntimeError("CUDA unavailable")
    before = _native.jerk_counts()
    if args.trace:
        driver, counters = trace_driver(args.backend)
        traced = 0
    if args.field:
        field(args, build, (driver, counters) if args.trace else None)
        if args.trace:
            driver.close()
        if args.backend != "cpu" and _native.jerk_counts()[0] != before[0]:
            raise RuntimeError("CPU fallback")
        return
    columns = (
        "model n batch failures max_iter max_condition scratch_bytes forward_ms_p50 p95"
    )
    print(
        "mu jerk_limit " + columns
        if args.auto
        else columns + " jvp_ms_p50 p95 vjp_ms_p50 p95"
    )
    cases = itertools.product(("A", "C->B"), (13, 49, 256), (1, 32, 256, 1024))
    if args.auto:
        cases = itertools.product(("A", "B", "C->B"), (13, 49), (1, 32))
    settings = ((0.01, 1e5),)
    if args.auto:
        settings = tuple(itertools.product((0.01, "auto"), (4.0, 1e5)))
    for (model, n, b), (mu, limit) in itertools.product(cases, settings):
        spec = jerk.Spec(
            np.linspace(0, 1, n),
            1,
            model=model,
            mu=mu,
            backend="cpu" if args.backend == "cpu" else "cuda",
        )
        status, diag, calls, sync = build(spec, inputs(n, b, limit))
        metrics = []
        for i, call in enumerate(calls[:1] if args.auto else calls):
            out = call()
            sync()
            if i:
                host = out.cpu().numpy() if args.backend == "torch" else np.asarray(out)
                if not np.isfinite(host).all():
                    raise ValueError("nonfinite product")
            if args.trace:
                with driver.trace() as events:
                    out = call()
                counters(events, require_no_alloc=True)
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
            *((mu, limit) if args.auto else ()),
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
