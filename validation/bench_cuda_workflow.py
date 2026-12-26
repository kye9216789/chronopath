import argparse
from collections import Counter
from contextlib import contextmanager
import ctypes as C
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
import sysconfig
from time import perf_counter

import numpy as np

SCRIPT = Path(__file__).resolve()
SCALING = [(n, b) for n in (16, 64, 256) for b in (1, 8, 32, 128, 256)]
WORK = [(16, 32), (16, 128), (64, 16), (64, 64), (256, 8), (256, 64)]
CURVES = [(d, b, n) for d in (3, 6) for b in (8, 32) for n in (16, 32)]
LR = 0.01


def emit(kind, **data):
    print(
        json.dumps(dict(kind=kind, **data), sort_keys=True, allow_nan=False), flush=True
    )


def measure(fn, wait, reps):
    samples = []
    result = fn()
    wait(result)
    for _ in range(reps):
        start = perf_counter()
        result = fn()
        wait(result)
        samples.append(1000 * (perf_counter() - start))
    return dict(ms=median(samples), samples=samples), result


class Info(C.Structure):
    _fields_ = [("site", C.c_int), ("name", C.c_char_p)]


class Driver:
    def __init__(self, library):
        self.lib = C.CDLL(str(Path(sysconfig.get_path("purelib")) / "nvidia" / library))
        self.handle = C.c_void_p()
        self.events = Counter()

        @C.CFUNCTYPE(None, C.c_void_p, C.c_int, C.c_uint, C.POINTER(Info))
        def record(_, domain, index, info):
            if info.contents.site == 0:
                self.events[info.contents.name.decode()] += 1

        self.record = record
        self.check(self.lib.cuptiSubscribe(C.byref(self.handle), record, None))

    @staticmethod
    def check(rc):
        if rc:
            raise RuntimeError(f"CUPTI error {rc}")

    @contextmanager
    def trace(self):
        self.events.clear()
        self.check(self.lib.cuptiEnableDomain(1, self.handle, 1))
        try:
            yield self.events
        finally:
            self.check(self.lib.cuptiEnableDomain(0, self.handle, 1))

    def close(self):
        self.check(self.lib.cuptiUnsubscribe(self.handle))


def counters(events, *, require_no_alloc=False):
    def count(key):
        return sum(v for k, v in events.items() if key in k)

    stats = dict(
        host=count("Memcpy") - count("MemcpyDtoD"),
        sync=count("Synchronize"),
        alloc=count("MemAlloc"),
    )
    if not count("Launch"):
        raise RuntimeError("empty driver trace")
    if stats["sync"] or stats["host"] or (require_no_alloc and stats["alloc"]):
        raise RuntimeError(events)
    return dict(**stats, driver=dict(events))


def problem(n, b):
    from test_cuda import chain

    spec, row = chain(n)
    x = np.tile(row, (b, 1))
    x[:, 3] += np.arange(b, dtype="f") / 512
    assert len(np.unique(x, axis=0)) == b
    return spec, x


def wide_problem():
    spec, p, w, v, a = kin.curve_case(7, 32, 17)
    jets = [
        kin.bernstein(spec.nodes, q.astype(float), z.astype(float))
        for q, z in zip(p, w)
    ]
    t, c = np.stack(jets, axis=1).astype("f")
    x = kin.joint_parameters(t, c, v, a, xp=np)
    assert len(np.unique(x, axis=0)) == len(x)
    return spec, x


def cpu_ref(spec, x):
    return replace(spec, backend="cpu", tolerance=1e-11), x.astype(float)


def error(actual, expected, atol):
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError("nonfinite solution")
    np.testing.assert_allclose(actual, expected, rtol=0, atol=atol)
    return float(np.max(abs(actual - expected)))


def accuracy(spec, x, times, grad):
    cpu, p = cpu_ref(spec, x)
    h = 1e-4
    diff = np.zeros_like(p)
    diff[:, 3] = h
    fd = (
        cpu.solve(p + diff).require()[:, -1] - cpu.solve(p - diff).require()[:, -1]
    ) / (2 * h)
    return dict(
        time_error=error(times, cpu.solve(p).require()[:, -1], 1e-4),
        fd=error(grad[:, 3], fd, 5e-5),
    )


def torch_wait(_):
    torch.cuda.synchronize()


def kernel(spec, p, reps):
    from chronopath import _cuda

    layout, k = _cuda._layout(spec, p.device)
    b, n, m = len(p), len(spec.nodes), len(spec.rows)
    dims = b, n, m, 0, k
    state = p.new_empty((b, 2 + 12 * n + 8 * m))
    io = p.new_empty((b, max(n + 4, k)))
    y = p.new_empty((b, spec.outputs))
    mask = p.new_empty(b, dtype=torch.bool)
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    samples = []
    for _ in range(reps + 1):
        state.zero_()
        io.zero_()
        start.record()
        _cuda._launch(False, dims, state, io, p, y, mask, layout)
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    assert mask.all()
    return dict(ms=median(samples[1:]), samples=samples[1:]), y


def scaling(spec, x, reps):
    cpu, p = cpu_ref(spec, x)
    data, ref = measure(lambda: cpu.solve(p).require(), lambda _: None, reps)
    native, host = measure(lambda: spec.solve(x).require(), torch_wait, reps)
    gpu = torch.tensor(x, device="cuda")
    device, y = kernel(spec, gpu, reps)
    resident, out = measure(lambda: ct.solve(spec, gpu), torch_wait, reps)
    err = max(
        error(a[:, -1], ref[:, -1], 1e-4)
        for a in (host, y.cpu().numpy(), out.cpu().numpy())
    )
    return dict(
        cpu=data, native=native, kernel=device, resident=resident, time_error=err
    )


def torch_work(spec, x, reps, driver, steps):
    results = {}
    for mode in ("resident", "graph", "audit", "cpu"):
        s, initial = cpu_ref(spec, x) if mode == "cpu" else (spec, x)
        p = torch.tensor(initial, device=s.backend)

        def run():
            y = ct.solve(s, p, audit=mode == "audit")
            if op == "infer":
                return y
            (g,) = torch.autograd.grad(y[:, -1].sum(), p)
            if op == "step":
                with torch.no_grad():
                    p[:, 3].add_(g[:, 3], alpha=-LR)
            return y.detach(), g

        timings = {}
        for op in ("infer", "grad", "step"):
            p.requires_grad_(op != "infer")
            fn = run
            if mode == "graph":
                run()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    outputs = run()

                def replay():
                    graph.replay()
                    return outputs

                fn = replay
                with torch.no_grad():
                    p.copy_(torch.tensor(initial, device=s.backend))
            wait = torch_wait if p.is_cuda else lambda _: None
            timings[op], out = measure(fn, wait, reps)
            if mode == "resident" and op != "step":
                with driver.trace() as events:
                    for _ in range(5):
                        out = run()
                torch_wait(None)
                timings[op].update(counters(events))
            if op == "grad":
                y, g = out
                timings.update(
                    accuracy(spec, x, y[:, -1].cpu().numpy(), g.cpu().numpy())
                )
                assert torch.isfinite(g).all()
        with torch.no_grad():
            goal = ct.solve(s, p, audit=mode == "audit")[:, -1]
            assert (goal < y[:, -1]).all()
            timings["delta"] = float(
                (p[:, 3] - torch.tensor(initial[:, 3], device=s.backend)).min()
            )
            assert timings["delta"] > 0
        if mode == "resident":
            torch_wait(None)
            before = torch.cuda.memory_allocated()
            with driver.trace() as events:
                for _ in range(steps):
                    out = run()
            torch_wait(None)
            drift = torch.cuda.memory_allocated() - before
            assert drift == 0 and torch.isfinite(out[1]).all()
            assert (ct.solve(s, p.detach())[:, -1] < goal).all()
            timings.update(counters(events), drift=drift, steps=steps)
        results[mode] = timings
    return results


def jax_work(spec, x, reps, driver, scale=False):
    results = {}
    for mode in ("gpu",) if scale else ("gpu", "cpu"):
        s, initial = (spec, x) if mode == "gpu" else cpu_ref(spec, x)
        device = jax.devices(mode)[0]
        p = jax.device_put(initial, device)

        def solve(z):
            return cj.solve(s, z)

        def loss(z):
            return solve(z)[..., -1].sum()

        timings = {}
        for op, f in [
            ("infer", solve),
            ("grad", jax.value_and_grad(loss)),
            ("vmap", jax.vmap(jax.value_and_grad(loss))),
        ]:
            lowered = jax.jit(f).lower(p)
            ir = lowered.as_text().lower()
            callbacks = ir.count("callback")
            assert not callbacks
            if mode == "gpu":
                assert "@chronopath_cuda_v1" in ir
            compiled = lowered.compile()
            if mode == "cpu":
                cj._prepared.cache_clear()
            inputs = []
            for i in range(reps, -1, -1):
                sample = initial.copy()
                if op != "infer":
                    sample[:, 3] += i / 8192
                inputs.append(jax.device_put(sample, device))
            jax.block_until_ready(inputs)
            sequence = iter(inputs)
            timings[op], out = measure(
                lambda: compiled(next(sequence)), jax.block_until_ready, reps
            )
            assert all(a.devices() == {device} for a in jax.tree.leaves(out))
            timings[op].update(callbacks=callbacks, device=repr(device))
            if op == "infer":
                times = np.asarray(out)[:, -1]
                if scale:
                    cpu, host = cpu_ref(spec, x)
                    timings["time_error"] = error(
                        times, cpu.solve(host).require()[:, -1], 1e-4
                    )
                    break
            else:
                values, g = map(np.asarray, out)
                assert np.isfinite(g).all()
                np.testing.assert_allclose(
                    values, times if op == "vmap" else times.sum(), rtol=1e-5
                )
                timings[op].update(accuracy(spec, x, times, g))
            if mode == "gpu":
                with driver.trace() as events:
                    for _ in range(5):
                        out = compiled(p)
                jax.block_until_ready(out)
                timings[op].update(counters(events, require_no_alloc=True))
        results[mode] = timings
    return results


def dense_ratio(case, points, weights, trajectory):
    spec, _, _, v, a = case
    grid = np.asarray(spec.nodes)
    t = np.linspace(0, 1, 65)
    ds = np.diff(grid)[:, None]
    dense = (grid[:-1, None] + ds * t).ravel()
    ratios = []
    for p, w, y in zip(
        points.astype(float), weights.astype(float), trajectory.astype(float)
    ):
        tangent, curvature = kin.bernstein(dense, p, w)
        x = y[: len(grid), None]
        u = np.diff(x, axis=0) / (2 * ds)
        speed2 = (x[:-1] + np.diff(x, axis=0) * t).reshape(-1, 1)
        acc = np.repeat(u, len(t), axis=0)
        ratios.append(
            [
                np.max(abs(tangent) * np.sqrt(speed2) / v),
                np.max(abs(tangent * acc + curvature * speed2) / a),
            ]
        )
    return np.max(ratios, axis=0).tolist()


def curve(framework, d, b, n, driver):
    case = kin.curve_case(d, b, n)
    case = (replace(case[0], mu=0.004), *case[1:])
    assert len(np.unique(case[1], axis=0)) == b
    p, w, layer, solve = curves.setup_curve(case)
    step = curves.training_step(layer, solve)
    if framework == "torch":

        def host(z):
            return z.detach().cpu().numpy()

        def apply(p, w):
            return p, w, step(p, w)

        wait = torch_wait
        times = solve(layer(p, w))[:, -1]
        gp, gw = torch.autograd.grad(times.sum(), (p, w))
        for _ in range(3):
            warm = apply(p.clone(), w.clone())
        placement = dict(device=str(p.device))
    else:
        host = np.asarray
        wait = jax.block_until_ready

        def objective(p, w):
            times = solve(layer(p, w))[:, -1]
            return times.sum(), times

        (_, times), (gp, gw) = jax.jit(
            jax.value_and_grad(objective, (0, 1), has_aux=True)
        )(p, w)
        lowered = step.lower(p, w)
        ir = lowered.as_text().lower()
        assert ir.count("@chronopath_cuda_v1") == 2 and "callback" not in ir
        placement = dict(callbacks=ir.count("callback"), device=repr(p.device))
        apply = lowered.compile()
        for _ in range(3):
            warm = apply(p, w)
    wait(warm)
    initial = host(times)
    gradients = host(gp), host(gw)
    spec, points, weights, v, a = case
    args = [z.astype(float) for z in (points[-1], weights[-1], v, a)]

    def reference():
        return kin.reference(spec, *args)[-1]

    err = error(initial[-1], reference(), 1e-4)
    fd_errors = []
    for param, grad in zip(args[:2], gradients):
        assert np.isfinite(grad).all()
        fd = np.empty_like(param)
        for idx in np.ndindex(param.shape):
            old = param[idx]
            param[idx] = old + 1e-5
            plus = reference()
            param[idx] = old - 1e-5
            fd[idx] = (plus - reference()) / 2e-5
            param[idx] = old
        fd_errors.append(error(grad[-1], fd, 2e-5))
    history = []
    samples = []
    wait((p, w))
    for _ in range(kin.STEPS):
        start = perf_counter()
        p, w, times = apply(p, w)
        wait((p, w, times))
        samples.append(1000 * (perf_counter() - start))
        history.append(times)
    y = (
        solve(layer(p, w))
        if framework == "torch"
        else jax.jit(lambda a, b: solve(layer(a, b)))(p, w)
    )
    trajectory = host(y)
    points, weights = host(p), host(w)
    final = trajectory[:, -1]
    history = np.stack(list(map(host, history)))
    assert (np.diff(np.vstack((history, final)), axis=0) < 0).all()
    np.testing.assert_array_equal(points[:, [0, -1]], case[1][:, [0, -1]])
    assert (weights > 0).all()
    assert np.isfinite(trajectory).all() and (trajectory[:, :n] >= 0).all()
    ratio = dense_ratio(case, points, weights, trajectory)
    assert max(ratio) < 1, ratio
    ref = [
        kin.reference(
            spec, q.astype(float), z.astype(float), v.astype(float), a.astype(float)
        )[-1]
        for q, z in zip(points, weights)
    ]
    final_error = error(final, ref, 1e-4)
    p, w, _, _ = curves.setup_curve(case)
    wait((p, w))
    with driver.trace() as events:
        for _ in range(kin.STEPS):
            p, w, times = apply(p, w)
    wait((p, w, times))
    np.testing.assert_allclose(host(p), points, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(host(w), weights, rtol=1e-5, atol=1e-6)
    t0, tf = float(initial.mean(dtype=float)), float(final.mean(dtype=float))
    return dict(
        mu=spec.mu,
        rate=kin.RATE,
        steps=kin.STEPS,
        t0=t0,
        final=tf,
        reduction=100 * (1 - tf / t0),
        ms=median(samples),
        samples=samples,
        fd=max(fd_errors),
        time_error=max(err, final_error),
        ratio=ratio,
        **placement,
        **counters(events),
    )


def stress(framework, d):
    case = kin.curve_case(d, 32, 32)
    p, w, layer, solve = curves.setup_curve(case)
    step = curves.training_step(layer, solve)
    history = []
    for _ in range(kin.STEPS):
        if framework == "torch":
            times = step(p, w)
        else:
            p, w, times = step(p, w)
        history.append(times)
    if framework == "torch":
        history.append(solve(layer(p, w))[:, -1].detach())
        data = torch.stack(history).cpu().numpy()
    else:
        history.append(jax.jit(lambda p, w: solve(layer(p, w))[:, -1])(p, w))
        data = np.asarray(jax.numpy.stack(history))
    bad = ~np.isfinite(data)
    emit(
        "stress",
        framework=framework,
        d=d,
        b=32,
        n=32,
        mu=case[0].mu,
        first_bad={
            str(i): int(bad[:, i].argmax()) for i in np.flatnonzero(bad.any(axis=0))
        },
    )


def worker(framework, quick):
    global torch, ct, jax, cj, kin, curves
    sys.path.insert(0, str(SCRIPT.parents[1] / "bindings/tests"))
    import chronopath as cp
    import test_kinematics as kin

    if framework == "torch":
        import torch
        import chronopath.torch as ct
        import test_rtgeomdl_cuda_torch as curves

        torch.cuda.set_stream(torch.cuda.Stream())
        version, gpu = torch.__version__, torch.cuda.get_device_name()
        lib = "cu13/lib/libcupti.so.13"
    else:
        import jax
        import chronopath.jax as cj
        import test_rtgeomdl_cuda_jax as curves

        jax.config.update("jax_enable_x64", True)
        jax.config.update("jax_default_matmul_precision", "highest")
        version, gpu = jax.__version__, jax.devices("gpu")[0].device_kind
        lib = "cuda_cupti/lib/libcupti.so.12"
    import rtgeomdl

    other = "torch" if framework == "jax" else "jax"
    assert other not in sys.modules and cp.has_cuda()
    driver = Driver(lib)
    reps = 2 if quick else 5
    emit(
        "environment",
        framework=framework,
        version=version,
        gpu=gpu,
        nvrtc=Path(os.environ["CHRONOPATH_NVRTC_PATH"]).name,
        rtgeomdl=rtgeomdl.__version__,
        python=platform.python_version(),
        platform=platform.platform(),
        numpy=np.__version__,
        native=hashlib.sha256(Path(cp._native.__file__).read_bytes()).hexdigest(),
        script=hashlib.sha256(SCRIPT.read_bytes()).hexdigest(),
        reps=reps,
        quick=quick,
    )
    shapes = WORK[:1] if quick else SCALING + [(15, 32), (17, 32), (512, 32)]
    for n, b in shapes:
        spec, x = problem(n, b)
        result = (
            scaling(spec, x, reps)
            if framework == "torch"
            else jax_work(spec, x, reps, driver, True)["gpu"]
        )
        emit("scale", framework=framework, n=n, b=b, **result)
    if not quick and framework == "torch":
        emit("wide", n=16, b=32, k=21, **scaling(*wide_problem(), reps))
    for n, b in WORK[:1] if quick else WORK:
        spec, x = problem(n, b)
        if framework == "torch":
            data = torch_work(spec, x, reps, driver, 5 if quick else 200)
        else:
            data = jax_work(spec, x, reps, driver)
        emit("workflow", framework=framework, n=n, b=b, **data)
    if not quick:
        for d in (3, 6):
            stress(framework, d)
    for d, b, n in CURVES[:1] if quick else CURVES:
        emit(
            "curve",
            framework=framework,
            d=d,
            b=b,
            n=n,
            **curve(framework, d, b, n, driver),
        )
    driver.close()
    assert other not in sys.modules


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--worker", choices=["torch", "jax"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.quick)
        return
    for framework, directory, major in [
        ("torch", "cu13", 13),
        ("jax", "cuda_nvrtc", 12),
    ]:
        env = dict(
            os.environ,
            XLA_PYTHON_CLIENT_PREALLOCATE="false",
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            PYTHONDONTWRITEBYTECODE="1",
            CHRONOPATH_NVRTC_PATH=str(
                Path(sysconfig.get_path("purelib"))
                / "nvidia"
                / directory
                / "lib"
                / f"libnvrtc.so.{major}"
            ),
        )
        subprocess.run(
            [sys.executable, SCRIPT, "--worker", framework, *sys.argv[1:]],
            env=env,
            check=True,
        )


if __name__ == "__main__":
    main()
