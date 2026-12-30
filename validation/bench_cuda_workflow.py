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


DTYPE = np.dtype("float32")


def emit(kind, **data):
    print(
        json.dumps(
            dict(kind=kind, dtype=data.pop("dtype", DTYPE.name), **data),
            sort_keys=True,
            allow_nan=False,
        ),
        flush=True,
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
        base = Path(sysconfig.get_path("purelib")) / "nvidia"
        path = base / library
        if not path.exists():
            path = next(base.rglob(Path(library).name), Path(library).name)
        self.lib = C.CDLL(str(path))
        self.handle = C.c_void_p()
        self.events = Counter()

        @C.CFUNCTYPE(None, C.c_void_p, C.c_int, C.c_uint, C.POINTER(Info))
        def record(_, domain, index, info):
            if info.contents.site == 0:
                name = info.contents.name.decode()
                self.events[name] += 1
                if "HostFunc" in name or "Callback" in name:
                    self.trailing_callbacks += 1
                elif "LaunchKernel" in name or "GraphLaunch" in name:
                    self.trailing_callbacks = 0

        self.record = record
        self.check(self.lib.cuptiSubscribe(C.byref(self.handle), record, None))

    @staticmethod
    def check(rc):
        if rc:
            raise RuntimeError(f"CUPTI error {rc}")

    @contextmanager
    def trace(self):
        self.events.clear()
        self.trailing_callbacks = 0
        self.check(self.lib.cuptiEnableDomain(1, self.handle, 1))
        try:
            yield self.events
        finally:
            self.check(self.lib.cuptiEnableDomain(0, self.handle, 1))

    def close(self):
        self.check(self.lib.cuptiUnsubscribe(self.handle))


class NoTrace:
    @contextmanager
    def trace(self):
        yield None

    def close(self):
        pass


def counters(events, *, require_no_alloc=False):
    if events is None:
        return dict(trace="disabled")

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
    return spec, x.astype(DTYPE)


def wide_problem():
    spec, p, w, v, a = kin.curve_case(7, 32, 17)
    jets = [
        kin.bernstein(spec.nodes, q.astype(float), z.astype(float))
        for q, z in zip(p, w)
    ]
    t, c = np.stack(jets, axis=1).astype("f")
    x = kin.joint_parameters(t, c, v, a, xp=np)
    assert len(np.unique(x, axis=0)) == len(x)
    return spec, x.astype(DTYPE)


def cpu_ref(spec, x):
    return replace(spec, backend="cpu", tolerance=1e-11), x.astype(float)


def error(actual, expected, atol):
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError("nonfinite solution")
    if DTYPE == np.dtype("float64"):
        atol = 1e-7 if atol < 1e-4 else 1e-8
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

    layout, k = _cuda._layout(spec, p.device, p.dtype)
    b, n, m = len(p), len(spec.nodes), len(spec.rows)
    dims = b, n, m, 0, _cuda.cuda_row_settings(spec, k)
    state = p.new_empty((b, _cuda.cuda_stride(spec, p.dtype == torch.float64)))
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
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
            with driver.trace() as events:
                for _ in range(steps):
                    out = run()
            torch_wait(None)
            drift = torch.cuda.memory_allocated() - before
            assert drift == 0 and torch.isfinite(out[1]).all()
            assert (ct.solve(s, p.detach())[:, -1] < goal).all()
            timings.update(
                counters(events),
                drift=drift,
                steps=steps,
                memory_allocated=before,
                max_memory_allocated=torch.cuda.max_memory_allocated(),
            )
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
        if mode == "gpu" and not scale:

            def update(z):
                return z.at[:, 3].add(-LR * jax.grad(loss)(z)[:, 3])

            lowered = jax.jit(update, donate_argnums=(0,)).lower(p)
            assert "callback" not in lowered.as_text().lower()
            step = lowered.compile()
            for _ in range(5):
                p = step(p)
            p.block_until_ready()
            before = device.memory_stats()["bytes_in_use"]
            for _ in range(200):
                p = step(p)
            p.block_until_ready()
            drift = device.memory_stats()["bytes_in_use"] - before
            assert drift == 0 and (np.asarray(p)[:, 3] > initial[:, 3]).all()
            timings.update(bytes_in_use=before, drift=drift, steps=200)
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


def typed_curve(d, b, n):
    spec, *values = kin.curve_case(d, b, n)
    return spec, *(v.astype(DTYPE) for v in values)


def curve(framework, d, b, n, driver):
    case = typed_curve(d, b, n)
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
    case = typed_curve(d, 32, 32)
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


def smooth_graph_nodes(graph):
    driver = C.CDLL("libcuda.so.1")
    raw = C.c_void_p(graph.raw_cuda_graph())
    size = C.c_size_t()
    Driver.check(driver.cuGraphGetNodes(raw, None, C.byref(size)))
    nodes = (C.c_void_p * size.value)()
    Driver.check(driver.cuGraphGetNodes(raw, nodes, C.byref(size)))
    kinds = Counter()
    for node in nodes:
        kind = C.c_int()
        Driver.check(driver.cuGraphNodeGetType(C.c_void_p(node), C.byref(kind)))
        kinds[kind.value] += 1
    if not kinds[0] or set(kinds) - {0, 2, 5}:
        raise RuntimeError(f"Unexpected graph nodes {kinds}")
    return dict(kinds)


def smooth_work(framework, driver):
    from chronopath import resident

    data = np.array([[.1, .8, 0., np.inf], [0., 0., .2, .2], [-1., .4, 0., .3]])
    grid = (0., .27, .63, 1.)

    def solve(q):
        a = xp.broadcast_to(xp.ones_like(q[:, :1, None]), (len(q), len(grid), 1))
        return resident.retime(
            grid, linear=(a, 0., 0., -1., 1.), velocity=(a, -2., 2.),
            start=(q[:, 0], q[:, 1]), end=(q[:, 2], q[:, 3]),
            mu=.01, backend="cuda",
        ).profile

    def report(op, events, **extra):
        emit("smooth_v2", framework=framework, operation=op,
             **counters(events, require_no_alloc=True), **extra)

    if framework == "torch":
        xp = torch
        ad = torch.autograd.forward_ad
        q = torch.tensor(data, device="cuda", requires_grad=True)
        v = torch.ones_like(q)
        w = torch.ones_like(solve(q))

        def run():
            y = solve(q)
            g, = torch.autograd.grad(y, q, w)
            with ad.dual_level():
                j = ad.unpack_dual(solve(ad.make_dual(q, v))).tangent
            return y, g, j

        run()
        pool = torch.cuda.graph_pool_handle()
        warm = torch.cuda.CUDAGraph()
        with torch.cuda.graph(warm, pool=pool, stream=torch.cuda.current_stream()):
            run()
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph, pool=pool, stream=torch.cuda.current_stream()):
            with driver.trace() as events:
                outputs = run()
        report("capture", events, nodes=smooth_graph_nodes(graph))
        graph.instantiate()
        q.detach().copy_(torch.tensor(np.roll(data, 1, axis=0), device="cuda"))
        with driver.trace() as events:
            graph.replay()
        report("replay", events)
        for actual, expected in zip(outputs, run()):
            torch.testing.assert_close(actual, expected, equal_nan=True)
        assert outputs[0][0].isnan().all() and outputs[0][1:].isfinite().all()
    else:
        import jax.numpy as xp

        q = jax.device_put(data)
        funcs = {
            "jit": solve,
            "jvp": lambda p: jax.jvp(solve, (p,), (xp.ones_like(p),))[1],
            "vjp": jax.grad(lambda p: solve(p).sum()),
        }
        for op, fn in funcs.items():
            compiled = jax.jit(fn)
            compiled(q).block_until_ready()
            compiled(q).block_until_ready()
            with driver.trace() as events:
                output = compiled(q)
            report(op, events)
            value = np.asarray(output)
            assert np.isfinite(value[:-1]).all()
            if op == "jit":
                assert np.isnan(value[-1]).all()
            else:
                assert not value[-1].any()


def worker(framework, quick, trace):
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
    driver = Driver(lib) if trace else NoTrace()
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
    if DTYPE == np.dtype('float64'):
        smooth_work(framework, driver)
    if framework == "torch":
        micro(reps)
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


def micro(reps):
    import test_cone as cone
    import test_costs as costs
    import test_duration as duration
    import test_rnea_graph as dynamics

    for device in ("cpu", "cuda"):
        backend = device if device == "cpu" else "cuda" + str(DTYPE.itemsize * 8)
        precision = DTYPE.name if device == "cuda" else "float64"
        nodes, rows = duration.straight(128)
        timing, result = measure(
            lambda: duration.solve_duration(nodes, rows, 3.0, backend=backend),
            lambda _: None,
            reps,
        )
        assert result.status == "Ok" and abs(result.seconds - 3) < 1e-5
        emit(
            "duration",
            backend=backend,
            dtype=precision,
            seconds=result.seconds,
            escalated=result.escalated,
            **timing,
        )
        args = cone.problem(cone.PARAMS)
        timing, result = measure(
            lambda: cone.solve_cone_barrier(
                cone.NODES, *args, mu=0.01, backend=backend
            ),
            lambda _: None,
            reps,
        )
        assert result.status == "Converged" and result.min_cone_margin > 0
        emit("cone", backend=backend, dtype=precision, seconds=result.seconds, **timing)
        spec = replace(costs.SPEC, backend=device, tolerance=1e-9)
        p = costs.P.astype(DTYPE if device == "cuda" else float)
        timing, y = measure(lambda: spec.solve(p).require(), lambda _: None, reps)
        emit(
            "quadratic",
            backend=backend,
            dtype=precision,
            seconds=float(y[-1]),
            **timing,
        )
        robot = dynamics.model("planar2")
        nodes = tuple(np.linspace(0, 1, 9))

        def cast(value):
            return torch.tensor(value, device=device, dtype=getattr(torch, DTYPE.name))

        fn = dynamics.objective(
            robot, nodes, cast(nodes), cast(np.repeat([0.0, 1.0], 4)), device, torch
        )
        values = list(map(cast, dynamics.inputs(robot)))
        timing, y = measure(
            lambda: fn(*values),
            torch_wait if device == "cuda" else lambda _: None,
            reps,
        )
        assert torch.isfinite(y).all() and (y > 0).all()
        emit("rnea", backend=backend, objective=float(y), **timing)


def cpu_comparison(quick):
    from importlib.metadata import version
    import chronopath as cp
    import chronopath.toppra as local
    import toppra as official
    from chronopath.duration import solve_duration

    if getattr(official, "__chronopath_compat__", False):
        raise RuntimeError("install official toppra in the benchmark environment")
    emit("environment", platform=platform.platform(), python=sys.version,
         packages={p: version(p) for p in ("numpy", "scipy", "toppra", "chronopath")},
         native=hashlib.sha256(Path(cp._native.__file__).read_bytes()).hexdigest())
    knots = np.linspace(0, 1, 5)
    base = np.stack((knots + .125*knots**2, .5*knots + .25*knots**2), axis=1)
    for d, n, batch in [(2, 16, 1), (2, 16, 32), (2, 16, 256), (7, 64, 1)]:
        grid = np.linspace(0, 1, n+1)
        velocity = np.resize([1., 1.2], d)
        values = base[:, np.arange(d) % 2]
        if d == 7:
            values = values * (1 - .05*np.arange(d))

        def inputs(ta):
            paths = [ta.SplineInterpolator(knots, values*(1+i/1024)) for i in range(batch)]
            limits = [ta.constraint.JointVelocityConstraint(velocity),
                      ta.constraint.JointAccelerationConstraint(2*velocity, 1)]
            return paths, limits

        paths, limits = inputs(local)
        references, constraints = inputs(official)

        def seidel():
            return [official.algorithm.TOPPRA(
                constraints, path, gridpoints=grid, solver_wrapper="seidel",
                parametrizer="ParametrizeConstAccel").compute_trajectory(0, 0)
                    for path in references]

        def solve():
            return cp.retime(paths, limits, gridpoints=grid)

        repeats = 1 if quick else (11 if batch == 1 else 3)
        stats = {}
        for name, fn in (("chronopath", solve), ("seidel", seidel)):
            fn()
            samples = []
            for _ in range(repeats):
                t = perf_counter()
                fn()
                samples.append((perf_counter()-t)*1e6)
            stats[name] = dict(median_us=median(samples), p95_us=np.percentile(samples, 95),
                               max_us=max(samples))
        errors, residuals, failures = [], [], Counter()
        for path, result, ref in zip(paths, solve(), seidel()):
            if result.profile is None or ref is None:
                failures["seidel" if ref is None else result.status.value] += 1
                continue
            p = result.profile
            errors.append(abs(float(p.T) - float(ref.duration)))
            tangent, curvature = path(grid, 1), path(grid, 2)
            residuals.append(np.max(np.abs(tangent*p.sd[:, None])-velocity))
            for side in (slice(None, -1), slice(1, None)):
                acc = tangent[side]*p.u[:, None] + curvature[side]*p.x[side, None]
                residuals.append(np.max(np.abs(acc)-2*velocity))
        emit("cpu", d=d, n=n, b=batch, repeats=repeats, failures=failures,
             max_seconds_error=max(errors, default=None), max_residual=max([0., *residuals]),
             **stats)
    nodes = np.array([0., .12, .5, .78, 1.])
    rows = [[(1., 0., -1., 1.), (0., 1., 0., 1.)] for _ in nodes[:-1]] + [[]]
    rows[2].append((0., 1., 0., 0.))
    zero = (0., 0.)
    reverse = [stage[::-1] for stage in rows]
    results = cp._native.reachability(nodes, [(rows, zero, zero), (rows, (2., 2.), zero),
                                              (reverse, zero, zero)])
    assert results[0]["x"] == results[2]["x"] and results[0]["x"][2] == 0
    assert results[1]["status"] == "Infeasible"
    target = 1.5 * results[0]["seconds"]
    duration = solve_duration(nodes, rows, target)
    assert duration.status == "Ok" and abs(duration.seconds-target) < 1e-12
    eps = 1e-5
    fd = (solve_duration(nodes, rows, target+eps).x -
          solve_duration(nodes, rows, target-eps).x)/(2*eps)
    np.testing.assert_allclose(duration.dx_dt, fd, atol=1e-9, rtol=0)
    emit("irregular_stop", seconds=duration.seconds, max_dx_error=max(abs(duration.dx_dt-fd)))


def comparison(official, quick, exact):
    if official:
        import toppra as ta

        assert not getattr(ta, "__chronopath_compat__", False)
    else:
        import chronopath as cp
        import chronopath.toppra as ta

    knots = np.linspace(0, 1, 5)
    grid = np.linspace(0, 1, 17)
    constraints = [
        ta.constraint.JointVelocityConstraint([1.0, 1.2]),
        ta.constraint.JointAccelerationConstraint([2.0, 2.4], 1),
    ]
    for b in [1] if quick else [1, 32, 256]:
        paths = [
            ta.SplineInterpolator(
                knots,
                np.stack(
                    (knots + 0.125 * knots**2, 0.5 * knots + 0.25 * knots**2), axis=1
                )
                * (1 + i / 1024),
            )
            for i in range(b)
        ]
        modes = (
            ["seidel"]
            if official
            else (["cpu", "cuda64", "barrier"] if exact else ["barrier"])
        )
        for mode in modes:

            def solve():
                if official:
                    return [
                        ta.algorithm.TOPPRA(
                            constraints,
                            path,
                            gridpoints=grid,
                            solver_wrapper="seidel",
                            parametrizer="ParametrizeConstAccel",
                        ).compute_trajectory(0, 0)
                        for path in paths
                    ]
                if mode == "barrier":
                    return [
                        cp.retime(
                            path,
                            constraints,
                            gridpoints=grid,
                            mu=0.004,
                            backend="cuda" + str(DTYPE.itemsize * 8),
                        ).trajectory
                        for path in paths
                    ]
                return [
                    r.trajectory
                    for r in cp.retime(
                        paths, constraints, gridpoints=grid, backend=mode
                    )
                ]

            timing, trajectories = measure(solve, lambda _: None, 1 if quick else 3)
            durations = [float(t.duration) for t in trajectories]
            assert np.isfinite(durations).all() and min(durations) > 0
            emit(
                "comparison",
                b=b,
                dtype=DTYPE.name if mode == "barrier" else "float64",
                mode=mode,
                durations=durations,
                **timing,
            )


def serial7_case(b, n, reps, driver):
    import torch
    import chronopath.torch as ct
    from chronopath import dynamics, rnea
    from chronopath.nurbs import DynamicNurbsPath
    from chronopath.robot import RobotModel, example_urdf

    robot = RobotModel.from_urdf_string(example_urdf("serial7"))
    nodes = tuple(np.linspace(0, 1, n + 1))

    def tensor(value):
        return torch.as_tensor(value, device="cuda", dtype=torch.float64)

    grid = tensor(nodes)
    knots = tensor(np.repeat([0.0, 1.0], 4))
    base = np.outer([0.0, 0.17, 0.43, 0.6], np.linspace(0.7, 1.2, 7))
    controls = tensor(np.linspace(0.9, 1.1, b)[:, None, None] * base).requires_grad_()
    weights = tensor(np.tile([1.0, 1.1, 0.9, 1.0], (b, 1))).requires_grad_()

    def pack():
        jets = DynamicNurbsPath(knots, 3, controls, weights).jets(grid, 2)
        torque = rnea.torque_rows(robot, *jets, -40.0, 40.0)
        return dynamics.tensor_problem(nodes, torque, backend="cuda", mu=0.004)

    spec, params = pack()
    params = params.detach().requires_grad_()

    def step(resident):
        problem, p = (spec, params) if resident else pack()
        y, ok = ct.solve_with_status(problem, p)
        loss = torch.where(ok, y[:, -1], 0.0).sum()
        grad = torch.autograd.grad(loss, (p,) if resident else (controls, weights))
        return loss, ok, grad

    for _ in range(3):
        step(False)
        step(True)
    torch.cuda.synchronize()
    with driver.trace() as events:
        step(True)
    trace = counters(events)
    if events is not None and any("HostFunc" in k or "Callback" in k for k in events):
        raise RuntimeError(events)
    torch.cuda.synchronize()
    samples = {"resident": [], "workflow": []}
    peaks = dict.fromkeys(samples, 0)
    failures = dict.fromkeys(samples, 0)
    for i in range(reps):
        for name in list(samples) if i % 2 == 0 else list(reversed(samples)):
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            loss, ok, grad = step(name == "resident")
            torch.cuda.synchronize()
            samples[name].append(1000 * (perf_counter() - start))
            peaks[name] = max(peaks[name], torch.cuda.max_memory_allocated())
            failures[name] += int((~ok).sum())
            if not all(t.isfinite().all() for t in (loss, *grad)):
                raise RuntimeError("nonfinite loss or derivative")
            del loss, ok, grad
    emit(
        "serial7",
        dtype="float64",
        b=b,
        n=n,
        reps=reps,
        trace=trace,
        peak_bytes=peaks,
        failures=failures,
        samples_ms=samples,
        p50_p95_ms={k: np.percentile(v, [50, 95]).tolist() for k, v in samples.items()},
    )


def callback_counts(events, trailing):
    total = sum(v for k, v in events.items() if "HostFunc" in k or "Callback" in k)
    if not any("LaunchKernel" in k or "GraphLaunch" in k for k in events):
        raise RuntimeError(f"No kernel or graph launch in trace: {events}")
    return total - trailing, trailing


def training(framework, b, n, dtype):
    """Measure one case per process so the JAX peak belongs to this case."""
    from chronopath import resident, rnea
    from chronopath.nurbs import DynamicNurbsPath
    from chronopath.robot import RobotModel, example_urdf

    is_torch = framework == "torch"
    if is_torch:
        import torch as xp

        xp.cuda.set_stream(xp.cuda.Stream())
        gpu = xp.cuda.get_device_name()
        library = "cu13/lib/libcupti.so.13"
    else:
        import jax
        import jax.numpy as xp

        jax.config.update("jax_enable_x64", True)
        jax.config.update("jax_default_matmul_precision", "highest")
        device = jax.devices("gpu")[0]
        gpu = device.device_kind
        library = "cuda_cupti/lib/libcupti.so.12"

    def array(x):
        if is_torch:
            return xp.as_tensor(x, device="cuda", dtype=getattr(xp, dtype))
        return jax.device_put(np.array(x, dtype), device)

    robot = RobotModel.from_urdf_string(example_urdf("serial7"))
    nodes = tuple(i / n for i in range(n + 1))
    grid = array(nodes)
    knots = array(np.repeat([0.0, 1.0], 4))
    base = np.outer([0.0, 0.17, 0.43, 0.6], np.linspace(0.7, 1.2, 7))
    initial = array(np.linspace(0.9, 1.1, b)[:, None, None] * base)
    fractions = array([0.193, 0.413, 0.729])

    def objective(controls):
        path = DynamicNurbsPath(knots, 3, controls)
        q, v, a = path.jets(grid, 2)
        torque = rnea.torque_coefficients(robot, q, v, a)
        result = resident.retime(
            nodes,
            velocity=(v, -2.0, 2.0),
            linear=(*torque, -40.0, 40.0),
            backend="cuda",
            mu=0.004,
        )
        sample = result.evaluate(path, grid, result.duration[..., None] * fractions)
        valid = result.feasible & sample.valid.all(-1)
        tracking = (sample.q**2 + 0.01 * sample.q_dot**2).mean((-2, -1))
        return xp.where(valid, result.duration + tracking, 0.0).sum(), valid

    def step(x):
        if is_torch:
            x = x.detach().requires_grad_()
            loss, valid = objective(x)
            (grad,) = xp.autograd.grad(loss, x)
            loss, x = loss.detach(), x.detach()
        else:
            (loss, valid), grad = jax.value_and_grad(objective, has_aux=True)(x)
        bad = (~xp.isfinite(grad) | ((~valid[:, None, None]) & (grad != 0))).any()
        return x - 0.0001 * grad, (loss, (~valid).sum(), bad)

    if is_torch:
        update = step

        def wait(out):
            xp.cuda.synchronize()
    else:
        lowered = jax.jit(step).lower(initial)
        ir = lowered.as_text().lower()
        assert ir.count("@chronopath_cuda_v1") == 2 and "callback" not in ir
        update = lowered.compile()
        wait = jax.block_until_ready

    def train(x):
        history = []
        for _ in range(20):
            x, stats = update(x)
            history.append(stats)
        return x, tuple(xp.stack(values) for values in zip(*history))

    if not is_torch:
        loop = jax.jit(lambda x: jax.lax.scan(lambda y, _: step(y), x, None, length=20))
        lowered = loop.lower(initial)
        ir = lowered.as_text().lower()
        assert ir.count("@chronopath_cuda_v1") == 2 and "callback" not in ir
        train = lowered.compile()

    driver = Driver(library)
    control_trailing = 0
    try:
        if not is_torch:
            control = jax.jit(lambda x: x + 1)
            wait(control(initial))
            with driver.trace() as events:
                result = control(initial)
            wait(result)
            counters(events)
            interleaved, control_trailing = callback_counts(
                events, driver.trailing_callbacks
            )
            if interleaved or control_trailing > 1:
                raise RuntimeError(f"Unexpected callbacks in plain JIT control: {events}")
        wait(train(initial))
        timing, _ = measure(lambda: update(initial), wait, 20)
        if is_torch:
            xp.cuda.reset_peak_memory_stats()
        with driver.trace() as events:
            final, history = train(initial)
        wait((final, history))
        trace = counters(events)
    finally:
        driver.close()
    peak = (
        xp.cuda.max_memory_allocated()
        if is_torch
        else device.memory_stats()["peak_bytes_in_use"]
    )
    interleaved, trailing = callback_counts(events, driver.trailing_callbacks)
    trace.update(
        callbacks=interleaved + trailing,
        trailing_callbacks=trailing,
        ir_callbacks=0 if is_torch else ir.count("callback"),
        interleaved_driver_callbacks=interleaved,
        trailing_driver_callbacks=trailing,
        control_trailing_callbacks=control_trailing,
    )
    losses, failures, bad = history
    _, (last, final_failures, final_bad) = update(final)
    assert not int(final_failures) and not bool(final_bad)
    assert not bool(bad.any()) and not int(failures.sum())
    assert bool((initial != final).any()) and float(last) < float(losses[0])
    assert ("jax" if is_torch else "torch") not in sys.modules
    emit(
        "training",
        framework=framework,
        dtype=dtype,
        gpu=gpu,
        b=b,
        n=n,
        steps=len(losses),
        mu=0.004,
        peak_bytes=peak,
        failures=int(failures.sum()),
        bad_grad_steps=int(bad.sum()),
        initial=float(losses[0]),
        final=float(last),
        p50_ms=float(np.percentile(timing["samples"], 50)),
        p95_ms=float(np.percentile(timing["samples"], 95)),
        **trace,
    )
    if trace["ir_callbacks"] or interleaved or trailing > control_trailing:
        raise RuntimeError(f"CUDA host functions in training trace: {events}")


def main():
    global DTYPE
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--barrier-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--training", choices=["torch", "jax"])
    parser.add_argument("--batch", type=int, choices=[1, 64], default=1)
    parser.add_argument("--intervals", type=int, choices=[16, 64], default=16)
    parser.add_argument("--serial7", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--no-cupti", action="store_true")
    parser.add_argument("--dtypes", default="float32,float64")
    for framework in ("torch", "jax", "toppra"):
        parser.add_argument(f"--{framework}-python", default=sys.executable)
    parser.add_argument(
        "--worker",
        choices=["torch", "jax", "toppra", "comparison"],
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args()
    if args.cpu_only:
        DTYPE = np.dtype("float64")
        return cpu_comparison(args.quick)
    if args.serial7:
        driver = NoTrace() if args.no_cupti else Driver("cu13/lib/libcupti.so.13")
        try:
            for n in (64, 128):
                for b in (64, 128, 256):
                    serial7_case(b, n, 2 if args.quick else 20, driver)
        finally:
            driver.close()
        return
    dtypes = args.dtypes.split(",")
    if not set(dtypes) <= {"float32", "float64"}:
        parser.error("expected float32,float64")
    if args.training:
        if len(dtypes) > 1:
            for dtype in dtypes:
                subprocess.run(
                    [sys.executable, SCRIPT, *sys.argv[1:], "--dtypes", dtype],
                    check=True,
                )
        else:
            training(args.training, args.batch, args.intervals, dtypes[0])
        return
    if args.worker:
        DTYPE = np.dtype(dtypes[0])
        if args.worker == "toppra":
            comparison(True, args.quick, True)
            return
        major = 12 if args.worker == "jax" else 13
        base = Path(sysconfig.get_path("purelib")) / "nvidia"
        (library,) = base.glob(f"*/lib/libnvrtc.so.{major}")
        os.environ["CHRONOPATH_NVRTC_PATH"] = str(library)
        if args.worker == "comparison":
            comparison(False, args.quick, not args.barrier_only)
        else:
            worker(args.worker, args.quick, not args.no_cupti)
        return
    env = dict(
        os.environ,
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    for framework in ("toppra", "comparison", "torch", "jax"):
        python = (
            args.torch_python
            if framework == "comparison"
            else getattr(args, framework + "_python")
        )
        for dtype in ["float64"] if framework == "toppra" else dtypes:
            flags = (
                ["--barrier-only"]
                if framework == "comparison" and dtype != dtypes[0]
                else []
            )
            subprocess.run(
                [
                    python,
                    "-I",
                    SCRIPT,
                    *sys.argv[1:],
                    *flags,
                    "--worker",
                    framework,
                    "--dtypes",
                    dtype,
                ],
                env=env,
                check=True,
            )


if __name__ == "__main__":
    main()
