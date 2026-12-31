"""Run with two unpacked wheel roots and their respective source trees on sm_89."""

import argparse
import ctypes as C
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

FLAGS = [
    "--gpu-architecture=sm_89",
    "--std=c++17",
    "--fmad=false",
    "--ftz=false",
    "--prec-div=true",
    "--prec-sqrt=true",
]
SMALL = [(17, 16), (17, 512), (33, 32), (33, 512)]
DENSE = [(33, 2151), (33, 2500), (33, 4096), (65, 4295)]
TOLERANCE = 5.0


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check(code):
    if code:
        raise RuntimeError(f"CUDA or NVRTC error {code}")


def binary(rtc, source, name, flags):
    program = C.c_void_p()
    check(
        rtc.nvrtcCreateProgram(C.byref(program), source, name.encode(), 0, None, None)
    )
    try:
        opts = (C.c_char_p * len(flags))(*(s.encode() for s in flags))
        status = rtc.nvrtcCompileProgram(program, len(flags), opts)
        size = C.c_size_t()
        check(rtc.nvrtcGetProgramLogSize(program, C.byref(size)))
        log = C.create_string_buffer(size.value)
        check(rtc.nvrtcGetProgramLog(program, log))
        if status:
            raise RuntimeError(log.value.decode())
        check(rtc.nvrtcGetCUBINSize(program, C.byref(size)))
        cubin = C.create_string_buffer(size.value)
        check(rtc.nvrtcGetCUBIN(program, cubin))
        check(rtc.nvrtcGetPTXSize(program, C.byref(size)))
        ptx = C.create_string_buffer(size.value)
        check(rtc.nvrtcGetPTX(program, ptx))
        return cubin.raw, ptx.value
    finally:
        check(rtc.nvrtcDestroyProgram(C.byref(program)))


def machine_code(cubin):
    assert cubin[:6] == b"\x7fELF\x02\x01"
    (table,) = struct.unpack_from("<Q", cubin, 40)
    stride, count = struct.unpack_from("<HH", cubin, 58)
    sections = []
    for i in range(count):
        flags, _, start, size = struct.unpack_from(
            "<QQQQ", cubin, table + stride * i + 8
        )
        if flags & 4 and size:
            sections.append(sha(cubin[start : start + size]))
    assert sections
    return sections


def resources(root):
    driver = C.CDLL("libcuda.so.1")
    rtc = C.CDLL(os.environ["CHRONOPATH_NVRTC_PATH"])
    major, minor, version = C.c_int(), C.c_int(), C.c_int()
    check(rtc.nvrtcVersion(C.byref(major), C.byref(minor)))
    check(driver.cuDriverGetVersion(C.byref(version)))
    path = root / "src/cuda"
    bridge = (path / "bridge.c").read_text()
    common = (path / "cost.cuh").read_bytes()
    extra = (
        (path / "native.rs")
        .read_text()
        .split("const FP32_SOURCE:", 1)[1]
        .split('r#"', 1)[1]
        .split('"#', 1)[0]
    )
    result = {
        "driver": version.value,
        "nvrtc": [major.value, minor.value],
        "flags": FLAGS,
        "bridge": sha(bridge.encode()),
    }
    for name in ("solver.cu", "solver_f64.cu"):
        source = (
            common
            + (path / name).read_bytes()
            + (extra.encode() if name == "solver.cu" else b"")
        )
        cubin, ptx = binary(rtc, source, name, FLAGS)
        with tempfile.TemporaryDirectory() as temp:
            src = Path(temp) / "kernel.ptx"
            out = src.with_suffix(".cubin")
            src.write_bytes(ptx)
            result["ptxas"] = subprocess.check_output(
                ["ptxas", "--version"], text=True
            ).splitlines()[-2]
            log = subprocess.run(
                ["ptxas", "-arch=sm_89", "--fmad=false", "-v", src, "-o", out],
                capture_output=True,
                text=True,
                check=True,
            ).stderr
            assert machine_code(cubin) == machine_code(out.read_bytes()), log
        module = C.c_void_p()
        check(driver.cuModuleLoadData(C.byref(module), cubin))
        kernels = {}
        try:
            entries = re.split(r"Compiling entry function '([^']+)'", log)
            for symbol, body in zip(entries[1::2], entries[2::2]):
                spill = re.search(
                    r"(\d+) bytes spill stores, (\d+) bytes spill loads", body
                )
                if not spill:
                    raise RuntimeError(body)
                fn = C.c_void_p()
                check(driver.cuModuleGetFunction(C.byref(fn), module, symbol.encode()))
                attr = C.c_int()
                record = {"spill_store": int(spill[1]), "spill_load": int(spill[2])}
                for key, index in (("regs", 4), ("shared", 1), ("local", 3)):
                    check(driver.cuFuncGetAttribute(C.byref(attr), index, fn))
                    record[key] = attr.value
                for block in (32, 128):
                    check(
                        driver.cuOccupancyMaxActiveBlocksPerMultiprocessor(
                            C.byref(attr), fn, block, 0
                        )
                    )
                    record[f"active_blocks_{block}"] = attr.value
                kernels[symbol] = record
        finally:
            check(driver.cuModuleUnload(module))
        assert len(kernels) == (10 if name == "solver.cu" else 9), log
        result[name] = {
            "source": sha(source),
            "code": machine_code(cubin),
            "kernels": kernels,
        }
    return result


def stats(values):
    return dict(
        zip(
            ("median", "p95", "max", "min"),
            np.percentile(values, [50, 95, 100, 0]).tolist(),
        )
    )


def validate(spec, inputs, x, fixtures):
    import chronopath as cp
    import torch
    from torch.autograd import forward_ad as ad

    cpu = replace(spec, backend="cpu")
    ref = cpu.prepare(inputs)
    target = ref.result.require()
    host = spec.solve(inputs)
    host.require()
    d, w = fixtures.seeds(spec)
    d, w = (np.tile(a, (len(x), 1)) for a in (d, w))
    t, weight = (torch.tensor(a, device="cuda") for a in (d, w))
    with ad.dual_level():
        j = ad.unpack_dual(cp.resident.solve(spec, ad.make_dual(x, t)).profile).tangent
    p = x.detach().requires_grad_()
    y, ok = cp.resident.solve(spec, p)
    (g,) = torch.autograd.grad(y, p, weight)
    assert ok.all()
    y, j, g = (v.detach().cpu().numpy() for v in (y, j, g))
    h = 1e-4
    fd = (cpu.solve(inputs + h * d).require() - cpu.solve(inputs - h * d).require()) / (
        2 * h
    )
    errors = {
        "profile": abs(y - target).max(1),
        "objective": abs(y[:, -1] - target[:, -1]),
        "jvp": abs(j - ref.jvp(d).require()).max(1),
        "vjp": abs(g - ref.vjp(w).require()).max(1),
        "fd_jvp": abs(j - fd).max(1),
        "fd_vjp": abs((d * g).sum(1) - (fd * w).sum(1)),
        "host_residual": [q["scaled_residual"] for q in host.diagnostics],
        "device_residual": [q["device_residual"] for q in host.diagnostics],
        "physical": [
            fixtures.physical_violation(spec, row, a) for row, a in zip(inputs, y)
        ],
    }
    assert all(
        np.isfinite(v).all() and np.max(v) < (2e-6 if k.startswith("fd") else 2e-8)
        for k, v in errors.items()
    ), errors
    return {key: stats(value) for key, value in errors.items()}


def setup(n, m, batch):
    import chronopath as cp
    import test_cuda_limits as fixtures
    import torch

    spec, row = fixtures.workload(n, m)
    inputs = np.tile(row, (batch, 1))
    inputs[:, 3::4] += np.linspace(0, 0.005, batch)[:, None]
    x = torch.tensor(inputs, device="cuda")
    torch.cuda.synchronize()

    def solve():
        return cp.resident.solve(spec, x)

    start = perf_counter()
    y, ok = solve()
    torch.cuda.synchronize()
    first = (perf_counter() - start) * 1000
    assert ok.all()
    for _ in range(5):
        solve()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    solve()
    torch.cuda.synchronize()
    info = {
        "batch": batch,
        "first_ms": first,
        "peak_bytes": torch.cuda.max_memory_allocated(),
        "increment_bytes": torch.cuda.max_memory_allocated() - before,
        "input": sha(inputs.tobytes()),
        "output": sha(y.cpu().numpy().tobytes()),
    }
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        replay = solve()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(replay.profile, y) and replay.feasible.all()
    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    cpu = replace(spec, backend="cpu")
    if m > 512:
        info["errors"] = validate(spec, inputs, x, fixtures)

    def measure():
        a.record()
        graph.replay()
        b.record()
        b.synchronize()
        start = perf_counter()
        solve()
        torch.cuda.synchronize()
        return {
            "graph_ms": a.elapsed_time(b),
            "eager_ms": (perf_counter() - start) * 1000,
        }

    def cpu_time():
        start = perf_counter()
        cpu.solve(inputs).require()
        return {"cpu_ms": (perf_counter() - start) * 1000}

    for _ in range(5):
        measure()
    return info, measure, cpu_time


def worker(root, wheel):
    sys.path[:0] = [
        str(wheel),
        str(Path(__file__).resolve().parents[1] / "bindings/tests"),
    ]
    import chronopath as cp
    import torch

    torch.set_num_threads(1)
    assert torch.cuda.get_device_capability() == (8, 9) and cp.has_cuda()
    torch.cuda.set_stream(torch.cuda.Stream())
    native = Path(cp._native.__file__).resolve()
    assert native.is_relative_to(wheel.resolve())
    for line in sys.stdin:
        cmd, *args = json.loads(line)
        if cmd == "audit":
            data = {
                "torch": torch.__version__,
                "gpu": torch.cuda.get_device_name(),
                "native": sha(native.read_bytes()),
                "audit": resources(root),
            }
        elif cmd == "setup":
            data, measure, cpu_time = setup(*args)
        elif cmd == "cpu":
            data = cpu_time()
        else:
            data = measure()
        print(json.dumps(data), flush=True)


def request(proc, *args):
    print(json.dumps(args), file=proc.stdin, flush=True)
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError("benchmark child exited")
    return json.loads(line)


def paired(base, head):
    delta = 100 * (np.array(head) / base - 1)
    rng = np.random.default_rng(2026)
    samples = rng.choice(delta, (5000, len(delta)))
    ci = np.percentile(np.median(samples, axis=1), [2.5, 97.5]).tolist()
    return {
        "base": stats(base),
        "head": stats(head),
        "delta_pct": stats(delta),
        "median_ci": ci,
        "regression": ci[0] > TOLERANCE,
        "samples": [base, head],
    }


def run(args):
    env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    with ExitStack() as stack:
        workers = []
        for root, wheel in ((args.base, args.baseline), (args.head, args.candidate)):
            proc = stack.enter_context(
                subprocess.Popen(
                    [sys.executable, "-I", __file__, "--worker", root, wheel],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                    env=env,
                )
            )
            workers.append(proc)
        meta = [request(p, "audit") for p in workers]
        print(json.dumps(meta), flush=True)
        assert (
            meta[0]["native"] != meta[1]["native"]
            and meta[0]["audit"] == meta[1]["audit"]
        )
        for n, m in SMALL + DENSE:
            small = m <= 512
            procs = workers if small else workers[1:]
            info = [request(p, "setup", n, m, args.batch) for p in procs]
            assert (
                info[0]["input"] == info[-1]["input"]
                and info[0]["output"] == info[-1]["output"]
            )
            times = [[] for p in procs]
            for i in range(args.reps):
                for k in [1, 0] if i % 2 else [0, 1]:
                    if small:
                        times[k].append(request(procs[k], "time"))
                    else:
                        times[0].append(request(procs[0], "cpu" if k else "time"))
            result = {"n": n, "m": m, "info": info}
            for key in (
                ["graph_ms", "eager_ms"]
                if small
                else ["graph_ms", "eager_ms", "cpu_ms"]
            ):
                values = [[v[key] for v in rows if key in v] for rows in times]
                result[key] = paired(*values) if small else stats(values[0])
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", nargs=2, type=Path)
    parser.add_argument("--base", type=Path)
    parser.add_argument(
        "--head", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--reps", type=int, default=40)
    args = parser.parse_args()
    if args.worker:
        worker(*args.worker)
    elif (
        not (args.base and args.baseline and args.candidate)
        or args.reps < 2
        or args.batch < 1
    ):
        parser.error(
            "provide --base SOURCE --baseline UNPACKED --candidate UNPACKED and positive batch, reps >= 2"
        )
    else:
        run(args)
