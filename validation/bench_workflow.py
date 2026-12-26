"""Paired macOS regression benchmark. See PHASE8.md for setup and record schema."""

import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import resource
import shutil
import statistics
import subprocess
import sys
import tempfile
from time import perf_counter
from zipfile import ZipFile

BASE = "6d894fbdd79fd99074974669bcae8cc5af87a417"
HEAD = "1170e76c66226f1f624bbc023925b1e441f5b8b6"
SCRIPT = Path(__file__).resolve()
CAPS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
MODES = ("torch-cpu", "torch-mps", "torch-audit", "jax-cpu", "jax-metal")
KERNEL = ["barrier", "linearize", "jvp", "vjp", "wallF", "wallJ", "wallV"]
LR = 0.01


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def build(root, rev):
    folder = root / rev[:7]
    folder.mkdir()
    archive = folder / "source.tar"
    subprocess.run(["git", "archive", rev, "-o", archive], check=True)
    subprocess.run(["tar", "xf", archive, "-C", folder], check=True)
    py = folder / "env/bin/python"
    shutil.copy(SCRIPT.with_name("workflow_kernel.rs"), folder / "examples")
    for args in [
        ["uv", "venv", "--python", "3.12", folder / "env"],
        [
            "uv",
            "pip",
            "install",
            "--python",
            py,
            "maturin==1.17.0",
            "numpy==2.5.5",
            "torch==2.16.0",
            "jax==0.12.2",
        ],
        [
            folder / "env/bin/maturin",
            "build",
            "-r",
            "--locked",
            "--features",
            "metal",
            "-i",
            py,
            "-o",
            folder,
            "-m",
            "bindings/Cargo.toml",
        ],
        [
            "cargo",
            "build",
            "--release",
            "--locked",
            "--features",
            "metal",
            "--example",
            "workflow_kernel",
        ],
    ]:
        subprocess.run(args, cwd=folder, check=True, stdout=sys.stderr)
    subprocess.run(
        ["uv", "pip", "install", "--python", py, *folder.glob("*.whl")],
        check=True,
        stdout=sys.stderr,
    )


def identity(folder, rev):
    (wheel,) = folder.glob("*.whl")
    native = Path(cp._native.__file__).resolve()
    assert folder.name == rev[:7]
    assert (folder / "examples/workflow_kernel.rs").read_bytes() == SCRIPT.with_name(
        "workflow_kernel.rs"
    ).read_bytes()
    assert sys.flags.isolated and native.is_relative_to(Path(sys.prefix).resolve())
    with ZipFile(wheel) as archive:
        for path in [native, *native.parent.glob("*.py")]:
            assert archive.read("chronopath/" + path.name) == path.read_bytes()
    assert cp.has_metal() and torch.backends.mps.is_available()
    assert jax.default_backend() == "cpu"
    return dict(
        revision=rev,
        wheel=sha256(wheel.read_bytes()).hexdigest(),
        native=sha256(native.read_bytes()).hexdigest(),
        python=platform.python_version(),
        numpy=np.__version__,
        torch=torch.__version__,
        jax=jax.__version__,
        devices=str(jax.devices()),
        torch_threads=torch.get_num_threads(),
    )


def inputs(case, sample):
    n, b, k, mu, mixed = case
    nodes = tuple(i / n for i in range(n + 1))
    spec = cp.Problem(
        nodes,
        ("stop",) + ("free",) * (n - 1) + ("stop",),
        tuple((i, k == 21 and i == 0) for i in range(n) for _ in range(k)),
        mu,
    )
    if k == 1:
        rows = np.tile([1.0, 0.0, -1.0, 1.0], (n, 1))
    else:
        rows = []
        for s in (nodes[1], *nodes[1:-1]):
            for j in range(7):
                curvature = (j - 3) / 32
                tangent = 1 + j / 16 + s * curvature
                inertia = 1 + j / 8
                bias = 0.25 * np.cos((1 + j / 16) * s + curvature * s * s / 2)
                rows.extend(
                    [
                        [tangent, curvature, -2.0, 2.0],
                        [0.0, tangent**2, -1.0, 1.5**2],
                        [inertia * tangent, inertia * curvature, -3 - bias, 3 - bias],
                    ]
                )
    p = np.tile(np.asarray(rows, dtype=np.float32).reshape(-1), (b, 1))
    p[:, 3] = 1 + np.arange(b) / 128 + sample / 8192
    if mixed:
        p[1, 4:8] *= 2.0**-100
        p[3, 6:8] = [-(2.0**-10), 2.0**-10]
        p[2, 6:8] = [-(2.0**-22), 2.0**-22]
    assert len(np.unique(p, axis=0)) == b
    return spec, p.astype(float)


def physical(y, p, n):
    x, u = y[:, :n].copy(), y[:, n + 1 : 2 * n + 1]
    x[:, 0] = y[:, 1]
    s = np.arange(n)[None, :, None] / n
    s[:, 0] = s[:, 1]
    j = np.arange(7)
    c = (j - 3) / 32
    t = 1 + j / 16 + c * s
    velocity = t * np.sqrt(x[..., None])
    accel = t * u[..., None] + c * x[..., None]
    torque = (1 + j / 8) * accel + 0.25 * np.cos((1 + j / 16) * s + c * s**2 / 2)
    upper = np.full_like(accel, 2.0)
    upper[:, 0, 0] = p[:, 3]
    return dict(
        speed=float(abs(velocity).max()),
        acceleration=float(abs(accel).max()),
        torque=float(abs(torque).max()),
        violation=max(
            0.0,
            float((abs(velocity) - 1.5).max()),
            float((accel - upper).max()),
            float((-2 - accel).max()),
            float((abs(torque) - 3).max()),
        ),
        dynamics=float(abs(np.diff(y[:, : n + 1]) * n / 2 - u).max()),
    )


def condition(spec, p, y):
    """2-norm condition of the free-node barrier Hessian, sampled at CPU x."""
    n = len(spec.nodes) - 1
    out = []
    for lane, profile in zip(p, y):
        if not np.isfinite(profile).all():
            out.append(None)
            continue
        x = profile[: n + 1]
        u = np.diff(x) * n / 2
        a, b, lo, hi = lane.reshape(n, -1, 4).transpose(2, 0, 1)
        right_row = np.array([right for _, right in spec.rows]).reshape(n, -1)
        value = a * u[:, None] + b * np.where(right_row, x[1:, None], x[:-1, None])
        w = spec.mu * ((hi - value) ** -2 + (value - lo) ** -2)
        left, right = b * (~right_row) - a * n / 2, a * n / 2 + b * right_row
        root = np.sqrt(x)
        sums = root[:-1] + root[1:]
        free = x[1:-1]
        diag = spec.mu / free**2 + (w * left**2).sum(1)[1:] + (w * right**2).sum(1)[:-1]
        for side in (sums[1:], sums[:-1]):
            diag += (0.5 / free**1.5 / side**2 + 1 / free / side**3) / n
        cross = (w * left * right).sum(1)[1:-1] + 1 / (
            n * root[1:-2] * root[2:-1] * sums[1:-1] ** 3
        )
        eig = np.linalg.eigvalsh(np.diag(diag) + np.diag(cross, 1) + np.diag(cross, -1))
        out.append(float(f"{eig[-1]/eig[0]:.6g}") if eig[0] > 0 else None)
    return out


def reference(spec, p, mixed):
    def accepted(result, status="Converged"):
        ok = np.array(result.status) == status
        if not ok.all() and not mixed:
            result.require()
        return np.where(ok[:, None], result.values, np.nan)

    forward = spec.solve(p)
    y = accepted(forward)
    seed = np.zeros_like(y)
    seed[:, -1] = 1
    g = accepted(spec.vjp(p, seed), "Ok")
    delta = np.zeros_like(p)
    delta[:, 3] = 1e-4
    fd = (
        accepted(spec.solve(p + delta))[:, -1] - accepted(spec.solve(p - delta))[:, -1]
    ) / 2e-4
    q = p.copy()
    q[:, 3] -= LR * g[:, 3]
    return y, g, fd, accepted(spec.solve(q)), forward.status


def elapsed(start):
    return (perf_counter() - start) * 1000


def torch_functions(spec, mode):
    kwargs = {"audit": True} if mode == "torch-audit" else {}

    def infer(p):
        return ct.solve_with_status(spec, p, **kwargs)[0]

    def train(p):
        p = p.requires_grad_()
        y, mask = ct.solve_with_status(spec, p, **kwargs)
        loss = torch.where(mask, y[:, -1], 0.0).sum()
        (g,) = torch.autograd.grad(loss, p)
        q = p.detach().clone()
        q[:, 3].add_(g[:, 3], alpha=-LR)
        return y.detach(), g, q, infer(q)

    return infer, train


def jax_functions(spec, p):
    def forward(x):
        return cj.solve(spec, x)

    def objective(x):
        y = forward(x)
        return y[:, -1].sum(), y

    def step(x):
        (_, y), g = jax.value_and_grad(objective, has_aux=True)(x)
        q = x.at[:, 3].add(-LR * g[:, 3])
        return y, g, q, forward(q)

    start = perf_counter()
    lowered = [jax.jit(fn).lower(p) for fn in (forward, step)]
    hlo = "\n".join(str(fn.compiler_ir("stablehlo")) for fn in lowered)
    compiled = [fn.compile() for fn in lowered]
    return compiled, dict(
        compile_ms=elapsed(start),
        callbacks=sum(
            "callback" in line.lower() and "custom_call" in line
            for line in hlo.splitlines()
        ),
        ffi=hlo.count("@chronopath_solve_v1"),
    )


def trace_transfers(functions, arrays):
    from torch.utils._python_dispatch import TorchDispatchMode

    counts = Counter()

    class Trace(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            counts["peak"] = max(counts["peak"], torch.mps.current_allocated_memory())
            if func == torch.ops.aten._to_copy.default:
                if args[0].device.type != out.device.type:
                    key = "download" if out.device.type == "cpu" else "upload"
                    counts[key] += 1
                    counts[key + "_B"] += out.nbytes
            if (
                func == torch.ops.aten.copy_.default
                and args[0].device.type != args[1].device.type
            ):
                key = "download" if out.device.type == "cpu" else "upload"
                counts[key] += 1
                counts[key + "_B"] += args[0].nbytes
            if func == torch.ops.aten._local_scalar_dense.default:
                counts["scalar"] += 1
            return out

    with Trace():
        for fn, p in zip(functions, arrays):
            fn(p)
    torch.mps.synchronize()
    return dict(counts)


def errors(result, p, ref, case):
    y, g, q, z = [a.astype(float) for a in result]
    valid = np.isfinite(y).all(1) & np.isfinite(g).all(1) & np.isfinite(z).all(1)
    changed = q[:, 3] != p[:, 3]
    assert np.allclose(q[valid, 3], p[valid, 3] - LR * g[valid, 3], rtol=2e-7, atol=0)
    metrics = dict(changed=int((valid & changed).sum()))
    g[~np.isfinite(y).all(1)] = np.nan
    if case[-1]:
        metrics["scaled_row_max"] = (
            float(abs(g[1, 4:8] - ref[1][1, 4:8]).max() * 2.0**-100)
            if np.isfinite(g[1]).all()
            else None
        )
    for name, diff in zip(
        ("profile", "gradient", "fd", "next"),
        (y - ref[0], g - ref[1], (g[:, 3] - ref[2])[:, None], z - ref[3]),
    ):
        metrics[name] = [
            float(f"{v:.5g}") if np.isfinite(v) else None for v in abs(diff).max(1)
        ]
    if case[2] == 21 and valid.any():
        metrics["physics"] = physical(z[valid], q[valid], case[0])
        assert metrics["physics"]["violation"] < 1e-5
    return metrics


def run_mode(mode, spec, pair, functions, ref, case, head):
    is_jax = mode.startswith("jax")
    mps = mode in ("torch-mps", "torch-audit")
    if mps or mode == "jax-metal":
        spec = replace(spec, backend="metal")

    def sync(value):
        if mps:
            torch.mps.synchronize()
        elif is_jax:
            jax.block_until_ready(value)

    start = perf_counter()
    arrays = [
        jax.numpy.asarray(x.astype(spec.dtype))
        if is_jax
        else torch.tensor(x.astype(spec.dtype), device="mps" if mps else "cpu")
        for x in pair
    ]
    sync(arrays)
    times = dict(pack=elapsed(start))
    record = {}
    if not functions:
        if is_jax:
            functions, record = jax_functions(spec, arrays[0])
            if head:
                assert record["callbacks"] == 0 and record["ffi"] >= 3
            else:
                assert record["callbacks"] >= 3
        else:
            functions = torch_functions(spec, mode)
    stats = getattr(cp._native, "stats", lambda: {})
    before = stats()
    outputs = []
    for name, fn, p in zip(("infer", "train"), functions, arrays):
        start = perf_counter()
        try:
            out = fn(p)
        except RuntimeError as exc:
            if (
                "ChronoPath backward lane" not in str(exc)
                or (head and not case[-1])
                or case[1] == 32
            ):
                raise
            record.update(
                exception=str(exc),
                ms=times,
                stats=None,
                rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
            return functions, record
        submitted = perf_counter()
        sync(out)
        times[name] = elapsed(start)
        times[name + "_wait"] = elapsed(submitted)
        outputs.append(out)
    delta = {k: v - before[k] for k, v in stats().items()}
    if head and mode == "torch-mps":
        assert not any(delta.values())
    record.update(ms=times, stats=delta if head else None)

    def host(x):
        return np.asarray(x) if is_jax else x.detach().cpu().numpy()

    y, g, q, z = result = tuple(map(host, outputs[1]))
    failed = {}
    for key, a in [
        ("infer", host(outputs[0])),
        ("forward", y),
        ("product", g),
        ("next", z),
    ]:
        bad = np.flatnonzero(~np.isfinite(a).all(1))
        if len(bad):
            failed[key] = bad.tolist()
    record["failed"] = failed
    required = (head and case[3:] == [0.02, False]) or case[:3] == [16, 32, 1]
    if required:
        assert not failed and (q[:, 3] != pair[1][:, 3]).all()
    if ref is not None:
        record["error"] = errors(result, pair[1], ref, case)
        if required:
            assert record["error"]["changed"] == len(q)
            for key in ("profile", "gradient", "fd", "next"):
                assert max(record["error"][key]) < (
                    1e-4 if spec.backend == "metal" else 1e-6
                )
        if spec.backend == "metal":
            record["host_status"] = list(spec.solve(pair[1].astype("f")).status)
    if ref is not None and mps:
        record["trace"] = trace_transfers(functions, arrays)
        if head and mode == "torch-mps":
            assert set(record["trace"]) == {"peak"}
    record["rss"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return functions, record


def emit(value):
    print(json.dumps(value, allow_nan=False, separators=(",", ":")), flush=True)


def exchange(proc, line):
    print(line, file=proc.stdin, flush=True)
    answer = proc.stdout.readline()
    if not answer:
        raise RuntimeError(f"{proc.args[0]} exited {proc.wait()}")
    return json.loads(answer)


def process(args):
    return subprocess.Popen(
        args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    )


def worker(rev):
    folder = Path(sys.prefix).parent
    info = identity(folder, rev)
    exe = folder / "target/release/examples/workflow_kernel"
    info["kernel"] = sha256(exe.read_bytes()).hexdigest()
    with process([exe]) as kernel:
        info["metal_init_ms"] = float(kernel.stdout.readline())
        emit(info)
        for line in sys.stdin:
            case, rep, warm = json.loads(line)
            if rep == 0:
                functions = {}
            start = perf_counter()
            spec, a = inputs(case, 2 * rep)
            _, p = inputs(case, 2 * rep + 1)
            data = {"prep": elapsed(start)}
            data["native"] = exchange(
                kernel, " ".join(map(str, [*case[:4], *p.ravel()]))
            )
            if rev == HEAD and case[3:] == [0.02, False]:
                assert not any(data["native"][19:])
            ref = reference(spec, p, case[-1]) if rep == warm else None
            if ref is not None:
                data["cpu_status"] = ref[4]
                metal = replace(spec, backend="metal")
                loss = np.zeros((len(p), spec.outputs), dtype="f")
                loss[:, -1] = 1
                data["metal_vjp_status"] = metal.vjp(p.astype("f"), loss).status
                data["condition"] = condition(spec, p, ref[0])
            for mode in MODES:
                if rev == BASE and mode == "torch-audit":
                    continue
                functions[mode], data[mode] = run_mode(
                    mode,
                    spec,
                    (a, p),
                    functions.get(mode),
                    ref,
                    case,
                    rev == HEAD,
                )
            emit(data)


def summary(values):
    q1, med, q3 = statistics.quantiles(values, n=4, method="inclusive")
    return [round(x, 6) for x in (med, q3 - q1, max(values))]


def report(case, rev, samples, warm):
    runs = samples[warm:]
    native = [s["native"] for s in runs]
    keys = KERNEL + [f"device{op}" for op in "FJV"]
    positions = [*range(7), 7, 11, 15]
    emit(
        dict(
            case=case,
            rev=rev[:7],
            condition=runs[0]["condition"],
            cpu_status=runs[0]["cpu_status"],
            metal_vjp_status=runs[0]["metal_vjp_status"],
            prep=summary([s["prep"] for s in runs]),
            kernel={
                k: summary([v[i] for v in native]) for k, i in zip(keys, positions)
            },
            cold=[samples[0]["native"][i] for i in positions],
            FJV_bytes=[native[0][i + 1 : i + 4] for i in positions[-3:]],
            failures=[sum(v[i] for v in native) for i in range(19, 26)],
        )
    )
    for mode in MODES:
        if mode not in runs[0]:
            continue
        rows = [s[mode] for s in runs]
        first = samples[0][mode]
        valid = [s for s in rows if "ms" in s]
        details = {
            k: v
            for k, v in rows[0].items()
            if k not in ("ms", "rss", "failed", "stats")
        }
        emit(
            dict(
                case=case,
                rev=rev[:7],
                mode=mode,
                cold=first.get("ms"),
                jit={
                    k: first[k]
                    for k in ("compile_ms", "callbacks", "ffi")
                    if k in first
                },
                ms={
                    k: summary(values)
                    for k in sorted(set.intersection(*(set(s["ms"]) for s in valid)))
                    if len(values := [s["ms"][k] for s in valid]) > 1
                },
                completed=sum("train" in s["ms"] for s in valid),
                rss=max((s["rss"] for s in valid), default=None),
                stats=[
                    json.loads(s)
                    for s in sorted({json.dumps(r["stats"]) for r in valid})
                ],
                failures=dict(
                    Counter(
                        json.dumps(r.get("failed", r.get("exception"))) for r in rows
                    )
                ),
                **details,
            )
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument(
        "--built", type=Path, help="Reuse both isolated archive builds under DIR"
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("verification requires assertions")
    os.environ.update(dict.fromkeys(CAPS, "1"))
    os.environ.pop("CARGO_TARGET_DIR", None)
    os.environ["JAX_PLATFORMS"] = "cpu"
    warm, count = (1, 2) if args.quick else (2, 6)
    cases = [[16, 32, 1, 0.02, False]]
    if not args.quick:
        cases.extend(
            [n, 2, 1, 0.02, False]
            for n in (15, 16, 17, 31, 32, 33, 63, 64, 65, 256, 512)
        )
        cases.extend(
            [
                [16, 2, 21, 0.02, False],
                [16, 4, 1, 0.02, True],
                [16, 2, 1, 1e-4, False],
                [16, 2, 1, 1e-6, False],
            ]
        )
    emit(
        dict(
            host=command("sysctl", "-n", "machdep.cpu.brand_string"),
            os=platform.platform(),
            sdk=command("xcrun", "--show-sdk-version"),
            rust=command("rustc", "--version"),
            threads={k: os.environ[k] for k in CAPS},
            warm=warm,
            runs=count,
            order="AB BA alternating",
            ms=["median", "IQR", "max"],
            lr=LR,
        )
    )
    with ExitStack() as stack:
        root = (
            args.built.resolve()
            if args.built
            else Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="cp38-")))
        )
        workers = {}
        for rev in (BASE, HEAD):
            if not args.built:
                build(root, rev)
            py = root / rev[:7] / "env/bin/python"
            proc = stack.enter_context(process([py, "-I", SCRIPT, "--worker", rev]))
            workers[rev] = proc
            emit(json.loads(proc.stdout.readline()))
        for case in cases:
            samples = {rev: [] for rev in workers}
            for rep in range(warm + count):
                for rev in reversed(workers) if rep % 2 else workers:
                    samples[rev].append(
                        exchange(workers[rev], json.dumps([case, rep, warm]))
                    )
            for rev in workers:
                report(case, rev, samples[rev], warm)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        import chronopath as cp
        import chronopath.jax as cj
        import chronopath.torch as ct
        import jax
        import numpy as np
        import torch

        jax.config.update("jax_enable_x64", True)
        worker(sys.argv[2])
    else:
        main()
