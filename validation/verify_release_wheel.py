"""Check release inputs, native dependencies and isolated installations."""

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tomllib
from dataclasses import replace
from email.parser import BytesParser
from importlib import metadata, util
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

VERSION = "0.2.0"
ROOT = Path(__file__).resolve().parents[1]
CORE = f"chronopath-{VERSION}-cp312-cp312-"
COMPAT = f"chronopath_toppra_compat-{VERSION}-py3-none-any.whl"
SOURCE = f"chronopath-{VERSION}.tar.gz"
PLATFORMS = {
    "x86_64": "manylinux_2_28_x86_64",
    "aarch64": "manylinux_2_28_aarch64",
    "arm64": "macosx_15_0_arm64",
}
NATIVE_WHEELS = {CORE + p + ".whl" for p in PLATFORMS.values()}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def smooth(case):
    import chronopath as cp
    import numpy as np

    cpu = cp.Problem((0.0, 0.5, 1.0), ("stop", "free", "stop"), ((0, False), (1, False)), 0.02)
    p = np.array([1.0, 0.0, -1.0, 1.0] * 2)
    d, w = np.eye(8)[3], np.eye(6)[-1]
    y = cpu.solve(p).require()
    j = cpu.jvp(p, d).require()
    g = cpu.vjp(p, w).require()
    h = 1e-5
    fd = (cpu.solve(p + h * d).require()[-1] - cpu.solve(p - h * d).require()[-1]) / (2 * h)
    require(all(np.isfinite(x).all() for x in (y, j, g, fd)) and g[3] != 0, "invalid CPU products")
    np.testing.assert_allclose(j[-1], g[3], rtol=0, atol=1e-9)
    np.testing.assert_allclose(j[-1], fd, rtol=1e-4, atol=1e-6)
    print("duration JVP, VJP, FD", j[-1], g[3], fd)
    if case == "metal":
        require(cp.has_metal(), "Metal unavailable")
        gpu = replace(cpu, backend="metal")
        x = p.astype("f")
        pairs = [
            (gpu.solve(x).require(), y),
            (gpu.jvp(x, d.astype("f")).require(), j),
            (gpu.vjp(x, w.astype("f")).require(), g),
        ]
    elif case in ("torch", "jax"):
        require("CHRONOPATH_NVRTC_PATH" not in os.environ and cp.has_cuda(), "default CUDA discovery failed")
        gpu = replace(cpu, backend="cuda")
        if case == "torch":
            import torch
            import chronopath.torch as ct

            require(torch.cuda.is_available() and torch.version.cuda == "13.2", "expected cu132")
            x = torch.tensor(p, device="cuda", requires_grad=True)
            out = ct.solve(gpu, x)
            (grad,) = torch.autograd.grad(out[-1], x)
            torch.cuda.synchronize()
            require(out.is_cuda and grad.is_cuda, "Torch fallback")
            pairs = [(out.detach().cpu().numpy(), y), (grad.cpu().numpy(), g)]
        else:
            require(util.find_spec("torch") is None, "Torch in JAX environment")
            import jax
            import chronopath.jax as cj

            require(
                jax.default_backend() == "gpu" and jax.config.x64_enabled and not jax.config.jax_disable_jit,
                "expected JAX GPU x64 JIT",
            )

            def duration(x):
                out = cj.solve(gpu, x)
                return out[-1], out

            (_, out), grad = jax.jit(jax.value_and_grad(duration, has_aux=True))(jax.numpy.asarray(p))
            jax.block_until_ready((out, grad))
            require(
                all(
                    a.dtype == np.float64 and {d.platform for d in a.devices()} == {"gpu"}
                    for a in (out, grad)
                ),
                "JAX fallback",
            )
            pairs = [(np.asarray(out), y), (np.asarray(grad), g)]
        version = 13 if case == "torch" else 12
        require(f"libnvrtc.so.{version}" in Path("/proc/self/maps").read_text(), "wrong NVRTC")
    else:
        return
    for actual, expected in pairs:
        require(np.isfinite(actual).all() and actual.any(), "invalid device output")
        print(case, "max absolute error", np.max(abs(actual - expected)))
        tol = 1e-5 if case == "metal" else 1e-8
        np.testing.assert_allclose(actual, expected, atol=tol, rtol=tol)


def host():
    import chronopath as cp
    import chronopath.toppra as ta
    import numpy as np
    from chronopath.constraints import compile_constraints
    from chronopath.paths import PolynomialPath
    from chronopath.ros2 import retime_waypoints

    line = PolynomialPath([0.0, 1.0])
    limits = [ta.constraint.JointVelocityConstraint([2.0]), ta.constraint.JointAccelerationConstraint([4.0])]
    result = cp.retime(line, limits, gridpoints=np.linspace(0, 1, 33))
    require(result.status == cp.RetimeStatus.Ok and abs(result.profile.T - 1) <= 1e-12, "CPU duration")
    grid = np.linspace(0.0, 1.0, 25)
    velocity = (1.6 - 0.6 * np.exp(-(((grid - 0.5) / 0.12) ** 2)))[:, None]
    jerk = cp.JerkConstraint(velocity, 3.0, 20.0, velocity_layout="node")
    result = cp.retime_jerk(line, jerk, gridpoints=grid, boundary=((0.3, 0.8), 0, "free", 0))
    require(
        result.feasible
        and 0 < result.duration < np.inf
        and 0.09 < result.x[0] < 0.64
        and np.isfinite(result.x).all()
        and (result.x <= velocity[:, 0] ** 2 + 1e-9).all(),
        "sampled jerk",
    )
    nodes = (0.0, 0.5, 1.0)
    q = np.ones((3, 1))
    fields = dict(velocity=(q, -2.0, 2.0), acceleration=(q, 0.0, -4.0, 4.0), start=0.0, end=0.0)
    spec, original, _ = compile_constraints(nodes, xp=np, check_terminal=True, **fields)
    fields["velocity"] = (q, -1.0, 1.0)
    packed = cp.pack_constraints(spec, **fields)
    _, params, mask = compile_constraints(nodes, xp=np, check_terminal=True, **fields)
    require(
        np.isfinite(params).all() and not np.array_equal(original, params) and mask.all(),
        "unchanged layout payload",
    )
    np.testing.assert_array_equal(packed.params, params)
    np.testing.assert_array_equal(packed.terminal, mask)
    samples = retime_waypoints(
        [[0.0], [1.0]], joint_names=["j1"], velocity_limits=[2.0], acceleration_limits=[4.0], dt=0.25
    )
    require(
        len(samples.positions) == 5
        and abs(samples.positions[-1, 0] - 1) <= 1e-12
        and (samples.sec[-1], samples.nanosec[-1]) == (1, 0),
        "ROS samples",
    )


def dropin():
    import chronopath.toppra as ta
    import numpy as np
    import toppra

    require(
        metadata.version("chronopath-toppra-compat") == VERSION
        and toppra.__chronopath_compat__
        and Path(toppra.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()),
        "wrong drop-in",
    )
    require(not list(metadata.distributions(name="toppra")), "upstream toppra installed")

    def duration(api):
        path = api.SplineInterpolator([0.0, 1.0], [[0.0], [1.0]])
        limits = [
            api.constraint.JointVelocityConstraint([2.0]),
            api.constraint.JointAccelerationConstraint([4.0]),
        ]
        return (
            api.algorithm.TOPPRA(limits, path, gridpoints=np.linspace(0, 1, 33))
            .compute_trajectory(0, 0)
            .duration
        )

    require(abs(duration(ta) - duration(toppra)) <= 1e-12, "drop-in duration")


def installed(case, wheel, profile):
    import chronopath as cp

    require(
        sys.prefix != sys.base_prefix and sys.flags.isolated and util.find_spec("pytest") is None,
        "dirty environment",
    )
    require(not any(Path(p).resolve().is_relative_to(ROOT) for p in sys.path), "checkout on path")
    require(cp.__version__ == metadata.version("chronopath") == VERSION, "installed version")
    binary = Path(cp._native.__file__).resolve()
    require(
        all(p.is_relative_to(Path(sys.prefix).resolve()) for p in (binary, Path(cp.__file__).resolve())),
        "foreign import",
    )
    with ZipFile(wheel) as archive:
        require(binary.read_bytes() == archive.read("chronopath/" + binary.name), "native identity")
    if case == "dropin":
        dropin()
    else:
        if case not in ("torch", "jax"):
            require(
                all(util.find_spec(n) is None for n in ("scipy", "torch", "jax", "toppra")),
                "unexpected package",
            )
            require(cp.has_metal() == (sys.platform == "darwin" and case != "rebuilt"), "Metal feature")
            if profile == "cpu":
                require(not cp.has_cuda(), "unexpected CUDA runtime in core environment")
            host()
        smooth(case)
    print(case, "passed", flush=True)


def smoke(core, compat, profile):
    require(sys.version_info[:2] == (3, 12) and sys.implementation.name == "cpython", "expected CPython 3.12")
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("PYTHONPATH", "PYTHONHOME", "CHRONOPATH_NVRTC_PATH", "VIRTUAL_ENV")
    }
    env.update(
        JAX_ENABLE_X64="1", XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="0.35"
    )
    cases = ["cpu" if profile == "cuda" else profile]
    if compat:
        cases.append("dropin")
    if profile == "cuda":
        cases.extend(["torch", "jax"])
    for case in cases:
        with TemporaryDirectory(dir="/tmp") as tmp:
            prefix = Path(tmp) / "env"
            require(not prefix.resolve().is_relative_to(ROOT), "temporary environment inside checkout")
            subprocess.run(
                [Path(sys.executable).resolve(), "-I", "-m", "venv", prefix], env=env, cwd=tmp, check=True
            )
            py = [prefix / "bin/python", "-I"]
            pip = [*py, "-m", "pip", "--isolated"]
            args = [core]
            if case == "dropin":
                args.append(compat)
            elif case == "torch":
                args.extend(
                    ["torch==2.16.0+cu132", "--extra-index-url", "https://download.pytorch.org/whl/cu132"]
                )
            elif case == "jax":
                args.append("jax[cuda12]==0.12.2")
            report = Path(tmp) / "install.json"
            subprocess.run(
                [*pip, "install", "--no-cache-dir", "--only-binary=:all:", "--report", report, *args],
                env=env,
                cwd=tmp,
                check=True,
            )
            install = json.loads(report.read_text())
            print(
                json.dumps(
                    {
                        entry["metadata"]["name"]: [entry["metadata"]["version"], entry["download_info"]]
                        for entry in install["install"]
                    }
                ),
                flush=True,
            )
            subprocess.run([*pip, "check"], env=env, cwd=tmp, check=True)
            subprocess.run(
                [*py, Path(__file__).resolve(), "--installed", case, "--profile", profile, "--core", core],
                env=env,
                cwd=tmp,
                check=True,
            )


def scan(name, data):
    pattern = rb"(?<![A-Za-z0-9_])(?i:C[P]-)|P[H]ASE"
    require(not re.search(pattern, name.encode()), f"marker in filename {name}")
    if b"\0" not in data:
        require(not re.search(pattern, data), f"marker in {name}")


def preflight():
    for folder, crate in (
        (".", "chronopath"),
        ("bindings", "chronopath-python"),
        ("wasm", "chronopath-wasm"),
    ):
        base = Path(folder)
        package = tomllib.loads((base / "Cargo.toml").read_text())["package"]
        require((package["name"], package["version"], package["publish"]) == (crate, VERSION, False), folder)
        packages = tomllib.loads((base / "Cargo.lock").read_text())["package"]
        local = [(p["name"], p["version"]) for p in packages if "source" not in p]
        require(sorted(local) == sorted((n, VERSION) for n in {"chronopath", crate}), local)
    for folder in ("bindings", "compat"):
        project = tomllib.loads(Path(folder, "pyproject.toml").read_text())["project"]
        require(project["version"] == VERSION, folder)
        if folder == "compat":
            require(project["dependencies"] == [f"chronopath=={VERSION}", "scipy>=1.13"], "compat pin")
    oracle = "bindings/tests/_jerk_oracle.py"
    for command in (["git", "hash-object", oracle], ["git", "rev-parse", "HEAD:" + oracle]):
        require(
            subprocess.check_output(command, text=True).strip() == "268db29df78e56cc85e1f930c0af43c3da4a03bd",
            oracle,
        )
    for name in subprocess.check_output(["git", "ls-files", "-z"], text=True).split("\0")[:-1]:
        scan(name, Path(name).read_bytes())
    if os.getenv("GITHUB_EVENT_NAME") == "push":
        require(os.getenv("GITHUB_REF") == "refs/tags/v" + VERSION, "tag mismatch")


def check_metadata(data, compat):
    msg = BytesParser().parsebytes(data)
    name = "chronopath-toppra-compat" if compat else "chronopath"
    require(msg.get_all("Name") == [name] and msg.get_all("Version") == [VERSION], "distribution identity")
    (python,) = msg.get_all("Requires-Python", [])
    require(sorted(python.replace(" ", "").split(",")) == ["<3.13", ">=3.12"], "Python range")
    extras = ["cvxpy", "ecos", "matplotlib"] if compat else ["jax", "torch"]
    require(sorted(msg.get_all("Provides-Extra", [])) == extras, "extras")
    if compat:
        expected = [f"chronopath=={VERSION}", "scipy>=1.13", *[f"{n};extra=='{n}'" for n in extras]]
    else:
        expected = [
            "numpy>=1.26",
            "jax>=0.12.0;extra=='jax'",
            "jaxlib>=0.12.0,<=0.12.2;extra=='jax'",
            "scipy>=1.13;extra=='jax'",
            "torch>=2.4;extra=='torch'",
        ]
    actual = [s.replace(" ", "").replace('"', "'") for s in msg.get_all("Requires-Dist", [])]
    require(sorted(actual) == sorted(expected), f"requirements {actual}")


def check_source(path):
    require(path.name == SOURCE, path)
    files = {}
    with tarfile.open(path) as archive:
        for entry in archive:
            parts = Path(entry.name).parts
            require(parts[0] == f"chronopath-{VERSION}" and ".." not in parts, entry.name)
            if entry.isdir():
                continue
            name = "/".join(parts[1:])
            require(entry.isfile() and name not in files, entry.name)
            require(not name.lower().endswith((".whl", ".tar.gz")), f"nested artifact {name}")
            files[name] = archive.extractfile(entry).read()
            scan(entry.name, files[name])
    check_metadata(files["PKG-INFO"], False)
    project = tomllib.loads(files["pyproject.toml"].decode())
    require(
        project["project"]["version"] == VERSION and project["project"]["name"] == "chronopath",
        "source project",
    )
    config = project["tool"]["maturin"]
    require(config["manifest-path"] == "bindings/Cargo.toml" and config["python-source"] == "python", config)
    for folder, name in (("", "chronopath"), ("bindings/", "chronopath-python")):
        manifest = tomllib.loads(files[folder + "Cargo.toml"].decode())
        require(manifest["package"]["name"] == name and manifest["package"]["version"] == VERSION, name)
    require(manifest["dependencies"]["chronopath"]["path"] == "..", "crate path")
    needed = {
        "bindings/Cargo.lock",
        "build.rs",
        "bindings/src/lib.rs",
        "src/lib.rs",
        "python/chronopath/__init__.py",
        "src/cuda/bridge.c",
        "src/cuda/cone.cu",
        "src/cuda/cost.cuh",
        "src/cuda/duration.cu",
        "src/cuda/jerk.cu",
        "src/cuda/mod.rs",
        "src/cuda/native/cone.rs",
        "src/cuda/native/jerk.rs",
        "src/cuda/native.rs",
        "src/cuda/reachability.cu",
        "src/cuda/smooth_v2.cu",
        "src/cuda/smooth_v2.rs",
        "src/cuda/solver.cu",
        "src/cuda/solver_f64.cu",
        "src/metal/bridge.m",
        "src/metal/native.rs",
        "src/metal/solver.metal",
        "src/metal.rs",
    }
    for folder in ("src/cuda", "src/metal"):
        needed.update(
            path.relative_to(ROOT).as_posix()
            for path in (ROOT / folder).rglob("*")
            if path.suffix in {".rs", ".cu", ".cuh", ".c", ".h", ".metal", ".m"} and path.is_file()
        )
    missing = sorted(name for name in needed if not files.get(name))
    require(not missing, f"missing or empty source inputs {missing}")


def wheel_payload(path, *, local=False):
    compat = path.name == COMPAT
    if not compat:
        require(path.name.startswith(CORE) and path.suffix == ".whl", path)
        if not local:
            require(path.name in NATIVE_WHEELS, path)
    dist, version, tag = path.stem.split("-", 2)
    info = f"{dist}-{version}.dist-info/"
    namespace = "toppra/" if compat else "chronopath/"
    native = []
    with ZipFile(path) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)) and namespace + "__init__.py" in names, "wheel contents")
        check_metadata(archive.read(info + "METADATA"), compat)
        tags = BytesParser().parsebytes(archive.read(info + "WHEEL")).get_all("Tag")
        require(tags == [tag], f"wheel tags {tags}")
        for name in names:
            require(name.startswith((namespace, info)) and ".." not in Path(name).parts, name)
            data = archive.read(name)
            scan(name, data)
            if data.startswith((b"\x7fELF", b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe", b"MZ")) or re.search(
                r"\.(so(\.|$)|dll$|pyd$|dylib$|a$)", name
            ):
                require(
                    not compat and re.fullmatch(r"chronopath/_native\.cpython-312-[\w-]+\.so", name), name
                )
                native.append(data)
    if not compat:
        (payload,) = native
        return payload


def elf(report, arch):
    machine = {"x86_64": "Advanced Micro Devices X86-64", "aarch64": "AArch64"}[arch]
    loader = {"x86_64": "ld-linux-x86-64.so.2", "aarch64": "ld-linux-aarch64.so.1"}[arch]
    require(
        re.findall(r"Machine:\s*(.+)", report) == [machine] and re.search(r"Class:\s+ELF64", report),
        "ELF architecture",
    )
    libs = re.findall(r"\(NEEDED\).*?\[(.*?)\]", report)
    allowed = {
        "libc.so.6",
        "libm.so.6",
        "libgcc_s.so.1",
        "libdl.so.2",
        "libpthread.so.0",
        "librt.so.1",
        loader,
    }
    require(
        libs and set(libs) <= allowed and not re.search(r"\((?:RPATH|RUNPATH)\)", report),
        f"ELF dependencies {libs}",
    )


def links(path, *, local=False):
    arch = platform.machine()
    if not local:
        require(path.name == CORE + PLATFORMS[arch] + ".whl", "wrong native wheel")
    payload = wheel_payload(path, local=local)
    require(payload, "missing native payload")
    with TemporaryDirectory() as tmp:
        binary = Path(tmp) / "native.so"
        binary.write_bytes(payload)

        def inspect(*args):
            report = subprocess.check_output([*args, binary], text=True)
            print(report)
            return report

        if sys.platform == "linux":
            elf(inspect("readelf", "-h", "-d"), arch)
            report = subprocess.check_output(["auditwheel", "show", path], text=True)
            print(report)
            if not local:
                require(f'"{PLATFORMS[arch]}"' in report, "unexpected auditwheel platform")
        else:
            subprocess.run(["delocate-listdeps", "--all", path], check=True)
            require(inspect("lipo", "-archs").strip() == "arm64", "Mach-O architecture")
            commands = inspect("otool", "-l")
            require(
                re.findall(r"\bminos (\S+)", commands) == ["15.0"] and "LC_RPATH" not in commands,
                "deployment or rpath",
            )
            libs = inspect("otool", "-L").splitlines()[1:]
            if "LC_ID_DYLIB" in commands:
                require(
                    libs.pop(0).strip().split()[0] == "@rpath/chronopath._native.cpython-312-darwin.so",
                    "Mach-O install ID",
                )
            require(
                libs
                and all(
                    s.strip().startswith(("/usr/lib/", "/System/Library/Frameworks/"))
                    and "python" not in s.lower()
                    for s in libs
                ),
                libs,
            )


def bundle(folder):
    expected = {"compat": COMPAT, "sdist": SOURCE, **{k: CORE + v + ".whl" for k, v in PLATFORMS.items()}}
    require(
        {p.name for p in folder.iterdir()} == {"input-" + p for p in expected}, "missing or extra producers"
    )
    target = Path("dist")
    target.mkdir()
    for producer, name in expected.items():
        artifact = folder / ("input-" + producer) / name
        require(
            list(artifact.parent.iterdir()) == [artifact] and artifact.is_file(),
            f"missing or extra files for {producer}",
        )
        if name == SOURCE:
            check_source(artifact)
        else:
            wheel_payload(artifact)
        shutil.copyfile(artifact, target / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core", type=Path)
    parser.add_argument("--compat", type=Path)
    parser.add_argument("--profile", choices=["cpu", "cuda", "metal", "rebuilt"], default="cpu")
    parser.add_argument(
        "--installed",
        choices=["cpu", "cuda", "metal", "rebuilt", "dropin", "torch", "jax"],
        help=argparse.SUPPRESS,
    )
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--preflight", action="store_true")
    actions.add_argument("--archive", type=Path)
    actions.add_argument("--sdist", type=Path)
    actions.add_argument("--links", type=Path)
    actions.add_argument("--check-compat", type=Path)
    args = parser.parse_args()
    if args.preflight:
        preflight()
    elif args.archive:
        bundle(args.archive)
    elif args.sdist:
        check_source(args.sdist)
    elif args.links:
        links(args.links, local=args.links.name not in NATIVE_WHEELS)
    elif args.check_compat:
        require(args.check_compat.name == COMPAT, COMPAT)
        wheel_payload(args.check_compat)
    elif args.installed:
        installed(args.installed, args.core, args.profile)
    else:
        if not args.core:
            parser.error("--core is required")
        core = args.core.resolve(strict=True)
        compat = args.compat.resolve(strict=True) if args.compat else None
        links(core, local=args.profile == "rebuilt")
        if compat:
            require(compat.name == COMPAT, COMPAT)
            wheel_payload(compat)
        print(core.name, hashlib.sha256(core.read_bytes()).hexdigest())
        smoke(core, compat, args.profile)


if __name__ == "__main__":
    main()
