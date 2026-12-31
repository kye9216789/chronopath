#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
torch_python=
jax_python=
qualify_only=false
regressions=false
strict_cuda=false
jerk_only=false
cpu_wheel_dir=
if [[ $# == 1 && -d $1 ]]; then
    cpu_wheel_dir=$(cd "$1" && pwd)
    set --
elif [[ ${1:-} == --jerk-check ]]; then
    [[ $# == 3 ]] || { echo "Expected --jerk-check PYTHON BACKEND" >&2; exit 2; }
    jerk_only=true
    interpreter=$2
    jerk_backend=$3
    set --
elif [[ ${1:-} == --qualify ]]; then
    if [[ $# == 5 && $5 == --with-regressions ]]; then
        regressions=true
    elif [[ $# != 4 ]]; then
        echo "Usage: $0 --qualify PYTHON CORE_DIR COMPAT_DIR [--with-regressions]" >&2
        exit 2
    fi
    qualify_only=true
    interpreter=$2
    core_dir=$3
    compat_dir=$4
    set --
elif [[ ${1:-} == --strict-cuda ]]; then
    [[ $# -ge 2 ]] || { echo "Expected --strict-cuda CORE_DIR" >&2; exit 2; }
    strict_cuda=true
    cuda_dir=$(cd "$2" && pwd)
    shift 2
fi
while (( $# )); do
    case "$1" in
        --torch-python) torch_python=$(realpath -s "$2") ;;
        --jax-python) jax_python=$(realpath -s "$2") ;;
        *) echo "Expected --torch-python or --jax-python and a disposable venv interpreter" >&2; exit 2 ;;
    esac
    shift 2
done
case $(uname -sm) in
    "Darwin arm64")
        accelerator=metal
        export MACOSX_DEPLOYMENT_TARGET=15.0
        export CARGO_PROFILE_RELEASE_STRIP=none
        ;;
    "Linux x86_64") accelerator=cuda ;;
    "Linux aarch64")
        $qualify_only || { echo "Linux aarch64 supports qualification only" >&2; exit 2; }
        accelerator=cpu
        ;;
    *) echo "Unsupported wheel platform" >&2; exit 2 ;;
esac
d=$(mktemp -d "${TMPDIR:-/tmp}/chronopath.XXXXXXXX")
trap 'rm -rf "$d"' EXIT
check_linkage() {
    if [[ $accelerator == metal ]]; then
        otool -L "$1" | awk >&2 '{print}
            NR > 1 && /libpython|Python\.framework/ {exit 1}
            END {if (NR < 2) exit 1}'
        return
    fi
    local loader=ld-linux-x86-64.so.2
    if [[ $(uname -m) == aarch64 ]]; then loader=ld-linux-aarch64.so.1; fi
    ldd "$1" | awk -v loader="$loader" >&2 '{print; sub(/^.*\//,"",$1)}
        $1 != loader && $1 !~ /^(linux-vdso\.so\.1|libgcc_s\.so\.1|libm\.so\.6|libc\.so\.6|libdl\.so\.2|libpthread\.so\.0|librt\.so\.1)$/ || /not found/ {exit 1}
        END {if (!NR) exit 1}'
}
single_wheel() {
    local files=("$1"/*.whl)
    if [[ ${#files[@]} != 1 || ! -f ${files[0]} ]]; then
        echo "Expected exactly one wheel in $1, refusing missing or duplicate tags" >&2
        return 1
    fi
    printf '%s\n' "${files[0]}"
}
regression_tests=("$root"/bindings/tests/test_{toppra_callbacks,validation_joins}.py)
require_tests() {
    local python=$1 framework=$2
    shift 2
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTEST_PLUGINS= \
        PYTHONSAFEPATH=1 XLA_PYTHON_CLIENT_PREALLOCATE=false "$python" -I -B - "$framework" "$@" <<'PY'
import os
import sys
from importlib.util import find_spec
from pathlib import Path

if os.environ.get("PYTEST_ADDOPTS"):
    raise SystemExit("PYTEST_ADDOPTS is not permitted")

import chronopath
import pytest

framework, *modules = sys.argv[1:]
if framework == "torch":
    import torch
    assert torch.cuda.is_available() and chronopath.has_cuda()
elif framework == "jax":
    assert find_spec("torch") is None
    import jax
    assert jax.default_backend() == "gpu" and chronopath.has_cuda()
    assert not jax.config.jax_disable_jit
elif framework == "cpu":
    assert not chronopath.has_cuda()
else:
    assert framework == "compat"

class Required:
    def __init__(self):
        self.collected = {}
        self.deselected = set()
        self.forbidden = set()
        self.passed_calls = set()

    @pytest.hookimpl(tryfirst=True)
    def pytest_collection_modifyitems(self, items):
        for item in items:
            self.collected[item.nodeid] = (item.path.resolve(), item.name)

    def pytest_deselected(self, items):
        self.deselected.update(item.nodeid for item in items)

    def pytest_collectreport(self, report):
        if report.skipped or report.failed:
            self.forbidden.add(report.nodeid)

    def pytest_runtest_logreport(self, report):
        if report.skipped or report.failed or getattr(report, "wasxfail", None) is not None:
            self.forbidden.add(report.nodeid)
        elif report.when == "call" and report.passed:
            self.passed_calls.add(report.nodeid)

guard = Required()
status = pytest.main([
    "-c", os.devnull, "--rootdir=.", "--confcutdir=.",
    "-o", "addopts=",
    "-o", "python_files=test_*.py",
    "-o", "python_classes=Test*",
    "-o", "python_functions=test_*",
    "-p", "no:cacheprovider", "-q", "-rs", *modules,
], plugins=[guard])
if status:
    raise SystemExit(status)
if guard.deselected:
    raise SystemExit(f"{len(guard.deselected)} deselected: {min(guard.deselected)}")
if guard.forbidden:
    raise SystemExit(f"{len(guard.forbidden)} skipped, xfailed, xpassed or failed: {min(guard.forbidden)}")
if not guard.collected:
    raise SystemExit("No tests collected")
missing = guard.collected.keys() - guard.passed_calls
if missing:
    raise SystemExit(f"{len(missing)} missing passed calls: {min(missing)}")
passed = [guard.collected[nodeid] for nodeid in guard.passed_calls]
if framework == "compat":
    assert sum(name.startswith("test_installed_spline[") for _, name in passed) == 12
for module in modules:
    module = Path(module).resolve()
    names = {name for path, name in passed if path == module}
    assert names, f"No passed calls in {module}"
    print(f"{module.name}: {len(names)} passed")
    if module.name == "test_jerk_contract.py":
        import hashlib
        digest = hashlib.sha256(("\n".join(sorted(names))+"\n").encode()).hexdigest()
        if os.environ.get("CP_JERK_BACKEND", "cpu") in ("torch-cuda", "jax-cuda"):
            assert len(names) == 216 and sum("Native" in n for n in names) == 44
            assert digest == "fef38b60ad221460cbd5947086490b69e45e45dc673704bdffb854259fdf575c", digest
        else:
            assert len(names) == 245 and sum("Native" in n for n in names) == 73
            assert digest == "447f1aa365d7e4f70dcc1a73312a68955ccaa6583b6ec8f77c744ed8127ef475", digest
    if module.name == "test_jerk_torch.py" and framework == "torch":
        assert "test_graph_replay" in names
    if module.name == "test_jerk_jax.py":
        assert "test_jit_transforms" in names
    if module.name == "test_resident_torch.py":
        assert "test_capture" in names and any(n.startswith("test_steps[cuda-") for n in names)
    if module.name == "test_resident_jax.py":
        assert any(n.startswith("test_steps[") for n in names)
PY
}
jerk_tests=("$root"/bindings/tests/test_jerk_{contract,native}.py)
jerk_check() {
    local python=$1 backend=$2
    local suites=("${jerk_tests[@]}" "$root/bindings/tests/test_jerk_continuous.py")
    case "$backend" in
        cpu) ;;
        torch-cpu|jax-cpu) suites+=("$root/bindings/tests/test_jerk_${backend%-cpu}.py") ;;
        *) echo "Unsupported CPU jerk backend" >&2; return 2 ;;
    esac
    CP_JERK_BACKEND="$backend" JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" \
        require_tests "$python" cpu "${suites[@]}"
}
if $jerk_only; then
    jerk_check "$interpreter" "$jerk_backend"
    exit
fi
qualify() (
    local interpreter=$1 target=$2 core compat mode py
    "$interpreter" -I -S - "$target" "$3" <<'PY'
import itertools
import re
import sys
from pathlib import Path

def wheel_tags(wheel):
    parts = wheel.stem.lower().split("-")
    if (not wheel.name.endswith(".whl") or len(parts) not in (5, 6)
            or not parts[0] or not parts[1]
            or (len(parts) == 6 and not re.match(r"[0-9]", parts[2]))
            or any(not all(field.split(".")) for field in parts[-3:])):
        raise SystemExit(f"Invalid wheel filename: {wheel.name}")
    dist = re.sub(r"[-_.]+", "-", parts[0])
    py, abi, plat = parts[-3:]
    return set(itertools.product([dist], py.split("."), abi.split("."), plat.split(".")))

tag_sets = [wheel_tags(wheel) for folder in map(Path, sys.argv[1:]) for wheel in folder.glob("*.whl")]
seen = set()
for tags in tag_sets:
    if duplicate := seen & tags:
        raise SystemExit(f"Duplicate wheel tag {min(duplicate)}")
    seen.update(tags)
PY
    core=$(single_wheel "$target")
    compat=$(single_wheel "$3")
    for mode in core dropin; do
        py="$d/$(basename "$target")-$mode/bin/python"
        uv venv --python "$interpreter" "${py%/bin/python}"
        set -- "$core"
        if [[ $mode == dropin ]]; then set -- "$core" "$compat"; fi
        uv pip install --python "$py" "$@" pip pytest packaging
        "$py" -I -m pip check
        "$py" -I "$root/bindings/tests/identity.py" "$core"
        "$py" -I - "$@" <<'PY'
import hashlib
import platform
import re
import sys
from importlib import metadata, util
from pathlib import Path

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename

core = metadata.version("chronopath")
for filename, name in zip(sys.argv[1:], ("chronopath", "chronopath-toppra-compat")):
    wheel = Path(filename)
    dist, version, _, tags = parse_wheel_filename(wheel.name)
    assert dist == name and str(version) == metadata.version(name)
    assert tags.intersection(sys_tags()), tags
    assert SpecifierSet(metadata.metadata(name)["Requires-Python"]) == SpecifierSet(">=3.12,<3.13")
    requirements = [Requirement(r) for r in metadata.requires(name)]
    required = {str(r) for r in requirements if not r.marker or r.marker.evaluate({"extra": ""})}
    if name == "chronopath":
        assert all(t.interpreter == t.abi == "cp312" for t in tags), tags
        assert required == {"numpy>=1.26"}, required
        extras = {r.name: r.specifier for r in requirements if r.marker and r.marker.evaluate({"extra": "jax"})}
        assert extras == {"jax": SpecifierSet(">=0.12.0"), "jaxlib": SpecifierSet(">=0.12.0,<=0.12.2"),
                          "scipy": SpecifierSet(">=1.13")}, extras
        policy = "macosx_15_0_arm64" if platform.system() == "Darwin" else rf"manylinux_2_\d+_{platform.machine()}"
        assert all(re.fullmatch(policy, t.platform) for t in tags), tags
    else:
        assert required == {f"chronopath=={core}", "scipy>=1.13"}, required
        assert [str(t) for t in tags] == ["py3-none-any"]
    print(hashlib.sha256(wheel.read_bytes()).hexdigest(), wheel.name)
if len(sys.argv) == 2:
    assert util.find_spec("scipy") is None
    try:
        import toppra
    except ModuleNotFoundError as error:
        assert error.name == "toppra"
    else:
        raise AssertionError("core wheel leaked toppra")
else:
    import toppra
    assert toppra.__chronopath_compat__
PY
        check_linkage "$("$py" -I -c 'import chronopath._native as n; print(n.__file__)')"
        if [[ $mode == core ]]; then
            "$py" -I "$root/bindings/example.py"
        else
            require_tests "$py" compat "$root"/compat/tests/test_*.py
            if $regressions; then
                uv pip install --python "$py" jax==0.12.2
                "$py" -I -m pip check
                JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" \
                    require_tests "$py" cpu "${regression_tests[@]}"
                jerk_check "$py" cpu
            fi
        fi
    done
)
if $qualify_only; then
    qualify "$interpreter" "$core_dir" "$compat_dir"
    exit
fi
check_install() (
    local backend=$1 name=$2 python=$3
    local wheel_dir="$d/$backend"
    if $strict_cuda; then wheel_dir=$cuda_dir; fi
    shift 3
    if [[ -z $python ]]; then
        python="$d/$name/bin/python"
        uv venv --python 3.12 "$d/$name"
    else
        "$python" -I -c 'import sys, importlib.util as u
assert sys.prefix != sys.base_prefix and u.find_spec(sys.argv[1]) is None' "$2"
        export CP_COST_FRAMEWORK="$name"
        export CHRONOPATH_NVRTC_PATH
        CHRONOPATH_NVRTC_PATH=$("$python" -I -c 'import sysconfig, pathlib, sys
p, = pathlib.Path(sysconfig.get_path("purelib")).glob("nvidia/*/lib/libnvrtc.so." + sys.argv[1])
print(p)' "$1")
        export XLA_PYTHON_CLIENT_PREALLOCATE=false
        shift 2
    fi
    local wheel
    wheel=$(single_wheel "$wheel_dir")
    uv pip install --python "$python" "$wheel" pytest==9.2.0 "$@"
    "$python" -I "$root/bindings/tests/identity.py" "$wheel"
    "$python" -I -c "from chronopath import has_metal, has_cuda
import importlib.util
assert importlib.util.find_spec('toppra') is None
assert has_metal() == ('$backend' == 'metal')
assert has_cuda() == ('$backend' == 'cuda')"
    check_linkage "$("$python" -I -c 'import chronopath._native as n; print(n.__file__)')"
    "$python" -I "$root/bindings/example.py"
    set --
    if [[ $backend == cuda ]]; then
        local suites=("$root/bindings/tests/test_cuda_$name.py" "$root/bindings/tests/test_resident_$name.py" "${regression_tests[@]}")
        if [[ $name == torch ]]; then suites=("$root/bindings/tests/test_cuda.py" "${suites[@]}"); fi
        suites+=("$root/bindings/tests/test_smooth_endpoints.py" "${jerk_tests[@]}" "$root/bindings/tests/test_jerk_$name.py")
        CP_JERK_BACKEND="$name-cuda" JAX_ENABLE_X64=1 require_tests "$python" "$name" "${suites[@]}"
        if $strict_cuda; then exit 0; fi
        for file in "${suites[@]}" "$root/bindings/tests/test_cuda.py"; do set -- "$@" --ignore="$file"; done
    fi
    if [[ $name == jax ]]; then
        local host_tests=("$root"/bindings/tests/test_{jax,cpu_endpoints,prepared,validation}.py)
        JAX_PLATFORMS=cpu "$python" -I -m pytest -q -rs "${host_tests[@]}"
        for file in "${host_tests[@]}"; do set -- "$@" --ignore="$file"; done
    fi
    "$python" -I -m pytest -q -rs "$root/bindings/tests" "$@"
    if [[ $name == *full ]]; then "$python" -I "$root/bindings/transforms.py"; fi
)
check_cuda() {
    if [[ -z $torch_python && -z $jax_python ]]; then
        uv venv --python 3.12 "$d/torch"
        torch_python="$d/torch/bin/python"
        uv pip install --python "$torch_python" torch==2.16.0 --index-url https://download.pytorch.org/whl/cu132
        uv venv --python 3.12 "$d/jax"
        jax_python="$d/jax/bin/python"
        uv pip install --python "$jax_python" "jax[cuda12]==0.12.2"
    fi
    if [[ $torch_python ]]; then
        check_install cuda torch "$torch_python" 13 jax scipy nvidia-cuda-nvrtc-cu12
    fi
    if [[ $jax_python ]]; then
        check_install cuda jax "$jax_python" 12 torch scipy
    fi
}
if $strict_cuda; then
    [[ $accelerator == cuda ]] || { echo "Expected Linux x86_64" >&2; exit 2; }
    if [[ -n $torch_python || -n $jax_python ]]; then
        [[ -n $torch_python && -n $jax_python ]] || { echo "Strict CUDA requires both interpreters" >&2; exit 2; }
    fi
    check_cuda
    exit
fi
export CARGO_TARGET_DIR="$d/target"
cargo build --locked --example sensitivity
export CP_RUST="$CARGO_TARGET_DIR/debug/examples/sensitivity"
uv venv --python 3.12 "$d/build"
uv pip install --python "$d/build/bin/python" maturin==1.17.0
uv build --wheel compat --out-dir "$d/compat"
cd bindings
cargo fmt --check
for backend in cpu "$accelerator"; do
    set --
    if [[ $backend != cpu ]]; then set -- --features "$backend"; fi
    cargo clippy --locked "$@" -- -D warnings
    if [[ $backend == cpu && -n $cpu_wheel_dir ]]; then
        mkdir "$d/cpu"
        cp "$(single_wheel "$cpu_wheel_dir")" "$d/cpu/"
    else
        "$d/build/bin/maturin" build -r --locked "$@" -i "$d/build/bin/python" -o "$d/$backend"
    fi
done
cd "$d"
for backend in cpu "$accelerator"; do
    qualify "$d/build/bin/python" "$d/$backend" "$d/compat"
    if [[ -n $cpu_wheel_dir ]]; then
        jerk_check "$d/$backend-dropin/bin/python" cpu
    fi
done
check_install cpu minimal "" numpy==1.26.4
if [[ $accelerator == metal ]]; then
    check_install cpu cpu-full "" numpy==2.5.5 torch==2.16.0 jax==0.12.2 scipy
    check_install metal metal126 "" numpy==1.26.4 torch==2.16.0 scipy
    check_install metal metal-full "" numpy==2.5.5 torch==2.16.0 jax==0.12.2 scipy
else
    check_cuda
fi
py="$d/cpu-dropin/bin/python"
"$py" -I - <<'PY'
import toppra, toppra.cpp, pytest
from toppra.exceptions import SolverNotFound
assert toppra.__chronopath_compat__ is True and not toppra.cpp.bindings_loaded()
with pytest.raises(SolverNotFound):
    toppra.algorithm.TOPPRA([], toppra.PolynomialPath([[0, 1]]), solver_wrapper="seidel")
PY
"$py" -I -m pytest -q -rs "$root/bindings/tests/test_toppra_compat.py"
