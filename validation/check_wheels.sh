#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
torch_python=
jax_python=
qualify_only=false
if [[ ${1:-} == --qualify ]]; then
    [[ $# == 4 ]] || { echo "Usage: $0 --qualify PYTHON CORE_DIR COMPAT_DIR" >&2; exit 2; }
    qualify_only=true
    interpreter=$2
    core_dir=$3
    compat_dir=$4
    shift 4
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
    *) echo "Unsupported wheel platform" >&2; exit 2 ;;
esac
d=$(mktemp -d "${TMPDIR:-/tmp}/chronopath.XXXXXXXX")
trap 'rm -rf "$d"' EXIT
check_linkage() {
    ldd "$1" | awk >&2 '{print; sub(/^.*\//,"",$1)}
        $1 !~ /^(linux-vdso\.so\.1|libgcc_s\.so\.1|libm\.so\.6|libc\.so\.6|ld-linux-x86-64\.so\.2)$/ || /not found/ {exit 1}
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
from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename

core = metadata.version("chronopath")
for filename, name in zip(sys.argv[1:], ("chronopath", "chronopath-toppra-compat")):
    wheel = Path(filename)
    dist, version, _, tags = parse_wheel_filename(wheel.name)
    assert dist == name and str(version) == metadata.version(name)
    assert tags.intersection(sys_tags()), tags
    requirements = [Requirement(r) for r in metadata.requires(name)]
    required = {str(r) for r in requirements if not r.marker or r.marker.evaluate({"extra": ""})}
    if name == "chronopath":
        assert required == {"numpy>=1.26"}, required
        policy = "macosx_15_0_arm64" if platform.system() == "Darwin" else r"manylinux_2_\d+_x86_64"
        assert all(re.fullmatch(policy, t.platform) for t in tags), tags
    else:
        assert required == {f"chronopath=={core}", "scipy"}, required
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
        if [[ $accelerator == cuda ]]; then
            check_linkage "$("$py" -I -c 'import chronopath._native as n; print(n.__file__)')"
        fi
        if [[ $mode == core ]]; then
            "$py" -I "$root/bindings/example.py"
        else
            "$py" -I -B -m pytest -p no:cacheprovider -q -rs --junitxml="$d/results.xml" "$root/compat/tests"
            "$py" -I -c 'import sys, xml.etree.ElementTree as ET
cases = ET.parse(sys.argv[1]).findall(".//testcase")
assert len([c for c in cases if c.get("name").startswith("test_installed_spline[")]) == 12
assert not any(c.find("skipped") is not None for c in cases)' "$d/results.xml"
        fi
    done
)
if $qualify_only; then
    qualify "$interpreter" "$core_dir" "$compat_dir"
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
    "$d/build/bin/maturin" build -r --locked "$@" -i "$d/build/bin/python" -o "$d/$backend"
done
cd "$d"
for backend in cpu "$accelerator"; do
    qualify "$d/build/bin/python" "$d/$backend" "$d/compat"
done
check_install() (
    local backend=$1 name=$2 python=$3
    shift 3
    if [[ -z $python ]]; then
        python="$d/$name/bin/python"
        uv venv --python 3.12 "$d/$name"
    else
        "$python" -I -c 'import sys, importlib.util as u
assert sys.prefix != sys.base_prefix and u.find_spec(sys.argv[1]) is None' "$3"
        export CP_COST_FRAMEWORK="$name"
        export CHRONOPATH_NVRTC_PATH
        CHRONOPATH_NVRTC_PATH=$("$python" -I -c 'import sysconfig, pathlib, sys
p, = pathlib.Path(sysconfig.get_path("purelib")).glob("nvidia/*/lib/libnvrtc.so." + sys.argv[1])
print(p)' "$1")
        export XLA_PYTHON_CLIENT_PREALLOCATE=false
        "$python" -I -c "$2"
        shift 3
    fi
    uv pip install --python "$python" "$d/$backend"/*.whl pytest==9.2.0 "$@"
    "$python" -I "$root/bindings/tests/identity.py" "$d/$backend"/*.whl
    "$python" -I -c "from chronopath import has_metal, has_cuda
import importlib.util
assert importlib.util.find_spec('toppra') is None
assert has_metal() == ('$backend' == 'metal')
assert has_cuda() == ('$backend' == 'cuda')"
    if [[ $accelerator == cuda ]]; then
        so=$("$python" -I -c 'import chronopath._native as n; print(n.__file__)')
        check_linkage "$so"
    fi
    "$python" -I "$root/bindings/example.py"
    set --
    if [[ $backend == cuda ]]; then
        "$python" -I -m pytest -q -rs "$root/bindings/tests/test_cuda.py"
        set -- --ignore="$root/bindings/tests/test_cuda.py"
    fi
    if [[ $name == jax ]]; then
        local host_tests=("$root"/bindings/tests/test_{jax,cpu_endpoints,prepared,validation}.py)
        JAX_PLATFORMS=cpu "$python" -I -m pytest -q -rs "${host_tests[@]}"
        for file in "${host_tests[@]}"; do set -- "$@" --ignore="$file"; done
    fi
    "$python" -I -m pytest -q -rs "$root/bindings/tests" "$@"
    if [[ $name == *full ]]; then "$python" -I "$root/bindings/transforms.py"; fi
)
check_install cpu minimal "" numpy==1.26.4
if [[ $accelerator == metal ]]; then
    check_install cpu cpu-full "" numpy==2.5.5 torch==2.16.0 jax==0.12.2 scipy
    check_install metal metal126 "" numpy==1.26.4 torch==2.16.0 scipy
    check_install metal metal-full "" numpy==2.5.5 torch==2.16.0 jax==0.12.2 scipy
else
    if [[ -z $torch_python && -z $jax_python ]]; then
        uv venv --python 3.12 "$d/torch"
        torch_python="$d/torch/bin/python"
        uv pip install --python "$torch_python" torch==2.16.0 --index-url https://download.pytorch.org/whl/cu132
        uv venv --python 3.12 "$d/jax"
        jax_python="$d/jax/bin/python"
        uv pip install --python "$jax_python" "jax[cuda12]==0.12.2"
    fi
    if [[ $torch_python ]]; then
        check_install cuda torch "$torch_python" 13 'import torch; assert torch.cuda.is_available()' jax scipy
    fi
    if [[ $jax_python ]]; then
        check_install cuda jax "$jax_python" 12 'import jax; assert jax.devices("gpu")' torch scipy
    fi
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
