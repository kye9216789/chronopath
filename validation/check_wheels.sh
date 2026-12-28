#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
torch_python=
jax_python=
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
        ldd "$so" | tee /dev/stderr | awk '{sub(/^.*\//,"",$1)}
            $1 !~ /^(linux-vdso\.so\.1|libgcc_s\.so\.1|libm\.so\.6|libc\.so\.6|ld-linux-x86-64\.so\.2)$/ || /not found/ {exit 1}
            END {if (!NR) exit 1}'
    fi
    "$python" -I "$root/bindings/example.py"
    set --
    if [[ $backend == cuda ]]; then
        "$python" -I -m pytest -q -rs "$root/bindings/tests/test_cuda.py"
        set -- --ignore="$root/bindings/tests/test_cuda.py"
    fi
    if [[ $name == jax ]]; then
        local host_tests=("$root"/bindings/tests/test_{jax,cpu_endpoints,prepared}.py)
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
        check_install cuda torch "$torch_python" 13 'import torch; assert torch.cuda.is_available()' jax
    fi
    if [[ $jax_python ]]; then
        check_install cuda jax "$jax_python" 12 'import jax; assert jax.devices("gpu")' torch
    fi
fi
uv venv --python 3.12 "$d/dropin"
py="$d/dropin/bin/python"
uv pip install --python "$py" "$d/cpu"/*.whl "$d/compat"/*.whl pytest
"$py" -I - <<'PY'
import toppra, toppra.cpp, pytest
from toppra.exceptions import SolverNotFound
assert toppra.__chronopath_compat__ is True and not toppra.cpp.bindings_loaded()
with pytest.raises(SolverNotFound):
    toppra.algorithm.TOPPRA([], toppra.PolynomialPath([[0, 1]]), solver_wrapper="seidel")
PY
"$py" -I -m pytest -q -rs "$root/compat/tests" "$root/bindings/tests/test_toppra_compat.py"
