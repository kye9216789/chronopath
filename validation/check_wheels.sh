#!/bin/bash
# Local release evidence on the tested arm64 macOS toolchain. No uploads.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
d=$(mktemp -d)
echo "Local validation directory $d"
cargo build --locked --example sensitivity
export CP_RUST="$root/target/debug/examples/sensitivity"
export SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk
export RUSTFLAGS="-C link-arg=-fuse-ld=$(rustc --print sysroot)/lib/rustlib/aarch64-apple-darwin/bin/gcc-ld/ld64.lld"
export CARGO_TARGET_DIR="$d/target"
uv venv --python 3.12 "$d/build"
uv pip install --python "$d/build/bin/python" maturin==1.17.0
cd bindings
cargo fmt --check
for backend in cpu metal; do
    if [[ $backend == metal ]]; then
        cargo clippy --locked --features metal -- -D warnings
        "$d/build/bin/maturin" build -r --locked --features metal -i "$d/build/bin/python" -o "$d/$backend"
    else
        cargo clippy --locked -- -D warnings
        "$d/build/bin/maturin" build -r --locked -i "$d/build/bin/python" -o "$d/$backend"
    fi
done
cd "$d"
check_install() {
    local backend=$1 name=$2
    shift 2
    local python="$d/$name/bin/python"
    uv venv --python 3.12 "$d/$name"
    uv pip install --python "$python" "$d/$backend"/*.whl pytest==9.2.0 "$@"
    "$python" -I "$root/bindings/tests/identity.py" "$d/$backend"/*.whl
    "$python" -I -c "from chronopath import has_metal; assert has_metal() == ('$backend' == 'metal')"
    "$python" -I "$root/bindings/example.py"
    "$python" -I -m pytest -qs "$root/bindings/tests"
    if [[ $name == *full ]]; then
        "$python" -I "$root/bindings/transforms.py"
    fi
}
check_install cpu minimal numpy==1.26.4
check_install cpu cpu-full numpy==2.5.5 torch==2.16.0 jax==0.12.2
check_install metal metal126 numpy==1.26.4 torch==2.16.0
check_install metal metal-full numpy==2.5.5 torch==2.16.0 jax==0.12.2
