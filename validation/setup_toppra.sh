#!/usr/bin/env bash
set -euo pipefail
dir=${1:?supply a scratch directory}
version=${2:-0.6.2}
case "$version" in
    0.6.2|0.6.11) ;;
    *) echo "Unsupported toppra version: $version" >&2; exit 2 ;;
esac
mkdir -p "$dir"
dir=$(cd "$dir" && pwd -P)
mkdir "$dir/env"
unset PYTHONPATH PYTHONHOME
uv venv --python 3.12 "$dir/env"
py="$dir/env/bin/python"
uv pip install --python "$py" numpy==1.26.4 scipy==1.13.1 matplotlib==3.9.2
if [[ "$version" == 0.6.2 ]]; then
    pin=adc177e79977945833b641b7ef7d9a4f1da73023
    git clone -q --depth 1 --branch v0.6.2 https://github.com/hungpham2511/toppra.git "$dir/upstream"
    test "$(git -C "$dir/upstream" rev-parse HEAD)" = "$pin"
    uv pip install --python "$py" cython==0.29.37 setuptools==75.3.0 wheel==0.45.1
    uv pip install --python "$py" --no-build-isolation --no-deps "$dir/upstream"
else
    sha256=62051b0b695fbc2738d62083f96b00129546f30443d0b2ae00aebae8a7766adc
    uv pip install --python "$py" --only-binary :all: --no-deps --require-hashes -r - <<< "toppra==$version --hash=sha256:$sha256"
fi
"$py" -I -c 'import sys, toppra, importlib.metadata as m
if m.version("toppra") != sys.argv[1]:
    raise SystemExit("Unexpected toppra version")
print(sys.argv[1], toppra.__file__)' "$version"
