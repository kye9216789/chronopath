#!/bin/sh
# Run from repo root. Keep official sources and dependencies out of the crate.
set -eu
dir=${1:?supply an empty scratch directory}
pin=adc177e79977945833b641b7ef7d9a4f1da73023
mkdir -p "$dir"
git clone -q --depth 1 --branch v0.6.2 https://github.com/hungpham2511/toppra.git "$dir/upstream"
test "$(git -C "$dir/upstream" rev-parse HEAD)" = "$pin"
uv venv --python 3.11 "$dir/env"
py="$dir/env/bin/python"
uv pip install --python "$py" numpy==1.26.4 scipy==1.13.1 matplotlib==3.9.2 cython==0.29.37 setuptools==75.3.0 wheel==0.45.1
uv pip install --python "$py" --no-build-isolation --no-deps "$dir/upstream"
"$py" -c 'import toppra; print(toppra.__file__)'
