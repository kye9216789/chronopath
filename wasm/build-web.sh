#!/bin/sh
set -eu
cd "$(dirname "$0")"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/target}"
out="${1:-pkg}"
cargo build --locked --target wasm32-unknown-unknown --release
wasm-bindgen --target web --out-dir "$out" "$CARGO_TARGET_DIR/wasm32-unknown-unknown/release/chronopath_wasm.wasm"
cat web.js >> "$out/chronopath_wasm.js"
cat web.d.ts >> "$out/chronopath_wasm.d.ts"
