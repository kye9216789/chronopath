# Python bindings and first-order transforms

## CP-22 Installation and contract

The separate bindings crate pins PyO3 0.30.1 and links the local core.
The default wheel needs only NumPy. Metal is an explicit build feature.
The following reproduces the clean install on arm64 macOS 27.3, M1 Pro,
Rust 1.90.0. The installed default ld-27200 produced a dylib rejected by
dyld for a misaligned LINKEDIT string pool. Use the installed 26.5 SDK
with rust-lld on this machine. Rust 1.90 lld cannot parse the newer
27.3 SDK stubs. These two exports are local build workarounds.

```sh
root=$PWD
d=$(mktemp -d)
uv venv --python 3.12 "$d/env"
export PATH="$d/env/bin:$PATH"
uv pip install --python "$d/env/bin/python" maturin==1.17.0 numpy==2.5.5 pytest==9.2.0
cargo build --locked --example sensitivity
export CP_RUST="$root/target/debug/examples/sensitivity"
export SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk
export RUSTFLAGS="-C link-arg=-fuse-ld=$(rustc --print sysroot)/lib/rustlib/aarch64-apple-darwin/bin/gcc-ld/ld64.lld"
cd bindings
maturin build -r --locked --features metal -i "$d/env/bin/python" -o "$d/wheels"
uv pip install --python "$d/env/bin/python" --no-deps "$d"/wheels/*.whl
cd "$d"
python -I "$root/bindings/tests/identity.py" "$d"/wheels/*.whl
python -I "$root/bindings/example.py"
python -I -m pytest -q "$root/bindings/tests/test_binding.py"
```

Repeat without --features metal in another empty environment for CPU only.
The wheel names coincide, so keep the output directories separate.
CPython 3.12.9, built and imported extension SHA256 at CP-22, verified
byte for byte against each wheel by identity.py

- CPU 25858a2a7c258225b4ea06f1a024c6c5bc645b12a86355650162274604272efd
- Metal 795a3a6f2fa849c46a1531cf5ae14a944e6f290c242d6c4fc268e4cf4844d89f

Problem fixes nodes, free/stop/positive fixed kinds, stage-ordered
(stage,right) row positions, μ and backend. Pack positive fixed x
values in node order then each row's a,b,lower,upper. Solve returns
[x nodes, u stages, seconds], JVP the same layout and VJP parameter
order. A single vector or nonempty leading batch is allowed. CPU
requires native NumPy float64, Metal float32. Host copies traverse
logical strides, PyO3 owns Rust vectors and outputs own their memory.
No zero-copy or asynchronous lifetime is required. Each product
re-solves the immutable problem. Metal runs a fresh native batch,
reuses factors within the call and synchronizes before returning.
has_metal indicates compilation, not device availability.

Result carries per-lane status, diagnostics and budget. Failed lanes
without a profile have NaN output. Finite early iterates retain their
nonconverged status. require() raises on any failed lane. Convergence
does not promise derivative eligibility. Budget assessment is CPU-only
and never overrides stationarity. Backend and input layout errors raise.
Metal retains its own convergence settings and Phase 5 restrictions.

Four tests passed in each wheel. Direct Rust sensitivity example
comparisons matched exactly for 14 JVP axes, a mixed VJP and 15
switch fixtures. Tests include negative and zero strides, collected
input storage, shape and dtype errors, mixed invalid lanes, loose
convergence and IterationLimit with Met. The real Metal two-stage
comparison passed 1e-5 absolute tolerance, while the 16-stage μ=1e-6
stall propagated through JVP. No other platform ABI was tested.

## CP-23 PyTorch

Install torch==2.16.0 in the test environment (optional extra torch).
Run `python -I -m pytest -qs "$root/bindings/tests/test_torch.py"`.
chronopath.torch.solve(spec,p) is an eager custom autograd Function.
CPU float64 uses the Rust CPU solver. CPU or MPS float32 requires the
explicit metal backend. It copies tensors through CPU NumPy and returns
to the input device. MPS does not share a command queue with the native
solver. There is no CUDA or implicit CPU fallback. Input version tracking
guards mutation. Backward re-solves with the original inputs and requests
the Rust VJP. create_graph=True is rejected. No torch.func, compilation,
forward AD or higher-order support is claimed.

The strict call raises on a failed forward. solve_with_status returns
(values, converged) with NaNs for failed lanes. Select valid lanes before
forming the loss. Failed lanes require zero cotangent and receive zero
gradient. A failed VJP on a converged lane raises, even for a loose
forward tolerance. Status alone never promises derivative eligibility.

All four PyTorch tests passed. FP64 gradcheck used eps=1e-5, atol=1e-8,
rtol=1e-6 on the coupled Phase 3 fixture. Seed 2301, four independent
normalized directions per h, fresh forward loss differences at
1e-3, 1e-4, 1e-5, 1e-6 gave maximum absolute errors 7.89e-7,
3.08e-8, 4.28e-11, 5.49e-10. Both CPU-staged Metal and actual MPS
tensor time gradients differed from CPU FP64 by at most 6.38e-8 on
the two-stage fixture. Strided batch isolation, mutation, invalid
device/dtype, loose tolerance and higher-order rejection were tested.
