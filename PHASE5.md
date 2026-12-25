# Experimental native Metal batches

## CP-19 Forward

Run `cargo test --release --locked --features metal --test metal -- --nocapture`
on macOS. The default CPU build has no Metal dependencies. The feature
builds an ARC bridge using Command Line Tools clang. Runtime compilation
uses MTLDevice with fast math disabled. The standalone metal tool was
absent on this M1 Pro. Other OS builds expose an unavailable constructor.
A missing device or compiler returns Unavailable. No fallback is run.

Metal::solve takes equal node counts with independent rows, seeds and μ.
CPU Phase I, boundedness checks and binary32 packing precede one GPU
thread per lane. It assembles time and log terms, factors the tridiagonal
Hessian, backtracks using affine log changes and checks stationarity.
Use SI units as in Phase 2. Each lane reports a result or explicit error.
The cap is 80 Newton steps, 28 trials per search, scaled gradient 4e-5
and pivot floor 1e-5 of local diagonal. Host FP64 replay checks original
row strictness, fixed nodes, scaled gradient ≤1e-4, and relative time
difference ≤2 times node count times FP32 epsilon. These are FP32
acceptance criteria, with no change to CPU tolerances. They provide
no time-gap or inter-sample proof. Nonrepresentable fixed nodes,
eliminated constant rows, failed phase I or unbounded inputs are
unsupported. Limits are 1024 nodes, 8192 rows, 65536 lanes and 256 MiB
of requested state plus I/O buffers. Counts exclude driver overhead.

For uniform unit paths, rest endpoints, |u|≤1 with first upper limit
1+(lane mod 4)/16, μ=.02 s, (stages,batch)=(2,1),(8,5),(16,32),(32,4),
39 valid lanes converged and three NaN lanes failed independently.
Max absolute x and time differences versus CPU FP64 were 2.483e-6
m²/s² and 7.755e-7 s, replay residual 3.183e-5. Shared buffers used
244, 3740, 45440 and 11056 requested bytes respectively. An additional
nonuniform path with a moving boundary, right velocity cap and mixed
signed row returned identical profiles on either side of two rejected
lanes. Tests replay original rows. Large grids, extreme dynamic range
and other device families remain unqualified.

## CP-20 Implicit products

Use the CP-19 command. Batch owns its shared MTLBuffer of final factors
and an immutable association with the compiled device. Calls use the same
fixed-grid and fixed-μ contract as Phase 3. The device computes the mixed
row blocks, cross terms and direct output derivatives from the saved state.
No solution or factors are uploaded for a product. Each synchronous call
uploads and reads back one padded I/O block per lane, including status,
fixed, row, x, u and time slots. Failed forward lanes and malformed product
lanes are masked before dispatch. Input length mismatch at batch level is
an error. A NaN in one lane never supplies a seed or loss to another.

The signed inverse-row-sum check uses the diagonally scaled free Hessian,
with condition cutoff 2896 (about 1/√ε32). The raw unscaled test rejected
the otherwise accurate 32-stage fixture. The device reuses the original
LDLT by multiplying the signed RHS and solution by √diag for this check.
It also checks the derivative system residual against 128ε32 times the
maximum absolute row contribution sum. The CPU extended-exponent path
is not implemented in Metal. Extreme scale, cancellation and underflow
of small tails are outside the validated range.

At 2, 8, 16 and 32 stages, sparse and dense products versus CPU FP64
had maximum absolute component differences 2.261e-6 JVP and 1.771e-7
VJP, transpose mismatch 4.104e-8. Alternating JVP/VJP/JVP reproduced
the same x derivatives exactly. On the nonuniform right-row fixture
moving both prescribed speeds, maximum VJP component error was 1.192e-6.
Independent central re-solves at h=1/64, 1/256, 1/1024 gave these
maximum profile/control/time and scalar loss errors, respectively.

| h | CPU FP64 forward | CPU loss | Metal forward | Metal loss |
|---|---:|---:|---:|---:|
|1/64|8.21e-5|1.12e-4|9.27e-5|1.22e-4|
|1/256|5.90e-6|8.08e-6|2.08e-5|3.29e-5|
|1/1024|1.15e-6|1.61e-6|1.66e-5|9.12e-6|

These are mixed-unit absolute maxima on the specified inputs. The
nonuniform product took 100 bytes each way and 396 shared buffer bytes
including resident state. Results are observed on this device only.

## CP-21 Synchronized benchmark

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 cargo run --release --locked --features metal --example metal_bench
cargo fmt --check
cargo clippy --locked --all-targets --features metal -- -D warnings
cargo test --locked
cargo test --locked --features metal
cargo test --release --locked --features metal
```

Measured on one Apple M1 Pro (16 GPU cores, 10 CPU cores, 16 GiB
unified memory, Metal recommended working set 12,713,115,648 bytes),
macOS 27.3 build 26C62, arm64 Rust 1.90.0, release defaults.
One sequential host thread, no BLAS or Rayon, no core pinning. Runtime
pipeline compilation, fixture generation and result comparisons are
outside timing. Three warmups then eleven paired repetitions, CPU
forward only, CPU linearization and products, then GPU solve and
products in that order. No thermal or background load controls.
Each device command contains one dispatch and waits for completion.
Device time is Metal GPUEndTime minus GPUStartTime, including command
overhead, without host preparation or explicit host copies. Wall time
uses Instant and includes allocations, host packing, Phase I, transfers,
synchronization, FP64 replay and output conversion. All use identical
CP-19 inputs, direction [.1,.2,−.3,.4] on every row, fixed tangents
zero and loss T. CPU uses its original FP64 tolerances and exact local
mixed block preparation. GPU performs mixed products on demand at
FP32 precision. Host FP64 validation does not constitute a mixed
precision Newton mode. Device FP64, FP16, iterative mixed precision
and CPU FP32 modes are unavailable in this implementation.

Measured batch medians in microseconds for μ=.02 s. Totals include
one solve and one JVP and VJP. CPU forward-only is a separate run.

| stages | lanes | CPU forward | GPU forward wall | device forward | CPU total | GPU total |
|---:|---:|---:|---:|---:|---:|---:|
|2|1|19|654|405|156|1234|
|8|1|116|1885|1520|1010|2671|
|8|32|3425|5789|1981|28510|6581|
|16|32|7383|11047|3183|59742|12122|
|32|8|4152|8802|4002|30759|10197|

CPU forward-only won all five comparisons. Larger batches favored
Metal for the combined workflow. The CPU setup includes expensive
exact preparation, so total ratios cannot be attributed solely to GPU
arithmetic. The samples establish no general crossover threshold.
Across 814 repeated lanes CPU and GPU reported zero failures. Maximum
absolute x, T, JVP and VJP differences were 2.483e-6, 7.755e-7 s,
5.957e-6 and 5.652e-7. At μ=1e-6 s, 16 stages and 4 lanes, CPU
converged but Metal stalled on 44/44 runs. Both products propagated
those failures. The timings there are failure costs and NaN indicates
no comparable output. No retry, precision switch or tolerance change.

validation/metal.txt gives p10/median/p90 (sorted indices 1,5,9) per
operation. Failure counts are CPU workflow, GPU forward, JVP and VJP.
Maxima are x, seconds, JVP, VJP, FP64 stationarity. Bytes are forward
upload and readback, per-product upload and readback, peak requested
simultaneous MTLBuffer bytes. They count memcpy payloads in unified
memory, excluding 16 inline dimension bytes per dispatch, driver
allocations and CPU containers. No discrete bus traffic or process
peak memory is inferred. At 16 stages ×32, 42,752+2,688 forward
bytes and twice 14,848+14,848 product bytes give 104,832 copied bytes
per workflow, with 57,600 simultaneous buffer bytes.

Default 60 Rust tests and feature-enabled 65 tests in both debug and
release passed. Phase 0's 17 tests and Phase 1–4 reference checks,
including official TOPPRA, LP, LDLT, sensitivity and dynamics, reproduced
the earlier outputs. Timings vary by run. No deployment claim.
