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
