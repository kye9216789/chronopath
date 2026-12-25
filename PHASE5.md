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
