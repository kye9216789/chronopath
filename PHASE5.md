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

## CP-28 Positive row scaling

Base `6d894fbdd79fd99074974669bcae8cc5af87a417`, M1 Pro arm64,
Rust 1.90.0, Python 3.12.9, NumPy 2.5.5, Torch 2.16.0, JAX 0.12.2.
The 11 cases in `bindings/tests/test_metal_scale.py` all failed against
the isolated base wheel. For two Left rows [1,0,-1,1], stops at 0 and 1,
free node at .5, μ=.02, multiply the first row by K and its upper bound
by θ. At θ=1, K=2^65 and 2^80, forward converged and both products
reported Ok but the time JVP, chained VJP and MPS backward were zero.
Even at 2^60 the chained derivative was about -0.500838.

The unweighted inverse-square slack terms could flush or overflow before
meeting their row coefficients. The device now uses coefficient/slack
ratios in diagonal, off-diagonal and mixed terms. Packing changes units
by an exact power of two when all entries stay normal or zero, protecting
line-search displacements too. The stage and endpoint share one exact
integer slot so the scale fits in the existing buffer. Since scaling
adds a constant to the barrier, hold the units fixed for differentiation.
Multiply row directions and returned row adjoints by that same factor.
Moving boundary terms use the invariant curvature. For large normalized
directions the device scales the entire RHS once, including preceding
rows, and restores solution units after the residual check.

### Reproduction and observations

Run the following in each checkout with a distinct empty temporary
directory D. Use the revised Python test file against both wheels.
The SDK and linker exports follow validation/check_wheels.sh.

```sh
cargo fmt --check && cargo fmt --manifest-path bindings/Cargo.toml --check
cargo clippy --locked --all-targets --features metal -- -D warnings
cargo clippy --manifest-path bindings/Cargo.toml --locked --features metal -- -D warnings
cargo test --locked
cargo test --release --locked --features metal
cargo run --release --locked --features metal --example metal_bench
cargo build --locked --example sensitivity
export CP_RUST="$PWD/target/debug/examples/sensitivity"
export SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk
export RUSTFLAGS="-C link-arg=-fuse-ld=$(rustc --print sysroot)/lib/rustlib/aarch64-apple-darwin/bin/gcc-ld/ld64.lld"
uv venv --python 3.12 "$D/env"
p="$D/env/bin/python"
uv pip install --python "$p" maturin==1.17.0
(cd bindings && CARGO_TARGET_DIR="$D/target" "$D/env/bin/maturin" build -r --locked --features metal -i "$p" -o "$D")
uv pip install --python "$p" "$D"/*.whl pytest==9.2.0 numpy==2.5.5 torch==2.16.0 jax==0.12.2
"$p" -I bindings/tests/identity.py "$D"/*.whl
"$p" -I -m pytest -qs bindings/tests
```

Rust checks passed, Python 28 passed. Identity checked installed bytes
against each archive (Metal enabled). SHA-256 values in base/fixed order:

- Wheel `5b5ae7f815c0c66e4962d2c5aa3c9aba99b33e89bd6f02ad70a40c8ca53f282b` / `a36c8f61f688e9816c4889496940f9599daec4e89569510204eaeeb1fa00f895`
- Loaded `d949c0d65a1f821656a46317d33fa83b3d66c6464eee9ee2af7a79743663abe4` / `835b842f6935ea18cd576fa2711e9e5a3557ca73829cc7c39a811ce04020bc8b`

The 70-digit scalar bisection and implicit derivative give
-0.5007563823535911. Sample maxima of absolute error in chained units
were 5.89e-10 JVP and 5.91e-8 VJP/MPS. Across both signs and sides,
all eight columns and the time pullback differed from CPU FP64 by at
most 6.38e-8. On the nonuniform moving-boundary fixture the maxima
were 1.277e-6 and 1.252e-6. The 1e-5 absolute budget is in original
units after chaining, matching the existing small Torch fixture.

| Metal re-solve h | absolute error vs derivative | vs Decimal secant |
|---|---:|---:|
| 1/64 | 2.3031e-3 | 3.40e-6 |
| 1/256 | 1.5915e-4 | 4.27e-6 |
| 1/1024 | 9.811e-5 | 8.84e-5 |

The coarse secant has truncation error even in Decimal. Check all
secants within 3e-4 (roughly one FP32 time ULP per side divided by
the smallest step), and the two finer derivatives within 1e-3.
The negative perturbation at 2^-126 is subnormal and explicitly
Unsupported. At 2^114 the lower-bound adjoint leaves normal range,
so the full pullback reports Numerical even though the chained upper
JVP still works. A time weight of 16 at 2^-126 overflows the pullback.
The tests check neighboring lanes and unit directions separately.

ABBA order, two process medians per build, 3 warmups and 11 samples
each, μ=.02. Times in microseconds from metal_bench, including host
setup in total. Frequency variation was substantial on short batches.

| stages × batch | total base → fixed | device forward | device JVP | device VJP |
|---|---|---|---|---|
| 8 × 32 | 6788/6871 → 6900/7031 | 2078/2080 → 2067/2064 | 217/212 → 234/229 | 193/194 → 197/198 |
| 16 × 32 | 12328/12499 → 12299/12542 | 3180/3212 → 3154/3177 | 385/377 → 422/397 | 343/344 → 343/341 |
| 32 × 8 | 11224/11545 → 11656/11945 | 5261/5263 → 5285/5443 | 502/529 → 660/636 | 469/464 → 551/548 |

The longest case showed roughly 4% extra total time and higher
device product costs. All ordinary benchmark lanes succeeded. The
existing μ=1e-6 stress case still stalled on 44/44 runs in both builds.
No general extended-exponent arithmetic, guarantee for arbitrary
within-row dynamic range, extreme seeds, cancellation, subnormal
tails, or measurements on other GPU families.

### CP-28 follow-up after Helium R1

On 6101aa954fba332980f43344e22f7798bf493af1 the reverse mixed terms
could flush before either the slack division or the row unit change.
Ten of the eleven new tests in `bindings/tests/test_metal_product_range.py`
failed against the verified R1 wheel above. The remaining test caught
a false rejection in an intermediate revision when a tiny contribution
was unrepresentable on its own but the sum was normal.

The packing loop tags losses below 2^-64 in magnitude. The Metal device
lifts these terms by 2^64 before assembly, bringing minimum normal inputs
to 2^-62. Mixed losses use separate solves with the same factors and
residual criterion. Restore units at the end, rounding subnormal tails
of lifted contributions in units of 2^-149 directly into the output
buffer. This preserves e.g. the normal first row and subnormal second-row
tail together. The existing normal-input rule and rejection of out-of-range
ordinary row conversions remain. No change to the forward solver.

For JVPs the previous global 2^-32 rescaling could erase earlier RHS
terms, fixed directions or subsequent seeds. Directions at or above
2^96 in normalized row units now have their own RHS with 32 bits of
headroom, using the otherwise empty output slots. A second solve runs
only when needed. The device combines both solutions before evaluating
the output derivatives. The ordinary path uses directional row values
and slopes directly, avoiding the old pair of four-column products.

#### Accuracy and range checks

Same hardware, versions and commands as above. Both Rust test commands,
formatting, clippy and Ruff on the new file passed. The isolated release
Metal wheel passed 39 Python tests including JAX and actual MPS backward.
Wheel SHA-256 `192edf62e7381b993a2a368fe2570896eb014ed931d7214f8eae987eed953e9c`,
loaded extension `d1de3f76bb8215e94bec4eeb60f51771017d60f637f15564cae03c5e3d558059`
matched archive bytes under python -I.

For the first row [a,b,lo,hi], d=a+b on Right and d=a on Left.
Independently bisect on (0,min(1,hi/d)) for 255 steps in Decimal(80)
using the sign of
`-1/(x sqrt(x)) - μ/x + μ(1/(1-x)-1/(1+x)+d/(hi-dx)-d/(dx-lo))`.
Central differences of 2/sqrt(x) at h=2^-50 for each unit-row column,
multiplied by w/K, gave the raw references in the regression.
CPU FP64 at tolerance 1e-12 differed by at most 1.07e-14 relative
on nonzero normal columns. Metal and MPS max relative errors were
1.60e-6 Left and 3.06e-6 Right, with rtol 1e-5 and one subnormal
quantum absolute allowance. Raw and chained derivatives are separate tests.

| log2 K | log2 w | raw column | FP64 | Metal |
|---|---|---|---:|---:|
| -126 | -121 | upper | -16.02420424 | -16.0242023 |
| -126 | -115 | lower | -0.352773574 | -0.352773011 |
| -80 | -120 | Right b=1/16 before scaling, hi=2, b column | 6.42494136e-16 | 6.42496090e-16 |
| 0 | -121 | upper | -1.88363616e-37 | -1.88363593e-37 |

Additional sweep used log2 w from -126 through 1 and log2 K in
{-126,-120,-80,-64,-16,0,16,64,80,113,114,126}, excluding Right -126
where b is a subnormal input. Of 2944 lanes, 1844 returned Ok.
All 1631 lanes with only normal or zero reference components succeeded.
Worst relative error on normal components of accepted lanes was 3.14e-6.
The rest include tails outside the supported conversion range.
A weight of 16 at K=2^-126 remains Numerical and subnormal input is
Unsupported. Signed and zero losses, mixed fixed and row seeds and two
independent blocks with both large and tiny nonzero outputs passed.
The original θ witness still had max absolute chained error 5.91e-8.

#### Paired timing checks

R1 and follow-up release builds, ABBA order on M1 Pro, μ=.02.
The original metal_bench command gave these process medians in µs.
Clock drift is visible even in the unchanged forward path.

| stages × batch | total R1 → follow-up | device forward | device JVP | device VJP |
|---|---|---|---|---|
| 8 × 32 | 6741/6801 → 6480/5946 | 2058/1953 → 2063/1253 | 227/215 → 167/133 | 198/164 → 143/113 |
| 16 × 32 | 10359/11607 → 12032/10992 | 1409/2084 → 2546/1952 | 173/255 → 225/289 | 160/215 → 188/242 |
| 32 × 8 | 7416/9371 → 11037/9441 | 1636/3112 → 4279/3194 | 221/419 → 458/350 | 185/344 → 371/285 |

To isolate ordinary product costs, reuse one successful batch per shape
with the same metal_bench inputs, directions and time loss. Alternate
JVP then VJP for 20 warmups and 101 measured pairs, checking every
lane and taking the median of each device_seconds series. ABBA device
medians (µs) were as follows.

| stages × batch | JVP R1 → follow-up | VJP R1 → follow-up |
|---|---|---|
| 8 × 32 | 148/84 → 74/77 | 127/73 → 64/65 |
| 16 × 32 | 243/147 → 127/129 | 188/118 → 101/104 |
| 32 × 8 | 242/241 → 197/200 | 184/182 → 152/153 |

All ordinary lanes succeeded. The existing μ=1e-6 stress case still
stalled 44/44 in both builds. No general speedup claim, bound on
cancellation, coverage of every dynamic range within a row, guarantee
for subnormal arithmetic after downstream MPS operations, or other
device qualification. Mixed passes can cost a second solve.

### CP-28 follow-up after Neon R1

Base `8434efeed8e32b529c9d5fdd278ade129016268e`, same M1 Pro and
commands as the preceding checks. Nine tests in test_metal_product_range.py
failed on its verified wheel. Tight rows amplified the direction by up
to two inverse slacks. Selecting a scale from the direction alone missed
this gain. With both bounds ±.001, slope 1, μ=.02 and a unit first
stored upper direction, e=-95 through -89 failed between successful
neighbors -96 and -88.

The Metal JVP now routes by each endpoint's actual mixed RHS contribution.
Below 2^108 there are 20 exponent bits left for summing up to 8192 rows
and forming the residual. Larger terms use a second RHS in units of
2^96, leaving at least 2^12 for a finite contribution at the transition.
Nonfinite terms are recomputed after changing direction units, with the
row factor applied in an order that avoids overflow. Both solves reuse
the same factors and residual check. A stopped endpoint's b column is
exactly null, so its tangent is omitted before conversion. Assembly and
line search reject nonfinite slacks. The final successful assembly checks
the same immutable row and x data used by both products. The extreme
Right fixture with b=1.9×2^127 now reports Numerical before host replay
(previously Audit). Ordinary neighbors still succeed.

#### Range and independent checks

- Isolated Metal wheel SHA-256 `cc838e55cf1ff1f259f501074fbe01a8eb34656aaec2c6f50c60d65e804cc178`.
  Installed extension `fa228295dd77c0da31b7f7a6e4ca7c97923d7c4528a05568603414d31bece989`
  matched archive bytes with python -I. All 54 Python tests passed,
  including actual MPS and JAX. Rust CPU debug and release Metal suites,
  both manifests' formatting and Metal clippy, and Ruff on the new
  regression file passed.
- For B=FP32(.001), first upper H in unscaled units, bisect the scalar
  stationarity equation from the earlier check with the barrier term
  μ(1/(B-x)+1/(H-x)-2/(B+x)). Use Decimal(80), 254 steps and central
  re-solves of T=2/sqrt(x) at H=B±B×2^-55. Divide by K to differentiate
  the stored upper. At e=-95, reference -6.263546971291233e32, FP64
  -6.2635469712912344e32 and Metal -6.263547962045422e32 (1.582e-7
  relative). Actual FP32 re-solves with relative perturbations
  2^(-6,-8,-10,-12) gave relative errors 1.184e-2, 2.799e-3, 1.454e-4,
  1.411e-4 against the derivative, and 5.48e-6, 2.38e-6, 3.03e-4,
  1.06e-4 against the same quantized-input Decimal secants.
- Sweep slopes {.25,.5,1,2,4,8}, bounds ±{.0001,.0005,.001,.002,.01,.1,1},
  e=-126 through -40, normal FP32 row entries or zero. CPU FP64 on
  identical quantized inputs at tolerance 1e-11 succeeded on 3321 cases.
  Both Metal builds stalled on 222 forward cases. Of 3099 converged,
  58 exceeded FP32 output range. The earlier build rejected another
  216. All 3041 representable cases passed here with worst relative
  time error 1.244e-6 (slope 8, bound 1, e=-126). At bound .001 and
  slope 1, -114 succeeded and -115 failed as expected. Regression
  tests also bracket the RHS transition with adjacent FP32 directions.
- At μ=.001 and w=2^-117, Metal/MPS retained both normal upper
  gradients (K=1 and 2^-126), including -256.00116 at the latter.
  The weaker lower gradient differed by 3.84e-5 relative, consistent
  with FP32 rounding of an active slack near .002. New checks use
  rtol 1e-4 there, 1e-5 on the upper, one subnormal quantum for tails.
  Stop and fixed split chains, row 2 scales 2^86 through 2^94, fixed
  directions 2^-91 through 2^-86 and mixed losses 2^-126 through 2^-116
  passed componentwise against FP64. Prior Helium tests remain in force.

#### Time cost versus 8434efe

Ordinary metal_bench ABBA process medians in µs (3 warm, 11 measured).
Columns show both baseline runs then both revised runs.

| stages × batch | total | device forward | device JVP | device VJP |
|---|---|---|---|---|
| 2 × 1 | 1035/1249 → 1224/1233 | 210/403 → 410/404 | 43/69 → 75/72 | 42/67 → 71/69 |
| 8 × 1 | 2325/2711 → 2683/2735 | 995/1512 → 1513/1508 | 106/154 → 162/157 | 88/129 → 133/128 |
| 8 × 32 | 7309/6370 → 7201/6999 | 2065/1245 → 2059/2048 | 203/129 → 210/205 | 172/111 → 169/167 |
| 16 × 32 | 12744/12101 → 11768/12481 | 2701/2509 → 2110/3123 | 196/282 → 292/323 | 157/234 → 159/237 |
| 32 × 8 | 10452/11063 → 9858/10507 | 3716/4277 → 3313/3889 | 439/459 → 349/339 | 281/367 → 243/239 |

Saved-factor ABBA then BAAB, same directions as above, 20 warm and
101 measured JVP/VJP pairs per process, median of four process medians
per build. Device timings in µs. The last column is the median of each
process's JVP median divided by its VJP median.

| stages × batch | JVP | VJP | JVP/VJP |
|---|---|---|---|
| 8 × 32 | 160 → 203 | 137 → 166 | 1.165 → 1.228 |
| 16 × 32 | 264 → 354 | 221 → 285 | 1.198 → 1.249 |
| 32 × 8 | 446 → 435 | 361 → 335 | 1.239 → 1.304 |
| 16 × 256 | 355 → 332 | 297 → 269 | 1.195 → 1.237 |
| 32 × 256 | 696 → 647 | 564 → 510 | 1.233 → 1.271 |
| 64 × 128 | 811 → 1130 | 654 → 859 | 1.241 → 1.290 |

The ratios suggest ~3–5% extra JVP work relative to the unchanged VJP.
Clock drift prevents a precise attribution of wall time. No speedup
claim. The μ=1e-6 stress benchmark still stalled 44/44 per run. Extreme
cancellation, arbitrary within-row ranges and other GPUs remain unqualified.
