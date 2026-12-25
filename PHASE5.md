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

### CP-28 after R2 · weak rows and independent blocks

Self-check against fbf29b9 on Apple M1 Pro, macOS 27.3 arm64, Rust 1.90,
CPython 3.12.9, NumPy 2.5.5, Torch 2.16.0 MPS and JAX 0.12.2.
The 12 cases in `bindings/tests/test_metal_product_blocks.py` failed on
the installed R2 wheel and passed here. The isolated Metal release wheel
SHA-256 was `eb507bc076137946b53c140e2335e1ee11adec2205a0eb9076615e0b3a40619f`.
The loaded extension matched its archive member byte for byte
(`a5c621f93625be8391bf46b2d517626ced800001f439a414ee8c45986ba154f1`).
All 66 Python tests, 60 CPU debug and 65 release Metal Rust tests passed.
Root and bindings fmt and Metal clippy, examples and regression Ruff passed.

* For opposite-sign bounds and slacks within a factor two use
  (2y−(lo+hi))/max(l,h)/min(l,h) for 1/h−1/l. This retains the first
  derivative term lost by subtracting rounded reciprocals. Fuse the
  subtraction on acceleration-only rows. Drop structurally absent endpoint
  terms, keeping the derivative of the coefficients themselves.
* After convergence, use one Newton correction to prepare the saved
  derivative factors. Keep the forward result and apply the displacement
  directly to the slacks before rounding. Store those slacks, the slope
  and reciprocal difference in the former row slots. The fixed-middle
  example had x≈7.44e−9 and relative x error 1.42e−8. At that rounded
  x the weak adjoint was off by 2.44e−5. Solving only the range problem
  left this discrepancy. The correction is limited to 2^-12 relative
  per node. It costs one solve, assembly and factorization per converged
  lane, with no additional state buffers.
* Compare residuals per connected tridiagonal block. A residual alone
  cannot detect a zero assembled RHS. Lift small normalized directions
  and weak row coefficients (magnitude below 2^-64) before assembly.
  Carry small JVP contributions in separate 2^96 units through the solve,
  velocity differences and time contraction. Route large moving-boundary
  terms through the existing large RHS. The small-loss split now starts
  below 2^-32 with a 96-bit exponent shift, retaining the same 2^64
  upper bound on lifted loss inputs. Restore row units before rounding
  subnormal tails, including stored tails from an earlier pass.

#### Numerical checks

The scalar regression differentiates the stationarity of 2/√x minus μ
times the log of x and both rows' slack products, using Decimal(125) on
the actual FP32 inputs. For 17 additional checks with one or two free
nodes, refine the physical stationarity equations in Decimal(175).
Use central re-solves with steps equal to the largest absolute stored
entry in each row (or prescribed x) times 2^-95, also 2^-82 on the
selected direction. Compare every raw loss column and every selected
JVP output. Maximum relative errors on normal components were 6.724e−7
JVP, 5.397e−7 VJP and MPS backward, 1.582e−7 MPS chain. Largest fraction
of the 1e−5 relative plus one 2^-149 quantum budget was 0.381 or less.
The existing weak lower test at μ=.001 keeps 1e−4 relative.

| Observation | R2 | Revised | Reference |
|---|---:|---:|---:|
| a=2^-25, symmetric unit bounds, dT/da | 2.084939e−11 | 4.169874e−11 | 4.169875e−11 |
| 1.25×2^-25, scaled MPS chain, c=1 / 1.5 | .00230059 / .00087449 | .001748972 both | .001748972 |
| a=2^-126, W=1024 / 2048 | 0 / 0 | 1.684199e−38 / 3.368398e−38 | 1.684199e−38 / 3.368398e−38 |
| lower chain, a=2^-125, W=2048, K=.5 / .75 | −.730163 / 0 | −.7301623 both | −.7301624 |
| short second block, W3=2^-64, stop / fixed | 0 / 0 | .000973989 / 1.618838e−7 | .000973989 / 1.618838e−7 |
| K=2^118, du[2] | 0 | 1.094211e−36 | 1.094211e−36 |
| single block, ±64, K=2^116, dx | 0 | 4.6189915e−36 | 4.6189914e−36 |
| speed bound 1, K=1, seed 2^124, dT | Numerical | −6.659307e36 | −6.659308e36 |
| moving fixed x=.0002, seed 2^110, dT | Numerical | −2.191290e37 | −2.191290e37 |

The 3321-case tight sweep again had 222 forward stalls and 58 genuine
output overflows. All 3041 representable JVPs passed, worst component
relative error 1.901e−7 or less. Of 2944 tiny-loss cases 2744 returned Ok,
including all 1631 with only normal or zero reference outputs. Worst
normal error 1.596e−7 or less. At μ=.001, W=2^-117 the weak lower error
was 2.28e−7. Stop/fixed segmented, mixed, adjacent 2^108 and sign controls
passed. Invalid lanes left valid Metal, MPS and JAX neighbors bit-identical.

#### Ordinary timing and limits

ABBA then BAAB, four processes per build, single-threaded BLAS and OMP.
Device saved-factor medians in µs over 20 warm and 101 measured pairs
per process, then median across processes. Brackets give the range of
process medians in the dedicated saved-factor run.

| shape | JVP R2 → revised | VJP R2 → revised |
|---|---|---|
| 8×32 | 169.8 [132.8,206.9] → 159.5 [123.0,194.7] | 137.6 [107.0,168.1] → 142.0 [109.8,173.1] |
| 16×32 | 364.0 [363.6,364.1] → 341.5 [206.4,342.3] | 289.5 [289.4,290.0] → 294.9 [183.6,295.1] |
| 64×128 | 1101.8 [1059.6,1103.4] → 1053.8 [1053.2,1054.6] | 860.8 [859.4,862.0] → 864.5 [863.8,866.1] |

Interleaving saved-factor and full runs showed pronounced clock drift.
For example 64×128 saved JVP then ranged 436–808 → 426–1059 µs.
Full metal_bench (3 warm, 11 measured) median GPU total for 16×32
was 12394 [11895,12717] → 12728 [12154,12944] µs and 32×8 was
9397 [9188,9596] → 10025 [9774,10609] µs. Device forward medians
rose 14% and 22% respectively. These samples include clock variation.
No throughput guarantee. All ordinary lanes passed, μ=1e−6 still stalled
44/44 times. Extreme within-row ranges, cancellation of nearly equal
large terms and downstream MPS arithmetic on subnormals remain limited.
Ordinary output conversion can still return Numerical for a subnormal
row component. No other GPU or release-wide matrix was tested.

### CP-28 combined exponent stabilization after c4b7a59

The mixed derivative uses the corrected slacks and the same polished
LDLᵀ factors in both directions. A single lift chosen from the largest
seed can erase a smaller sibling before assembly, and a finite RHS can
overflow at a small pivot. The exceptional path keeps each nonzero
intermediate as m·2^e with 1 ≤ |m| < 2 and a signed integer exponent.
This includes the centered reciprocal difference, coefficient and bound
terms, fixed-node coupling, triangular sweeps, pivot division, block
residual and final contraction. Each pivot subtracts its own exponent.
A common shift for the entire block would constrain unrelated components.
Alignment rounds in FP32, so cancellation can still expose discarded
bits. Only final conversion rounds to the subnormal grid or signals
Numerical for overflow. Zero primal coefficients retain their derivatives.

The ordinary path classifies saved factors once and checks seeds during
packing. Its input window [2^-12,2^12) leaves room for products of seven
factors, row summation and the residual. A failed residual or a nonzero
step outside [2^-32,2^32] retries with extended exponents before writing
any outputs. The condition gate, backward error test and forward polish
remain in place. These are engineering guards, not a guarantee for every
chain length, ill-conditioned cancellation or underflow in forward factors.

#### Reproduction and sampled error

Use the isolated Metal wheel recipe above and the Phase 7 SDK and linker.
With single-threaded BLAS and OMP run the following in each environment.

```sh
"$VIRTUAL_ENV/bin/python" -I -B bindings/tests/identity.py "$D"/*.whl
"$VIRTUAL_ENV/bin/python" -I -B validation/metal_exponents.py > "$D/products.jsonl"
CP_RUST="$PWD/target/debug/examples/sensitivity" "$VIRTUAL_ENV/bin/python" -I -m pytest -qs bindings/tests
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 cargo run --release --locked --features metal --example metal_bench
```

M1 Pro, Python 3.12.9, NumPy 2.5.5, Torch 2.16.0 and JAX 0.12.2.
The 373 scalar cases use quantized FP32 inputs, Decimal(185) stationarity
and implicit differentiation, and CPU FP64 (maximum normal relative
difference 1.04e-12). Both builds converged on all 373. Of the 372
representable products per direction, c4b7a59 rejected 44 JVPs and 142
VJPs and returned another 29 and 30 outside 1e-5 relative + 2^-149.
The revision passed all 372 in each direction, including 14 JVPs and 30
VJPs with subnormal components. Limit:-115 alone exceeded range
(−6.568e38) and returned Numerical in both directions. The old isolation
test now requires actual subnormal values at scales 2^114 and 2^127
and still checks overflow at 2^-126 with weight 16.

Maximum normal relative errors J/V were 2.85e-7/3.70e-7 against true
re-solves, 1.80e-5/4.99e-5 at the rounded returned primal and
2.85e-7/3.70e-7 after one reference Newton correction. Absolute maxima
3.17e31/1.14e31 occurred at Limit:-114. Scalar equilibrated condition
number is one even as H ranges from 1.88e-35 to 7.43e21. At spacing
2^90 the relative 1/64 centered Metal re-solve gave 336.923828 versus
Decimal secant 336.925229 and analytic 336.914946. Smaller steps lose
resolution. Worst relative transpose discrepancy was 1.47e-4 on a
4.52e-42 contraction. Stored subnormal rounding precedes contraction.

All 372 raw MPS gradients matched Metal. Both amplified B3 chains rose
from zero to 0.813797891 (reference 0.813798043). Downstream MPS
arithmetic still flushed 14 subnormal B2 chains and 12 H2 chains using
subnormal gradients, the latter losing up to 5.50e-37 despite a normal
final reference. External tensor operations are outside the Metal solver.
The tight sweep retained 3041/3041 representable controls (2.77e-7),
222 forward stalls and 58 true overflows. All 2944 tiny-loss products
passed including 1631 normal controls (1.85e-7). The existing weak lower
exception remains 1e-4. The 12 earlier block regressions and the full
99-test binding suite passed. No other GPU was tested.

#### Paired samples in microseconds

Saved-factor device J/V, 20 warmups and 101 pairs per process, ABBA
with A=c4b7a59. Entries show both process medians to expose clock drift.

| shape | A first | B first | B second | A last |
|---|---:|---:|---:|---:|
| 8×32 | 66/59 | 70/68 | 68/67 | 71/66 |
| 16×32 | 114/98 | 118/106 | 115/105 | 128/105 |
| 32×8 | 173/148 | 180/161 | 172/154 | 193/156 |
| 64×128 | 420/337 | 398/356 | 398/357 | 753/581 |
| 16×32 weak row | 155/108 | 165/140 | 163/139 | 438/302 |

An ordinary-only diagnostic build passed all six saved shapes without
extended solves. Caching classification and contracting the adjoint once
before dividing by slacks reduced 16×32 candidate VJP from 121 to 105 µs
in these runs. Weak rows cost more. Full setup/device forward/total
(3 warm, 11 measured, paired process median averages) for 16×32 were
9125/1267/9935 at fbf29b9, 9237/1231/9990 at c4b7a59 and
8946/1295/9768 here. For 64×128 they were 153589/9208/156245,
155443/9616/157675 and 154777/11122/156902. Forward includes the
pre-existing polish and now classifies the factors. These variable clocks
do not establish a speedup. Ordinary lanes passed and the benchmark's
μ=1e-6 case still stalled 44/44 times.

### CP-28 fixed time and velocity-only slopes after d633101

Newton needs time derivatives only at free nodes. A prescribed positive
node now computes its direct time column during the product. For each
incident edge add −span/(sqrt(x)+sqrt(y))², then divide the sum by
2 sqrt(x), where span is twice the grid spacing. Stops have no column.
This keeps both incident edges and the indirect response of adjacent
free nodes in the same product units. A velocity-only row can also have
an out-of-range acceleration partial even though its primal coefficient
is zero. In that case the saved row retains the polished numerator and
marks it with the sign of the normally positive scale. Division then
uses extended exponents. No layout or public API change.

Reserved IEEE exponents now propagate failure through Wide conversion,
alignment and rounding. A probe using the Metal shader directly passed
±Inf and NaN through normalization, multiplication by zero and addition
to 2^90. Each stayed nonfinite. Final conversion retains the sign of
overflow and of a negative result rounding to zero. True output overflow
returns Numerical through the existing per-lane finite check.

Reproduce with the isolated builds above, then run the binding suite,
including `bindings/tests/test_metal_fixed_time.py`. M1 Pro, same
versions and budgets as the previous section. The module went from
24 failures and 8 passes to 32 passes, including both signs of slope,
reversed grids, all-fixed interiors, nextafter, half-quantum ties and
overflow neighbors. The full suite passed 131 tests. At x₀=2^-126,
free bounds [2^-31,2^-29], spacing 2^40 and μ=2^55, the time JVP for
dx₀=x₀ changed from +1.911796 to −80.674591 (CPU −80.67460). MPS
backward at weight 2^-10 gave −6.702183e36. Unit weight now fails
explicitly (reference −6.863036e39). At spacing 2^89, x₀=2^-120 and
μ=FP32(0.02·2^89), time weight 2^-50 gave −6.341740e29 instead of
+1.196342e28. Weight 2^-21 overflows (−3.404696e38).

For 30 mixed cases (five exponent triples in the test, both orientations,
x₀=2^-126 through 2^-124), Decimal(180) bisection and differentiated
stationarity gave maximum relative errors 1.25e-7 for both time products
and 2.47e-7 for the free-node tangent. Maximum absolute time errors were
0.01151 for dx₀=x₀ and 7.47e30 for weight −2^-16. The scalar Hessian
ranged from 3.38e35 to 1.96e37. Decimal centered re-solves at relative
step 2^-28 agreed within 1.74e-18. FP32 primal output lacks the resolution
for that difference. At spacing 2^-101 and symmetric bound 2^50 the
velocity-only acceleration gradient changed from ±5.649269e21 to
±1.412317e22. Python forward still reports Range when its own acceleration
cannot fit. Separately requested finite products remain available.

The 373-case replay retained 372 representable products per direction
and one true overflow. All 372 raw MPS gradients matched bitwise. Pure
Torch MPS reproduced 19 subnormal input flushes and 7 product flushes,
including 12 normal final references. No single rescaling is guaranteed.
The 3041 tight and 1631 normal tiny-loss controls passed, with maximum
relative errors 2.77e-7 and 1.85e-7. The separate reciprocal-gap
cancellation issue on mixed rows with a structurally absent endpoint
remains open.

With OMP and OpenBLAS limited to one thread, the isolated BAAB saved
run (20 warm, 101 measured pairs per process) gave device J/V in µs
of 115/103–104 → 121–123/105–106 at 16×32, 394–395/354 → 412–414/368–369
at 64×128 and 158–161/136–138 → 165–167/138 on the 16×32 weak row.
The additional checks and time-column work cost up to about 7% in
these ordinary samples. The interleaved ABBA run varied substantially
(16×32 candidate JVP 123–334 µs). Full benchmark 16×32 device forward
3621–3626 → 2479–2543 µs and setup including forward 11427–11787 →
10705–10786 µs, total 12339–12792 → 11709–11826 µs. Clock variation
precludes a speedup claim. No ordinary failures, 44/44 stalls at μ=1e-6.

### CP-28 endpoint cancellation after 874c913

Let S be twice the grid spacing. The same row can be written as
a(y−x)/S + b·selected or Lx + Ry. When the magnitude of the selected
endpoint coefficient is at most |b|, use the packed endpoint form
through Newton and line search. This includes exact and near cancellation
and pure velocity. Otherwise retain the difference for nearly equal
states on short spans. During polish shift the original slacks once by
L·step₁ + R·step₂. The extended centered reciprocal numerator uses the
polished states in the same representation. This separates loss of a
small state in the slope from rounding the two slacks equal.

Choose the tangent form independently. With slacks l,h and spatial
gradient d=(L,R), the mixed term for a coefficient direction is
μ[(1/l²+1/h²)d δY + (1/h−1/l)δd]. A zero entry of d can still have a
nonzero derivative. Fuse δb·S ± δa before division near cancellation,
aligning mantissas for extended exponents. At S=3 and seed
(1, FP32(−1/3)), rounding 1/S first lost the residual, giving −3.554
instead of +291507.28 in the shifted-grid regression.

Reproduce with the isolated wheel and full binding command above.
All five tests in `bindings/tests/test_metal_endpoints.py` failed on
874c913 and passed here. For the reference use Decimal(190) on identical
FP32 inputs, solve stationarity of T minus μ times the sum of log free
states and log slacks by Newton to relative correction below 1e−164.
T is the sum of S/(√x+√y) over edges. Solve the resulting two-by-two
Hessian system against the negative mixed term, then contract with ∇T.

On unit doubled spans use outer bounds ±2^e, ±2^f, middle right
(a,b)=(1,−1), bounds ±4·2^e, both signs, both adjacent b values and
left reflections. Pairs (e,f) were (0,3), (0,10), (−6,10), (0,13),
(−6,13), (−12,13), (−12,15), (−12,19). Exact axis misses fell from
20/32 to 0/32 and adjacent misses from 28/40 to 0/40. All 24 previously
rejected neighbors now converged and passed too. Across 96 cases,
coordinate and joint JVP and time VJP maximum relative error vs stationary
was 4.93e−6 (maximum absolute 48200 on large state products).
Against the returned unpolished state the maximum relative discrepancy
was 1.03e−4, after one reference polish 4.93e−6. Minimum returned slack
1.52e−7, maximum diagonal ratio 1.23e24, diagonally equilibrated condition
number ≤1.006. Recovering λ from the two outer inactive bound VJPs gave
max componentwise |Hλ−∇T|/(|H||λ|+|∇T|) 2.79e−7 at stationarity.

At (−12,15) dx₂/da changed from −0.4174 to +5.037916e10 and MPS time
backward from −160.21 to −16968.732. At (−6,13) next toward −∞ it
changed from −111.669 to −112.36635. Raw MPS backward matched native
VJP bits. Scaling the exact middle row by 2^-20 gave direct (1,−1)
JVP 3.712016 instead of zero. Contracting already rounded VJP entries
still gives zero, since both round alike near −1.78e10. Forward FP32
secants also lose that signal. At (0,13), step 2^-15, the actual Metal
time secant −2.00195 agreed in scale with Decimal −2.00405.

Further samples used grid origin 4, outer doubled spans .75 and 1.25,
middle S in {.25,1,1.25,1.5,3}, outer coefficients equal to their spans,
middle |a|=S, row multipliers 2^-20, 1, 2^65. All 360 exact and adjacent
cases passed including zero directions and rounded reciprocal seeds
(max stationary relative error 5.26e−7). All 108 short-span controls
(S=2^-4, 2^-6, 2^-8, |a|=1, |b| near 2^-8) passed, max 6.76e−6.

Additional stress diagnostics retained 1e−5 relative plus 2^-149.
With unit outer bounds, middle bounds ±4, |b| near .5 at the switch,
24/180 exceeded this on dx₁/db, identically on both builds. At S=.25,
left (−.25,nextafter(−.5,−∞)), the gap and curvature terms cancel
by a factor of 5178. Observed −8.7102954e−8 vs −8.7119340e−8,
absolute error 1.64e−11, relative 1.89e−4. Time errors stayed below
3.27e−7 relative. In 540 mixed coefficient/bound directions three
dx₁ values missed identically on both builds (max relative 2.70e−5,
right S=1.5, seed [1,0,.125,−.0625]). These are residual FP32
limitations, not new tolerances or a guarantee across the switch.

The 136 binding tests, Rust gates and prior 372 representable products
per direction, 3041 tight and 1631 normal tiny-loss controls passed.
True overflow still returned Numerical. Raw MPS matched all 372 VJPs,
while 26 downstream Torch chains still flushed subnormals. As before,
metal_bench reported 44 Stalled lanes at μ=1e−6 and zero failures on
the ordinary shapes.

M1 Pro paired medians in μs below. Order 874c913, d633101, candidate,
then reverse. Each cell gives two runs. Device JVP and VJP reused
factors (20 warmups, 101 samples). Device forward and wall total
(solve + both products) used 5 warmups and 11 samples. Weak adds
a loose first-stage row [2^-126,0,−1,1+lane%4/16] and seeds only
its acceleration, with time weight 2048. Replacing the original row
instead failed forward on 874c913 at 64×128.

| Shape | Build | JVP | VJP | Forward | Total |
|---|---|---:|---:|---:|---:|
|16×32|874c913|208/333|188/301|2877/3173|12276/12284|
|16×32|d633101|320/321|296/298|3680/3671|12888/14713|
|16×32|candidate|220/353|189/301|3174/3541|12454/14013|
|16×32 weak|874c913|371/456|334/411|3616/2550|14056/12319|
|16×32 weak|d633101|280/450|256/412|3479/2972|13325/18993|
|16×32 weak|candidate|474/310|415/257|2172/2478|12337/12830|
|64×128|874c913|774/1025|695/911|10879/10069|165425/164663|
|64×128|d633101|795/1201|751/1082|9549/9455|162686/176187|
|64×128|candidate|1074/1159|918/1089|7842/9124|161934/173055|
|64×128 weak|874c913|1495/1337|1370/1182|9609/9364|166401/205364|
|64×128 weak|d633101|1409/1632|1326/1466|9238/10335|220059/189531|
|64×128 weak|candidate|1046/1395|890/1195|8092/9277|168234/165446|

Device times varied substantially without clock control. JVP/VJP at
16×32 rose from 1.10–1.11 on 874c913 to 1.16–1.18. Similar increases
at 8×32, 32×8 and 32×256 suggest modest extra tangent work. The total
timings do not resolve a consistent change.

### CP-28 original spans and free time columns after 9ea34d3

The grid fixes the binary64 doubled spacing S. On a right row the
selected endpoint derivative is (b S + a)/S, on a left row (b S − a)/S.
Metal preparation now fuses the numerator in binary64 before division.
This can change the forward model rounded to FP32 when the old quotient
rounded to exactly ±b. Losing that residual also changes the saved Hessian
and mixed terms. A power-of-two lift keeps small residuals normal when
the whole row fits. Original input, feasibility, audit and polish checks
still apply. Other device uses of S retain FP32 precision.

For spans inexact in FP32 the batch retains row indices and signed S.
JVP packing independently applies the same rule to represented da, db
when the selected seed shrinks to at most |db|. One mantissa/exponent
pair per addressed row shares the initially unused output profile.
The negative mode encodes the last corrected index plus three. Both
the directional row value and gradient variation use the correction.
Raw seeds survive, and short-span difference evaluation and exact-span
fusion still apply. For n nodes, maximum m rows and last inexact row
index j (zero based), JVP uses 1+n+4m+max(2n,2j+2) floats per lane,
with j=−1 if absent. Dense batches can reach the allocation limit
earlier. There is no extra dispatch or host readback.

A free node has strictly negative time partials on every incident edge.
A zero magnitude during final assembly therefore means a lost edge,
even when the sum is normal. A positive marker invalidates that cached
sum and excludes the lane from ordinary products. Both JVP and VJP
then reconstruct both edges in Wide as for positive fixed nodes.
Stops contribute zero. Complete free sums retain the cached path.

#### Independent checks on Apple M1 Pro

Use the isolated wheel recipe above, the complete binding suite and
`"$p" -I validation/metal_span.py`. The latter re-solves stationarity at
220 digits from represented inputs, with two central steps, and reports
the separate CPU JVP and four CPU primal secants. For spacing .1 and
(da,db)=(1,−5), the selected derivatives for (0,10), (−6,13), (−12,15)
were .00330979704, 2.49688321e−5 and −7.18767013e−6. In the last case
CPU JVP gave +6.35871e−8 while its primal secant at 2^-8 gave −7.18795e−6
(CP-39). Metal gave −7.18766933e−6, previously −912.795.

Across 40 cases including signs, reflections, adjacent coefficients,
S near 1.3, S=3 and unit controls, observed worst relative error over
the two free derivatives and time was 5.73e−7 against converged Decimal
and 1.36e−4 against differentiation at the returned FP32 state before
polish. All 40 returned state pairs matched the base. Axis VJP errors
were at most 2.80e−7. At S near 1.3 and upper limit 4000 the effective
rounded direction at step 1/64 gave Decimal 7.88873448, Metal JVP
7.88873482 and Metal secant 7.890625. Separately rounded reverse
components still cannot recover a severely cancelled dot product.
For (−6,13) MPS and JAX reverse scalar chains gave −4 and −2, while
JAX forward mode gave 2.49688219e−5. The MPS absolute error divided
by the sum of absolute directional terms was 3.62e−8 or less there.

For the free-time tests use T=(S0+S1)/sqrt(x), positivity barrier
−μ log x and two rows with y=b x. Solve for the zero of the objective
derivative, then dT/dU=T' μ b / ((U−y)^2 H) with total curvature H.
The 69 cases per direction went from 48 misses each to zero, worst
relative errors 1.17e−7 JVP and 1.07e−7 VJP. Unit and rescaled VJP
gave −4.99333019e−10 and −.00209435448, including MPS and JAX.
The mixed loss 2^-126 x + 16 T recovered the negative upper derivative.
Sixteen fixed controls passed and eight overflows were rejected.

The 96/360/108 endpoint suites had maxima 4.93e−6, 5.26e−7 and 6.76e−6.
All 372 representable exponent probes, 3041 representable tight rows
and 2944 tiny losses (1631 normal) passed the previous budgets.
The prior 24/180 and 3/540 cancellation diagnostics remain, with no
wrong signs or false zeros and worst time relative error 3.96e−6.
The 26 downstream flushes still reproduce in pure Torch after bit-exact
MPS gradient transfer. These are samples on one machine.

#### Paired timings against 9ea34d3

Release build, one OMP and OpenBLAS thread, base/candidate/candidate/base.
Use uniform grids from 0 to 1, stop ends, one left acceleration row per
stage, bounds ±1 except first upper 1+(lane mod 4)/16, μ=.02.
Ordinary directions repeat (.1,.2,−.3,.4) and unit time weight.
Weak adds a first-stage row with a=2^-126 before the ordinary row,
seeds only that a and uses time weight 2048. Private timing probes
bracketed packing before transfer. Average of two medians in µs,
20 warmups then 61 saved pairs, 5 warmups then 5 totals including
forward, JVP and VJP. Columns show base → candidate.

|Stages × lanes|Device JVP|Device VJP|Device forward|Wall total|
|---|---:|---:|---:|---:|
|16×32|233→122|200→102|1379→1084|10103→9724|
|16×32 weak|170→163|141→138|1131→1124|10255→10449|
|64×128|436→431|370→367|10109→9075|158089→155451|
|64×128 weak|552→562|470→492|8798→10529|158487→160679|

The two ordinary 16×32 base medians drifted by 67% on device, so
there is no reliable speedup estimate. At 64×128 weak, recomputing
every Wide time column cost about 7–10% in an earlier sample. Marking
only incomplete sums reduced this to 1.8% and 4.5% here. At 65×128,
inexact spans raised ordinary JVP packing from 64.5 to 76.7 µs against
348 ms total. Neighboring 15/17 and 63/65 shapes varied by −2.4% to
+0.4% in total. Transfer sizes were unchanged on these shapes.
The standard benchmark still stalled on all 44 small-μ stress lanes.

Rust tests passed (60 default and 65 release Metal). Eleven new tests
failed on the verified base and all 147 binding tests passed here.
Metal wheel SHA-256
`598425aaea71f2ae150ec2100875cf83c3c70746a7938a7dbe52838b8a5cdddc`,
loaded extension
`85a055b43c5e22cdf52147f4ebbbfa8b7a5405535278ff644d4e48ca97b621fe`.
