# Phase 7 offline validation

## CP-25 Closed-loop forward dynamics

```sh
cargo build --locked --example replay
python3 -B -W error validation/closed_loop.py
```

The standard-library experiment consumes the actual 4- and 16-stage
rest-to-rest Rust barrier profiles in PHASE4.md. It reconstructs elapsed
stage times from endpoint speeds and integrates s with constant u.
At knots the controller uses the following stage. After T it commands
the final pose at rest for 0.5 s. Independent nominal inverse dynamics
matched all 660 Rust torque samples within 5.33e-15 N m. The 4-stage
plan exceeds the elbow limit by .00239929 N m between nodes.

Starting exactly on the reference, every 1 or 4 ms compute torque from
the nominal mass matrix, velocity products and gravity at the measured
state with reference acceleration plus 2ω velocity and ω² position
feedback (ω=25 or 8 s⁻¹). Clip to ±(22,4) N m and hold. The simulated
plant solves the coupled 2×2 forward dynamics at every RK4 substage.
Compare one and four integration steps per control tick, shortening only
the final tick. The load scenario increases link 2 mass from 1.2 to
1.32 kg only. The limited scenario instead clips at ±(19,3.5) N m.

validation/closed_loop.txt contains all 32 runs. Peak absolute joint
errors are rad and rad/s. Excesses are above 2 rad/s, 3 rad/s² and
the two torque limits (N m before clipping). Applied torque stays
within limits. Saturation counts seconds with either channel clipped,
including the hold. Settle time is the first sampled time at or after
T from which both errors stay within .001 rad and .01 rad/s for the
rest of the run with at least .05 s observed. These are experimental
criteria. Sampled peaks include both sides of torque switches.

| stages | T planned s | tick ms | peak rad | peak rad/s | saturation s | acceleration excess rad/s² | settle s |
|---|---:|---:|---:|---:|---:|---:|---:|
|4|1.466760|4|.001678|.01529|.176|.001332|1.467|
|4|1.466760|1|.000397|.00433|.138|0|1.467|
|16|1.405984|4|.0000724|.00638|.028|.03228|1.406|
|16|1.405984|1|.0000159|.000233|.003|.000375|1.406|

Table uses nominal gains and four RK4 steps per tick. The largest
change in terminal position error across integration refinements was
below 6e-9 rad. The weaker controller at 16 stages and 1 ms peaked
at .000138 rad. Load and limited cases did not settle. Worst observed
errors reached 1.657 rad and 5.008 rad/s, with speed and acceleration
excesses 3.008 rad/s and 62.781 rad/s². Peak requested excess reached
969.914 N m on the shoulder and 40.289 N m on the elbow. Such commands
indicate controller failure under saturation. No hardware was actuated.
These samples give no continuous guarantee or evidence about real
tracking, friction, contact, actuator bandwidth or unmodeled delays.

## CP-26 Jerk research, no production promotion

From a CP-22 CPU wheel environment with NumPy 2.5.5 run

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -I research/jerk.py
```

One metre straight line, 12 uniform stages, rest endpoints, acceleration
bound a=1 m/s², speed ceiling 2 m/s (checked, redundant), μ=.01 s.
D maps interior x to u, B maps x to consecutive differences of u.
Minimize the same log-barrier objective plus λ‖Bx‖²/2. λ has units
s⁵/m². The penalty preserves strict convexity, adds λBᵀB and expands
the tridiagonal Hessian to pentadiagonal. A fixed-band factorization
would still be linear in grid size. The independent NumPy prototype
uses dense solves and measures no production throughput. It compares
unpenalized x,T and their derivatives with respect to a against the
Rust wheel (maximum discrepancies 3.17e-14 and 8.07e-14). For λ≥0
differentiate stationarity at fixed μ and compare to independent
re-solves at h=1e-3,1e-4,1e-5. The largest absolute discrepancy
across x and T at h=1e-5 was 9.94e-11. Hessian 2-norm conditions
were 323–575. Timings are medians of 21 warmed single-thread requests
including the implicit solve and condition estimate, M1 Pro, CPython
3.12.9. See research/jerk.txt for the sampled run.

| λ | T s | peak acceleration m/s² | internal jump m/s² | midpoint proxy m/s³ | steps | μs |
|---|---:|---:|---:|---:|---:|---:|
|0|2.07775|.97367|.60836|6.1942|9|1009|
|.1|2.08832|.97344|.35982|3.5561|9|999|
|1|2.13381|.96771|.23908|2.2136|7|798|

The proxy divides each jump by the mean adjacent stage duration.
Between switches path jerk is zero. At a switch acceleration jumps,
so classical jerk is undefined and the distributional derivative
contains an impulse. At λ=1 sampling across the largest internal
jump over 1 ms versus .1 ms gives 239 versus 2391 m/s³. Entering
from a hold adds an unpenalized jump of .968 m/s². Hard jump bounds
are affine strips but do not bound jerk. For a smooth path even
constant u gives joint jerk q''' v³+3q''vu, with an additional
q' du/dt when u varies. A bound on |√x du/ds| is generally nonconvex
in these coordinates. For bound 1 the pairs (x,du/ds)=(1,1),(4,.5)
pass but their midpoint fails.

The second alternative is an analytic single segment
10r³−15r⁴+6r⁵ with r=t/T. Its peak speed, acceleration and jerk are
1.875/T, 10/(√3 T²), 60/T³. Zero endpoint accelerations allow
joining holds with bounded one-sided jerk, though jerk itself jumps.
Taking the maximum of the three minimum durations solves a scalar
feasibility problem for this restricted family. With jerk limit 3
or 6 m/s³ the respective durations are 2.71442 and 2.40281 s,
peak jerks 3 and 4.32506 m/s³, dT/da 0 and −1.20141. Maximum
derivative discrepancy at h=1e-5 was 7.35e-11. Active ties can
lack a derivative. Both analytic calculations took about .96 μs.
At exact limits floating evaluation overshot by up to 9e-16 in the
respective units. These formulas supply no physical margin.

Keep both alternatives experimental. Jump regularization changes
factor bandwidth and leaves impulses. Quintic timing costs more
travel time here and does not address general coupled torque limits.
Neither the CP-11 time certificate nor CP-13 factors can be reused
unchanged for the penalized objective. No production APIs were changed.

## CP-27 Local release checks

P6-D1 reproduced with the Phase 6 Metal wheel. Malformed lanes exposed
`Some(InvalidInput)` through the binding. Formatting the underlying
error gives the same `InvalidInput` as CPU. The regression exercises
solve and both derivative products alongside a valid lane.

P6-D2 did not reproduce. With NumPy 1.26.4 and 2.5.5, the original
mask and its pullback preserved float32 for CPU-staged and MPS
Metal calls. Mixed batches with a NaN lane retained float32 outputs
and gradients. The dependency floor and masking implementation remain
unchanged. The JAX regression masks per-lane losses and gradients
before reduction. See README for device and failure contracts.

Run `bash validation/check_wheels.sh` on the tested Mac. The script
builds in a fresh target directory, checks binding formatting and
Clippy, installs the wheels outside the checkout and compares each
loaded extension byte for byte with its archive member. All four
environments ran example.py and the full environments ran transforms.py.
Local host was an M1 Pro with 16 GB on macOS 27.3, Rust 1.90,
CPython 3.12.9, maturin 1.17.0 and SDK 26.5 with ld64.lld.
Framework versions were torch 2.16.0 and JAX/jaxlib 0.12.2.

| Wheel | NumPy | Frameworks | Passed | Skipped |
|---|---|---|---:|---:|
| CPU | 1.26.4 | none | 4 | 3 |
| CPU | 2.5.5 | both | 11 | 6 |
| Metal | 1.26.4 | torch | 11 | 1 |
| Metal | 2.5.5 | both | 17 | 0 |

Skips reflect missing optional frameworks or Metal. SHA-256 for
this build only, in wheel then loaded extension order per backend.

```text
CPU   1d8474079a3f7a4545a79063fc219cf1b9744217ef6643e23f8792c335c22e8b
      f2134ceb7abf62b9728e9c0d65073d9d5245b06247fdb6f3f651674b0dc9586e
Metal 8b690e385f6eb0a76a2e48cb4317943deb591180ca7242ad29e76a33110f788e
      d949c0d65a1f821656a46317d33fa83b3d66c6464eee9ee2af7a79743663abe4
```

### Regression scope

```sh
cargo fmt --check
for features in '' metal; do
    cargo clippy --locked --all-targets --features "$features" -- -D warnings
    cargo test --locked --features "$features"
    cargo test --locked --release --features "$features"
done
cargo build --locked --examples
python3 -B -W error -m unittest
# Use the isolated toppra environment from PHASE1.md for compare_toppra.
for check in pivot_sign projection_edges compare_ldlt compare_lp compare_interior compare_barrier compare_budget compare_sensitivity compare_dynamics closed_loop; do
    python3 -B "validation/$check.py"
done
cargo run --release --locked --features metal --example metal_bench
```

Both profiles passed 60 CPU and 65 Metal-enabled Rust tests each.
All 17 Phase 0 tests passed. The earlier numerical comparisons,
including isolated toppra 0.6.2, reproduced the stored numerical
outputs. The jerk rerun matched excluding timings. Metal at μ=.02
had zero failures in 814 lane runs across 2–32 stages, with the
largest entry in the Phase 5 error columns 3.183e-5 (rounded up).
At μ=1e-6 all 44 Metal lane runs stalled and derivative products
were unavailable. CPU FP64 succeeded on the same cases.

Ready for independent review of this local build. Other platforms,
Python ABIs, accelerators and higher derivatives remain unverified
or unsupported. Stalls, the adverse tracking failures above and
acceleration jumps limit deployment. No hardware test or publication
was performed.
