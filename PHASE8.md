# Phase 8 · Stabilization and workflow regression

CP-38 compares Phase 7 `6d894fbdd79fd99074974669bcae8cc5af87a417`
(A) with `1170e76c66226f1f624bbc023925b1e441f5b8b6` (B). The
[record](validation/workflow.txt) covers one Apple M1 Pro running arm64
macOS 27.3, SDK 26.5, Rust 1.90.0, CPython 3.12.9, NumPy 2.5.5,
PyTorch 2.16.0 and JAX 0.12.2. The two revisions share this harness.
Earlier phase reports describe the code at their respective dates.

## Reproduction

Run from a checkout containing both commits, with uv, the above SDK,
Rust toolchain, Apple command line tools and MPS shader support.

```sh
export SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk
export RUSTFLAGS="-C link-arg=-fuse-ld=$(rustc --print sysroot)/lib/rustlib/aarch64-apple-darwin/bin/gcc-ld/ld64.lld"
python3 -I validation/bench_workflow.py --quick > /tmp/cp38-quick.jsonl
python3 -I validation/bench_workflow.py > /tmp/cp38-full.jsonl
```

The default builds each Git archive with locked dependencies and maturin
1.17.0 in a separate directory. The standalone Rust helper is copied to
each archive's examples directory. The original four-input example and
its historical results stay intact. Each isolated Python worker checks
installed module bytes against the wheel, prints SHA-256 identities and
runs one persistent native helper. For repeated measurements pass
`--built DIR` only with trusted matching archives at
`DIR/{6d894fb,1170e76}`, each with its wheel, env and release helper.
The record used this option after fresh builds. The wheel hash identifies
a particular build, including packaging metadata.

The quick check uses the 32-lane case, one warmup and two measured pairs.
Full mode uses two warmups and six pairs per case, alternating AB and BA,
with OMP, OpenBLAS and Accelerate thread caps of one. Framework order
within a worker is fixed. Clocks and thermal state were uncontrolled.
These are sample distributions. There is no universal latency gate.

## Reading the JSON lines

* Each case gives stages N, batch B, rows per stage K, μ in seconds and
  the mixed flag. Uniform unit paths have rest endpoints. For K=1 the
  acceleration bounds are ±1 except the first upper bound
  `1 + lane/128 + sample/8192`. Inference uses sample 2r and training
  2r+1 for repetition r starting at zero. Lanes and repetitions are
  distinct within a workload. Matched backends see identical binary32
  inputs widened exactly for FP64. Validation replays are untimed.
* Times in ms are [median, inclusive IQR, maximum]. Cold fields give
  first use per case including initial dispatch. Shader/library startup
  may be cached across cases. Native Metal initialization and JAX
  lowering plus compilation have separate fields. Cold times do not
  isolate OS shader caches. JIT counts combine both StableHLO programs.
* Native CPU barrier and linearize each start from constructed grids.
  Linearize includes its own solve. JVP and VJP reuse that state with a
  first-bound unit tangent and time cotangent. Metal wall F/J/V include
  packing, dispatch, waits and host checks. Only device F/J/V use GPU
  timestamps. FJV_bytes lists upload, readback and requested buffer
  bytes per native operation. Kernel failures total lane attempts in
  barrier, linearize, JVP, VJP, Metal F/J/V order. Host phase and exact
  fallback counts are unavailable through these public APIs.
* Prep generates two host batches and topologies. Pack converts both to
  framework inputs and waits, including two initial tensor uploads on
  MPS. Infer and train start with resident inputs and include completion
  waits. Wait fields measure the final synchronization call, so blocking
  work inside dispatch stays in the total. Torch uses eager autograd.
  JAX compiles a forward and a step using value_and_grad. The step sums
  lane times, differentiates, updates each first upper bound by −0.01
  times its gradient and solves again. Torch masks failed forward lanes.
  JAX propagates NaNs. Completed counts returned calls including NaNs.
  Failures group repetitions by stage and zero-based nonfinite lane
  indices or caught backward exception. A failed step is never a speedup.
* Stats lists distinct native counter deltas for one infer plus one step
  (absent on A). Trace counts CPU/MPS tensor copies and scalar reads via
  Torch dispatch in a separate replay. Missing counters mean zero in a
  present trace. Peak is sampled live MPS tensor bytes after traced ops.
  RSS is the Python worker's cumulative high-water mark in bytes. Neither
  includes a guarantee about driver allocations or transient peaks.
  CPU JAX has no framework GPU tensor transfers. Native Metal still
  stages buffers as measured separately by the helper.
* Accuracy arrays cover every lane of the first measured training batch.
  Profile and next use max absolute error over x, u and seconds, gradient
  over all row components, against that revision's CPU FP64 solve and
  VJP. FD checks the trained coordinate by centered FP64 forward re-solves
  at ±1e−4, independent of backward code. It shares the primal solver.
  Next includes update rounding. Null means unavailable. Condition is
  the spectral ratio of an independently assembled free-node Hessian
  at the FP64 primal, before equilibration. It differs from solver
  rejection tests. Host statuses describe separate replay, since async
  MPS exposes a mask without a cause code. The ordinary-case regression bounds
  (1e−6 FP64, 1e−4 Metal) are absolute regression alarms for these
  ordinary fixtures only, allowing FD truncation and FP32 rounding.

## Measured results

### 16 stages, 32 distinct lanes, μ = 0.02

The ticket's historical Torch inference and training medians were
8.656 / 71.658 ms on CPU and 12.820 / 26.632 ms on MPS. Its exact
input sequence and update boundary were unspecified. The matched A and B
reruns below include the updated inference in every training step.
A has a single host-staged MPS path and Python JAX callbacks. Compare
that MPS path with either B's default or B's explicit audit path.

| Revision and path | Inference median / IQR / max ms | Step median / IQR / max ms | Pack median ms | First infer / step ms |
|---|---:|---:|---:|---:|
| 6d894fb torch-cpu | 9.333 / 0.018 / 9.410 | 83.753 / 0.245 / 83.984 | 0.073 | 9.289 / 85.338 |
| 6d894fb torch-mps | 13.488 / 1.375 / 14.373 | 42.018 / 0.451 / 42.407 | 1.015 | 53.328 / 130.756 |
| 6d894fb jax-cpu | 9.293 / 0.090 / 9.406 | 83.883 / 0.177 / 84.178 | 0.181 | 10.228 / 83.708 |
| 6d894fb jax-metal | 13.486 / 0.205 / 14.320 | 38.657 / 0.858 / 43.197 | 0.101 | 14.148 / 37.837 |
| 1170e76 torch-cpu | 1.609 / 0.065 / 1.646 | 4.906 / 0.075 / 4.941 | 0.056 | 1.938 / 6.888 |
| 1170e76 torch-mps | 1.549 / 0.301 / 1.942 | 3.056 / 0.046 / 3.866 | 0.878 | 88.376 / 11.134 |
| 1170e76 torch-audit | 3.202 / 0.124 / 3.729 | 8.975 / 0.373 / 10.484 | 0.498 | 40.299 / 12.455 |
| 1170e76 jax-cpu | 0.675 / 0.025 / 0.707 | 1.489 / 0.054 / 1.598 | 0.171 | 0.900 / 1.640 |
| 1170e76 jax-metal | 1.791 / 0.048 / 1.834 | 3.252 / 0.073 / 3.438 | 0.052 | 4.601 / 6.615 |

| Native batch operation | A median ms | B median ms |
|---|---:|---:|
| barrier | 8.232 | 0.624 |
| linearize | 60.887 | 0.692 |
| jvp | 0.057 | 0.060 |
| vjp | 0.074 | 0.074 |
| wallF | 11.213 | 1.923 |
| wallJ | 0.544 | 0.424 |
| wallV | 0.507 | 0.373 |
| deviceF | 2.477 | 1.244 |
| deviceJ | 0.243 | 0.160 |
| deviceV | 0.262 | 0.131 |

All 32 lanes changed in each step and returned finite outputs. Across
the head FP32 modes the largest first-pair profile, full gradient, FD
and updated profile differences were
4.5837e-07, 1.116e-07, 7.8721e-08, 4.6062e-07 respectively.

| Trace for infer plus step | Downloads / bytes | Uploads / bytes | Sampled live MPS peak bytes | Worker peak RSS bytes |
|---|---:|---:|---:|---:|
| 6d894fb torch-mps | 5 / 37120 | 7 / 21344 | 71680 | 614957056 |
| 1170e76 torch-mps | 0 / 0 | 0 / 0 | 126720 | 619839488 |
| 1170e76 torch-audit | 4 / 28928 | 7 / 21344 | 72704 | 619888640 |

All six native counters stayed unchanged on warm B async MPS. Its tensor
transfer trace also stayed empty. For each JAX backend the two programs
together went from four Python callback calls to four CPU FFI calls
and zero callbacks. B's CPU and Metal-backed JAX programs took
28.633 ms and 23.909 ms to lower and compile, respectively.

### Scaling at two lanes, μ = 0.02

Each cell gives A → B medians in ms. The last column compares the older
host path with the new default path. A rejected product has no usable
step time.

| N × K | CPU barrier | CPU linearize | Metal device forward | Torch CPU step | Torch MPS step |
|---|---:|---:|---:|---:|---:|
| 15 × 1 | 1.075 → 0.049 | 4.928 → 0.047 | 0.646 → 0.726 | 7.510 → 0.544 | 10.982 → 2.262 |
| 16 × 1 | 0.551 → 0.051 | 3.977 → 0.047 | 0.760 → 0.839 | 5.718 → 0.571 | 9.477 → 2.485 |
| 17 × 1 | 1.416 → 0.052 | 6.028 → 0.052 | 0.800 → 0.890 | 9.671 → 0.594 | 13.588 → 2.631 |
| 31 × 1 | 2.127 → 0.081 | 9.983 → 0.082 | 1.375 → 1.521 | 14.861 → 0.806 | 17.908 → 4.130 |
| 32 × 1 | 1.143 → 0.079 | 7.797 → 0.080 | 1.408 → 1.553 | 11.072 → 0.776 | 14.677 → 4.160 |
| 33 × 1 | 2.667 → 0.082 | 11.376 → 0.085 | 1.454 → 1.610 | 17.599 → 0.811 | 20.333 → 4.279 |
| 63 × 1 | 4.091 → 0.139 | 20.020 → 0.148 | 2.744 → 3.023 | 29.301 → 1.283 | 28.887 → 7.834 |
| 64 × 1 | 2.398 → 0.141 | 15.713 → 0.149 | 2.755 → 3.026 | 22.012 → 1.334 | 23.957 → 7.737 |
| 65 × 1 | 5.083 → 0.144 | 22.119 → 0.154 | 3.599 → 3.102 | 34.149 → 1.328 | 32.731 → 8.027 |
| 256 × 1 | 7.082 → 0.543 | 59.563 → 0.590 | 15.736 → 13.559 | 78.520 → 4.535 | failed → 33.607 |
| 512 × 1 | 13.560 → 1.214 | 117.049 → 1.324 | 33.207 → 29.501 | 153.537 → 9.089 | failed → 71.568 |
| 16 × 21 | 60.391 → 0.192 | 138.179 → 0.231 | 7.003 → 4.810 | 262.755 → 2.849 | 217.461 → 12.130 |

A's Metal JVP and VJP each failed 12/12 lane attempts at both N=256
and 512. Torch raised IllConditioned and JAX returned nonfinite
products. B completed all 12/12 for each product at both lengths.
The two-lane long-path timings favor CPU. The new Metal product checks
cost device time, and short failed calls on A do not measure useful
throughput. Adjacency comparisons hold batch size fixed and do not
establish smooth scaling for other coefficients.

### Physical replay and stress cases

The synthetic seven-axis model uses
qⱼ(s) = (1+j/16)s + (j−3)s²/64 for j=0…6, diagonal inertias
1+j/8 and bias 0.25 cos(qⱼ). Each stage has seven acceleration rows,
seven squared velocity rows and seven torque rows. The velocity
lower bound −1 is redundant for nonnegative x. Limits are 1.5 rad/s,
±2 rad/s² except the trained upper bound, and ±3 N m. The first
stage samples its right endpoint and all others their left. This avoids
a constant velocity row at a locked stop, which both native Metal
revisions rejected as Unsupported in a preliminary all-left probe.
The first interior knot therefore has both one-sided acceleration checks.

Reconstruction uses the updated solution and analytic q′, q″ in FP64.
Across the first measured pair of lanes and all paths, sampled maxima
rounded upward were 0.941116 rad/s, 1.503904 rad/s² and 2.572276 N m.
Maximum sampled limit excess and |NΔx/2−u| were both zero.
This verifies the selected collocation points for a diagonal model.
It gives no guarantee between samples or for a coupled physical robot.

At N=16, B=2 native Metal forward failures were 0/12 for μ=.02,
9/12 for 1e−4 and 12/12 for 1e−6 on both revisions. The first measured
1e−4 batch on B returned Converged and PrecisionLimit. At 1e−6 both
lanes changed from Stalled on A to PrecisionLimit on B. CPU still
converged, with first-coordinate FD discrepancy up to 5.5501e−6 at
1e−6. The fixed FD step can span appreciable curvature. The new status
does not recover a usable FP32 gradient. Zero masked gradients on failed
Torch lanes are excluded from derivative comparisons.

The mixed case keeps lane 0 ordinary, scales the second row of lane 1
by 2⁻¹⁰⁰ and restricts the second acceleration to ±2⁻²² and ±2⁻¹⁰
on lanes 2 and 3. Both CPU references rejected lane 2 as IllConditioned.
Lane 3's sampled CPU Hessian condition was 4,447,700. B's host Metal VJP
statuses were Ok, Ok, Numerical and IllConditioned. Async MPS exposed
only the mask and nonfinite values. Lane 3 sometimes failed in forward
and otherwise in backward. Whole-batch audit exceptions can prevent a
step even for a valid neighbor. The scaled row uses inverse-scale gradient
units. Its raw B absolute component discrepancy reached 2.1207e22,
or about 1.673e−8 after multiplying by 2⁻¹⁰⁰ to restore original units.

### Regression interpretation and gates

At N=16, B=32, CPU linearization fell from 60.887 to 0.692 ms.
The CPU Torch step still costs 4.906 ms including framework conversions
and three solves. At batch size two the device forward time **increased** on eight
of the nine adjacent grids even while the full MPS steps got faster.
For example at N=64 it rose from 2.755 to 3.026 ms. At N=512 the B
MPS step took 71.568 ms versus 9.089 ms on CPU, with maximum MPS
post-update profile difference 7.6752e−6 across the two checked lanes.
Per-kernel speedups cannot be inferred from the workflow gains.

The B native FFI Metal counters for the headline case show three forward
batches and one product. Applying the helper's buffer sizes gives a
logical payload estimate of 143,104 bytes up and 22,912 bytes down
for the four operations. These are shared-buffer payloads. They do
not measure physical bus traffic or extra internal copies. The async
MPS result excludes initial input placement, cached layout creation
and post-timing validation reads.

The verification run passed 85 CPU tests, 94 release Metal tests and
294 Python tests against the verified Metal wheel. The independent
four-environment check_wheels.sh run passed 54, 82, 275 and 294 tests
with 179, 212, 9 and 0 skips respectively. Cargo fmt, Metal clippy with
warnings denied, Ruff and Git whitespace checks passed. The CLI smoke
check also exercises callback detection against A as a positive control.
No solver tolerances changed.

## Device placement at 1170e76

| Operation | Where work runs | Availability and boundaries |
|---|---|---|
| `reachability::{controllable, solve}` | CPU Rust | Interval projection and forward pass |
| `dynamics::{project, replay, torque}`, `physical::rows` | CPU Rust | Physical construction and replay |
| `validation::Path::check`, `refine::Path::{grid, refine}` | CPU Rust | Exact Bernstein checks and adaptive grid decisions |
| `ldlt::Ldlt` | CPU Rust | Metal has its own internal factorization |
| `budget::{assess, barrier_budget, budget_mu}` | CPU | Host Python exposes certification through Problem. Metal::solve_budget replays on CPU via Forward::assess. Async MPS has no budget certificate. |
| Barrier and first-order products | FP64 CPU or FP32 Metal | Native Metal uses CPU preparation and replay. Torch audit adds synchronous tensor transfers. |
| Torch MPS default | MPS stream | Device Phase I, solve, retained factors and VJP. Cached topology, device mask, no exact host replay. |
| JAX jit and first-order transforms | CPU PJRT | Native CPU XLA FFI optionally stages a Metal solve. Arrays, optimizer and loss stay on CPU. |

## Initial requirements scorecard

These judgments concern demonstrated capability, independent of ticket
administration. 달성 means the stated scope has evidence. 부분 달성(분리)
identifies a working subset with a separate limitation. 미달 marks a
known unmet capability. 미검증 marks missing platform or implementation
evidence. The 46 rows comprise 28 달성, 11 부분 달성(분리), 6 미달 and 1 미검증.
Earlier numbers below are historical results from the linked
phase reports, not fresh runs of every research experiment.

| Ticket | Result | Evidence and scope |
|---|---|---|
| CP-1 | 달성 | [Phase 0](README.md#cp-1-reachability-audit), 2c9e143. TOPP-RA v0.6.2 pinned at adc177e. Upper-facet slope changes sign at 2hb/a = 1. |
| CP-2 | 달성 | 2c9e143. Unique minimizer on compact feasible node sets with finite time. Two adjacent zeros give infinite time. |
| CP-3 | 달성 | a34a804. Bound D‖r‖ + mμ. At the switch the barrier derivative tends to 1/3, or 1/2 with a duplicated cap. |
| CP-4 | 달성 | a34a804. Independent reference, 20 straight-path cases, maximum speed excess 0. |
| CP-5 | 달성 | [Phase 1](PHASE1.md), 70e074d. Signed physical rows, torque discrepancy 3.56e−15 N m. |
| CP-6 | 달성 | 5ec8557. Nonuniform elimination down to 1e−12 m, row error 1.12e−16. |
| CP-7 | 달성 | 253a9f7, 5c11097. LP comparison, 50 jointly feasible and 33 jointly infeasible, zero mismatches reported. No unrestricted optimality claim. |
| CP-8 | 달성 | 25cfc8f, 960a1ce. LDLT scaled residual 1.21e−16 on ordinary comparison set. |
| CP-9 | 달성 | [Phase 2](PHASE2.md), 20a77c2. LP agreement 43/43, including 3 boundary-only cases. |
| CP-10 | 달성 | a0f8783. Ten Decimal comparisons, max time error 5.25e−13 s. |
| CP-11 | 달성 | 0fb8fce. CPU time bounds checked on 30 cases. Read budget status separately. |
| CP-12 | 달성 | 6bc608b. Narrow bands and eliminated rows replayed. Extreme 1e±250 length scales returned errors. |
| CP-13 | 달성 | [Phase 3](PHASE3.md), c404efd. Coupled JVP vs re-solves, 6.15e−12 at h=1e−5. |
| CP-14 | 달성 | 7b97ae6. VJP scalar loss difference 2.25e−11 at h=1e−5. |
| CP-15 | 달성 | 430ef46, 589bd81. Decimal loss error 5.15e−16. Hard switches have distinct one-sided limits. |
| CP-16 | 달성 | [Phase 4](PHASE4.md), d1f6c80. Polynomial hull decisions matched 72/72. Depth caps can leave unresolved intervals. |
| CP-17 | 달성 | 19a3b50. Two to three nodes, 1.09415565 s after refinement. Gradients require a frozen mesh. |
| CP-18 | 달성 | ad842d4. Planar rigid-body replay vs Decimal, projected torque error 8.45e−15 N m. |
| CP-19 | 부분 달성(분리) | [Phase 5](PHASE5.md), 1acb612. 39 valid Metal forwards, three isolated NaN failures. Low μ remains limited. |
| CP-20 | 부분 달성(분리) | 9fabdf4. JVP/VJP differences 2.261e−6 / 1.771e−7 on 2–32 stages. See CP-40 and CP-42. |
| CP-21 | 달성 | 93e96f1 and this paired record. Separate CPU, GPU timestamps and wall clocks, 16 workloads. Historical inputs repeated four lanes. |
| CP-22 | 달성 | [Phase 6](PHASE6.md), 345e2f3. Both Metal wheels matched loaded CPython 3.12 extension bytes. |
| CP-23 | 달성 | 66cf27f. First-order eager autograd, independent scalar FD error 4.28e−11 at h=1e−5. |
| CP-24 | 달성 | f215317, ab0806c. CPU JAX first-order transforms, scalar stationarity errors below 1e−14. GPU residency tracked in CP-45. |
| CP-25 | 부분 달성(분리) | [Phase 7](PHASE7.md), 49d65b0. Nominal 16-stage 1 ms simulation peaked at .0000159 rad. Load and limited controllers saturated and failed to settle, up to 1.657 rad. |
| CP-26 | 부분 달성(분리) | ce7da14. Experimental jump penalty reduced the internal jump from .60836 to .23908 m/s². Production bounded jerk remains unmet. |
| CP-27 | 달성 | 6d894fb. Four local installation combinations. No registry publication or other platform qualification. |
| CP-28 | 부분 달성(분리) | bf2a020. Original-span Decimal comparison 5.73e−7. Extreme FTZ cases remain in CP-40. |
| CP-29 | 달성 | 080ddfe. External NumPy mutation, shared views, batched masks and retained-graph checks in the 294-test Metal suite. |
| CP-30 | 부분 달성(분리) | d5a8d0b. 12/12 native VJPs accepted at each of N=256,512 in B. CP-42 remains open. |
| CP-31 | 부분 달성(분리) | b18da56, ab643a3. Continuation and explicit time budgets. At μ=1e−6 B rejected 12/12 Metal forwards. |
| CP-32 | 부분 달성(분리) | 7d9a0c5, 27ba688. Certified FP64 fast paths with exact fallback. See N=16 linearize measurements and CP-46. |
| CP-33 | 달성 | fb4980e. Nine adjacent N values at batch size two in the scaling table. Variability remains measurable. |
| CP-34 | 달성 | 1170e76. Seven joints × three row types per stage, zero sampled violation in updated profiles. |
| CP-35 | 달성 | da68b49. Head audit counter deltas show three Metal solves and one product per infer plus step, zero new Metal contexts when warm. |
| CP-36 | 부분 달성(분리) | 497fe69, 0a1f13c. Zero measured warm host transfers on async MPS. Exact boundary alignment deferred to CP-44. |
| CP-37 | 부분 달성(분리) | ab0806c. Four native FFI calls and zero StableHLO callback calls across both programs. CPU PJRT only. |
| CP-38 | 달성 | A/B harness, two verified wheels, 16 cases, six steady pairs each. Independent Helium and Neon review remains a separate closure gate. |
| CP-39 | 부분 달성(분리) | 8249c15, 532a3db. Decimal tests at grid spacing 0.1, JVP relative tolerance 2e−10. See CP-41. |
| CP-40 | 미달 | Backlog at B. Metal lift ≠ 1 and FTZ sign or normalization errors around 2⁻¹⁰⁰ to 2⁻¹⁰⁴. One scaled row cannot clear this family. |
| CP-41 | 미달 | Backlog at B. CPU non-endpoint parallel tangents at asymmetric bound ≥1e16 and cancellation exponents 30/60/80. |
| CP-42 | 미달 | Backlog at B. Metal chains beyond about 675 stages, diagonal >2⁴⁸ or RHS spectrum beyond 64 bits. |
| CP-43 | 미달 | Backlog at B. Higher precision primal and factor storage for μ=1e−6 and N≥256 with 0.01 s target. |
| CP-44 | 미달 | Backlog at B. Device Phase I narrow slivers and DE-1 with a=2⁶⁰, b=1 diverge from exact host boundaries. |
| CP-45 | 미검증 | Backlog at B. No resident GPU/CUDA/Metal PJRT target implemented or tested. Zero accelerator PJRT devices here. |
| CP-46 | 미달 | Backlog at B. RowPoint::fast chained cancellation budget, constructive bound 6.69e−10, remains unresolved. |

CUDA, ROCm, other GPUs, multi-GPU, Linux, Windows, other Python ABIs,
physical robot hardware and hard real-time operation are **미검증**.
