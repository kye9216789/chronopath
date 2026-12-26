# Phase 9 · CUDA workflows and limits

[CP-52 harness](validation/bench_cuda_workflow.py) · [Full JSONL record](validation/cuda_workflow.txt) · [Phase 8 Apple baseline](PHASE8.md)

The solver and bindings are pinned to CP-51 `985e7ec3b5b4ca90f14d6731f226432adfd0822d`.
CP-52 adds this report, the benchmark, its output and the README changes.
The record identifies the script and loaded extension by SHA-256.

**CPU won at B = 1 and 8** across the three main grids. The
single-thread-per-lane CUDA implementation benefits from independent
lanes. At N = 64, B = 256, resident Torch took 4.944 ms and CUDA PJRT
5.501 ms against 48.862 ms for CPU NumPy. Host-staged CUDA took
37.994 ms. At N = 512, B = 32, Torch and JAX narrowly beat CPU NumPy.
Framework choice matters. JAX CPU uses a different FFI path and remained
competitive at several shapes in Table 3.

**Training lowered mean travel time by 8.69–10.07%** on the measured
fixed grids at μ = 0.004. Both frameworks rejected lanes at the original
μ = 0.001. That failure remains reproducible in the full benchmark.

## Reproduce on Linux

The measured host was an RTX 4090 (SM89, driver 610.88) and Ryzen 7 7800X3D
under WSL2 Linux x86_64. Rust 1.100.1, CPython 3.12.3, NumPy 2.5.5,
PyTorch 2.16.0+cu132, JAX/jaxlib and CUDA 12 PJRT/plugin 0.12.1,
rtgeomdl 0.4.1, pytest and maturin were available. The two workers use
the Python environment's NVIDIA NVRTC/CUPTI wheels (13.2.86/13.2.86
and 12.9.86/12.9.79 respectively). The CUDA bridge loads the driver and
NVRTC dynamically. No nvcc build or link-time CUDA runtime is required.

From this checkout, with the above environment active and RT_OVERLAY
pointing at the extracted rtgeomdl package, run

```sh
set -eu
out=$(mktemp -d)
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
maturin build --release --locked --features cuda -m bindings/Cargo.toml -i "$(command -v python)" -o "$out"
python -m zipfile -e "$out"/*.whl "$out/overlay"
export PYTHONPATH="$out/overlay:$RT_OVERLAY"
/usr/lib/wsl/lib/nvidia-smi
python validation/bench_cuda_workflow.py --quick > "$out/quick.jsonl"
/usr/lib/wsl/lib/nvidia-smi
python validation/bench_cuda_workflow.py > "$out/full.jsonl"
```

Check for idle compute before each run. Keep assertions enabled. Each
invocation launches Torch then JAX in separate Python processes with
explicit NVRTC paths and XLA preallocation disabled. The harness reuses
the checked-in chain and CP-51 curve test fixtures. Quick mode exercises
one shape per matrix, two timed repetitions and five Torch drift steps.
Full mode uses five repetitions after warmup, plus the dedicated training
and stress runs below. Per-call wall times include completion via CUDA
synchronization or JAX tree readiness. CPU Torch and NumPy calls return
synchronously. Medians are in ms per batch. Raw samples include scheduling
noise. Process startup, compilation, graph capture, input creation, traces
and reference checks are outside the timed calls. No clock or thermal lock.

## Table 1 · Inference crossover

N counts stages, B distinct lanes. Uniform unit path, rest endpoints,
one acceleration row per stage, bounds ±1 except the first upper bound
1 + lane/512, μ = 0.02. Fixed inference inputs repeat across timings.
CPU is NumPy → Rust FP64 (tolerance 1e−11). Native is NumPy → Rust CUDA
with host staging and replay. Kernel uses CUDA events around the direct
forward launch on preallocated device buffers, excluding zeroing. Torch
and JAX use resident FP32 arrays. Error is the largest absolute T
difference in seconds across all four GPU paths vs CPU, gated at 1e−4.
The last three rows probe adjacent grids and a longer chain.

| N | B | CPU | Native | Kernel | Torch | JAX | Max ΔT |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 1 | 0.060 | 1.072 | 0.536 | 0.735 | 1.244 | 5.15e-08 |
| 16 | 8 | 0.434 | 1.451 | 0.541 | 0.723 | 1.269 | 2.15e-07 |
| 16 | 32 | 1.854 | 2.732 | 0.924 | 1.147 | 1.222 | 2.41e-07 |
| 16 | 128 | 6.656 | 6.181 | 1.344 | 1.483 | 2.294 | 3.39e-07 |
| 16 | 256 | 13.226 | 10.751 | 1.359 | 1.497 | 2.289 | 3.39e-07 |
| 64 | 1 | 0.194 | 2.597 | 2.044 | 2.181 | 2.325 | 3.18e-07 |
| 64 | 8 | 1.535 | 3.514 | 2.116 | 2.227 | 2.293 | 3.57e-07 |
| 64 | 32 | 5.895 | 8.662 | 4.277 | 4.135 | 4.451 | 5.16e-07 |
| 64 | 128 | 24.534 | 24.337 | 4.887 | 5.027 | 5.512 | 8.40e-07 |
| 64 | 256 | 48.862 | 37.994 | 4.828 | 4.944 | 5.501 | 8.40e-07 |
| 256 | 1 | 0.796 | 9.546 | 9.009 | 9.273 | 8.733 | 3.76e-07 |
| 256 | 8 | 7.126 | 21.584 | 18.901 | 19.096 | 16.465 | 6.55e-07 |
| 256 | 32 | 25.738 | 38.759 | 22.476 | 22.525 | 22.589 | 1.04e-06 |
| 256 | 128 | 101.672 | 99.506 | 31.935 | 32.190 | 28.956 | 1.82e-06 |
| 256 | 256 | 208.712 | 168.655 | 30.184 | 30.984 | 29.001 | 1.87e-06 |
| 15 | 32 | 1.564 | 2.428 | 0.799 | 0.941 | 1.230 | 3.41e-07 |
| 17 | 32 | 1.758 | 2.765 | 0.937 | 1.052 | 1.235 | 2.56e-07 |
| 512 | 32 | 53.872 | 90.599 | 56.730 | 51.206 | 49.248 | 1.51e-06 |

The additional `wide` record uses seven joints at N = 16, B = 32,
μ = 0.001. There are 21 rows per stage except 14 at the last stage,
where the stop has no velocity rows. Precomputed rational cubic jets feed
the same FP32 row array to all paths, promoted to FP64 for CPU timing.
CPU took 84.030 ms, native 99.592 ms, kernel 16.490 ms and resident Torch
16.056 ms. Max ΔT was 2.49e−7 s. Event and wall-clock samples come from
different launches. Their difference cannot isolate framework overhead.

## Table 2 · PyTorch workflows

Each triplet gives inference / forward + backward / SGD. The objective
sums lane times. SGD updates each lane's first upper bound at rate 0.01.
A fresh solve must improve every lane after training. Graph captures
separate operations on a warmed stream and replays with persistent buffers.
Audit stages through host Phase I and replay. CPU uses FP64.
Resident columns give CUPTI host copies / synchronizations / change in
Torch live allocated bytes across 200 additional SGD steps. Inference
and backward have separate five-call traces. Allocator reservations and
peak process VRAM are outside the live-byte metric.

| N | B | Resident | Audit | CPU | Graph | Copy / sync / ΔB | ΔT | FD |
|---:|---:|---|---|---|---|---|---:|---:|
| 16 | 32 | 0.979 / 1.152 / 1.252 | 3.017 / 5.221 / 5.765 | 1.782 / 4.764 / 4.903 | 0.938 / 0.980 / 1.098 | 0 / 0 / 0 | 2.41e-07 | 8.57e-08 |
| 16 | 128 | 1.685 / 1.612 / 1.719 | 6.811 / 16.296 / 15.078 | 7.466 / 14.606 / 17.587 | 1.460 / 1.559 / 1.568 | 0 / 0 / 0 | 3.39e-07 | 8.77e-08 |
| 64 | 16 | 3.273 / 3.532 / 3.423 | 5.806 / 10.420 / 10.165 | 3.902 / 7.947 / 8.384 | 3.134 / 3.359 / 3.344 | 0 / 0 / 0 | 5.16e-07 | 7.04e-08 |
| 64 | 64 | 4.824 / 5.166 / 5.211 | 12.986 / 27.770 / 29.708 | 12.164 / 27.489 / 27.688 | 4.168 / 4.445 / 4.481 | 0 / 0 / 0 | 6.21e-07 | 1.18e-07 |
| 256 | 8 | 18.347 / 19.718 / 17.323 | 22.727 / 32.876 / 66.293 | 6.606 / 14.019 / 17.029 | 19.353 / 35.224 / 32.925 | 0 / 0 / 0 | 6.55e-07 | 1.14e-07 |
| 256 | 64 | 32.903 / 60.310 / 32.020 | 55.280 / 110.821 / 109.586 | 50.011 / 107.900 / 106.634 | 24.562 / 26.382 / 25.602 | 0 / 0 / 0 | 1.82e-06 | 2.07e-07 |

Tables 2–3 report maximum absolute resident time error (seconds) and
absolute gradient error vs centered CPU FP64 re-solves (h = 1e−4) on
the first upper bound in every lane. Gates are 1e−4 and 5e−5 respectively.
The other gradient coordinates are checked for finiteness. Times are
compared at the original parameters. The FD comparisons test the
pullback against changes in scalar T, not just an adjoint identity.

## Table 3 · JAX CUDA PJRT

Triplets give jit(solve) / jit(value_and_grad of summed times) /
jit(vmap(value_and_grad of one time)). Gradients here are evaluated
at preloaded inputs. Each differentiated program adds i/8192 to
every first upper bound, with i descending from five at warmup to zero
at the final call. Clearing the CPU prepared-state cache before each
program and varying the inputs prevent cross-call reuse. Accuracy uses
the last call. Table 4 updates parameters. CUDA inputs and outputs
were on `CudaDevice(id=0)`. The native `platform="CUDA"` target
`chronopath_cuda_v1` accepts XLA FFI 0.5 and 0.6. This run used one
installed JAX stack. CPU uses x64. Counts sum StableHLO callback
occurrences and driver allocations / synchronizations / host copies
across the three programs (five warm executions each). FD takes the
worse of the two differentiated programs.

| N | B | CUDA | CPU | Callbacks / alloc / sync / copy | ΔT | FD |
|---:|---:|---|---|---|---:|---:|
| 16 | 32 | 1.239 / 1.337 / 1.342 | 0.770 / 0.893 / 0.880 | 0 / 0 / 0 / 0 | 2.41e-07 | 8.57e-08 |
| 16 | 128 | 2.330 / 2.447 / 2.447 | 2.994 / 3.489 / 3.532 | 0 / 0 / 0 / 0 | 3.39e-07 | 8.77e-08 |
| 64 | 16 | 3.377 / 3.474 / 3.459 | 1.316 / 1.566 / 1.539 | 0 / 0 / 0 / 0 | 5.16e-07 | 7.04e-08 |
| 64 | 64 | 4.455 / 4.576 / 4.565 | 5.076 / 6.072 / 6.259 | 0 / 0 / 0 / 0 | 6.21e-07 | 1.18e-07 |
| 256 | 8 | 16.172 / 17.313 / 17.312 | 2.829 / 3.368 / 3.350 | 0 / 0 / 0 / 0 | 6.55e-07 | 1.14e-07 |
| 256 | 64 | 24.728 / 26.101 / 25.989 | 22.454 / 29.108 / 26.215 | 0 / 0 / 0 / 0 | 1.82e-06 | 2.07e-07 |

CUPTI observes Driver API entry calls in separate warm dispatch windows.
The final completion wait is outside each trace. Host copies count all
Memcpy calls except explicit DtoD, including HtoD and DtoH. Sync counts
Synchronize calls, allocation counts MemAlloc calls. Raw counters include
device copies, events and PJRT cuLaunchHostFunc bookkeeping. Zero
StableHLO callbacks concerns the compiled graph. These traces cannot
exclude work internal to CUDA graphs or unobserved runtime activity.

## Table 4 · Fixed-grid rtgeomdl → ChronoPath training

Here N counts **nodes**, matching CP-51. Seed 51 generates distinct
rational cubics. Torch uses NurbsCurveLayer and JAX uses make_curve_eval_fn
(highest matmul precision). Both use derivative order two, joint_parameters
and rest_to_rest. The 60 steps at rate 0.005 update interior controls and
all weights with loss ΣT + 0.01 Σ(w−1)². T columns are batch means in
seconds before training and after a fresh final solve. Reduction is
100(1−T_final/T0). Each timed step waits for completion. A second
60-step trace from the same inputs checks final parameters and records
copies. Callbacks refer to JAX StableHLO only. Dynamic Torch
`rtgeomdl.torch.eval_curve_ders` incurs host copies on the rtgeomdl
side and is outside these fixed-grid timings.

| Framework | d | B | N | T0 | T final | % | ms/step | FD | Ratio | Copies | Callbacks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| torch | 3 | 8 | 16 | 2.100871 | 1.896509 | 9.73 | 5.225 | 4.32e-08 | 0.979228 | 0 | — |
| torch | 3 | 8 | 32 | 2.138708 | 1.945683 | 9.03 | 8.579 | 7.95e-08 | 0.974648 | 0 | — |
| torch | 3 | 32 | 16 | 2.112721 | 1.899929 | 10.07 | 8.097 | 1.22e-07 | 0.980736 | 0 | — |
| torch | 3 | 32 | 32 | 2.147626 | 1.945446 | 9.41 | 15.091 | 9.39e-08 | 0.976426 | 0 | — |
| torch | 6 | 8 | 16 | 2.183754 | 1.964805 | 10.03 | 8.979 | 8.63e-08 | 0.980313 | 0 | — |
| torch | 6 | 8 | 32 | 2.236588 | 2.036934 | 8.93 | 17.741 | 1.06e-07 | 0.975722 | 0 | — |
| torch | 6 | 32 | 16 | 2.195351 | 1.980786 | 9.77 | 18.494 | 1.04e-07 | 0.980842 | 0 | — |
| torch | 6 | 32 | 32 | 2.251955 | 2.056334 | 8.69 | 26.077 | 7.70e-08 | 0.976300 | 0 | — |
| jax | 3 | 8 | 16 | 2.100871 | 1.896509 | 9.73 | 4.539 | 1.07e-07 | 0.979228 | 0 | 0 |
| jax | 3 | 8 | 32 | 2.138708 | 1.945683 | 9.03 | 7.730 | 9.89e-08 | 0.974648 | 0 | 0 |
| jax | 3 | 32 | 16 | 2.112721 | 1.899929 | 10.07 | 6.757 | 1.05e-07 | 0.980736 | 0 | 0 |
| jax | 3 | 32 | 32 | 2.147626 | 1.945446 | 9.41 | 13.150 | 1.46e-07 | 0.976426 | 0 | 0 |
| jax | 6 | 8 | 16 | 2.183754 | 1.964805 | 10.03 | 7.800 | 1.14e-07 | 0.980312 | 0 | 0 |
| jax | 6 | 8 | 32 | 2.236588 | 2.036934 | 8.93 | 15.433 | 6.79e-08 | 0.975722 | 0 | 0 |
| jax | 6 | 32 | 16 | 2.195351 | 1.980786 | 9.77 | 14.210 | 1.61e-07 | 0.980842 | 0 | 0 |
| jax | 6 | 32 | 32 | 2.251955 | 2.056334 | 8.69 | 24.940 | 1.03e-07 | 0.976299 | 0 | 0 |

All Table 4 lanes must decrease at every step with μ = 0.004. FD is the
maximum initial absolute error over every control and weight coordinate
of the last lane for T alone (centered h = 1e−5, gate 2e−5). Independent
FP64 rational Bernstein derivatives and row assembly feed the CPU solver
for FD and final time checks (all final lanes within 1e−4 s). Ratio is
the largest absolute velocity or acceleration divided by its joint limit,
reconstructed in FP64 at 65 samples per interval with linear squared
speed and constant path acceleration. Both sides of knots are sampled.
Values below one do not prove continuous feasibility or robot safety.

**Known failure at lower μ.** The four `stress` records retain the
original μ = 0.001 cases at B = N = 32. Torch and JAX both first produced
a nonfinite T in zero-based lane 21 after 20 updates for d = 3 and lane
24 after seven updates for d = 6. A separate Torch replay found finite
rows and a false resident status in each case. CPU FP64 converged for
both row sets. Host-staged CUDA reported Numerical for d = 3 and
converged for d = 6. The cause of the device failures is unresolved.
A Torch sweep motivated the common larger μ in Table 4. This changes
the barrier objective and does not fix the original failures.

The warm Torch trace at d = 6, B = N = 32 included one cuMemAlloc.
The zero-copy result does not imply allocation-free execution.

## Table 5 · CP-1 through CP-53

Historical classifications follow the [Phase 8 ticket ledger](PHASE8.md).
“Partial” keeps the original qualification even when later work provides
a different device path. Phases 0–7 ended at `6d894fb`, Phase 8 at
`6e104cb`. This run rechecks local test gates and the CUDA workflows,
without repeating all historical experiments.

| Tickets | Status | Scope and evidence |
|---|---|---|
| CP-1–4 | Met | Phase 0 reachability, barrier and reference studies |
| CP-5–8 | Met | Phase 1 path physics, elimination, LP and LDLT |
| CP-9–12 | Met | Phase 2 interior, Newton, time bounds and scale tests |
| CP-13–15 | Met | Phase 3 first-order sensitivity at fixed μ |
| CP-16–18 | Met | Phase 4 interval checks, refinement and dynamics |
| CP-19–20 | Partial | Metal forward and derivatives have range and precision limits |
| CP-21–24 | Met | Synchronized timings, wheels and first-order Torch/JAX interfaces |
| CP-25–26 | Partial | Simulated tracking limits and experimental jump penalty |
| CP-27 | Met | Local installation matrix on macOS |
| CP-28 | Partial | Metal span correction, extreme cases in CP-40 |
| CP-29 | Met | Ownership and retained graphs |
| CP-30–32 | Partial | Long chains, continuation and FP64 fast paths |
| CP-33–35 | Met | CPU optimization, projection and prepared-state reuse |
| CP-36–37 | Partial | MPS boundary cases and CPU PJRT Metal dispatch |
| CP-38 | Met | Phase 8 paired workflow record |
| CP-39 | Partial | CPU cancellation cases remain |
| CP-40 | Backlog | Metal normalization and subnormal flush-to-zero |
| CP-41 | Backlog | CPU non-endpoint parallel tangents and cancellation |
| CP-42 | Backlog | Metal long chains, large diagonals and mixed RHS scales |
| CP-43 | Backlog | Small-μ primal and factor precision on long Metal problems |
| CP-44 | Backlog | Device Phase I slivers and exact host boundary alignment |
| CP-45 | Partial / backlog | CUDA PJRT delivered by CP-50. Apple Metal PJRT remains deferred |
| CP-46 | Backlog | RowPoint::fast chained cancellation error budget |
| CP-47 | Met | WSL2 toolchain and architecture survey at `6e104cb` |
| CP-48 | Met for FP32 | `1ab4efb` Driver + NVRTC, native solver and products |
| CP-49 | Met for FP32 | `c2a96b1` Torch stream dispatch, retained gradients and CUDA Graphs |
| CP-50 | Met for FP32 | `faec7c5` CUDA PJRT FFI, JIT, vmap and first derivatives |
| CP-51 | Demonstrated with limits | `985e7ec` joint rows and fixed-grid training. See the stress failures above |
| CP-52 | Measured | This harness, JSONL and scorecard. Independent review is a separate gate |
| CP-53 | Backlog | Native FP64 CUDA solve and resident differentiation. FP64 CUDA arrays are rejected |

**Placement and limits.** CUDA is the primary accelerator target. MPS and
Metal remain secondary local verification and inference targets on the
Apple M1 Pro (macOS arm64). Resident MPS Torch training is covered in
Phase 8. Metal through JAX still uses CPU PJRT. No paired cross-machine
speed comparison was run. Reachability, dynamics, validation, refine
and budget APIs remain CPU-only and outside the differentiable CUDA
graph. Host replay does not turn a CUDA solve into an FP64 device solve.
Multi-GPU, native Windows CUDA, GPUs other than SM89, ROCm, higher
derivatives, hard real-time operation and physical robots are unverified.
