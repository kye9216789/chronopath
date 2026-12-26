# ChronoPath

ChronoPath computes finite-grid timing for prescribed robot paths.
The default Rust solver uses FP64 and a log barrier with strict
feasibility checks. CUDA is the primary training target. The optional
CUDA backend runs FP32 solves and first-order products through the
NVIDIA Driver API and runtime NVRTC compilation, with no `nvcc` build
step. Metal and MPS are secondary targets for local verification and
inference. This is a local research build. No hardware safety, hard
real-time performance or bounded jerk is certified.

## Build and run locally

```sh
cargo test --locked
cargo run --locked --example barrier
# On Linux with the NVIDIA driver and a discoverable NVRTC shared library
cargo test --release --locked --features cuda
maturin build --release --locked -m bindings/Cargo.toml --features cuda
# On a Metal-capable Mac
cargo test --release --locked --features metal
```

For Python follow [the wheel instructions](PHASE6.md), including
the tested macOS linker workaround, then run
`python -I bindings/example.py`. The full local macOS install matrix
is `bash validation/check_wheels.sh`. It uses uv, Cargo, Python 3.12,
the installed macOS 26.5 SDK and the Apple Silicon linker described
in PHASE6.md. It creates fresh environments and prints their temporary
directory. No package registry release is required.

| Interface | Tested placement | Precision and restrictions |
|---|---|---|
| Rust and NumPy | CPU | FP64, strict interior required for barrier |
| Native CUDA | RTX 4090, WSL2 Linux x86_64 | FP32, host-staged NumPy inputs and outputs |
| PyTorch CUDA | CUDA tensors, current stream, CUDA Graph replay | FP32 resident first-order autograd, `audit=True` stages through the host |
| JAX CUDA | CUDA PJRT, native XLA FFI | FP32 `jit`, `vmap` and first-order products |
| Native Metal | Apple M1 Pro | FP32 Newton and products, CPU seed and replay, explicit lane errors |
| PyTorch CPU and MPS | eager CPU, explicit Metal via CPU or MPS tensors | FP64 CPU or FP32 Metal, resident MPS without audit |
| JAX CPU | CPU arrays and CPU lowering | FP64 with x64 enabled, optional FP32 Metal through CPU XLA FFI |

Select `backend="cuda"` explicitly and use FP32 CUDA arrays. Set
`CHRONOPATH_NVRTC_PATH` to the matching shared library when needed.
Run Torch and JAX in separate processes for the tested CUDA 13 and 12
environments. See [Phase 9](PHASE9.md) for reproduction and crossover
measurements, [Phase 8](PHASE8.md) for Apple results and
[Phase 7](PHASE7.md) for historical macOS installation checks.

For fixed-grid training, use rtgeomdl’s `NurbsCurveLayer` with explicit
`dtype=torch.float32` and `device="cuda"`, or JAX `make_curve_eval_fn`,
with `deriv_order=2`. Pass the first and second path derivatives to
`chronopath.kinematics.joint_parameters` for a matching `rest_to_rest`
problem. Both frameworks updated control points and weights on CUDA.
Dynamic Torch `eval_curve_ders` incurs host transfers in rtgeomdl.
Physical validation, refinement and time certificates remain on CPU.
No automatic CPU fallback, higher derivatives or multi-GPU qualification.

## Read results before using a trajectory

Use strictly increasing metre coordinates, squared path speed x≥0
and constant stage acceleration u=Δx/(2Δs). Joint motion follows
q̇=q'√x and q̈=q'u+q''x. Supply physically derived two-sided rows
lower ≤ a u + b x ≤ upper. No friction or uncertainty model is
added automatically. Adjacent prescribed stops are infeasible.
Node checks alone miss interior peaks. Require an appropriate
inter-sample audit for the chosen interpolation and model.

Check each lane status before using its values. In Python
`result.require()` raises for failures including finite stalled
iterates. A CPU time budget concerns the represented discrete
objective only. BoundExceeded means the bound was too large and
Unverified means no certificate. Even Met does not establish
stationarity or derivative eligibility. JVP and VJP concern the
stationary barrier solution at fixed grid and positive fixed μ.
Free and stop slots cannot be perturbed as prescribed speeds.
Refinement requires a new solve and linearization. A Metal stall
requires an explicit caller decision. No automatic CPU retry occurs.

PyTorch MPS arithmetic can flush FP32 subnormal gradients or products
to zero after Metal returns a correct gradient. Even a normal final loss
derivative can disappear if an intermediate is subnormal. Compare raw
gradients and the full loss chain with CPU FP64 when working near the
range limits. Rescaling can help individual cases but has no universal
safe factor.

JAX failed lanes produce NaNs. Mask **both losses and per-lane
gradients before reduction**, including when parameters are shared.
A finite forward alone does not validate its pullback. For example,
with static Problem `spec`, a batch `p` and x64 enabled on CPU

```python
import jax
import jax.numpy as jnp
from chronopath.jax import solve

loss = lambda row: solve(spec, row)[-1]
values, grads = jax.jit(jax.vmap(jax.value_and_grad(loss)))(p)
ok = jnp.isfinite(values) & jnp.isfinite(grads).all(axis=-1)
loss_sum = jnp.where(ok, values, 0).sum()
grad_sum = jnp.where(ok[:, None], grads, 0).sum(axis=0)
rejected = (~ok).sum()  # report and handle explicitly, including all failed
```

Multiplying NaN by zero does not remove it. For PyTorch select converged lanes
before loss arithmetic with `solve_with_status`. Failed lanes must receive
zero cotangent.

### PyTorch MPS

With a Metal wheel and `torch.mps.compile_shader` (tested on PyTorch 2.16),
`chronopath.torch.solve(spec, p)` and `solve_with_status(spec, p)` use the
PyTorch MPS stream for FP32 MPS tensors and `backend="metal"`. The first
call compiles the shader and caches the grid and batch dimensions. Reuse
the same Problem and batch size for training. CPU tensors keep the host
path. Metal uses tolerance 1e-9 and iterations 100 as fixed API settings.
It accepts up to 1024 nodes, 8192 rows and 65536 lanes within the Metal
allocation limit. Device dispatch requires at least one input parameter,
normal FP32 μ and representable span components.

The asynchronous path checks FP32 interval projections, strict interior,
profile time, row slacks and scaled stationarity on device. Unresolved
lanes, including precision stalls, return NaN values and a false mask.
Their backward returns zero for zero cotangents and NaNs otherwise.
A failed derivative on a converged lane also returns NaNs. Check gradients
before using them. FP32 projection and replay can disagree with the exact
host phase and FP64 checks near boundaries. Pass `audit=True` to use
synchronous host validation, Rust Metal and backward exceptions. With
that option `solve` also raises on forward failure. For a time certificate
use `Problem.solve_budget` with a host array, then reuse the reported
`mu_used` for fixed-μ differentiation.

## Evidence by phase

- [Path physics, grid, reachability and LDLT](PHASE1.md)
- [Strict interior, Newton diagnostics and time certificates](PHASE2.md)
- [Implicit derivatives and numerical limits](PHASE3.md)
- [Interval proofs, adaptive solves and torque replay](PHASE4.md)
- [GPU implementation and synchronized timings](PHASE5.md)
- [Python API, devices and transform coverage](PHASE6.md)
- [Simulation, jerk study and release checks](PHASE7.md)
- [Paired kernel and learning workflows, device placement and CP-1–46 scorecard](PHASE8.md)
- [CUDA workflows, accuracy and CP-1–53 scorecard](PHASE9.md)

# Phase 0 research reference

## CP-1. Reachability audit

Read [Pham & Pham v2](https://arxiv.org/pdf/1707.07239v2), Algorithm 1,
Definition 5, Theorems 1–3 and Appendices B–D alongside the official
Python v0.6.2 [backward pass](https://github.com/hungpham2511/toppra/blob/adc177e79977945833b641b7ef7d9a4f1da73023/toppra/algorithm/reachabilitybased/reachability_algorithm.py#L166-L372)
and [forward pass](https://github.com/hungpham2511/toppra/blob/adc177e79977945833b641b7ef7d9a4f1da73023/toppra/algorithm/reachabilitybased/time_optimal_algorithm.py#L55).
Recheck the pin with `git ls-remote --tags https://github.com/hungpham2511/toppra.git 'v0.6.2^{}'`.

For increasing path coordinate s, let h be the positive stage length,
x the squared speed and u the constant acceleration. Start with the
admissible terminal squared speed interval. Project the stage polytope
in (u,x) intersected with x+2hu in K_next onto x to obtain K_i.
Convexity makes this an interval, and backward induction characterizes
all continuations. Empty sets or a start outside K_0 imply infeasibility.
From a viable start maximize x+2hu at fixed x, preserving viability.
Theorem 1 addresses exact discrete feasibility. The polygon description
is the paper's linear case. With auxiliary variables (e.g. contact forces)
project the full feasible set existentially. The conic extensions discussed
in the paper may require conic programs, with no polygon assumption.
The pinned forward code stores entries after (u,x) as auxiliary variables.
Our sufficient condition for monotone costs is as follows. If each maximum successor
map is nondecreasing, induction gives componentwise dominance and hence
optimality for any decreasing time cost. On an upper facet au+bx<=c
with a>0 the slope is 1-2hb/a. Its sign reverses only for b>0 and 2hb/a>1.
Theorem 2 uses sufficiently small uniform steps without zero inertia.
Appendix B uses continuity over a compact path with finitely many rows
to bound |a| away from zero and the positive-a ratios b/a from above.
At a=0 retain the state constraint without division. Theorem 3 gives
an O(h) gap for the paper's sampled cost under its isolated-point
analysis. Appendix C aligns the point to the grid. Lemma 3 expands a
at a simple zero (nonzero slope), and Lemma 4 bounds admissible controls.
For the displayed inverse-speed estimate we additionally require a
uniformly positive local speed in the perturbation strip, keeping
max K minus the O(h) strip width away from zero. This is a sufficient
reading of the proof, not an explicit hypothesis of Theorem 3.
This does not certify
arbitrary grids, zero-inertia arcs or the exact stop times below.
Under Appendix D smoothness and boundedness, left collocation incurs
O(h) constraint error. Enforcing both ends with the same u gives O(h²)
by linear interpolation remainder. Appendix D assumes bounded coefficient
derivatives. For uniform constants we require bounded first derivatives
for collocation and bounded derivatives through order two for interpolation,
bounded coefficients, u and x along the stages (x′=2u, x″=0).
Neither guarantees continuous safety.

In the pinned source _one_step uses opposite objectives ±(1e-9 u - x),
a scale-sensitive perturbation of exact projection. _forward_step minimizes
-x-2hu. compute_parameterization flags FailUncontrollable for invalid
sets/start, retries failed forward solves by reducing x, and can leave
NaNs with ErrUnknown. Even successful steps reduce the raw successor
using max(x_next-TINY, 0.9999 x_next) before clipping. The pinned
[constants](https://github.com/hungpham2511/toppra/blob/adc177e79977945833b641b7ef7d9a4f1da73023/toppra/constants.py)
set TINY=1e-8 and SMALL=1e-5. The squared start check (line 291)
allows absolute slack SMALL. Line 185 seeds K_N with the squared
requested range without an explicit terminal state intersection there.
Check endpoint coverage separately for each discretization, since a
preceding interpolated stage may already enforce terminal rows.
Clipping to K and numerical reductions warrant
rechecking dynamics and physical rows even on Ok. Source comparison only.

## CP-2. Finite-grid theorem

Use SI units for a straight path in metres, forward motion only.
Integrating d(v²)/ds=2u gives u_i=(x_{i+1}-x_i)/(2h_i).
Since velocity is affine in elapsed time, its time average is the
arithmetic mean of the two endpoint speeds. Distance divided by this
time average gives exact time
T=Σ 2h_i/(√x_i+√x_{i+1}), including one zero endpoint by continuity.
Two zeros on one positive interval require infinite time. This model
cannot accelerate then brake *within* that interval.

Substitute fixed endpoint and prescribed stop values, eliminate u and
retain all affine rows (including nonnegativity) as a closed polyhedron P.
For two distinct finite endpoint pairs, strict concavity of the sum
of square roots makes its value at any proper mixture strictly larger
than the mixture of values. Applying the strictly decreasing convex
reciprocal yields strict convexity, even on the axes. Extension by
infinity at the origin is lower semicontinuous by divergence there.
Every changed free node touches a positive interval, so summation preserves
strictness. A nonempty compact P containing a finite profile therefore
attains a unique minimum by lower semicontinuity. The eliminated controls
are unique too. A cap on each speed or bounded accelerations from a fixed
start suffice for boundedness. An isolated fixed stop separates adjacent time
terms. It splits the optimization only when the constraints also separate,
as with stage-local rows in (x_i,u_i). For example a bound on the sum
of the two neighboring squared speeds still couples the two sides.
With no free nodes simply check feasibility and time.

Conversely an unbounded polyhedron here with a finite profile has a
nonzero recession direction, necessarily nonnegative, strictly reducing
time along the ray. For (0,z,0) on unit intervals T=4/√z approaches
zero without attaining it. Forcing z=0 instead leaves only infinite time,
and imposing z<=-1 empties P. A zero length breaks control elimination
and can leave arbitrary controls. An extra unused variable destroys
uniqueness in the augmented space. The proof concerns node values only.

## CP-3. Physical rows and sensitivity

Eliminate equalities and always-tight rows on the affine hull first.
Check constant rows for feasibility. Assume a bounded feasible set,
a strictly feasible point with positive free speeds and finite T, and
smooth data in a fixed reduction. Include free positivity among m rows.
With slack s=b-Az minimize B=T-μΣ log(s_j/ref_j) for μ>0 seconds and
fixed positive same-unit references. Compactness and divergence at the
boundary ensure interior attainment. No physical bound is relaxed.

At any strict iterate let λ=μ/s and r=T_z+Aᵀλ. By convexity,
0<=T(z)-T*<=rᵀ(z-z*)+λᵀ(Az*-Az)<=D||r||₂+mμ,
where D bounds feasible diameter. At stationarity the residual vanishes.
Without D use a support LP for the first term if finite. Infeasible
iterates have no such certificate. At z=1/4 for T=2/√z, 0<z<1,
μ=.01, the gap 2 exceeds .02. Early stopping matters.

For F=B_z, H=T_zz+Aᵀdiag(μ/s²)A. Each interval contributes
2h[2 dg dgᵀ/g³ - Hess(g)/g²] for g the sum of endpoint speeds,
differentiating free positive entries only. Negative diagonal Hess(g)
makes H positive definite on independent free coordinates. For C¹ F
and nonsingular H the implicit function theorem gives H z_p=-F_p
(including row and boundary dependence), dT/dp=T_p+T_zᵀz_p.
This differentiates a converged optimum. Small residual alone cannot
certify sensitivity with ill-conditioning. A varying fixed squared speed
at zero has singular square-root derivative. A fixed zero left as a log
row gives log(0). Duplicate caps preserve primal feasibility but multiply
their barrier weight and can make hard KKT multipliers nonunique.

For two half-metre steps from rest to rest, acceleration magnitude <=1,
squared cap p, z*=min(p,1). Left/right derivatives at 1 are 1 and 0.
Both acceleration signs on each interval give slacks 1±z twice.
Add z and p-z. Then F=-z^(-3/2)+μ[-1/z+1/(p-z)+
2/(1-z)-2/(1+z)]. At p=1 the three tight rows give
z_p=(μ/(p-z)²)/H tending to 1/3 since 1-z ~ 3μ.
Duplicating the speed cap changes this limit to 1/2. A small time
gap cannot bound gradient error at a switch.

## CP-4. Reproduction and evidence

Run `python3 -B -m unittest -v > /tmp/chronopath-results.txt` at repo root.
Recorded in results.txt using Python 3.13.7, NumPy 2.2.1, SciPy 1.18.0,
float64, deterministic inputs. No TOPP-RA runtime dependency.
The dense SLSQP reference solves the convex formulation independently
with linear difference constraints and analytic objective gradients.
It checks solver status, primal feasibility and the attainable envelope. This is a small-scale
research check without a general dual certificate.

From rest to rest, acceleration magnitude a and speed cap V imply
x(s)<=min(2as,2a(L-s),V²). The envelope is attainable by accelerating,
possibly cruising, then braking. Integrating gives 2√(L/a) for L<=V²/a
and L/V+V/a otherwise. Sampling that envelope yields the largest feasible
node vector since the minimum remains 2a-Lipschitz. Linear interpolation
of x between nodes can fall below it at missed switches, increasing time.

* grid rows give V (m/s), interval count, max squared-speed error (m²/s²),
  absolute discrete time error and signed continuous gap (s), acceleration
  and speed excess (m/s² and m/s). For L=1 m, a=1 m/s², 20 cases had
  maxima 2.11e-15, 8.89e-16, 0.007689, 2.65e-14 and 0 respectively
  (rounded up). The smallest signed gap was 0 s. The 1e-8
  regression budgets at unit scale allow solver variation while resolving
  the smallest tested misalignment. A nonuniform moving-start case,
  invalid grids, nonfinite limits, unreachable speed and adjacent stops
  are checked separately.
* barrier rows give p (m²/s²), μ (s), time gap (s), minimum slack in
  squared-speed units, absolute retained stationarity residual, scalar H, dz/dp,
  absolute hard derivative bias (None at switch), and absolute errors
  against re-solved central differences at 1e-6, 1e-7, 1e-8 in p.
  Across 12 cases max gap was 0.028799 s, minimum slack 7.15e-6
  (rounded down), max residual 1.16e-15, H from 39.38 to 1.96e5
  (scalar condition number 1). Max bias away from the switch was
  0.01723. Max difference errors were 8.23e-5, 8.24e-7 and 1.36e-8.
  The coarse step crosses appreciable curvature near μ=1e-5. The two
  smaller steps are checked to 2e-6 to allow truncation and root rounding.
  D=min(p,1) here. Each case checks the residual-adjusted gap and strict slack.

These are sampled results at ordinary SI scales. Extreme magnitudes,
ill-conditioned multivariate barriers, arbitrary robot paths, continuous
constraint certification and production performance remain untested.

### Helium R1 replication and numerical limits

To replay the pre-fix cases, copy test_scales.py from commit 5a3f868 into a temporary directory
with `git show 2c9e143:reference.py` saved there as reference.py and run
`python3 -B -m unittest -v test_scales` there. At L=100 m, 10 equal
steps, a=V numerically 1000, 5000, 10000 and 100000, the original
solver accepted 0.636396, 0.422140, 0.379473 and 0.120000 s. Exact
times were 0.632456, 0.282843, 0.200000 and 0.063246 s. Absolute
finite-difference steps and unscaled gradients allowed false convergence.

The revised solve scales nodes by local distance, normalizes constraint
rows and time, and differentiates the two incident time terms per node.
A positive machine-epsilon floor in scaled coordinates keeps the gradient
finite. After optimization it checks the relative node error against the
independent envelope min(V²,start²+2as,end²+2a(L-s)) for s measured
from the first node. The envelope never supplies the optimizer result.
A 1e-8 relative budget on each interior node and on physical limits
rejects false success including floor bias. This is a research acceptance
threshold at the tested scales. Very small intervals with moving boundaries
can lose accuracy by subtraction and trigger rejection. Inputs must yield
normal positive squared speeds (except stops), stage budgets and times.
The continuous formula compares V with √L √a to avoid squaring V.

Scaled rows list L, minimum interval, a, V, computed and envelope seconds,
and max relative interior error. The eight cases include two irregular grids,
a small path and a tight speed cap. Max relative node error was 2.67e-15.
The largest absolute time difference was 1.14e-13 s. Boundary and invalid
input checks are in test_scales.py.

The barrier solver brackets log(z/(upper-z)) on [-40,40] for
upper=min(p,1). It retains upper-z separately and divides stationarity
by the sum of absolute terms. An unbracketed root, nonfinite diagnostics,
scaled residual above 1e-10 or a rounded boundary value raises ValueError.
F, H and dz/dp describe the internally resolved slack. Reconstructing
slack from rounded z can lose digits, so recompute F at the actual
iterate for a rigorous residual bound on an exported profile.
The cases (p,μ)=(1,1e-17) and (1e-12,1e-10) round to the upper bound
even with 85-digit Decimal bisection followed by float64 conversion.
They are rejected. For (1.2,1e-14) the old relative derivative error
was 0.02366. Stress rows give p, μ, cap multiplicity k, relative z and
dz/dp errors and scaled residual. Independent 240-step Decimal bisection
and central differences at 1e-25 min(p,1) give maxima 2.23e-16,
3.11e-15 and 7.90e-16 respectively across three accepted cases,
including μ=1e155. With k=2, m=7 (four acceleration rows, positivity
and two caps). The test uses diameter min(p,1) and checks the gap
with the corresponding residual allowance. These samples provide no
uniform error bound for arbitrary scales or cap multiplicities.

### Neon R1 replication on 5a3f868

Run the full suite above or `python3 -B -m unittest -v test_neon`.
For the earlier version create a temporary directory, place test_neon.py from 4b7aad4
there with reference.py and test_scales.py from `git show 5a3f868:<file>`,
and run the latter command there. The original review targeted 2c9e143.
On 5a3f868 all five D1 cases and the first two D2 cases already passed.
The 1e-6 switch refinement failed the independent check with relative node
error 4e-6. The 1e-9 m/s start failed SLSQP because interpolating squared
speeds alone initialized free nodes near zero. D3–D5 already gave resolved
slack diagnostics or explicit scale rejection, correct extreme continuous
times, and invalid-input errors. D6 is addressed in CP-1 and CP-2 above.

The seed now adds a triangular lift to the affine interpolant with half
the unused slope budget, then clips at the speed cap. This preserves
the endpoints and acceleration bound. Tightening normalized ftol from
1e-12 to 1e-14 resolved the 1e-6 case. Even so, a central node between
two tiny stages has very little weight in total time. At 1e-7 and 1e-8
the first solve still missed that node. If validation fails, solve again
from the seed maximizing the sum of scaled free nodes with the same
constraints. The attainable greatest vector proved above uniquely
maximizes this sum since every weight is positive. This fallback applies
only to this scalar model. A passing primary solve returns immediately. If retried,
only a fallback passing the same checks can supply the output. Neither receives the envelope
as input.

* neon rows report L, minimum step, a, V, start speed, time, absolute
  time error versus discrete envelope (s), maximum relative interior
  squared-speed error and relative acceleration excess. Across eleven
  cases maxima were 1.43e-14 s, 1.12e-15 and 5.56e-11. The 21-node
  V=.01 case took 110 s. Four refined grids took 2 s to roundoff.
  Separate asymmetric tests include either, both or neither of the two
  trapezoid switches at .125 and .875 m.
* objective rows report p, μ, k and absolute errors in z, dz/dp and
  dT/dp. A 75-digit Decimal golden-section search minimizes the log
  objective directly for 145 iterations at p and p±1e-13. Maxima over
  six cases were 1.12e-16, 6.78e-20 and 2.23e-16 respectively.
* near rows report p, μ, relative z and dz/dp errors, retained and
  reconstructed absolute residuals divided by the sum of absolute
  stationarity terms for each respective representation, and relative H error. Maxima versus
  Decimal were 2.23e-16, 2.23e-16 and 3.34e-15 for z, dz/dp and H.
  Retained residual ratios reached 8.50e-16. Reconstructing the slack
  gave up to 0.14933 at p=1, μ=1e-16. The returned diagnostics cannot
  certify that rounded iterate. Extreme inputs with unresolved roots,
  curvature overflow or sensitivity underflow are rejected in the tests.

### Neon R2 and Helium rounding checks

Run `python3 -B -W error -m unittest -v > /tmp/chronopath-r3.txt` and
`diff -u results.txt /tmp/chronopath-r3.txt`. To replay D1, copy only
test_r2.py alongside the original reference.py and test_scales.py from
4b7aad4 and run `python3 -B -m unittest test_r2.RoundTwo.test_asymmetric`
there. The original solver rejected 24 of the 30 moving cases. The
geometric grid passed with little margin. These are sampled comparisons
on the Python and SciPy versions above.

**D1. Moving boundaries.** For each free node we scale x by the minimum
of V², left+4a times distance from the left, and right+4a times distance
from the right (left and right are squared boundary speeds). Each distance
term uses its own boundary. The factor four makes this scale between the
greatest feasible x and twice that value, so the optimum in scaled units
lies in [1/2,1]. The epsilon floor cannot exclude it. Row scaling and
the analytic objective use these units. The separate factor-two envelope
remains a validation check only.

On the grid refined at both ends, a few ulps near the moving end produced
6.06e-8 relative acceleration excess after scaling alone. When a row
exceeds the existing 1e-8 budget, forward and reverse passes lower only
violating free nodes by at most 32 local ulps per adjustment, rounding
toward feasibility. This small correction covers the observed SLSQP
roundoff without projecting arbitrary profiles. Endpoints remain fixed.
The original relative physical and optimality checks still apply to the
returned vector. If neither candidate passes, solve raises. Extremely
short steps near moving endpoints can still be unrepresentable.

The test oracle propagates squared speeds forward and clips backward.
For [0,1e-8,2e-8,.5,1] with a=1, V=2 and speeds 0 to 1 it gives
[0,2e-8,4e-8,1,1]. Acceleration to 1 m/s takes 1 s over the first
half metre, then cruising takes .5 s. The discrete time is **1.5 s**.
Moving rows give case index (test_r2.py order), reversal flag, common
multiplier on length, acceleration and speed, time and absolute time
error (s), relative interior node error and relative acceleration excess.
Negating the reversed grid preserves tiny distances. Across five grids,
two directions and three scales, maxima were 4.45e-16 s, 1.12e-14
and 5.03e-9 respectively.

**D2. Same-point certificates.** The four-value barrier API is unchanged.
barrier_details additionally exposes the retained upper slack and the
sum of absolute residual terms from that representation. All exported
time bounds use barrier_checks.py to recompute the time gap, residual
and its own normalization at the exported float in 90-digit Decimal.
The scaled retained residual is a separate solver diagnostic.

Rounding rows list p, μ, k, exported time gap, invalid mixed allowance
(for comparison only), exported allowance, retained and exported residual
ratios, and relative retained slack error against Decimal bisection.
At p=.5, μ=7.9671135249850677e-18, k=20 the gap 3.1402e-16 s
exceeds the mixed 2.0183e-16 s. The consistent allowance is 0.6966 s.
At p=1, μ=3.9309e-17, k=1 the mixed inequality happens to hold, yet
the exported residual ratio is 0.3063. At this literal μ the naive
float64 gap is 4.4409e-16 s versus 2.2204e-16 s in Decimal. The mixed
allowance here is 2.4794e-15 s, so the smaller Helium allowance was
not reproduced at the supplied precision. Across both cases retained slack
relative error was at most 1.78e-15. A valid bound may be very loose.

**D3. Primary coverage.** Three ordinary 21-node grids must converge
with `allow_fallback=False`. This isolates the time objective even if the
scalar fallback could recover. Overflow of the total grid span raises
ValueError without a NumPy warning. Integral NumPy copy counts are
accepted, while booleans remain invalid. No general KKT certificate,
multivariate barrier or continuous robot safety claim is implied.
