# ChronoPath | Phase 0 research reference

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
Theorem 1 addresses exact discrete feasibility. If each maximum successor
map is nondecreasing, induction gives componentwise dominance and hence
optimality for any decreasing time cost. On an upper facet au+bx<=c
with a>0 the slope is 1-2hb/a. Coarse grids can reverse its sign.
Theorem 2 requires sufficiently small steps without zero inertia.
At a=0 retain the state constraint without division. Theorem 3 gives
an O(h) gap for the paper's sampled cost under its isolated-point
analysis (Appendix C assumes grid alignment). This does not certify
arbitrary grids, zero-inertia arcs or the exact stop times below.
Under Appendix D smoothness and boundedness, left collocation incurs
O(h) constraint error. Enforcing both ends with the same u gives O(h²)
by linear interpolation remainder. Neither guarantees continuous safety.

In the pinned source _one_step uses opposite objectives ±(1e-9 u - x),
a scale-sensitive perturbation of exact projection. _forward_step minimizes
-x-2hu. compute_parameterization flags FailUncontrollable for invalid
sets/start, retries failed forward solves by reducing x, and can leave
NaNs with ErrUnknown. Clipping to K and numerical reductions warrant
rechecking dynamics and physical rows even on Ok. Source comparison only.

## CP-2. Finite-grid theorem

Use SI units for a straight path in metres, forward motion only.
Integrating d(v²)/ds=2u gives u_i=(x_{i+1}-x_i)/(2h_i).
Average velocity gives exact time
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
start suffice for boundedness. An isolated fixed stop splits the problem.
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
with linear difference constraints and numerical objective gradients.
It checks solver status and primal feasibility. This is a small-scale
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
  maxima 2.89e-14, 7.73e-14, 0.007689, 1.58e-13 and 0 respectively
  (rounded up). The smallest signed gap was -5.33e-15 s. The 1e-8
  regression budgets at unit scale allow solver variation while resolving
  the smallest tested misalignment. A nonuniform moving-start case,
  invalid grids, nonfinite limits, unreachable speed and adjacent stops
  are checked separately.
* barrier rows give p (m²/s²), μ (s), time gap (s), minimum slack in
  squared-speed units, absolute stationarity residual, scalar H, dz/dp,
  absolute hard derivative bias (None at switch), and absolute errors
  against re-solved central differences at 1e-6, 1e-7, 1e-8 in p.
  Across 12 cases max gap was 0.028799 s, minimum slack 7.15e-6
  (rounded down), max residual 5.11e-12, H from 39.38 to 1.96e5
  (scalar condition number 1). Max bias away from the switch was
  0.01723. Max difference errors were 8.23e-5, 8.24e-7 and 1.05e-8.
  The coarse step crosses appreciable curvature near μ=1e-5. The two
  smaller steps are checked to 2e-6 to allow truncation and root rounding.
  D<=1 here. Each case checks the residual-adjusted gap and strict slack.

These are sampled results at ordinary SI scales. Extreme magnitudes,
ill-conditioned multivariate barriers, arbitrary robot paths, continuous
constraint certification and production performance remain untested.
