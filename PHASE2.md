# Phase 2 finite-grid barrier solver

The APIs take the Phase 1 grid, metre path units, squared speeds x and
constant stage accelerations u. Inputs and returned states are binary64.
Evidence is sampled on Rust 1.90.0 and Python 3.13.7, NumPy 2.2.1,
SciPy 1.18.0. Run examples from the repository root.

## CP-9 Phase I

Grid::phase_one tests whether a positive common inequality slack exists
after substituting prescribed nodes. It need not maximize that slack.
Free positivity and both sides of each nonconstant row count separately.
Satisfied constants, including equalities, are omitted. The reported
minimum is a raw diagnostic across possibly different units.

A backward sweep projects the closed adjacent strips. For each free
coordinate, a pinched interval or identical opposing lower and upper
lines forces a boundary. Empty outer projections prove infeasibility.
Each stage uses local rational operations on the supplied floats and
rounds propagated ranges outwards to binary64, bounding operand growth.
This does not invoke the CP-7 solver. A forward conditional midpoint
sweep proposes a witness. A forced boundary requires a closed witness
or an exact unrounded closure proof. Strict witnesses are checked against
exact rows and floating-point physical evaluations. If a witness cannot
be established, return Unresolved rather than infer infeasibility.
For example, a one-ulp open interval has no float64 member. BoundaryOnly
describes the linear closure and does not promise finite traversal time.

```sh
cargo test --test interior
cargo build --example cp7_driver
python3 -B validation/compare_interior.py
```

An independent HiGHS common-slack LP (seed 9201, two free nodes, three
half-metre stages, |u|<=1 on the outer stages) agreed on all 43 cases.
31 strict witnesses, 3 boundary-only, 9 empty. Maximum observed witness
violation zero, minimum strict slack 0.00182904 in the sampled row units.
This comparison excludes gaps comparable to LP tolerances. The one-ulp
case is checked separately by its representability.

## CP-10 Structured Newton

Grid::barrier accepts Options with μ in seconds, dimensionless stationarity
tolerance and iteration cap. The Phase I seed and two one-sided projections
check boundedness. A coordinate unbounded in both projections is unbounded
in the chain since compatible prefixes and suffixes meet there.
The Newton loop uses only f64. Prescribed coordinates have zero steps and
unit diagonal placeholders. Each free node contributes −μ log x. Each
nonconstant two-sided strip contributes two logs, including duplicates.
For span d=2h and s=√x+√y, time is d/s. Its x gradient is −g where
g=d/(2s²√x). Diagonal curvature is g(1/(2x)+1/(s√x)) and mixed
curvature g/(s√y). Each log adds μ times an outer product of its
slack derivative divided by slack. Only adjacent entries are stored.

The line search halves a full step up to 64 times, requiring positive
free nodes, outward-rounded physical row enclosures inside both bounds,
and Armijo decrease with coefficient 1e-4 on the rounded displacement.
Time differences use rationalized square roots. Log changes use log1p
of the affine slack change divided by the old slack. Subtracting rounded
slacks stalled the two-variable μ=.01 case before this correction.
Stationarity is the maximum componentwise gradient magnitude divided
by the sum of absolute contributions per component. Default tolerance
1e-9 is a stopping rule. IterationLimit and Stalled retain a feasible
iterate. They do not imply convergence.

LDLᵀ solves the diagonally equilibrated tridiagonal system. A diagonal
sign transformation makes off-diagonals nonpositive. For SPD the
transformed inverse is entrywise nonnegative, so a signed ones solve
estimates the infinity condition number. Reject a step if the estimated
condition times epsilon exceeds √epsilon or the normwise scaled solve
residual exceeds 128 eps. These are diagnostic policies, not certified
forward errors. Tests reject a near-rank-one system even when factorable.

```sh
cargo test --lib --test barrier -- --nocapture
cargo build --example barrier
python3 -B validation/compare_barrier.py
```

validation/barrier.txt columns are nodes, μ, iterations, backtracks,
absolute max x and time errors, minimum strict slack, independent
stationarity infinity norm, solver scaled residual, max equilibrated
condition and max scaled linear residual. Compare 1 and 2 free nodes
on [0,.5,1] and [0,.25,.625,1] m with zero endpoints, |u|<=1 m/s²,
μ=.1 through 1e-5. A 78-digit Decimal reference uses 110-step
bisection, nested for the second coordinate, and differences the direct
objective at step 1e-26. Ten cases converged. Max x error 5.32e-13
m²/s², time error 5.25e-13 s, independent stationarity 1.11e-10,
minimum slack 1.77e-5, max condition 1.183 and linear residual
8.13e-17. Hessian vs gradient differences at step 1e-5 on a coupled
right-end row had maximum absolute error 1.51e-8. This comparison
does not qualify ill-conditioned or large robotic systems.

## CP-11 Exported time budget

Grid::barrier_budget reserves half the requested seconds for mμ and
uses the other half as headroom. Grid::assess can also audit a supplied
Solution. Met requires an upper bound no larger than the target.
BoundExceeded means the certificate is too loose or the iterate is too
far from optimal. Unverified supplies no numeric bound. Newton status
and certificate status are separate.

For each free node intersect forward and reverse outer projections to
bound every feasible coordinate. Let R_i be the maximum distance from
the exported coordinate to either endpoint. At the exported x use
λ_j=μ/slack_j. Convexity and feasibility of x* give

```text
T(x)−T* <= mμ + Σ R_i |g_i| + Σ R_i |r_i−g_i|
```

Here r is the exact barrier gradient and g is its recomputed FP64
counterpart. The first sum is the finite iteration term. The second is
charged to roundoff along with the difference between reported seconds
and enclosed T(x). Audit uses exact rational row slacks and barrier
derivatives at exported floats. It brackets square roots by adjacent
floats, verifies the squares, and encloses the monotone time and time
gradient terms. Rational-to-float sums are rounded outward and checked.
This one-time audit is separate from the Newton loop. It bounds the
represented discrete model only, with no continuous discretization or
upstream coefficient uncertainty allowance.

```sh
cargo test --test budget -- --nocapture
cargo build --example barrier
python3 -B validation/compare_budget.py
```

validation/budget.txt records node count, budget in seconds, iteration
cap, Met flag, true discrete time gap, total allowance and roundoff.
A 90-digit Decimal check against the hard acceleration envelopes at
the CP-10 grids verified all 30 cases (targets .1 to 1e-5 s, caps
0, 3, 100). Ten Met and twenty BoundExceeded. Maximum roundoff
allowance 1.89e-12 s. At a .001 s target the initial scalar gap was
.828427 s despite mμ=.0005 s. After 10 steps the gap was .00019994 s
or less with total allowance .000500001 s or less. Tests replace a
stored residual with zero and move x to a different interior point,
then to the boundary and NaN. Invalid exports cannot inherit a certificate.
