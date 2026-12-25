# Fixed-grid implicit sensitivities

## CP-13 JVP

Grid::linearize solves internally and owns the immutable export while
borrowing the grid. It factors the final Hessian, including when no
Newton step was taken. This differentiates the smooth stationary solution
at fixed μ>0 and fixed grid, evaluated at a converged numerical point.
Iteration counts, line searches, hard optima and the budget policy are
outside the derivative. The reported normalized residual must also be
at most 1e-9. The final equilibrated condition estimate must be at most
1/√ε and each scaled linear residual at most 128ε as in Phase 2.

Parameters.rows follows stage then insertion order, including duplicates,
with columns (a,b,lower,upper) in the original physical row units.
Parameters.fixed is one squared-speed tangent per node. Require zero for
free nodes and fixed zero stops. Positive prescribed values can move.
Profile returns derivatives of squared speeds (m²/s²), accelerations
(m/s²) and traversal time (s) per direction unit. No grid, μ, stop
release or upstream robot model derivative is implied.

For row y=a u+b x_at with local state coefficients c, write L=y−lower,
U=upper−y, w=μ/U−μ/L and C=μ/U²+μ/L². The free gradient contribution
is w c. Its differential is w dc + c(C dy−μ dlower/L²−μ dupper/U²).
This also handles a strictly slack constant becoming state dependent.
Reject any touching constant and any physical slack differing from its
exact represented-input value by more than √ε relative to the FP slack.
Local rational products prepare the two-by-four mixed blocks once.
Fixed/free cross terms include time curvature as well as C c_i c_j.
Solve H dx_free=−B dp and insert prescribed tangents. Apply the span
difference to dx for du and contract with the time gradient for dT.
Storage and each product are linear in nodes plus rows.

Run `cargo test --test implicit -- --nocapture` and
`cargo clippy --all-targets -- -D warnings`. The scalar upper-limit
derivative on two half-metre stages with μ=.05 s differed from the
closed stationarity derivative by 3.34e-16 or less. On nodes
[0,.3,.85,1.5] m, moving both positive boundaries and all four central
right-row parameters, independent solves at ±h with tolerance 1e-12
gave maximum absolute component errors 1.62e-8, 1.62e-10, 6.15e-12,
5.06e-11 for h=1e-3 through 1e-6. Final equilibrated condition 1.28.
These maxima mix output units and describe this direction only.

## CP-14 VJP

Linearization::vjp takes a Profile of Euclidean output cotangents.
First form r = x_bar + Dᵀ u_bar + T_x T_bar with D the span difference.
Keep positive prescribed components as direct derivatives. Solve
H λ=r_free with the same cached symmetric factors as JVP, then subtract
Bᵀ λ from the parameter cotangents. Masked slots return zero. No dense
solution Jacobian is assembled. There is no API accepting detached
factors or caller-supplied solutions. Shapes and finite values are
checked. Callers must preserve the documented row order.

Run `cargo test --test implicit -- --nocapture`. Reusing one
linearization on the CP-13 coupled case, eight output axes and one
mixed loss had maximum absolute scalar central difference error
2.25e-11 (h=1e-5) and maximum transpose mismatch 8.33e-17. The
all-prescribed case x=(1,4), length 1, loss weights (3,4,2,9) gave
exact fixed derivatives (1,4.5). Wrong control length and infinite
time cotangents failed. These tests exercise first derivatives only.

## CP-15 Independent checks and limits

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test --locked
cargo test --release --locked
cargo build --locked --examples
python3 -B -W error validation/compare_sensitivity.py
cargo test --test implicit -- --nocapture
```

The Python script uses 82-digit Decimal arithmetic. The coupled oracle
starts at (.75,1.3), evaluates the full objective, differences that
objective at spacing 1e-19 for a dense two-variable Newton solve and
requires gradient below 1e-32. It re-solves at ±1e-12 for 14 parameter
axes and six mixed directions (Python random seed 1503). Loss weights
are (.3,−.1,.9,−.6,−.5,1.2,.3,1.4) on x,u,T. Maximum absolute
component, scalar loss and transpose errors were 7.26e-16, 5.15e-16
and 5.04e-16 respectively. The independent FP64 re-solves above
show the truncation and roundoff tradeoff at larger step sizes.

The scalar oracle bisects stationarity 210 times per solve and
differences independently optimized x, T and x+1.3T at ±1e-20.
With two bands [−1,1] and [−1,p], the hard optimum min(1,p) has
left slope 1 and right slope 0 at p=1. The finite barrier is smooth.
At μ=.001 s the upper-limit x sensitivities at .95, 1 and 1.05
were .998152, .498510 and .0003961. The two identical rows at the
tie have identical individual sensitivities. Including both neighboring
floats at 1 and μ=.01,.001,.0001 s, 15 cases had maximum errors
1.77e-15 in x, 1.37e-14 in dx, 1.21e-14 in dT and 2.12e-15 in
loss derivative. See validation/sensitivity.txt. The Rust normalized
scalar check also covers squared-speed scales 1e−40 and 1e40 with
length scaled by the square root (error below 1e−11).

At a two-ulp band the continuous stationary upper sensitivity is
approximately 1/2 even though the exported interior float cannot move
smoothly. A middle acceleration band ±1e−7 between two free nodes
triggers IllConditioned. On duplicate unit rows with tolerance 1e−30
both cap 0 (IterationLimit) and cap 100 (Stalled) met a 100 s budget
but differentiation failed as required. No bounds were relaxed.

On the Phase 2 toolchain, 46 debug and 46 release Rust tests and 17
Phase 0 tests passed. Repeating PHASE1.md and PHASE2.md commands
reproduced the saved official TOPPRA, LP, LDLT, pivot, barrier and
budget results. Phase I matched all 43 LP labels. Exact local
preparation has additional cost. Large-grid performance, extreme
dynamic range, higher orders and sensitivity error bounds for general
inputs remain unverified. The condition diagnostic describes the
equilibrated Hessian, not parameter scaling or cancellation in a loss.

## Neon R1 P3-D1 at 430ef46

Run `cargo test --release --test cruise -- --nocapture` and
`cargo test --lib wide` in addition to the CP-15 commands. Before
the change, tests/cruise.rs sparse failed all three cases. On uniform
rest-to-rest grids each left row bounds |u| by amax, and each interior
left state has bounds [0,vmax²]. The first acceleration upper direction
and unit losses on x[1] and u[0] gave the following results.

| N | L (m) | vmax² | amax | μ (s) | equilibrated condition | new dx[1] | new dT |
|---|---|---|---|---|---|---|---|
|95|10|1|1|1e-4|4.64046|0.210450|−0.350687|
|75|10|1|1|1e-5|2.65977|0.266657|−0.378403|
|95|5|.25|2|1e-4|1.00184|0.105156|−0.070487|

The first two JVPs failed during rescaling and the third during
substitution. All six VJPs returned IllConditioned because the old
wrapper mapped every factor error to that status. Factor range errors
now map to Numerical. A forward Converged result above the derivative
residual cap returns InsufficientAccuracy.

The derivative path keeps a normalized binary64 mantissa with a separate
integer exponent from contraction through equilibration, substitution,
unscaling and final products. The cached pivots and multipliers are
unchanged. Standalone LDLT remains strict. With A the equilibrated
matrix, every row must satisfy |Az−b| ≤ 128ε (|A||z|+|b|) using
the extended exponent. End conversion compares each rounded result
to the retained value and requires absolute error ≤ ε times its group
infinity norm. Groups are x, u, T, each row parameter column and fixed
coordinates. This protects whole small groups and permits vanishing
far tails. It gives no relative guarantee for a single tiny component
within a group or subsequent amplification by external callers.
A synthetic 2⁻¹²⁰⁰ intermediate recovered to 2⁻⁸⁰⁰ after unscaling,
then to 1 after contraction. An isolated unexportable derivative,
overflow, subnormal inputs and the existing ill-conditioned case fail.
The extended exponent adds work per operation without changing linear
complexity or significand precision. Cancellation and extreme ranges
during forward assembly remain limitations.

Across first, middle and last acceleration upper perturbations and
h=1e-4, 1e-5, 1e-6, 54 independent forward solves (tolerance 1e-11)
gave maximum absolute component discrepancy 1.925e-9 over x,u,T.
Localized state and control losses differed by at most 3.345e-10,
transpose mismatch 1.111e-16. Dense upper directions against time
passed at 1e-11. Debug and release each passed 51 tests, including
the range controls. Formatting, strict clippy, 17 Phase 0 tests,
official TOPPRA, LP, LDLT, pivot and Phase 2–3 reference checks passed
with saved outputs unchanged. No throughput or general error claim.
