# Phase 1 numerical reference

Run `cargo test -- --nocapture` from the repository root. Tests use
Rust 1.90.0 and f64 inputs and outputs. CP-7 also uses exact rational arithmetic internally. Numerical results below are sampled, not uniform bounds.

## CP-5 Physical model

Supply derivatives per metre of increasing path s. Joint position is in
rad or m. With forward speed v in m/s, x=v² and u in m/s², joint velocity
is q′v and acceleration q′u+q″x. Signed velocity limits are divided by
the signed tangent, sorted, intersected with v>=0, then squared. At zero
tangent check whether zero velocity is allowed and keep q″x. Supply
path-projected inverse dynamics as a*u+b*x+c, including coupling and
gravity, with effort in N m or N. This assumes affine dynamics in (u,x).
No friction model, robot model or inter-sample safety is inferred.
Invalid finite ranges and nonfinite data are errors. Unsupported range
loss can produce Numerical. Joint and torque rows are checked at a pose.

`cargo test --test physical -- --nocapture` compares 24 (v,u) pairs
against q′=-2, q″=.75 and torque 3q̈+.5x+4. Maximum absolute torque
difference 3.56e-15 N m, no acceptance mismatch. Tests include zero
and negative tangents, incompatible signs, nonfinite and underflow cases.

## CP-6 Adjacent constraints

Grid nodes are strictly increasing metres. Prescribe squared speeds with
Some(x), including isolated stops. Grid::expand restores fixed nodes in a
free profile. Each interval has its own constant u=(right-left)/(2h).
Add rows sampled at either endpoint explicitly. A left row has coefficients
(b-a/(2h), a/(2h)), a right row (-a/(2h), b+a/(2h)). This models the
same control on both sides of one interval, allowing control jumps between
intervals. A fixed pair is checked directly. Adjacent prescribed zeros
cannot traverse a positive step.

`cargo test --test grid -- --nocapture` compares both forms on five stages
from 1e-12 to 1 m with an internal stop, a=-1.75 and b=.3. Maximum
absolute row error 1.12e-16 in row units. At h=1e-20 m and x=1 on both
ends, the difference form preserves the state term 1 while the expanded
coefficients lose it and return Numerical. Partial cancellation can still
reduce accuracy. Grid inputs are interpreted as represented f64 values.

## CP-7 Reachability and pinned comparison

Grid::controllable starts from a prescribed terminal x. At each stage,
express admissible u as affine lower and upper lines in current x.
Intersect every lower-versus-upper inequality plus state-only rows and
fixed values. This Fourier–Motzkin projection compares O(m²) pairs per stage for m
rows. Rational arithmetic cost depends on operand size. Grid::solve takes **squared** start speed, maximizes each successor,
then recovers u and exact interval times. Explicitly add endpoint rows
where required. A missing terminal is invalid. Unbounded greedy maxima
return Numerical. GreedyStop distinguishes an infinite-time greedy
trajectory from an empty projected set. On unit steps with x1<=1 and
2x1+x2<=3, greedy takes 5 s while (.9,1.2) takes 4.9123390782 s.
General finite-grid optimality requires additional hypotheses (README CP-1).

The 25-stage regression checks a backward boundary where rebuilding a
floating-point forward interval previously gave a false empty set. The
revised exact projection and bounded output checks are described below.
The original expanded CP-6 coefficients remain available for inspection,
but CP-7 no longer uses them in either pass.

Reproduce from the repository root with git, uv, a C compiler and Cargo.

```sh
d=$(mktemp -d)
sh validation/setup_toppra.sh "$d"
cargo build --example profile
"$d/env/bin/python" -B validation/compare_toppra.py
```

The setup checks v0.6.2 commit adc177e79977945833b641b7ef7d9a4f1da73023
and builds upstream Cython extensions in isolated Python 3.11.11 with
NumPy 1.26.4 and SciPy 1.13.1. See validation/toppra.txt. Seidel and
left collocation use the same path samples as Rust. Profile rows give
interval count, V, a, initial and final speeds, then maximum absolute
errors for Rust K against analytic intervals, Rust x and T against
Phase 0 SLSQP, Rust versus official K, x and T, then official dynamics
residual |Δx−2hu|. Times use the exact same formula on returned speeds.

For 11 feasible 1 m straight paths (7/10/25 uniform intervals plus two
nonuniform moving-boundary profiles), maxima in that order were
2.23e-16, 8.89e-16, 2.23e-16, 5.73e-8, 1.21e-7, 9.29e-8, 1.01e-8
in m²/s² or s for time. The official forward shrink described in README
is consistent with the observed dynamics discrepancy. The comparison
alarms at 1e-8 for the independent reference and 1e-4 for gross upstream
disagreement, allowing accumulated shrink on these short grids.
All three rejected 0 to 1.5 m/s at a=1 over 1 m. For q=(s,(s-.5)²)
at s=0,.5,1, the zero tangent imposes 2x1<=1. Rust matched analytic
K and x exactly, official max discrepancy 1e-8. These are discrete
checks, without continuous or general robot certification.

## CP-8 Reusable tridiagonal LDLᵀ

`Ldlt::factor` takes the diagonal and one off-diagonal of a symmetric
positive definite matrix. For e=A[i,i+1] it stores l=e/d[i] and
d[i+1]=A[i+1,i+1]−l e using fused multiply-add. Each immutable solve
performs forward substitution, diagonal division and backward substitution
on a copy of its RHS. Time and storage are linear. The API reports a
zero-based pivot index for a nonpositive or nonnormal computed pivot,
or if the propagated lower bound is nonfinite or at most 8 eps times
the input diagonal magnitude. This
conservative cancellation guard can reject positive definite inputs.
It is not a condition estimate. Unsupported multiplier range, nonfinite
input and solve overflow are errors. Intermediate underflow is not
exhaustively detected. There is no pivoting or regularization.

```sh
cargo test --test ldlt
cargo build --example ldlt
python3 -B validation/compare_ldlt.py
```

See validation/ldlt.txt, Python 3.13.7 and NumPy 2.2.1. Each row lists
matrix family, size, infinity-norm condition number, maximum scaled
residual ||Ax-b||∞/(||A||∞ ||x||∞+||b||∞), maximum absolute difference
from a dense LAPACK solve, and maximum absolute difference from a
manufactured solution before rounding b. Four RHS share each factor.
The 11 matrices cover Poisson systems up to n=128, a diagonally dominant
seed-712 system scaled by 1e-200, 1 and 1e200, and nearly singular
2-by-2 systems with final pivot 2^-12 through 2^-44. Tests budget
10 eps for backward error and 10 eps times condition number for forward
error on order-one solutions. Failure cases include zero, negative,
singular and one-epsilon pivots, shape errors and nonfinite data.

Max scaled residual 1.21e-16 and max dense difference 3.56e-15. At
condition number 7.04e13, both solvers agreed but the manufactured
solution differed by 0.001240 after RHS formation and solving. A zero
computed residual in float64 does not establish forward accuracy.

## Helium R1 follow-up on 25cfc8f

### CP-5 and CP-7 range checks

A torque bias of 1e16 N m made both shifted ends of [-1,1] equal
-1e16. A distinct velocity interval one ulp wide starting at the next
float above 1.5 also collapsed when divided by tangent 3. Both now
return Numerical. Exact equalities and the representable torque interval
[-2,2] in this example still work. Nonzero velocity magnitudes must
produce normal squared bounds. The code does not promise to detect
partial width loss or every underflow in upstream path coefficients.

With equal squared speeds 16 and the smallest positive f64 path step,
the computed stage time used to be zero. Each stage now requires a
normal positive duration. A subnormal duration is rejected too, while
the smallest normal duration passes. A tiny positive contribution can
still disappear when summed into a much larger total. Helium reported
30 exact-rational CP-7 probes with maximum interval error 8.882e-16
m²/s². This is reviewer evidence, separate from our upstream replay.

### CP-8 propagated pivot sign

For the exact real matrix represented by the input floats, write the
Schur pivot as p[i]=a[i]−e²/p[i−1]. Start the lower bound L at a[0].
For e≠0 and L>0, next_up(|e|/L) bounds |e|/p[i−1] from above.
Subtract that upper quotient times |e| from a[i] in one FMA and take
next_down. This gives a lower bound on p[i] by induction under IEEE
round-to-nearest with gradual underflow and correctly rounded division
and FMA. A zero edge restarts the bound at the exact next diagonal.
Division before multiplication avoids forming a potentially overflowing
square. Nonfinite or unresolved bounds fail closed. The former local
8 eps margin now applies to L, with no larger threshold. The extra
state is one scalar and the cost remains O(n). Pivot errors include
uncertain signs and do not imply proven indefiniteness.

Pivots and nonzero stored multipliers must be normal. Substitution
rejects nonzero subnormal outputs, detected product underflow with a
zero addend, and division of a nonzero RHS to zero or subnormal.
FMA cancellation to zero with a nonzero addend is not fully diagnosed.
No claim is made for flush-to-zero hardware or arbitrary extreme scales.

```sh
cargo test --test ldlt
cargo build --example ldlt
python3 -B validation/pivot_sign.py
```

The script uses Python 3.13 Fraction on binary64 inputs. It eliminates
the outer variables independently for the all-ones RHS and uses the
adjugate for the infinity-norm condition number. In validation/pivot_sign.txt
offsets are ulps of the middle diagonal from 0.3333333333333343, with
outer diagonal (3,1) and edges (1,3.1610136383170495e-8). Columns give
exact-arithmetic final pivot rounded for display, reference middle
solution, Rust middle solution or rejection, relative infinity-norm
solution error and condition number. On 25cfc8f the computed last pivot
was +1.87824e-15 versus −0.0188679245283 and the middle solution was
+3.55227e29 versus −3.60288e16. The revised factor rejects offsets
−1, 0 and +1. The +1 case is SPD but fails the conservative margin.
Offset +2 passes with condition 5.765e16 and relative error 0.167.
A positive pivot certificate alone cannot establish solve accuracy.

In a deliberately boundary-focused sweep, vary the middle entry by ±1
ulp including zero offset, the second edge within two ulps of the
rounded SPD threshold, both signs and scales 2^-500, 1 and 2^500.
All 54 indefinite and all 36 SPD samples were rejected. This is not a
population rejection rate. The 11 previous dense comparisons and 44
RHS still reproduce validation/ldlt.txt byte for byte.

## Neon R1 follow-up on 960a1ce

Neon reviewed 25cfc8f and passed CP-5, CP-6 and CP-8. CP-7 failed.
The five HiGHS mismatches reproduced on 960a1ce (trials 13, 25, 29,
31 and 51), as did cancellation at zero, a 0.0001 m step, 2000 and
5000 stages, and an erroneous empty opposing-row intersection.

### Projection and export

The solver models the **represented** binary64 coefficients, prescribed
states and computed spans. It converts them to num-rational BigRational
for backward sets and greedy selection. Use the row (a,b) on the left
and (a+2hb,b) on the right in (u,x). Include next-set membership as
bounds on x+2hu. Compare every lower and upper line exactly, without
a slope threshold. Prescribed pairs are checked in the same arithmetic.
The same real feasible set need not survive conversion from intended
decimal data to binary64. Exact arithmetic here protects projection
decisions after that conversion. It cannot recover original geometry.

The public intervals round their endpoints to nearest binary64. At a
rounded endpoint just outside the rational set, solve uses the exact
endpoint internally, preserves the caller's start in the output and
checks its row residuals. A start outside the displayed interval or an
empty exact projection yields Infeasible. A rounded output failing the
physical audit yields Numerical. No search over alternative rounded
profiles is attempted. Inputs exactly prescribed by Grid are hard
constraints. GreedyStop retains its separate meaning.

Reconstruct u from **exported** adjacent nodes. Re-evaluate each original
row with its own endpoint. Let S=max(|au|,|bx|,|nearest bound|) for a
violation and eps be f64 machine epsilon. The acceptance budget is

```text
16 eps S + min(|a| (eps x_left + eps x_right)/(2h), sqrt(eps) S).
```

The first term covers the state product, quotient and fused evaluation
at ordinary scales, including cancellation at a zero limit. The second
uses one relative epsilon per rounded node and caps that contribution
at roughly half the significant bits of an uncancelled operand. The cap
is a rejection policy, not a guaranteed error bound. It prevents a tiny
h from authorizing arbitrarily large relative violations. The solver
can still return small physical excesses. No continuous feasibility,
subnormal accuracy or safety margin is implied.

The cost of exact arithmetic is a tradeoff for this reference solver.
Long chains of coupled rows can grow numerator and denominator bit
lengths and storage substantially. The long-grid tests have simple
straight-path rows. Real-time use and worst-case resource limits have
not been qualified.

### Reproduction and independent checks

```sh
cargo test --locked --test projection -- --nocapture
cargo build --locked --examples
target/debug/examples/profile 2 1.7 0 0 0 .4999 .5 1
python3 -B validation/projection_edges.py
python3 -B -W error validation/compare_lp.py
# With the isolated environment from CP-7
"$d/env/bin/python" -B validation/compare_toppra.py
```

* D1. The three-step case gives x=[0,1.69966,1.7,0] to roundoff and
  maximum acceleration excess 2.23e-13 m/s². The h=.1 row u−.7x<=0
  at x=1 now returns the expected successor 1.14 to roundoff.
  The two fine rows in validation/toppra.txt give N, a, Rust envelope
  error, acceleration excess, and differences from official x and time.
  Rust matched the sampled triangular envelopes exactly for N=2000 and
  5000. Max acceleration excess was 6.67e-14 m/s². Max upstream
  differences were 2.51e-5 m²/s² and 1.30e-5 s. The dense SLSQP
  reference was omitted on these two long grids.
* D2. Python Fraction gives a 7.14419e-17 separation between equality
  starts for (.7,.3) and the row multiplied in binary64 by .3 with
  h=.3 and terminal x=1. The equalities conflict. The opposing inequalities
  admit that narrow interval. Exact decimal inputs both give 5/26.
  Scaling by .5 is exactly proportional. Tests also retain the one-ulp
  crossing that imposes x>=2 and reject disjoint parallel rows.
* D3. With terminal x=100, h=1e-15 and b=.04, the real interval has
  width about 4e-15 and no binary64 member. The two nearest states
  give row values 4 and −3.1054 outside [-1,1]. Both return Numerical.
  At h=1e-12 and b=4 the rounded lower endpoint gives 1.00183, but
  its next float 100.00000000079801 passes.
* validation/lp.txt replays Neon's seed 202601 using Python 3.13.7,
  NumPy 2.2.1 and SciPy 1.18.0 HiGHS. The independent LP uses explicit
  (x,u,y) and y−x=2hu. Across 100 cases with 2–9 intervals, left/right
  rows, fixed nodes and asymmetric limits, 50 profiles solved, 33
  backward sets were empty and 17 starts or greedy stops failed, with
  no status disagreement. Max K and x differences were 4.45e-16 and
  2.23e-15 m²/s², max u difference 5.14e-13 m/s² and max time difference
  4.45e-15 s. Recomputed dynamics and row excess reached 2.23e-16
  m²/s² and 3.03e-13 row units. HiGHS is a floating-point comparator.
  The 1e-8 sample alarm detects large discrepancies at these scales.
