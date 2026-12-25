# Phase 1 numerical reference

Run `cargo test -- --nocapture` from the repository root. Tests use
Rust 1.90.0 and f64. Numerical results below are sampled, not uniform bounds.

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
express admissible next x as affine lower and upper lines in current x.
Intersect every lower-versus-upper inequality plus state-only rows and
fixed values. This Fourier–Motzkin projection costs O(m²) per stage for m
rows. Grid::solve takes **squared** start speed, maximizes each successor,
then recovers u and exact interval times. Explicitly add endpoint rows
where required. A missing terminal is invalid. Unbounded greedy maxima
return Numerical. GreedyStop distinguishes an infinite-time greedy
trajectory from an empty projected set. On unit steps with x1<=1 and
2x1+x2<=3, greedy takes 5 s while (.9,1.2) takes 4.9123390782 s.
General finite-grid optimality requires additional hypotheses (README CP-1).

A 25-stage regression exposed a false empty intersection when rebuilding
both forward limits at a backward boundary. The forward pass now uses
the implied upper limits, clips to the next interval and rechecks both
physical sides in difference form within 128 machine epsilons times the
larger magnitude of the evaluated value and its nearest bound. This
roundoff allowance targets ordinary scales, with no absolute floor.
Backward projection still uses float64 comparisons. Ill-conditioned or
near-degenerate rows can be misclassified. No exact feasibility certificate.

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
4.45e-16, 8.89e-16, 2.23e-16, 5.73e-8, 1.21e-7, 9.29e-8, 1.01e-8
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
