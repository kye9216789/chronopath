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
