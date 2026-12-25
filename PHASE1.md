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
