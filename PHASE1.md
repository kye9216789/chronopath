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
