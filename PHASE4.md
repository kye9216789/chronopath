# Phase 4 physical validation

## CP-16 Inter-sample checks

Path::check interprets finite binary64 inputs as exact reals. Path
position s is in metres. The global tangent polynomial dq/ds has degree
≤3 and its derivative gives curvature. Projected torque coefficients
are degree ≤2 in s. All arrays use ascending powers. Limits apply per
axis or effort channel, in rad/s, rad/s², N m for revolute joints
(m/s, m/s², N for prismatic). The path model is supplied independently
of the grid. No fit to node data, fit error or hardware margin is assumed.

For linear x(s)≥0, u=Δx/(2Δs) is constant on each closed stage.
Acceleration q' u+q'' x and torque A u+B x+C are cubics or lower.
For t in [0,1] on a subinterval the degree-three Bernstein basis is
nonnegative and sums to one. Inverting evaluation at 0, 1/3, 2/3, 1
gives four exact rational coefficients whose hull encloses the curve.
For velocity use all products of tangent hull endpoints (or all
coefficients) with both endpoint speeds. Compare signed products to
limits by exact squaring with sign cases. Dependency overestimation
can require subdivision. No square-root rounding enters the proof.

Nodes returns Sampled on an endpoint pass. Enclose returns Proven only
if every leaf passes the hull check, Violated(t) on an exact dyadic
witness in original stage coordinates, or Unresolved after exhausting
depth. Both one-sided knot limits are included. Isolated zero speeds
are allowed, consecutive zeros fail. The depth cap is 12, with worst
case 8191 visits per stage and channel. No integral tracking error,
jerk, or between-knot dynamics outside this polynomial model is covered.

Run `cargo test --release --test validation`. At unit x on [0,1],
endpoint-only passes miss peaks of 1, 3 and 1 for velocity,
acceleration and torque (each 0.1 above its limit). A quadratic peak
at 1235/4096 exceeds its limit by 2⁻³⁶ N m, unresolved at depth 4
and found at depth 12. Equality at the same peak is proven.
Independent stationary-root checks for x=1+s, 12 tangent offsets
and ±.01 limit offsets matched all 72 decisions at depth 9. Negative
tangents, a stop with different one-sided accelerations and invalid
inputs are tested separately. These cases do not imply completeness.
