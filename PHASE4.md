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

## CP-17 Adaptive forward solves

Run `cargo test --release --test refine -- --nocapture`. Path::grid
evaluates the original polynomials at each node, rounds coefficients
to binary64 and builds rows at both ends of every stage. Velocity
constraints at interior nodes therefore count twice in the barrier.
A fixed zero speed is checked directly against velocity limits.
Acceleration and effort retain both one-sided controls. The exact
CP-16 audit uses the actual returned x, original coefficients and exact
differences of represented node coordinates. A Proven result applies
to this continuous interpolant, not a controller using separately
rounded accelerations. It does not certify traversal time optimality.

Path::refine bisects each flagged stage once per round. Existing node
values and prescribed x entries are copied unchanged. Only newly
inserted nodes are free. Each new mesh gets a fresh solve at the same
μ, so barrier multiplicity and the discrete objective can change.
Stop on proof, node or round budget, missing floating midpoint, model
or solver failure, or nonconvergence. The node budget must accommodate
the initial mesh. A failed attempt preserves the last checked snapshot
if any. Read termination before using it. History counts checked solves
and Newton steps, excluding failed attempts. Call snapshot.grid.linearize
on the selected frozen mesh with the same options. It solves anew and
binds factors to that grid. No mesh selection derivative is supplied.

For q'=1, |q̇|≤2, |q̈|≤3, τ=4s(1−s)x on [0,1] m, x endpoints 1
and μ=.03 s, the 2-node solve (0 steps, 1 s) violated ±.8 N m by
.2 N m. Adding the midpoint gave 3 nodes, 5 steps, 1.09415565 s,
sampled peak .71839502 N m or less (1024 subdivisions per stage)
and proven compliance at depth 4. A depth-zero unresolved case with
limit 1.01 N m took the same node and step counts to prove compliance.
This is a work count, not a latency benchmark. Tests include an
interior prescribed stop, budget exits, infeasible next solve and a
one-ulp interval where the rounded tangent passes but exact replay
detects an excess and refinement reports Precision. Bisection need
not resolve a touching bound or produce a feasible mesh.
