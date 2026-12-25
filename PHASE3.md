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
