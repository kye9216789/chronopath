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
