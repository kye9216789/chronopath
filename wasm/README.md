# ChronoPath CPU showcase

Run from the repository root with Rust 1.90 and Node 24. Match the CLI version to the wasm-bindgen entry in wasm/Cargo.lock.

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.131 --locked
cargo test --manifest-path wasm/Cargo.toml
wasm/build-web.sh
node wasm/smoke.mjs wasm/pkg /tmp/certify-demo.json
```

Serve the generated package over HTTP with the WASM MIME type. Keep the JS, types and binary together. The build script appends the object API to wasm-bindgen's web module. The smoke test writes the actual input and both certificate results under `opts`, `before` and `after`.

```js
import init, { retimeSingle, certifyTrajectory, refineTrajectory } from "./pkg/chronopath_wasm.js";
await init();
const opts = {
    waypoints: Float64Array.of(0, 1, 0), dof: 1, numWaypoints: 3, numGrid: 4,
    vMax: Float64Array.of(3), aMax: Float64Array.of(3), mu: 0.005
};
const profile = retimeSingle(opts);
const before = certifyTrajectory(opts);
const after = refineTrajectory(opts);
```

## Waypoints

Use flat FP64 arrays in lane, waypoint, joint order. The spline uses natural boundary conditions and equally spaced parameters in [0, 1]. Limits are symmetric magnitudes per joint. Times are seconds. Grid size is a node count from 2 through 4096. End speeds default to zero. Zero mu selects reachability, positive mu selects the log barrier. The batch call solves all lanes in one WASM invocation. Failed lanes have NaN duration and bestIndex is -1 if none succeed. Check feasible before using a profile. solveMs includes conversion and runs synchronously, so use a Web Worker for large batches and certification.

Joint outputs are node-major. sDDot has one entry per interval. qdd uses the outgoing acceleration at internal nodes and the incoming acceleration at the last node. denseS repeats boundaries to show both sides of acceleration jumps. gridSafe compares FP64 values at both ends of intervals. Only encloseCertified means that the core proved all between-node bounds on the represented polynomial derivatives. A false result with no witnesses means unresolved. Exact rational witness coordinates are strings. Numeric witness excess and analytic peak estimates use FP64 and can round to zero excess near contact. Refinement bisects unproven intervals for up to eight rounds with the original mu and reports original interval indices. Check the returned verdict even after refinement.

## Lower-level exports

For N nodes, row data are contiguous [lane, node, row, 4] tuples (a, b, lower, upper) for lower ≤ a u + b x ≤ upper, where x is squared path speed and u is path acceleration.

- solve_reachability_batch uses the core packed collocation convention including terminal projection. Each lane has 6N+1 floats in order status, seconds, x[N], u[N-1], controllable[N,2], reachable[N,2]. Bounds are low then high. Missing values are NaN. Status codes 0 through 5 mean OK, infeasible, greedy stop, unbounded, unresolved predicate and invalid lane.
- solve_barrier_single applies finite rows at both ends of each interval and returns x[N], u[N-1], seconds.
- verify_and_refine_cubic accepts local position coefficients in [piece, joint, ascending power 0..3] order. It returns JSON with the initial and refined grids, squared speeds, witness, verdicts and termination. The core inserts interior knots before solving. Endpoint arguments here are speeds. The barrier weight is 0.001.

## Robot export

With the release Python wheel and PyTorch installed, run `python examples/showcase_7dof_optimize.py --out /tmp/hero-7dof-trace.json`. CUDA requires a CUDA-enabled wheel. The adjacent showcase_certify_demo.json is the Python polynomial speed example. The Node command above produces the separate browser acceleration example.

The first joint is at the world origin. Rotate each frame about its listed local axis, then translate along local +X by the corresponding link length. The eight positions are the seven pivots and tool tip. All lengths are metres, joint angles are radians and torques are N·m. The arm is a synthetic serial model. The optimizer holds the first and last controls fixed and takes 50 Adam steps with a quadratic penalty below 65 mm capsule clearance. A 5% reserve on solver limits allows for inter-node variation. Each iterate checks 17 positions per interval including both sides of switches, plus 60 uniform time samples. These sampled checks do not certify continuous safety or self-collision. solverWallMs sums forward path, constraint, retiming and loss evaluations. It excludes backward passes and trace validation.
