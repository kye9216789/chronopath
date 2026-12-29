import assert from "node:assert/strict";
import { readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

const pkg = resolve(process.argv[2] ?? "wasm/pkg");
const cp = await import(pathToFileURL(pkg + "/chronopath_wasm.js"));
await cp.default({ module_or_path: readFileSync(pkg + "/chronopath_wasm_bg.wasm") });
const opts = {
    waypoints: Float64Array.of(0, 1, 0), dof: 1, numWaypoints: 3, numGrid: 4,
    vMax: Float64Array.of(3), aMax: Float64Array.of(3), mu: 0.005,
};
const before = cp.certifyTrajectory(opts);
const after = cp.refineTrajectory(opts);
assert(before.gridSafe && !before.encloseCertified);
assert.equal(before.violations.length, 1);
assert.equal(before.violations[0].sPeak, 0.5);
assert(before.violations[0].peakRatio > 1.4);
assert(after.gridSafe && after.encloseCertified);
assert.deepEqual(after.refinedIntervals, Uint32Array.of(1));
assert.equal(after.addedGridPoints, 3);
assert.equal(after.violations.length, 0);
const batchSize = 256;
const waypointsBatch = Float64Array.from({ length: batchSize * 3 }, (_, i) =>
    i % 3 === 1 ? 1 + Math.floor(i / 3) / 256 : 0);
for (const mu of [0, 0.005]) {
    const args = { ...opts, mu, numGrid: 65 };
    const single = cp.retimeSingle(args);
    assert(single.feasible);
    assert.equal(single.q.length, 65);
    assert.equal(single.sDDot.length, 64);
    assert.equal(single.q[32], 1);
    assert(single.sDotUpper.every(Number.isFinite));
    const batch = cp.retimeBatch({ ...args, batchSize, waypointsBatch });
    assert(batch.feasible.every(Boolean));
    assert.equal(batch.totalTimeSec[0], single.totalTimeSec);
    assert.equal(batch.bestIndex, 0);
    console.log({ mu, singleMs: single.solveMs, batchMs: batch.solveMs });
}
if (process.argv[3]) {
    writeFileSync(process.argv[3], JSON.stringify({ opts, before, after },
        (_, x) => ArrayBuffer.isView(x) ? Array.from(x) : x) + "\n");
}
