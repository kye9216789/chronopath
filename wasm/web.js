
function inputs(opts, batch = false) {
    const { dof, numWaypoints, numGrid, vMax, aMax, mu = 0 } = opts;
    const count = batch ? opts.batchSize : 1;
    const points = batch ? opts.waypointsBatch : opts.waypoints;
    if (![dof, numWaypoints, numGrid, count].every(x => Number.isSafeInteger(x) && x > 0) ||
        numWaypoints < 2 || numGrid < 2 || numGrid > 4096 ||
        points.length !== count * numWaypoints * dof || vMax.length !== dof || aMax.length !== dof ||
        !Number.isFinite(mu) || mu < 0) {
        throw new RangeError("Invalid waypoint dimensions, grid size or barrier weight");
    }
    return [points, numGrid, vMax, aMax, mu];
}

function timedResult(start, raw, keys) {
    const result = JSON.parse(raw);
    for (const key of keys) {
        result[key] = Float64Array.from(result[key] ?? [], x => x ?? NaN);
    }
    if (result.refinedIntervals) result.refinedIntervals = Uint32Array.from(result.refinedIntervals);
    result.solveMs = performance.now() - start;
    return result;
}

export function retimeSingle(opts) {
    const start = performance.now();
    return timedResult(start, waypoint_single(...inputs(opts), opts.sDotStart ?? 0, opts.sDotEnd ?? 0),
        ["sGrid", "tGrid", "sDot", "sDotUpper", "sDDot", "q", "qd", "qdd"]);
}

export function retimeBatch(opts) {
    const start = performance.now();
    const [points, ...args] = inputs(opts, true);
    const totalTimeSec = waypoint_batch(points, opts.batchSize, ...args);
    const feasible = Uint8Array.from(totalTimeSec, Number.isFinite);
    let bestIndex = -1;
    for (let i = 0; i < totalTimeSec.length; i++) {
        if (feasible[i] && (bestIndex < 0 || totalTimeSec[i] < totalTimeSec[bestIndex])) bestIndex = i;
    }
    return { feasible, totalTimeSec, bestIndex, solveMs: performance.now() - start };
}

function certificate(opts, rounds) {
    const start = performance.now();
    return timedResult(start, waypoint_certificate(...inputs(opts), rounds),
        ["sGrid", "qddGrid", "denseS", "denseQdd"]);
}

export function certifyTrajectory(opts) {
    return certificate(opts, 0);
}

export function refineTrajectory(opts) {
    return certificate(opts, 8);
}
