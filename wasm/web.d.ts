
export interface WaypointOptions {
    waypoints: Float64Array;
    dof: number;
    numWaypoints: number;
    numGrid: number;
    vMax: Float64Array;
    aMax: Float64Array;
    mu?: number;
}
export interface Violation {
    intervalIndex: number;
    sStart: number;
    sEnd: number;
    jointIndex: number;
    quantity: "velocity" | "acceleration";
    peakRatio: number;
    peakValue: number;
    limitValue: number;
    sPeak: number;
    sStar: number;
    exactWitness: string;
    excess: number;
}
export interface Certificate {
    gridSafe: boolean;
    encloseCertified: boolean;
    sGrid: Float64Array;
    qddGrid: Float64Array;
    denseS: Float64Array;
    denseQdd: Float64Array;
    violations: Violation[];
    solveMs: number;
}
export function retimeSingle(opts: WaypointOptions & { sDotStart?: number; sDotEnd?: number }): {
    feasible: boolean; totalTimeSec?: number; reason?: string; solveMs: number;
    sGrid: Float64Array; tGrid: Float64Array; sDot: Float64Array; sDotUpper: Float64Array;
    sDDot: Float64Array; q: Float64Array; qd: Float64Array; qdd: Float64Array;
};
export function retimeBatch(opts: Omit<WaypointOptions, "waypoints"> & {
    batchSize: number; waypointsBatch: Float64Array;
}): { feasible: Uint8Array; totalTimeSec: Float64Array; bestIndex: number; solveMs: number };
export function certifyTrajectory(opts: WaypointOptions): Certificate;
export function refineTrajectory(opts: WaypointOptions): Certificate & {
    addedGridPoints: number; refinedIntervals: Uint32Array;
    totalTimeSecBefore: number; totalTimeSecAfter: number;
};
