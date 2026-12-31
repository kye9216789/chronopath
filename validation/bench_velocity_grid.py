"""Deterministic host comparison on q(s)=s with a known release at 1/2.

One budget unit buys a velocity point (including solve nodes), a closed
velocity box, a geometry midpoint curvature, or a tangent box. Each method
gets one solve. Solver internals and post-hoc audits are outside the query
budget. Wall time includes grid construction and solve. Audit separately.
"""

from collections import Counter
from time import perf_counter

import numpy as np

import chronopath as cp
from chronopath.grid import propose_gridpoints, refine_velocity_grid
from chronopath.toppra import PolynomialPath
from chronopath.toppra.constraint import JointVelocityConstraintVarying

METHODS = ("uniform", "geometry", "secant", "envelope", "cap")
TRIALS = {"contact": None, "hidden": (0.706, 0.709), "near_start": (0.006, 0.009)}
OPTIONS = dict(v_start=1.0, v_end=1.0, safety_margin=0.2)
SEED = [0.0, 0.25, 0.5, 1.0]


def contact(s):
    return min(1.25, 0.625 + max(16 * (0.34375 - s), 4 * (s - 0.34375)))


def constraint(dip, calls):
    def point(s):
        calls["point"] += 1
        return [0.5 if dip and dip[0] < s < dip[1] else contact(s)]

    def box(a, b):
        calls["box"] += 1
        low = contact(np.clip(0.34375, a, b))
        high = max(contact(a), contact(b))
        if dip and a <= dip[1] and b >= dip[0]:
            low = 0.5
            if dip[0] < a and b < dip[1]:
                high = 0.5
        return [[-high, low]], [[-low, high]]

    return JointVelocityConstraintVarying(point, vlim_interval=box)


def plan(path, method, n, dip):
    calls = Counter()
    row = constraint(dip, calls)
    rows = [row]
    if method == "uniform":
        grid = np.linspace(0, 1, n)
    elif method == "geometry":

        class Geometry:
            path_interval = path.path_interval

            def __call__(self, s, order):
                calls["geometry"] += 1
                return path(s, order)

        grid = propose_gridpoints(
            Geometry(),
            gridpoints=np.linspace(0, 1, (n + 1) // 2),
            max_seg_length=1.5 / (n - 1),
            min_nb_points=2,
        )
    else:
        refined = refine_velocity_grid(
            path,
            row,
            gridpoints=SEED,
            events=(0.5,),
            max_points=n,
            max_rounds=n,
            atol=1e-5,
            mode="sample" if method == "secant" else "interval",
            caps=method == "cap",
        )
        grid = refined.grid
        if method == "cap":
            calls["tangent"] += len(grid) - 1
            try:
                rows.append(refined.cap_constraint(**OPTIONS))
            except ValueError as error:
                if "endpoint speed conflicts" not in str(error):
                    raise
                return grid, calls, None
    assert len(grid) == n and 0.5 in grid
    result = cp.retime(path, rows, gridpoints=grid, mu=0.0, backend="cpu", **OPTIONS)
    return grid, calls, result


def replay(result, dip):
    trajectory = result.trajectory
    times = np.linspace(0.0, trajectory.duration, 65537)
    events = np.array([0.3046875, 0.34375, 0.5, *(dip or ())])
    probes = np.concatenate(
        (events, np.nextafter(events, 0.0), np.nextafter(events, 1.0), result.profile.s)
    )
    s = np.concatenate((trajectory(times).ravel(), probes))
    speed = np.concatenate(
        (
            trajectory(times, 1).ravel(),
            np.sqrt(np.interp(probes, result.profile.s, result.profile.x)),
        )
    )
    limit = np.interp(
        s, [0, 0.3046875, 0.34375, 0.5, 1], [1.25, 1.25, 0.625, 1.25, 1.25]
    )
    if dip:
        limit[(s > dip[0]) & (s < dip[1])] = 0.5
    excess = np.maximum.reduce([np.zeros_like(speed), -limit - speed, speed - limit])
    assert np.isfinite(excess).all()
    i = excess.argmax()
    return excess[i], s[i]


def compare(label, sizes, budget=None):
    path = PolynomialPath([0, 1])
    summary = {method: Counter() for method in METHODS}
    costs = {method: [] for method in METHODS}
    for trial, dip in TRIALS.items():
        timings = {method: [] for method in METHODS}
        runs = {}
        for repeat in range(10):
            for method in METHODS if repeat % 2 == 0 else reversed(METHODS):
                start = perf_counter()
                run = plan(path, method, sizes[method], dip)
                elapsed = 1000 * (perf_counter() - start)
                if repeat:
                    timings[method].append(elapsed)
                runs[method] = run
        baseline = runs["uniform"][2].trajectory.duration
        for method in METHODS:
            grid, calls, result = runs[method]
            if budget is not None:
                assert calls.total() <= budget
                if result is not None:
                    assert calls.total() == budget
            median, p95 = np.percentile(timings[method], [50, 95])
            mad = np.median(np.abs(timings[method] - median))
            prefix = (
                f"{label} {trial} {method} N={len(grid)} queries={calls.total()} "
                f"{dict(calls)} solve={int(result is not None)} ms={median:.3f}/{p95:.3f} MAD={mad:.3f}"
            )
            stats = summary[method]
            if result is None or result.status != "Ok":
                stats["failed"] += 1
                print(prefix, "endpoint conflict" if result is None else result.status)
                continue
            audit = Counter()
            start = perf_counter()
            report = cp.verify_between_nodes(
                path, result.trajectory, [constraint(dip, audit)], method="enclose"
            )
            worst, where = replay(result, dip)
            duration = result.trajectory.duration
            cost = duration / baseline - 1
            costs[method].append(cost)
            stats[report.verdict] += 1
            stats["worst"] = max(stats["worst"], worst)
            print(
                prefix,
                f"audit_ms={1000*(perf_counter()-start):.3f} audit_queries={audit.total()} "
                f"{report.verdict} overspeed>={worst:.8g} at={where:.17g} duration={duration:.7f}s cost={cost:+.2%}",
            )
    for method, stats in summary.items():
        print(
            f"{label} {method} failures={stats['failed']} proven={stats['proven']}/{len(TRIALS)} "
            f"worst>={stats['worst']:.8g} mean_paired_duration_cost={np.mean(costs[method]):+.2%}"
        )


def main():
    print(
        "Narrow dips can escape secants. Dense clock replay plus nominal one-sided probes "
        "only lower-bound worst overspeed. Caps may slow or block solves."
    )
    print(
        "CPU FP64, mu=0, margin=.2, endpoints=1, one solve allowed. "
        "Warm grid+solve median/p95 and MAD over 9 alternating runs after one warmup. "
        "Proof includes failures in the denominator. Costs use successful pairs versus uniform."
    )
    for n in (17, 33):
        compare(f"N{n}", dict.fromkeys(METHODS, n))
    print(
        "89 queries per plan. Uniform N, geometry 2N-1, secant 3N-1, "
        "envelope 5N-6, cap 6N-7 from four seed nodes. Conflicts stop before solving."
    )
    compare("B89", dict(zip(METHODS, (89, 45, 30, 19, 16))), 89)


if __name__ == "__main__":
    main()
