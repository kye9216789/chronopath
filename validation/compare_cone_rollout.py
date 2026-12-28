import argparse
from fractions import Fraction as F

import cvxpy as cp
import numpy as np
from chronopath.cone import solve_cone_reachability


def cases():
    for a in (2.0**-54, 2.0**-25):
        for at, b in (("left", -a), ("right", -a / 2)):
            for sign in (-1.0, 1.0):
                yield (
                    f"constant-{a:g}-{at}-{sign}",
                    [0.0, 0.5, 1.0],
                    [(1, "left", 1.0, 0.0, -8.0, 8.0)],
                    [(0, at, a, b, 1.0, [[0.0, 0.0, sign]])],
                    0.25,
                )
    yield (
        "backward-repeated",
        [0.0, 0.0625, 0.125],
        [(0, "left", 1.0, 0.0, -8.0, 8.0)],
        [(1, "left", -2.0, 0.0, 1048576.0, [[0.998046875, 0.0, 524288.0]] * 4)],
        0.5,
    )
    for case in half_boundary_cases():
        yield (*case, 0.5)


def cancellation_cases():
    nodes = [0.0, 0.5, 1.0]
    tail = (1, "left", 1.0, 0.0, -8.0, 8.0)
    for power, height, slack, slope in (
        (32, 16, 0.5, 2.0**-22),
        (19, 10, 1.0, 2.0**-6),
    ):
        p = [[slope, 0.0, 2.0**power], [0.0, 0.0, 2.0**height]]
        cone = (0, "left", 0.0, 0.0, 2.0**power + slack, p)
        yield f"ball-{power}", nodes, [tail], [cone], 0.5, 0.5
    p = [[2 - 2.0**-8, 0.0, 2.0**19], [0.0, 0.0, 2.0**10]]
    yield (
        "hyperbola",
        [0.0, 0.0625, 0.125],
        [(0, "left", 1.0, 0.0, -8.0, 8.0)],
        [(1, "left", -2.0, 0.0, 2.0**19 + 1, p)],
        0.5,
        0.5,
    )
    for a in (2.0**-25, 2.0**-54):
        p = [[0.0, 0.0, 1.0], [a / 2, a / 2, 0.0]]
        cone = (0, "left", a, -a, 1.0, p)
        yield f"variable-{a:g}", nodes, [tail], [cone], 0.25, 0.25
    a = 2.0**-9
    face = (0, "left", a, 3 + a - 3 * 2.0**-22, -8.0, 1.125 - 2.0**-22)
    yield "near-stop", nodes, [face, tail], [], 0.375, 2.0**-30
    k, e = -8 / 17, 2.0**-40
    p = [
        [17, 17 + (8 + e) / k, (2 - np.sqrt(1 - k * k) - e / 2) / k],
        [0, 0, 1],
        [0, e / 2, 0],
    ]
    yield (
        "projected",
        nodes,
        [(0, "left", 1.0, 0.0, -1.0, 1.0)],
        [(1, "left", 8.0, 0.0, 2.0, p)],
        0.25,
        (0.0, 10.0),
    )


def half_boundary_cases():
    den, d = 0.125, 2.0**-50
    for b in (2, 5):
        for scale in (2.0**-52, 1.0, 2.0**52):
            for a, offset, perturbation in ((1, 1, d), (2, 0, 4 * d)):
                p = [[(-a + perturbation) * scale, b * scale, offset * scale]]
                cone = (0, "right", a * scale, -b * scale, offset * scale, p)
                yield (
                    f"signed-{a}-{b}-{scale:g}",
                    [0.0, den / 2, den],
                    [(1, "left", 1.0, 0.0, -1.0, 8.0)],
                    [cone],
                )
            reverse = (
                1,
                "left",
                -2 * scale,
                -b * scale,
                0.0,
                [[(2 - 4 * d) * scale, b * scale, 0.0]],
            )
            yield (
                f"backward-{b}-{scale:g}",
                [0.0, den / 2, den],
                [(0, "left", 1.0, 0.0, -8.0, 8.0)],
                [reverse],
            )
    for radius in (0.0, 2.0**-50, 0.125):
        cones = [
            (i, "left", 0.0, 0.0, radius, [[3.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
            for i in range(4)
        ]
        yield f"plateau-{radius:g}", np.arange(5) * 0.5, [], cones
    yield (
        "ellipse",
        np.arange(4) * 0.5,
        [],
        [(1, "left", 0.0, 0.0, 4.0, [[0.0, 3.0, 0.0], [1.0, 1.0, 0.0]])],
    )
    for seed in (7, 89):
        rng = np.random.default_rng(seed)
        cones = []
        for i in range(8):
            for a, b in rng.uniform([0.5, -0.15], [1.5, 0.15], (7, 2)):
                for sign in (-1, 1):
                    cones.append(
                        (
                            i,
                            "left",
                            sign * a,
                            sign * b,
                            2.0,
                            np.diag([0.04, 0.02, 0.01]),
                        )
                    )
        yield f"robust7-{seed}", np.arange(9) * 0.125, [], cones


def global_time(nodes, linear, cones, boundary):
    x = cp.Variable(len(nodes), nonneg=True)
    constraints = [x[0] == boundary, x[-1] == boundary]
    spans = 2 * np.diff(nodes)
    u = cp.multiply(1 / spans, cp.diff(x))
    for i, at, a, b, lo, hi in linear:
        v = a * u[i] + b * x[i + (at == "right")]
        constraints.extend([lo <= v, v <= hi])
    for i, at, a, b, rhs, p in cones:
        z = x[i + (at == "right")]
        if len(p) == 4 and np.all(np.asarray(p) == p[0]):
            p = [2 * np.asarray(p[0])]
        if len(p) == 1:
            for sign in (1, -1):
                c, e, f = map(F, p[0])
                coeff = [F(a) + sign * c, F(b) + sign * e, F(rhs) - sign * f]
                scale = max(map(abs, coeff))
                slope, m, h = [float(t / scale) for t in coeff]
                constraints.append(slope * u[i] + m * z <= h)
        else:
            constraints.append(
                cp.norm(np.asarray(p) @ cp.hstack([u[i], z, 1.0]), 2)
                <= rhs - a * u[i] - b * z
            )
    speed = cp.sqrt(x)
    problem = cp.Problem(
        cp.Minimize(spans @ cp.inv_pos(speed[:-1] + speed[1:])), constraints
    )
    value = problem.solve(solver="ECOS")
    assert problem.status == cp.OPTIMAL, problem.status
    return value


def residual(x, y, span, rows, faces, control=None):
    u = (y - x) / span if control is None else control
    errors = []
    for _, at, a, b, lo, hi in rows:
        v = F(a) * u + F(b) * (x if at == "left" else y)
        errors.extend([v - F(hi), F(lo) - v])
    for _, at, a, b, rhs, p in faces:
        z = x if at == "left" else y
        t = F(rhs) - F(a) * u - F(b) * z
        square = sum((F(c) * u + F(e) * z + F(f)) ** 2 for c, e, f in p)
        errors.extend([-t, square - t * t])
    return max(errors, default=F(0))


def steps(nodes, linear, cones, result):
    for i, span in enumerate(2 * np.diff(nodes)):
        rows = [r for r in linear if r[0] == i]
        faces = [r for r in cones if r[0] == i]
        x, y = map(F, result.x[i : i + 2])
        yield i, F(span), rows, faces, x, y


def check_residuals(step, control):
    i, span, rows, faces, x, y = step
    worst = max(residual(x, y, span, rows, faces, u) for u in (None, F(control)))
    assert worst <= 0, (i, worst)
    return max(F(0), worst)


def duration(nodes, states):
    speeds = np.sqrt(states)
    return sum(2 * np.diff(nodes) / (speeds[1:] + speeds[:-1]))


def audit(name, nodes, linear, cones, boundary, result, cpu, eps):
    assert result.status == "Ok" and result.x[0] == result.x[-1] == boundary
    assert np.all(result.x >= 0) and np.isfinite(result.seconds)
    if name.startswith(("signed-", "backward-", "constant-")):
        exact_peak = result.x[1] == 0.5
    else:
        exact_peak = True
        assert not result.escalated, name
    gaps = []
    worst = F(0)
    for step in steps(nodes, linear, cones, result):
        i, span, rows, faces, x, y = step
        worst = max(worst, check_residuals(step, result.u[i]))
        cap = cpu.controllable[i + 1][1]
        if not np.isfinite(cap):
            assert name == "ellipse" and i == 1
            cap = 4.0
        low, high = y, F(cap)
        for _ in range(64):
            if low >= high:
                break
            mid = (low + high) / 2
            if residual(x, mid, F(span), rows, faces) <= 0:
                low = mid
            else:
                high = mid
        gaps.append(float(low - y))
    k = np.asarray(cpu.controllable)
    bound = 64 * len(nodes) * eps
    bad_k = np.flatnonzero(
        ~np.isclose(result.controllable, k, rtol=bound, atol=bound).all(axis=1)
    )
    tolerance = np.full(len(nodes), bound, dtype=float)
    tolerance[[0, -1]] = 0
    if name == "ellipse":
        tolerance[1] = 2 * eps * (4 / 3)
        tolerance[2] = np.sqrt(9 * (8 / 3) * tolerance[1])
    step = np.flatnonzero(np.asarray(gaps) > tolerance[1:])
    replay_ok = np.all(abs(result.x - cpu.x) <= tolerance)
    fastest = duration(nodes, cpu.x + tolerance)
    slowest = duration(nodes, np.maximum(0, cpu.x - tolerance))
    time_ok = fastest * (1 - bound) <= result.seconds <= slowest * (1 + bound)
    assert abs(duration(nodes, result.x) - result.seconds) <= bound * result.seconds
    state = np.max(abs(result.x - cpu.x))
    dt = result.seconds - cpu.seconds
    print(
        f"x1={result.x[1]:.17g} firstK={bad_k[-1:]} step={step[:1]} "
        f"slice={max(gaps):.4g} dx={state:.4g} dt={dt:.6g} violation={float(worst)} "
        f"escalated={result.escalated}"
    )
    return exact_peak and not (bad_k.size or step.size) and replay_ok and time_ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--backends", nargs="+", default=["cpu"], choices=["cpu", "cuda64", "cuda32"]
    )
    args = parser.parse_args()
    counts = {b: [0, 0, 0] for b in args.backends}
    for name, nodes, linear, cones, boundary in cases():
        problem = nodes, linear, cones, boundary, boundary
        cpu = solve_cone_reachability(*problem)
        optimum = global_time(nodes, linear, cones, boundary)
        print(
            name,
            f"greedy={cpu.seconds:.10g} ECOS={optimum:.10g} bias={cpu.seconds-optimum:.5g}",
        )
        for backend, count in counts.items():
            r = (
                cpu
                if backend == "cpu"
                else solve_cone_reachability(*problem, backend=backend)
            )
            print(backend, end=" ")
            eps = np.finfo(np.float32 if backend == "cuda32" else float).eps
            count[0] += 1
            count[1] += int(r.escalated)
            count[2] += int(
                not audit(name, nodes, linear, cones, boundary, r, cpu, eps)
            )
    for name, *problem in cancellation_cases():
        nodes, linear, cones, start, end = problem
        cpu = solve_cone_reachability(*problem)
        assert cpu.status == "Ok" and cpu.x[1] > 0
        for backend, count in counts.items():
            r = solve_cone_reachability(*problem, backend=backend)
            assert r.status == "Ok" and r.x[0] == start
            assert r.x[-1] == end if np.isscalar(end) else end[0] <= r.x[-1] <= end[1]
            for step in steps(nodes, linear, cones, r):
                check_residuals(step, r.u[step[0]])
            same = (
                np.array_equal(r.x, cpu.x)
                and r.seconds == cpu.seconds
                and r.controllable[1] == cpu.controllable[1]
                and r.reachable[1] == cpu.reachable[1]
            )
            print(
                name,
                backend,
                f"x1={r.x[1]:.17g} dt={r.seconds-cpu.seconds:g} escalated={r.escalated}",
            )
            count[0] += 1
            count[1] += int(r.escalated)
            count[2] += int(not same)
    print("total/escalated/divergent", counts)
    assert all(c[2] == 0 for c in counts.values())


if __name__ == "__main__":
    main()
