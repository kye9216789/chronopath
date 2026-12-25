"""Offline 2R sampled-data tracking of the Phase 4 native Rust trajectory."""

from bisect import bisect_right
from math import cos, sin, sqrt
from subprocess import check_output


def terms(state, mass):
    # Return symmetric mass entries and C(q,v)v + gravity.
    q, r, v, w = state
    d = 0.036 + mass * 0.3**2
    c = mass * 0.8 * 0.3
    m = d + c * cos(r)
    g = mass * 0.3 * 9.81 * cos(q + r)
    return (
        0.11 + 2 * 0.4**2 + mass * 0.8**2 + d + 2 * c * cos(r),
        m,
        d,
        (0.8 + 0.8 * mass) * 9.81 * cos(q) + g - c * sin(r) * w * (2 * v + w),
        g + c * sin(r) * v * v,
    )


def inverse(state, acc):
    a, b, c, g, h = terms(state, 1.2)
    return a * acc[0] + b * acc[1] + g, b * acc[0] + c * acc[1] + h


def flow(state, torque, mass):
    a, b, c, g, h = terms(state, mass)
    det = a * c - b * b
    assert det > 0
    u, v = torque[0] - g, torque[1] - h
    return state[2], state[3], (c * u - b * v) / det, (a * v - b * u) / det


def step(y, tau, mass, dt):
    def shifted(k, h):
        return [v + h * d for v, d in zip(y, k)]

    k1 = flow(y, tau, mass)
    k2 = flow(shifted(k1, dt / 2), tau, mass)
    k3 = flow(shifted(k2, dt / 2), tau, mass)
    k4 = flow(shifted(k3, dt), tau, mass)
    return shifted(
        [a + 2 * b + 2 * c + d for a, b, c, d in zip(k1, k2, k3, k4)], dt / 6
    )


class Plan:
    def __init__(self, n, records):
        self.n = n
        self.times = [0.0]
        self.stages = []
        for i in range(n):
            _, x, u, *_ = records[i, 0]
            _, z, *_ = records[i, 32]
            assert abs(z - x - 2 * u / n) < 1e-14
            if i:
                assert x == records[i - 1, 32][1]
            self.stages.append((sqrt(x), u))
            self.times.append(self.times[-1] + 2 / n / (sqrt(x) + sqrt(z)))
        self.duration = self.times[-1]
        assert records[0, 0][1] == records[n - 1, 32][1] == 0
        # Verify the independent plant against all one-sided Rust samples.
        self.replay = self.excess = 0.0
        for s, x, u, t1, t2, *_ in records.values():
            state, acc = self.pose(s, sqrt(x), u)
            tau = inverse(state, acc)
            self.replay = max(self.replay, abs(tau[0] - t1), abs(tau[1] - t2))
            self.excess = max(self.excess, abs(t1) - 22, abs(t2) - 4)
            assert (
                max(abs(a - b) for a, b in zip(flow(state, tau, 1.2)[2:], acc)) < 1e-12
            )
        assert self.replay < 1e-12

    @staticmethod
    def pose(s, v, u):
        p, r = 0.7 - 0.4 * s, 0.3 + 0.7 * s
        return (
            [0.2 + 0.7 * s - 0.2 * s * s, -0.6 + 0.3 * s + 0.35 * s * s, p * v, r * v],
            [p * u - 0.4 * v * v, r * u + 0.7 * v * v],
        )

    def reference(self, t):
        if t >= self.duration:
            return self.pose(1.0, 0.0, 0.0)
        i = bisect_right(self.times, t) - 1
        v, u = self.stages[i]
        h = t - self.times[i]
        return self.pose(i / self.n + h * (v + 0.5 * u * h), v + u * h, u)


def simulate(plan, period, substeps, mass=1.2, limits=(22.0, 4.0), gain=25.0):
    y = plan.reference(0)[0]
    final = plan.reference(plan.duration)[0]
    end = plan.duration + 0.5
    peak = [0.0] * 6
    saturated = 0.0
    settled = None
    ticks = 0
    while ticks * period < end:
        t = ticks * period
        ref, acc = plan.reference(t)
        command = inverse(
            y,
            [
                acc[i] + gain**2 * (ref[i] - y[i]) + 2 * gain * (ref[i + 2] - y[i + 2])
                for i in range(2)
            ],
        )
        tau = [max(-m, min(m, r)) for r, m in zip(command, limits)]
        assert all(abs(a) <= b for a, b in zip(tau, limits))
        dt = min(period, end - t) / substeps
        if tuple(tau) != command:
            saturated += dt * substeps
        for j in range(substeps + 1):
            now = t + j * dt
            a = flow(y, tau, mass)[2:]
            target = plan.reference(now)[0]
            error = [abs(v - r) for v, r in zip(y, target)]
            metrics = [
                max(error[:2]),
                max(error[2:]),
                max(map(abs, y[2:])) - 2,
                max(map(abs, a)) - 3,
                abs(command[0]) - limits[0],
                abs(command[1]) - limits[1],
            ]
            peak = list(map(max, peak, metrics))
            if now >= plan.duration:
                if max(error[:2]) > 0.001 or max(error[2:]) > 0.01:
                    settled = None
                elif settled is None:
                    settled = now
            if j < substeps:
                y = step(y, tau, mass, dt)
        ticks += 1
    return (
        *peak,
        saturated,
        settled if settled is not None and settled <= end - 0.05 else None,
        max(abs(v - r) for v, r in zip(y[:2], final[:2])),
    )


def main():
    data = {4: {}, 16: {}}
    for line in check_output(["target/debug/examples/replay"], text=True).splitlines():
        n, start, i, j, *values = map(float, line.split())
        if start == 0:
            data[int(n)][int(i), int(j)] = values
    print(
        "N scenario period steps qerr verr vexcess aexcess cmd1_excess cmd2_excess sat_s settle_s final_qerr"
    )
    for n, records in data.items():
        assert len(records) == 33 * n
        plan = Plan(n, records)
        print(
            f"plan {n} duration={plan.duration:.9f} replay={plan.replay:.5e} tau_excess={plan.excess:.6g}"
        )
        baseline = {}
        for label, kwargs in [
            ("nominal", {}),
            ("weak", dict(gain=8.0)),
            ("load", dict(mass=1.32)),
            ("limited", dict(limits=(19.0, 3.5))),
        ]:
            for period, steps in [(0.004, 1), (0.004, 4), (0.001, 1), (0.001, 4)]:
                values = simulate(plan, period, steps, **kwargs)
                print(
                    n,
                    label,
                    period,
                    steps,
                    *("unsettled" if x is None else f"{x:.9g}" for x in values),
                )
                if steps == 1:
                    coarse = values
                else:
                    assert abs(coarse[-1] - values[-1]) < 1e-6
                    if label == "nominal":
                        baseline[period] = values
                        assert values[7] is not None
                    if label == "limited":
                        assert values[6] > 0 and values[0] > baseline[period][0]
        assert baseline[0.001][0] < baseline[0.004][0]


if __name__ == "__main__":
    main()
