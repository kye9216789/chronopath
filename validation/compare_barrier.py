"""Independent Decimal scalar and nested two-variable stationarity solves."""

from decimal import Decimal as D, localcontext
import json
import subprocess


def bisect(fn, hi):
    lo = D(0)
    for _ in range(110):
        z = (lo + hi) / 2
        if fn(z) > 0:
            hi = z
        else:
            lo = z
    return (lo + hi) / 2


def reference(n, mu):
    if n == 3:
        return [
            bisect(
                lambda z: mu * (4 * z / (1 - z * z) - 1 / z) - 1 / (z * z.sqrt()), D(1)
            )
        ]

    # Minimize independently along the second coordinate. The derivative
    # of this partially minimized convex function is the first partial.
    def partial(x, y, h):
        t = -h / (2 * x * x.sqrt()) - D(".375") / x.sqrt() / (x.sqrt() + y.sqrt()) ** 2
        return t + mu * (
            2 * x / (h * h - x * x) + 2 * (x - y) / (D(".5625") - (x - y) ** 2) - 1 / x
        )

    def second(x):
        return bisect(lambda y: partial(y, x, D(".75")), D(".75"))

    x = bisect(lambda v: partial(v, second(v), D(".5")), D(".5"))
    return [x, second(x)]


def evaluate(z, spans, mu):
    full = [D(0), *z, D(0)]
    t = D(0)
    slacks = list(z)
    for left, r, h in zip(full, full[1:], spans):
        t += h / (left.sqrt() + r.sqrt())
        u = (r - left) / h
        slacks.extend([1 - u, 1 + u])
    assert min(slacks) > 0
    return t - mu * sum(v.ln() for v in slacks), t, min(slacks)


def check(line):
    fields = line.split(maxsplit=11)
    n = int(fields[0])
    mu = D(float(fields[1]))
    assert fields[2] == "Converged", line
    x = json.loads(fields[11])
    assert x[0] == x[-1] == 0.0
    z = list(map(D, x[1:-1]))
    spans = list(map(D, [1, 1] if n == 3 else [0.5, 0.75, 0.75]))
    ref = reference(n, mu)
    _, t, slack = evaluate(z, spans, mu)
    step = D("1e-26")
    residual = []
    for i in range(len(z)):
        values = []
        for delta in [-step, step]:
            point = z.copy()
            point[i] += delta
            values.append(evaluate(point, spans, mu)[0])
        residual.append(abs((values[1] - values[0]) / (2 * step)))
    err = max(abs(a - b) for a, b in zip(z, ref))
    time_error = abs(t - evaluate(ref, spans, mu)[1])
    assert err < D("1e-9") and time_error < D("1e-9") and max(residual) < D("1e-8")
    assert abs(D(float(fields[5])) - t) < D("1e-14")
    assert abs(D(float(fields[6])) - slack) < D("1e-14")
    print(
        n,
        float(mu),
        *fields[3:5],
        float(err),
        float(time_error),
        float(slack),
        float(max(residual)),
        *fields[8:11],
    )


if __name__ == "__main__":
    with localcontext() as ctx:
        ctx.prec = 78
        lines = subprocess.check_output(
            ["target/debug/examples/barrier"], text=True
        ).splitlines()
        assert len(lines) == 10
        for line in lines:
            check(line)
