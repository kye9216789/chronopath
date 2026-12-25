"""Check achieved and missed budgets at exported states with Decimal arithmetic."""

from decimal import Decimal as D, localcontext
import json
import subprocess
from compare_barrier import evaluate


def verify(line):
    f = line.split(maxsplit=10)
    n = int(f[0])
    target = D(float(f[1]))
    met = f[3] == "true"
    mu, reported, barrier, residual, roundoff, total = map(
        lambda s: D(float(s)), f[4:10]
    )
    spans = list(map(D, [1, 1] if n == 3 else [0.5, 0.75, 0.75]))
    x = list(map(D, json.loads(f[10])))[1:-1]
    # The largest feasible vector saturates both outer acceleration limits.
    hard = [D(0), *([D(1)] if n == 3 else [D(".5"), D(".75")]), D(0)]
    best = sum(h / (a.sqrt() + b.sqrt()) for a, b, h in zip(hard, hard[1:], spans))
    _, time, _ = evaluate(x, spans, mu)
    assert barrier >= (3 * n - 4) * mu
    assert total >= barrier + residual + roundoff
    assert roundoff >= abs(time - reported)
    assert max(time - best, abs(reported - best)) <= total
    assert met == (total <= target)
    print(n, f[1], f[2], met, float(time - best), float(total), float(roundoff))
    return met


if __name__ == "__main__":
    with localcontext() as ctx:
        ctx.prec = 90
        lines = subprocess.check_output(
            ["target/debug/examples/barrier", "--budget"], text=True
        ).splitlines()
        outcomes = [verify(line) for line in lines]
        assert len(outcomes) == 30 and any(outcomes) and not all(outcomes)
