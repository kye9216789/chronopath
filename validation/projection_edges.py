"""Resolve the tight-row and short-step examples as exact binary fractions."""

from fractions import Fraction as Q
from math import inf, nextafter


def boundary(h, a, b, c, terminal):
    span = 2 * Q(h)
    return (Q(a) * terminal - span * Q(c)) / (Q(a) - span * Q(b))


if __name__ == "__main__":
    base = boundary(0.3, 0.7, 0.3, 1.0, 1)
    scaled = boundary(0.3, 0.7 * 0.3, 0.3 * 0.3, 0.3, 1)
    decimal = boundary(Q("0.3"), Q("0.7"), Q("0.3"), 1, 1)
    assert decimal == boundary(Q(".3"), Q(".21"), Q(".09"), Q(".3"), 1) == Q(5, 26)
    assert base < scaled and float(base) < float(scaled)
    assert base == boundary(0.3, 0.7 * 0.5, 0.3 * 0.5, 0.5, 1)
    print("binary opposing width", float(scaled - base), "decimal width", 0)
    for h, b in [(1e-15, 0.04), (1e-12, 4.0)]:
        lo, hi = [boundary(h, 1.0, b, c, 100) for c in (1, -1)]
        first = float(lo)
        if Q(first) < lo:
            first = nextafter(first, inf)
        assert Q(nextafter(first, -inf)) < lo <= Q(first)
        assert (Q(first) <= hi) == (h == 1e-12)
        print(
            "short",
            h,
            float(lo),
            float(hi),
            "first",
            first,
            "representable",
            Q(first) <= hi,
        )
