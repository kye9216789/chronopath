"""Exact binary-rational sign and solution audit around the Helium R1 case."""
from fractions import Fraction as Q
from math import inf, nextafter, sqrt
import subprocess


def check(middle, edge, scale, direction, label):
    # Schur complement by direct elimination of first and last variables.
    a, b, c, e, f = map(Q, [3.*scale, middle*scale, scale, scale, direction*edge*scale])
    second = b-e*e/a
    last = c-f*f/second
    y = (1-e/a-f/c)/(second-f*f/c)
    exact = [(1-e*y)/a, y, (1-f*y)/c]
    payload = f"{float(a)} {float(b)} {float(c)}\n{float(e)} {float(f)}\n1 1 1\n"
    result = subprocess.run(["target/debug/examples/ldlt"], text=True, input=payload,
                            capture_output=True, check=False)
    accepted = result.returncode == 0
    if accepted:
        x = list(map(float, result.stdout.split()))
        error = float(max(abs(Q(v)-r) for v, r in zip(x, exact, strict=True))/max(map(abs, exact)))
    else:
        assert 'Pivot(' in result.stderr, result.stderr
        error = None
    if label:
        # Exact inverse via the adjugate, used only to characterize conditioning.
        det = a*second*last
        adj = [[b*c-f*f, -e*c, e*f], [-e*c, a*c, -a*f], [e*f, -a*f, a*b-e*e]]
        norm = max(a+abs(e), abs(e)+b+abs(f), abs(f)+c)
        cond = norm*max(sum(map(abs, row)) for row in adj)/abs(det)
        print(label, float(last), float(y), x[1] if accepted else 'rejected', error, float(cond))
    assert not accepted or last > 0, (payload, last, result.stdout)
    return last > 0, accepted, error


if __name__ == '__main__':
    d = .3333333333333343
    e = 3.1610136383170495e-08
    for i in range(-1, 3):
        check(nextafter(d, inf if i > 0 else 0., steps=abs(i)), e, 1., 1, f'offset_{i}')
    # Move the second edge within two ulps of the exact SPD boundary.
    cases = []
    for scale in (2.**-500, 1., 2.**500):
        for sign in (-1, 1):
            for middle in (nextafter(d, 0.), d, nextafter(d, inf)):
                threshold = sqrt(float(Q(middle)-Q(1, 3)))
                for i in range(-2, 3):
                    edge = nextafter(threshold, inf if i > 0 else 0., steps=abs(i))
                    cases.append(check(middle, edge, scale, sign, None))
    print('stress', len(cases), 'SPD', sum(s for s, _, _ in cases),
          'SPD rejected', sum(s and not ok for s, ok, _ in cases),
          'indefinite accepted', sum(not s and ok for s, ok, _ in cases))
