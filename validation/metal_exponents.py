"""CP28 scalar reduced KKT. Run -I -B validation/metal_exponents.py [case substring]."""

import sys
import json
import functools
from decimal import Decimal as D, getcontext
from dataclasses import replace
import numpy as np
import chronopath as cp
from chronopath.torch import solve
import torch


def dec(v):
    return D(float(v))


def two(e):
    return 2.0**e


def vec(n, pairs):
    a = np.zeros(n, "f")
    for i, t in pairs:
        a[i] = t
    return a


def fixtures():
    k = two(-65)

    def make(label, r0, v, *, r1=(1, 0, -1, 1), wx=None, s=0.5, mu=0.02, right=False):
        p = np.array([*r0, *r1], "f")
        spec = cp.Problem(
            (0, s, s * 2),
            ("stop", "free", "stop"),
            ((0, right), (1, False)),
            float(np.float32(mu)),
            "metal",
        )
        return (
            label,
            spec,
            p,
            vec(8, v),
            vec(6, [(1, wx)] if wx is not None else [(-1, 1)]),
        )

    for a in [-64, -65, -126]:
        for t in [-31, -32, -33, -40]:
            for j in [7, 0]:
                yield make(f"B1:{a}:{t}:{j}", (two(a), 0, -two(t), 1), [(j, 1)])
            for b in (False, True):
                r = (0, two(a)) if b else (two(a), 0)
                yield make(
                    f"H1:{a}:{t}:{int(b)}",
                    (*r, -1, two(t)),
                    [(3, 1)],
                    right=b,
                    r1=(1, 0, -two(33), two(33)),
                )
    for t in [31, 32, 33]:
        yield make(f"center:{t}", (two(-126), 0, -two(t), two(t + 1)), [(7, 1)])
    for a in [-65, -80, -126]:
        for lower_exp in [15, 16, 17]:
            for h in [-29, -30, -31, -32]:
                yield make(
                    f"H2:{a}:{lower_exp}:{h}",
                    (two(a), 0, -1, 1),
                    [(2, two(lower_exp)), (3, two(h))],
                )
    for t in range(59, 68):
        for q in [6, 20]:
            for unscaled in [0, 1]:
                z = two(t * unscaled)
                yield make(
                    f"B2:{t}:{q}:{unscaled}",
                    (z * two(-t), 0, -z, z),
                    [(3, z * two(-t))],
                    r1=(1, 0, -two(q), two(q)),
                )
    for a, b, w, ex in [(-121, -90, -32, 41), (-126, -56, 0, 82)]:
        for t in sorted(set([b - 1, b, b + 1, a + 53, a + 54, a + 55])):
            for wt in [w - 1, w, w + 1]:
                yield make(
                    f"B3:{a}:{t}:{wt}",
                    (two(a), 0, -two(t), two(t)),
                    [(3, two(ex))],
                    s=two(-11),
                    wx=two(wt),
                    r1=(1, 0, -two(-19), two(-19)),
                )
    for q in [30, 31, 32, 33, 34]:
        for w in [-65, -64, -63, -39, -38, -37, -36, -35, -34, -33, -32, -31]:
            r = (1, 0, -two(q), two(q))
            yield make(f"B4:{q}:{w}", r, [(0, 1)], r1=r, wx=two(w))
    for e in range(30, 100):
        for j in (0, 3):
            yield make(
                f"H3s:{e}:{j}",
                (two(e - 65), 0, -1, 1),
                [(j, two(65 - e) if j == 0 else 1)],
                s=two(e),
                mu=0.02 * two(e),
            )
    for e in range(11, 23):
        r = (k, 0, -1, 1)
        yield make(f"H3m:{e}", r, [(3, 1)], mu=two(e), r1=r)
    for e in [-115, -114]:
        r = (1, 0, -0.001, 0.001)
        yield make(f"Limit:{e}", np.array(r) * two(e), [(3, 1)], r1=r)


def data(spec, params):
    S = dec(2 * spec.nodes[1])
    mu = dec(spec.mu)
    rows = []
    for (i, right), j in zip(spec.rows, range(0, len(params), 4)):
        a, b, lo, hi = map(dec, params[j : j + 4])
        da = D(1 - 2 * i) / S
        db = D(int(right != bool(i)))
        rows.append((da * a + db * b, lo, hi, da, db))
    return S, mu, rows


def evaluate(inputs, x):
    S, mu, rows = inputs
    # T = 2S / sqrt(x). Differentiate the scalar barrier directly.
    dt = -S / (x * x.sqrt())
    f = dt - mu / x
    H = (-D("1.5") * dt + mu / x) / x
    Fp = []
    for d, lo, hi, da, db in rows:
        L = d * x - lo
        U = hi - d * x
        assert min(L, U) > 0
        z = 1 / U - 1 / L
        c = 1 / L**2 + 1 / U**2
        f += mu * d * z
        H += mu * d * d * c
        q = mu * (z + d * x * c)
        Fp.extend([q * da, q * db, -mu * d / L**2, -mu * d / U**2])
    return f, H, [-z / H for z in Fp], [D(0), D(1), D(0), 1 / S, -1 / S, dt]


@functools.lru_cache(None)
def root(spec, params):
    inputs = data(spec, params)
    S, mu, rows = inputs
    lower = D(0)
    upper = min((hi if d > 0 else lo) / d for d, lo, hi, *_ in rows if d)
    x = upper / 2
    for _ in range(210):
        f, h, _, t = evaluate(inputs, x)
        if abs(f) < D("1e-161") * (abs(t[-1]) + mu / x):
            return x
        if f < 0:
            lower = x
        else:
            upper = x
        xn = x - f / h
        x = xn if lower < xn < upper else (upper + lower) / 2
    raise ArithmeticError((params, x, f))


def refs(inputs, x, v, w):
    _, H, d, t = evaluate(inputs, x)
    j = sum(dec(u) * z for u, z in zip(v, d))
    g = sum(dec(u) * z for u, z in zip(w, t))
    return dict(
        j=[float(j * z) for z in t],
        g=[float(g * z) for z in d],
        chain=[float(g * j)],
        H=float(H),
        step=float(g / H),
    )


def metrics(y, ref, seed):
    r = np.array(ref, float)
    a = np.asarray(y, float)
    if not np.isfinite(a).all():
        return None
    err = abs(a - r)
    return dict(
        abs=err.tolist(),
        component_rel=[float(e / abs(z)) if z else None for e, z in zip(err, r)],
        input_rel=float(err.max() / np.max(abs(np.asarray(seed, float))))
        if np.any(seed)
        else None,
        budget=float(np.max(err / (1e-5 * abs(r) + two(-149)))),
        zeros=int(np.count_nonzero((a == 0) & (abs(r) >= two(-126)))),
        spurious=int(np.count_nonzero((a != 0) & (r == 0))),
    )


def probe(name, spec, p, v, w):
    cpu = replace(spec, backend="cpu", tolerance=1e-12)
    exact = root(spec, tuple(p))
    inputs = data(spec, p)
    ref = refs(inputs, exact, v, w)
    result = dict(
        name=name,
        p=p.tolist(),
        s=spec.nodes[1],
        right=spec.rows[0][1],
        mu=spec.mu,
        v=v.tolist(),
        w=w.tolist(),
        x=float(exact),
        ref=ref,
    )
    for key, backend, dtype in [("cpu", cpu, float), ("metal", spec, "f")]:
        a, b, c = (r.astype(dtype) for r in (p, v, w))
        y = backend.solve(a)
        out = result[key] = dict(
            status=y.status[0], y=y.values.tolist(), diagnostics=str(y.diagnostics)
        )
        for k, t in [("j", backend.jvp(a, b)), ("g", backend.vjp(a, c))]:
            out[k] = t.values.tolist()
            out[k + "status"] = t.status[0]
            out[k + "err"] = metrics(out[k], ref[k], b if k == "j" else c)
        if y.status[0] == "Converged":
            x = dec(y.values[1])
            out["xerr"] = float((x - exact) / exact)
            out["at_returned_x"] = refs(inputs, x, v, w)
            out["one_newton"] = refs(
                inputs, x - evaluate(inputs, x)[0] / evaluate(inputs, x)[1], v, w
            )

    def tensor(a):
        return torch.tensor(a, device="mps")

    theta = torch.zeros((), device="mps", requires_grad=True)
    pt = tensor(p) + theta * tensor(v)
    pt.retain_grad()
    np.testing.assert_array_equal(pt.detach().cpu().numpy(), p)
    try:
        (solve(spec, pt) * tensor(w)).sum().backward()
        mps = result["mps"] = dict(
            g=pt.grad.cpu().numpy().tolist(), chain=[theta.grad.item()]
        )
        mps["gerr"] = metrics(mps["g"], ref["g"], w)
        mps["chainerr"] = metrics(
            mps["chain"],
            ref["chain"],
            [np.max(abs(v).astype(float)) * np.max(abs(w).astype(float))],
        )
    except RuntimeError as e:
        if "ChronoPath" not in str(e):
            raise
        result["mps"] = dict(error=str(e))
    if name in ["B1:-65:-32:7", "B2:63:20:0", "H3s:90:0"]:
        import jax
        import jax.numpy as jnp
        from chronopath.jax import solve as js

        result["jax"] = np.asarray(
            jax.jvp(lambda a: js(spec, a), (jnp.array(p),), (jnp.array(v),))[1]
        ).tolist()
    return result


if __name__ == "__main__":
    getcontext().prec = 185
    assert cp.has_metal() and torch.backends.mps.is_available()
    print(
        cp._native.__file__,
        cp.has_metal(),
        torch.__version__,
        torch.backends.mps.is_available(),
        np.__version__,
        file=sys.stderr,
    )
    for case in fixtures():
        if len(sys.argv) == 1 or any(q in case[0] for q in sys.argv[1:]):
            print(json.dumps(probe(*case)), flush=True)
