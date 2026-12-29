import os
import numpy as np
from chronopath import jerk, _native
from chronopath.paths import PiecewisePolynomial
from _jerk_oracle import JerkSolution, JerkStatus

BACKEND = os.environ.get("CP_JERK_BACKEND", "cpu")
if BACKEND not in ("cpu", "torch-cpu", "jax-cpu", "torch-cuda", "jax-cuda"):
    raise ValueError("invalid jerk backend")


def geometry(p):
    degree = max(a.degree() for piece in p.path.pieces for a in piece)
    c = np.zeros((degree + 1, len(p.path.pieces), len(p.path.pieces[0])))
    for i, piece in enumerate(p.path.pieces):
        shift = np.polynomial.Polynomial([p.path.breaks[i], 1])
        for j, a in enumerate(piece):
            values = a(shift).coef
            c[-len(values) :, i, j] = values[::-1]
    path = PiecewisePolynomial(p.path.breaks, c)
    return jerk.Geometry(
        path,
        jerk.JerkConstraint(p.v_lim, p.a_lim, p.j_lim),
        p.s,
        p.boundary,
        p.controls,
    )


class Native:
    def __init__(self, model, backend=BACKEND):
        if model == "D":
            raise ValueError("continuous model unavailable")
        self.model = model
        self.framework, _, self.device = backend.rpartition("-")

    def prepare(self, problems, backward=True):
        p = problems[0]
        items = [geometry(a) for a in problems]
        spec = jerk.Spec(
            p.s,
            items[0].d,
            p.stops,
            self.model,
            p.mu,
            backend=self.device,
            c2=items[0].c2,
        )
        before = _native.jerk_counts()
        batch = jerk.PathBatch(spec, items, self.framework or "numpy", backward)
        if self.device == "cuda":
            assert _native.jerk_counts()[0] == before[0]
        return batch

    def solve(self, p, backward=True):
        if p.mode != "sampled" or p.torque_limits is not None or p.rnea is not None:
            return JerkSolution(JerkStatus.Unresolved)
        return self.batch([p], backward)[0]

    def batch(self, problems, backward=True):
        return [
            JerkSolution(
                JerkStatus[r.status.name],
                r.duration,
                r.x,
                r.u,
                r.j,
                None,
                r.sensitivities,
                r.sample,
            )
            for r in self.prepare(problems, backward).results
        ]

    def batch_reduce(self, problems, weights):
        return self.prepare(problems).reduce(weights)
