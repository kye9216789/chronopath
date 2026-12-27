from dataclasses import dataclass
from math import fsum

import numpy as np

from . import _native


@dataclass(frozen=True)
class DurationResult:
    status: str
    x: np.ndarray
    u: np.ndarray
    seconds: float | None
    t_min: float | None
    t_max: float | None
    alpha: float | None
    dwell_limit: bool
    d_alpha_dt: float | None
    dx_dt: np.ndarray
    du_dt: np.ndarray
    escalated: bool
    fast: np.ndarray
    slow: np.ndarray
    spans: np.ndarray

    def jvp(self, dx_fast, dx_slow, d_target=0.0):
        if self.d_alpha_dt is None:
            raise ValueError("duration derivative unavailable at this solution")
        f, s = (np.asarray(v, dtype=float) for v in (dx_fast, dx_slow))
        if f.shape != self.x.shape or s.shape != self.x.shape:
            raise ValueError("expected one endpoint tangent per node")
        if np.any((self.x == 0) & ((f != 0) | (s != 0))):
            raise ValueError("nonzero tangent at a stop")
        with np.errstate(all="raise"):
            partial = self.alpha * f + (1 - self.alpha) * s
            v = np.sqrt(self.x)
            dv = np.divide(partial, 2 * v, out=np.zeros_like(v), where=v > 0)
            den = v[:-1] + v[1:]
            dt = -fsum((self.spans / den) * ((dv[:-1] + dv[1:]) / den))
            da = (float(d_target) - dt) * self.d_alpha_dt
            dx = partial + da * (self.fast - self.slow)
            du = np.diff(dx) / self.spans
        if not (np.isfinite(da) and np.isfinite(dx).all() and np.isfinite(du).all()):
            raise ValueError("nonfinite duration tangent")
        return da, dx, du


def solve_batch(nodes, lanes, targets, *, backend="cpu", saturate=False):
    nodes = np.asarray(nodes, dtype=float)
    spans = 2 * np.diff(nodes)
    results = _native.duration(nodes, lanes, targets, backend, saturate)
    for r in results:
        for name in ("x", "u", "dx_dt", "du_dt", "fast", "slow"):
            r[name] = np.asarray(r[name], dtype=float)
    return [DurationResult(**r, spans=spans) for r in results]


def solve_duration(nodes, rows, target, *, start=(0., 0.), end=(0., 0.),
                   backend="cpu", saturate=False):
    lane = (rows, start, end)
    return solve_batch(nodes, [lane], [target], backend=backend, saturate=saturate)[0]
