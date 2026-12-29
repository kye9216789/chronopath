from dataclasses import replace
from math import isfinite

import numpy as np

from ...duration import solve_duration
from ...retime import _reach, _terminal_feasible


def _satisfies(rows, result):
    if not (np.isfinite(result.x).all() and (result.x >= 0).all()
            and np.isfinite(result.u).all() and np.isfinite(result.spans).all()
            and (result.spans > 0).all()):
        return False
    for i, stage in enumerate(rows[:-1]):
        x = float(result.x[i])
        slope = (float(result.x[i + 1]) - x) / float(result.spans[i])
        if not isfinite(slope):
            return False
        for a, b, lo, hi in stage:
            offset = float(b) * x
            for u in (slope, float(result.u[i])):
                control = float(a) * u
                value = control + offset
                tol = 1e-9 * max(abs(control), abs(offset), 1.0)
                if not isfinite(value) or not lo - tol <= value <= hi + tol:
                    return False
    return _terminal_feasible(np.asarray(rows[-1]), result.x[-1], np)


def solve_stopped_profile(grid, rows, target, backend, unresolved):
    """Search the ray from rest to a reachable profile when node maxima conflict.

    A box with the reachable profile as upper bounds makes the duration
    interpolation a uniform scaling of squared speed. Certify the actual
    rounded result against the original rows. No global minimum is inferred.
    """
    if any(not lo <= 0 <= hi for stage in rows[:-1] for _, _, lo, hi in stage):
        return unresolved
    if not _terminal_feasible(np.asarray(rows[-1]), 0.0, np):
        return unresolved
    stop = (0.0, 0.0)
    (profile,) = _reach(grid, [(rows, stop, stop)], backend)
    if profile["status"] != "Ok" or profile["seconds"] > target:
        return unresolved
    box = [[(0.0, 1.0, 0.0, x)] for x in profile["x"]]
    result = solve_duration(
        grid, box, target, backend=backend, saturate=target == profile["seconds"]
    )
    if result.status != "Ok" or not _satisfies(rows, result):
        return unresolved
    return replace(result, t_min=None)
