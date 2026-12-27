from dataclasses import replace
from fractions import Fraction

from ...duration import solve_duration
from ...retime import _reach


def _satisfies(rows, result):
    for i, stage in enumerate(rows):
        x = Fraction(result.x[i])
        accelerations = (0,)
        if i < len(result.u):
            slope = (Fraction(result.x[i + 1]) - x) / Fraction(result.spans[i])
            accelerations = (slope, Fraction(result.u[i]))
        for a, b, lo, hi in stage:
            offset = Fraction(b) * x
            if any(not lo <= Fraction(a) * u + offset <= hi for u in accelerations):
                return False
    return True


def solve_stopped_profile(grid, rows, target, backend, unresolved):
    """Search the ray from rest to a reachable profile when node maxima conflict.

    A box with the reachable profile as upper bounds makes the duration
    interpolation a uniform scaling of squared speed. Certify the actual
    rounded result against the original rows. No global minimum is inferred.
    """
    if any(not lo <= 0 <= hi for stage in rows for _, _, lo, hi in stage):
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
