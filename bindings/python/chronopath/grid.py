import itertools
from numbers import Integral, Real

import numpy as np


def _mesh(values):
    points = np.asarray(values, dtype=np.float64)
    if (
        points.ndim != 1
        or points.size < 2
        or not np.isfinite(points).all()
        or not np.all(points[1:] > points[:-1])
    ):
        raise ValueError("expected finite strictly increasing gridpoints")
    return points


def _midpoint(left, right):
    midpoint = 0.5 * (float(left) + float(right))
    return midpoint if np.isfinite(midpoint) else 0.5 * left + 0.5 * right


def _bisect(left, right):
    midpoint = _midpoint(left, right)
    if not left < midpoint < right:
        raise ValueError("no representable interior gridpoint")
    return midpoint


def propose_gridpoints(
    path,
    max_err_threshold=1e-4,
    max_iteration=100,
    max_seg_length=0.05,
    min_nb_points=100,
    gridpoints=None,
):
    for value in (max_err_threshold, max_seg_length):
        if (
            not isinstance(value, Real)
            or isinstance(value, bool)
            or not np.isfinite(value)
            or value <= 0
        ):
            raise ValueError("expected positive finite error and length limits")
    for value, minimum in ((max_iteration, 1), (min_nb_points, 2)):
        if (
            not isinstance(value, Integral)
            or isinstance(value, bool)
            or value < minimum
        ):
            raise ValueError("expected max_iteration >= 1 and min_nb_points >= 2")
    knots = _mesh(path.x if hasattr(path, "x") else path.path_interval)
    points = knots.copy() if gridpoints is None else _mesh(gridpoints).copy()
    if points[0] != knots[0] or points[-1] != knots[-1]:
        raise ValueError("gridpoints must span the path interval")

    for iteration in range(max_iteration):
        additions = []
        for left, right in itertools.pairwise(points):
            length = right - left
            if length > max_seg_length:
                additions.append(_bisect(left, right))
                continue
            midpoint = _midpoint(left, right)
            curvature = np.asarray(path(midpoint, 2), dtype=np.float64)
            error = np.max(np.abs(0.5 * curvature * length**2))
            if not np.isfinite(error):
                raise ValueError("nonfinite midpoint curvature error")
            if error > max_err_threshold:
                additions.append(_bisect(left, right))
        if not additions:
            break
        points = np.sort(np.concatenate((points, additions)))
    if iteration == max_iteration - 1:
        raise ValueError("grid refinement exceeded max_iteration")

    while points.size < min_nb_points:
        additions = [_bisect(a, b) for a, b in itertools.pairwise(points)]
        points = np.sort(np.concatenate((points, additions)))
    return points
