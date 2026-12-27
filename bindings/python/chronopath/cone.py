from dataclasses import dataclass

import numpy as np

from . import _native, has_cuda

PreparedCone = _native.PreparedCone


@dataclass(frozen=True)
class ConeReachability:
    feasible: list
    controllable: list
    reachable: list
    x: np.ndarray
    u: np.ndarray
    seconds: float | None
    status: str
    escalated: bool


def _right(at):
    if at not in ("left", "right"):
        raise ValueError("expected left or right")
    return at == "right"


def _rows(linear, cones):
    return (
        [(i, _right(at), row) for i, at, *row in linear],
        [(i, _right(at), [a, b, rhs], p) for i, at, a, b, rhs, p in cones],
    )


def _backend(backend):
    if backend in ("cuda32", "cuda64") and not has_cuda():
        raise RuntimeError("CUDA unavailable")
    return backend


def _interval(x):
    return (x, x) if np.isscalar(x) else x


def solve_cone_reachability_batch(nodes, lanes, *, backend="cpu"):
    args = [
        (_rows(linear, cones), _interval(start), _interval(end))
        for linear, cones, start, end in lanes
    ]
    results = _native.cone_reachability(nodes, args, _backend(backend))
    for r in results:
        for k in ("x", "u"):
            r[k] = np.asarray(r[k], dtype=float)
    return [ConeReachability(**r) for r in results]


def solve_cone_reachability(nodes, linear, cones, start, end, *, backend="cpu"):
    return solve_cone_reachability_batch(
        nodes, [(linear, cones, start, end)], backend=backend
    )[0]


def solve_cone_barrier(nodes, linear, cones, start, end, *, mu=1e-3,
                       tolerance=None, backend="cpu"):
    if tolerance is None:
        tolerance = 2e-4 if backend == "cuda32" else 1e-9
    return _native.cone_barrier(
        nodes, _rows(linear, cones), (start, end), mu, tolerance, _backend(backend)
    )
