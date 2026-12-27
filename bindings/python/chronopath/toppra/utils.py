import logging

import numpy as np

from .._deprecated import deprecated as deprecated
from .constants import FOUND_OPENRAVE


def setup_logging(level="WARN"):
    logger = logging.getLogger("toppra")
    logger.setLevel(level)
    if not any(isinstance(h, logging.StreamHandler) for h in logger.handlers):
        logger.addHandler(logging.StreamHandler())


def _require_openrave():
    if not FOUND_OPENRAVE:
        raise ImportError("openravepy is required for OpenRAVE integration")
    raise NotImplementedError("OpenRAVE integration is unavailable in ChronoPath")


def compute_jacobian_wrench(*args, **kwargs):
    _require_openrave()


def inv_dyn(*args, **kwargs):
    _require_openrave()


def smooth_singularities(parametrization_instance, us, xs, vs=None):
    n = parametrization_instance.N
    grid = np.asarray(parametrization_instance.ss)
    x = np.array(xs, dtype=float, copy=True)
    if (
        np.shape(us) != (n,)
        or x.shape != (n + 1,)
        or grid.shape != x.shape
        or not np.all(np.diff(grid) > 0)
    ):
        raise ValueError("expected one speed per node and one acceleration per segment")
    v = None if vs is None else np.array(vs, dtype=float, copy=True)
    if v is not None and len(v) not in (n, n + 1):
        raise ValueError("expected auxiliary variables per stage or node")
    du = np.diff(us)
    for i in np.flatnonzero((du[:-2] < 0) & (du[1:-1] > 0) & (du[2:] < 0)):
        x[i : i + 5] = np.linspace(x[i], x[i + 4], 5)
        if v is not None:
            j = min(i + 4, len(v) - 1)
            v[i : j + 1] = np.linspace(v[i], v[j], j - i + 1)
    result = np.diff(x) / (2 * np.diff(grid)), x
    return result if v is None else (*result, v)
