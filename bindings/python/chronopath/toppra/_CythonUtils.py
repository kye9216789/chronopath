import numpy as np

from .constants import JVEL_MAXSD


def _create_velocity_constraint_varying(qs, vlim):
    qs = np.asarray(qs, dtype=float)
    limits = np.broadcast_to(vlim, (*qs.shape, 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = limits / qs[..., None]
    lo = np.where(qs == 0, 0.0, ratios.min(axis=-1)).max(axis=1, initial=0.0)
    hi = np.where(qs == 0, JVEL_MAXSD, ratios.max(axis=-1)).min(
        axis=1, initial=JVEL_MAXSD
    )
    c = np.stack((-(hi**2), lo**2), axis=1)
    return np.zeros_like(c), np.tile([1.0, -1.0], (len(qs), 1)), c


def _create_velocity_constraint(qs, vlim):
    return _create_velocity_constraint_varying(qs, vlim)
