from dataclasses import dataclass
from math import inf, isfinite
from numbers import Real
from typing import Literal

import numpy as np

Speed = float | tuple[float, float | None] | Literal["free"]


@dataclass(frozen=True)
class Endpoint:
    lo: float
    hi: float
    x: tuple[float, float]

    @property
    def is_point(self):
        return self.lo == self.hi


def _bound(value, *, upper=False):
    if upper and value is None:
        return inf, inf
    if not isinstance(value, Real) or isinstance(
        value, (bool, np.bool_, np.timedelta64, np.datetime64)
    ):
        raise ValueError("expected a real endpoint speed")
    try:
        speed = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError("expected a real endpoint speed") from error
    except OverflowError as error:
        raise ValueError("endpoint speed overflow") from error
    if upper and value == inf:
        return inf, inf
    if not isfinite(speed) or value < 0:
        raise ValueError("expected a finite nonnegative endpoint speed")
    x = speed * speed
    if not isfinite(x):
        raise ValueError("squared endpoint speed overflow")
    if value > 0 and x == 0:
        raise ValueError("squared endpoint speed underflow")
    return speed, x


def parse_speed(value: Speed) -> Endpoint:
    if isinstance(value, str) and value == "free":
        return Endpoint(0.0, inf, (0.0, inf))
    if not isinstance(value, tuple):
        speed, x = _bound(value)
        return Endpoint(speed, speed, (x, x))
    if len(value) != 2:
        raise ValueError("expected a pair of endpoint speeds")
    lo, x_lo = _bound(value[0])
    hi, x_hi = _bound(value[1], upper=True)
    if lo > hi:
        raise ValueError("reversed endpoint speed interval")
    return Endpoint(lo, hi, (x_lo, x_hi))


def needs_smooth_bounds(value):
    if isinstance(value, tuple):
        return (
            len(value) != 2
            or any(hasattr(x, "ndim") for x in value)
            or value[0] != value[1]
        )
    return isinstance(value, str) or hasattr(value, "ndim")
