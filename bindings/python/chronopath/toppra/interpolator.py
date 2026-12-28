from ..paths import (
    AbstractGeometricPath as AbstractGeometricPath,
    PolynomialPath as PolynomialPath,
    SplineInterpolator as SplineInterpolator,
    UnivariateSplineInterpolator as UnivariateSplineInterpolator,
)
from .algorithm import propose_gridpoints as propose_gridpoints
from .utils import _require_openrave


class RaveTrajectoryWrapper:
    def __init__(self, *args, **kwargs):
        _require_openrave()
