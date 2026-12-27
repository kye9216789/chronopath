from dataclasses import dataclass
from enum import Enum

import numpy as np

from ..retime import (
    RetimeStatus,
    _geometry,
    _grid,
    _propose,
    _reach,
    _sets,
    _stages,
    retime,
)
from .parametrizer import ParametrizeConstAccel, ParametrizeSpline


def propose_gridpoints(
    path,
    max_err_threshold=1e-4,
    max_iteration=100,
    max_seg_length=0.05,
    min_nb_points=100,
    gridpoints=None,
):
    return _propose(
        path,
        max_err_threshold=max_err_threshold,
        max_iteration=max_iteration,
        max_seg_length=max_seg_length,
        min_nb_points=min_nb_points,
        gridpoints=gridpoints,
    )


class ParametrizationReturnCode(Enum):
    Ok = "Ok"
    ErrUnknown = "ErrUnknown"
    ErrShortPath = "ErrShortPath"
    FailUncontrollable = "FailUncontrollable"
    FailBadInputData = "FailBadInputData"
    ErrForwardPassFail = "ErrForwardPassFail"


ParameterizationReturnCode = ParametrizationReturnCode


@dataclass
class ParameterizationData:
    gridpoints: np.ndarray
    return_code: ParametrizationReturnCode = ParametrizationReturnCode.ErrUnknown
    X: object = None
    K: object = None
    L: object = None
    sd_vec: object = None
    sdd_vec: object = None
    v_vec: object = None
    diagnostics: object = None


class TOPPRA:
    def __init__(
        self,
        constraint_list,
        path,
        gridpoints=None,
        solver_wrapper=None,
        parametrizer=None,
        *,
        backend="cpu",
        gridpt_max_err_threshold=1e-3,
        gridpt_min_nb_points=100,
    ):
        if solver_wrapper not in (None, "chronopath"):
            raise NotImplementedError(
                f"solver {solver_wrapper} is not provided by ChronoPath"
            )
        if parametrizer in (None, "ParametrizeSpline", ParametrizeSpline, "spline"):
            self.parametrizer = ParametrizeSpline
        elif parametrizer in (
            "ParametrizeConstAccel",
            ParametrizeConstAccel,
            "const_accel",
        ):
            self.parametrizer = ParametrizeConstAccel
        else:
            raise NotImplementedError(f"unknown parametrizer {parametrizer}")
        path = _geometry(path)
        if gridpoints is None:
            gridpoints = propose_gridpoints(
                path, gridpt_max_err_threshold, min_nb_points=gridpt_min_nb_points
            )
        self.gridpoints = _grid(path, gridpoints)
        self.path, self.constraints, self.backend = (
            path,
            tuple(constraint_list),
            backend,
        )
        self.problem_data = ParameterizationData(self.gridpoints)

    def _intervals(self, key, sdmin, sdmax):
        if not 0 <= sdmin <= sdmax or not np.isfinite(sdmin):
            raise ValueError("invalid speed interval")
        if any(v > 0 and float(v) ** 2 == 0 for v in (sdmin, sdmax)):
            raise ValueError("squared endpoint speed underflow")
        interval = (float(sdmin) ** 2, float(sdmax) ** 2)
        free = (0.0, np.inf)
        start = interval if key == "reachable" else free
        end = interval if key == "controllable" else free
        stages = _stages(self.path, self.constraints, self.gridpoints)
        (raw,) = _reach(self.gridpoints, [(stages, start, end)], self.backend)
        if raw["unresolved_predicates"]:
            raise ArithmeticError("unresolved interval predicates")
        return _sets(raw[key])

    def compute_feasible_sets(self):
        self.problem_data.X = self._intervals("feasible", 0.0, np.inf)
        return self.problem_data.X

    def compute_controllable_sets(self, sdmin, sdmax):
        self.problem_data.K = self._intervals("controllable", sdmin, sdmax)
        return self.problem_data.K

    def compute_reachable_sets(self, sdmin, sdmax):
        self.problem_data.L = self._intervals("reachable", sdmin, sdmax)
        return self.problem_data.L

    def _solve(self, start, end):
        result = retime(
            self.path,
            self.constraints,
            gridpoints=self.gridpoints,
            v_start=start,
            v_end=end,
            backend=self.backend,
            parametrizer="spline"
            if self.parametrizer is ParametrizeSpline
            else "const_accel",
        )
        data = self.problem_data
        data.diagnostics = d = result.diagnostics
        data.X, data.K, data.L = d.X, d.K, d.L
        code = ParametrizationReturnCode
        data.return_code = {
            RetimeStatus.Ok: code.Ok,
            RetimeStatus.Infeasible: code.FailUncontrollable,
            RetimeStatus.InvalidInput: code.FailBadInputData,
        }.get(result.status, code.ErrForwardPassFail)
        data.sd_vec = data.sdd_vec = data.v_vec = None
        if result.profile is not None:
            data.sd_vec, data.sdd_vec = result.profile.sd, result.profile.sdd
            data.v_vec = np.empty((len(self.gridpoints) - 1, 0))
        return result.trajectory

    def compute_parameterization(self, sd_start, sd_end, return_data=False):
        self._solve(sd_start, sd_end)
        data = self.problem_data
        arrays = data.sdd_vec, data.sd_vec, data.v_vec
        return (*arrays, data.K) if return_data else arrays

    def compute_trajectory(self, sd_start=0.0, sd_end=0.0):
        return self._solve(sd_start, sd_end)


class TOPPRAsd:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("duration control requires CP-64")
