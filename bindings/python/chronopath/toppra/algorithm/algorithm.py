from dataclasses import dataclass
from enum import Enum
from numbers import Real

import numpy as np

from ..._endpoints import parse_speed
from ...retime import (
    RetimeStatus,
    _cpu_rows,
    _exact_backend,
    _geometry,
    _grid,
    _propose,
    _reach,
    _sets,
    _stages,
)
from ..constraint.constraint import _is_conic, _validate_constraints
from ..exceptions import BadInputVelocities, SolverNotFound
from ..parametrizer import ParametrizeConstAccel, ParametrizeSpline
from ..solverwrapper import ChronoPathSolverWrapper, check_solver_availability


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
    gridpoints: np.ndarray | None = None
    return_code: ParametrizationReturnCode = ParametrizationReturnCode.ErrUnknown
    X: object = None
    K: object = None
    L: object = None
    sd_vec: object = None
    sdd_vec: object = None
    v_vec: object = None
    diagnostics: object = None
    duration_status: str | None = None
    stopped_profile_status: str | None = None
    controllable_status: str | None = None
    controllable_unresolved_predicates: int | None = None

    def __repr__(self):
        n = None if self.gridpoints is None else len(self.gridpoints) - 1
        return f"ParameterizationData(return_code:={self.return_code}, N={n})"


class ParameterizationAlgorithm:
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
        if solver_wrapper is not None and not check_solver_availability(solver_wrapper):
            raise SolverNotFound(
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

        _validate_constraints(self.constraints)
        self.solver_wrapper = ChronoPathSolverWrapper(
            self.constraints, path, self.gridpoints
        )

    @property
    def _N(self):
        return self.N

    @property
    def N(self):
        return len(self.gridpoints) - 1

    @property
    def ss(self):
        return self.gridpoints

    def inspect(self, compute=True):
        import matplotlib.pyplot as plt

        data = self.problem_data
        if compute and data.X is None:
            self.compute_feasible_sets()
        for sets, label in (
            (data.X, "Feasible"),
            (data.K, "Controllable"),
            (data.L, "Reachable"),
        ):
            if sets is not None:
                plt.plot(self.ss, sets, label=label)
        if data.sd_vec is not None:
            plt.plot(self.ss, data.sd_vec**2, label="Squared speed")
        plt.legend()
        plt.show()


class ReachabilityAlgorithm(ParameterizationAlgorithm):
    def _intervals(self, key, sdmin, sdmax=...):
        interval = parse_speed(sdmin if sdmax is ... else (sdmin, sdmax)).x
        free = (0.0, np.inf)
        start = interval if key == "reachable" else free
        end = interval if key == "controllable" else free
        if any(map(_is_conic, self.constraints)):
            from ...cone import solve_cone_reachability
            from ..constraint._cone import cone_rows

            dtype = np.float32 if self.backend == "cuda32" else float
            linear, cones, *_ = cone_rows(
                self.path, self.constraints, self.gridpoints, dtype=dtype
            )
            raw = solve_cone_reachability(
                self.gridpoints,
                linear,
                cones,
                start,
                end,
                backend=_exact_backend(self.backend),
            )
            return _sets(getattr(raw, key))
        stages = (
            _cpu_rows([self.path], self.constraints, self.gridpoints)[0]
            if self.backend == "cpu"
            else _stages(self.path, self.constraints, self.gridpoints)
        )
        (raw,) = _reach(self.gridpoints, [(stages, start, end)], self.backend)
        if raw["status"] == "UnresolvedPredicate":
            raise ArithmeticError("unresolved interval predicates")
        return _sets(raw[key])

    def compute_feasible_sets(self):
        self.problem_data.X = self._intervals("feasible", 0.0, np.inf)
        return self.problem_data.X

    def compute_controllable_sets(self, sdmin, sdmax=...):
        self.problem_data.K = self._intervals("controllable", sdmin, sdmax)
        return self.problem_data.K

    def compute_reachable_sets(self, sdmin, sdmax=...):
        self.problem_data.L = self._intervals("reachable", sdmin, sdmax)
        return self.problem_data.L

    def _solve(self, start, end, *, safety_margin=0.0):
        if any(isinstance(v, Real) and v < 0 for v in (start, end)):
            raise BadInputVelocities("Negative endpoint speeds are invalid")
        return self._compute(start, end, safety_margin=safety_margin)

    def compute_parameterization(
        self, sd_start, sd_end, return_data=False, *, safety_margin=0.0
    ):
        self._solve(sd_start, sd_end, safety_margin=safety_margin)
        data = self.problem_data
        arrays = data.sdd_vec, data.sd_vec, data.v_vec
        return (*arrays, data.K) if return_data else arrays

    def compute_trajectory(self, sd_start=0.0, sd_end=0.0, *, safety_margin=0.0):
        return self._solve(sd_start, sd_end, safety_margin=safety_margin)


class TOPPRA(ReachabilityAlgorithm):
    def _compute(self, start, end, *, safety_margin):
        result = self.solver_wrapper.solve(
            safety_margin=safety_margin,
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


class TOPPRAsd(ReachabilityAlgorithm):
    desired_duration = None

    def set_desired_duration(self, desired_duration):
        try:
            value = float(desired_duration)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError("expected a positive finite desired duration") from exc
        if not np.isfinite(value) or value <= 0:
            raise ValueError("expected a positive finite desired duration")
        self.desired_duration = value

    def compute_parameterization(self, sd_start, sd_end, return_data=False, atol=1e-5):
        """The native duration solver controls precision independently of atol."""
        return super().compute_parameterization(sd_start, sd_end, return_data)

    def _solve(self, start, end, *, safety_margin=0.0):
        data = self.problem_data
        data.return_code = ParametrizationReturnCode.ErrUnknown
        data.X = data.K = data.L = None
        data.sd_vec = data.sdd_vec = data.v_vec = None
        data.diagnostics = data.duration_status = data.stopped_profile_status = None
        data.controllable_status = data.controllable_unresolved_predicates = None
        return super()._solve(start, end, safety_margin=safety_margin)

    def _duration_sets(self, values):
        try:
            bounds = np.asarray(values, dtype=float)
        except (TypeError, ValueError, OverflowError):
            return None
        if (
            bounds.shape != (self.N + 1, 2)
            or not np.isfinite(bounds[:, 0]).all()
            or (bounds[:, 0] < 0).any()
            or not (bounds[:, 0] <= bounds[:, 1]).all()
        ):
            return None
        return bounds

    def _duration_bounds(self, raw, x, fixed):
        if raw["status"] not in ("Ok", "GreedyStop"):
            return None
        bounds = self._duration_sets(raw.get("controllable"))
        if bounds is None or not all(
            bounds[i, 0] <= x[i] <= bounds[i, 1] for i in (0, -1)
        ):
            return None
        if fixed:
            return bounds if np.isfinite(bounds[:, 1]).all() else None
        reachable = self._duration_sets(raw.get("reachable"))
        if reachable is None:
            return None
        lower = np.maximum(bounds[:, 0], reachable[:, 0])
        upper = np.minimum(bounds[:, 1], reachable[:, 1])
        if not np.isfinite(upper).all() or (lower > upper).any():
            return None
        return bounds

    def _valid_profile(self, result, first, last):
        x = result.x
        return (
            x.shape == (self.N + 1,)
            and result.u.shape == (self.N,)
            and np.isfinite(x).all()
            and (x >= 0).all()
            and not ((x[:-1] == 0) & (x[1:] == 0)).any()
            and np.isfinite(result.u).all()
            and result.seconds is not None
            and 0 < result.seconds < np.inf
            and first.x[0] <= x[0] <= first.x[1]
            and last.x[0] <= x[-1] <= last.x[1]
        )

    def _compute(self, start, end, *, safety_margin):
        from ...duration import solve_duration
        from ..._margin import validate_margin

        if validate_margin(safety_margin, 0):
            raise ValueError("TOPPRAsd does not support safety_margin")
        first, last = parse_speed(start), parse_speed(end)
        fixed = first.is_point and last.is_point

        if self.desired_duration is None:
            raise ValueError("set desired duration before solving")
        self.set_desired_duration(self.desired_duration)
        if any(map(_is_conic, self.constraints)):
            raise NotImplementedError(
                "TOPPRAsd with conic constraints is not supported"
            )
        stages = (_cpu_rows([self.path], self.constraints, self.gridpoints)[0]
                  if self.backend == "cpu" else _stages(self.path, self.constraints, self.gridpoints))
        backend = _exact_backend(self.backend)
        result = solve_duration(
            self.gridpoints,
            stages,
            self.desired_duration,
            start=first.x,
            end=last.x,
            backend=backend,
            saturate=True,
        )
        data = self.problem_data
        data.duration_status = result.status
        if result.status == "UnresolvedPredicate" and first.lo == last.lo == 0:
            from ._duration import solve_stopped_profile

            result = solve_stopped_profile(
                self.gridpoints, stages, self.desired_duration, backend, result
            )
            data.stopped_profile_status = result.status
        data.diagnostics = result
        code = ParametrizationReturnCode
        if result.status != "Ok":
            data.return_code = (
                code.FailUncontrollable
                if result.status == "Infeasible"
                else code.ErrForwardPassFail
            )
            return None
        if not self._valid_profile(result, first, last):
            data.return_code = code.ErrForwardPassFail
            return None
        initial = (0.0, np.inf) if fixed else first.x
        try:
            (raw,) = _reach(self.gridpoints, [(stages, initial, last.x)], backend)
        except ArithmeticError:
            data.return_code = code.ErrForwardPassFail
            return None
        data.controllable_status = raw["status"]
        data.controllable_unresolved_predicates = raw["unresolved_predicates"]
        bounds = self._duration_bounds(raw, result.x, fixed)
        if bounds is None:
            data.return_code = (
                code.FailUncontrollable
                if raw["status"] == "Infeasible"
                else code.ErrForwardPassFail
            )
            return None
        speeds = np.sqrt(result.x)
        packed = np.r_[result.x, result.u, result.seconds]
        try:
            curve = self.parametrizer(self.path, self.gridpoints, speeds, packed=packed)
        except ValueError as exc:
            from ... import clock

            if exc.args != ("invalid time profile",) or clock._valid_profiles(
                np, self.gridpoints, packed
            ):
                raise
            data.return_code = code.ErrForwardPassFail
            return None
        data.K = bounds
        data.sd_vec = speeds
        data.sdd_vec = result.u
        data.v_vec = np.empty((self.N, 0))
        data.return_code = code.Ok
        return curve
