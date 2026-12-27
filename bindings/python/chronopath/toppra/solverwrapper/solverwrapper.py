import numpy as np

from ...retime import retime
from ..exceptions import SolverNotFound


def available_solvers(output_msg=True):
    names = ("chronopath", "seidel", "hotqpoases", "qpoases", "ecos", "cvxpy", "glpk")
    result = tuple((name, name == "chronopath") for name in names)
    if output_msg:
        print(result)
    return result


def check_solver_availability(solver):
    return dict(available_solvers(False)).get(solver, False)


class SolverWrapper:
    def __init__(self, constraint_list, path, path_discretization):
        self.constraints = tuple(constraint_list)
        self.path = path
        self.path_discretization = np.asarray(path_discretization)
        self.deltas = np.diff(self.path_discretization)
        self.N = len(self.deltas)
        self.nV = 2 + sum(
            c.get_no_extra_vars()
            for c in self.constraints
            if hasattr(c, "get_no_extra_vars")
        )

    def get_no_stages(self):
        return self.N

    def get_no_vars(self):
        return self.nV

    def get_deltas(self):
        return self.deltas

    def setup_solver(self):
        pass

    def close_solver(self):
        pass

    def solve_stagewise_optim(self, *args, **kwargs):
        raise NotImplementedError("independent stage optimization is unavailable")


class ChronoPathSolverWrapper(SolverWrapper):
    def solve(self, **kwargs):
        return retime(
            self.path, self.constraints, gridpoints=self.path_discretization, **kwargs
        )


class _Unavailable(SolverWrapper):
    def __init__(self, *args, **kwargs):
        raise SolverNotFound(f"{type(self).__name__} is unavailable")
