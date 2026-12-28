from ..exceptions import SolverNotFound
from .solverwrapper import _Unavailable


class seidelWrapper(_Unavailable):
    pass


def solve_lp1d(*args, **kwargs):
    raise SolverNotFound("Seidel is unavailable")


solve_lp2d = solve_lp1d
