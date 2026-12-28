class ToppraError(Exception):
    pass


class BadInputVelocities(ToppraError):
    pass


class SolverNotFound(ToppraError, NotImplementedError):
    pass
