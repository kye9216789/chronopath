import numpy as np
from chronopath import Problem

problem = Problem((0., .5, 1.), ("stop", "free", "stop"), ((0, False), (1, False)))
p = np.array([1., 0., -1., 1.] * 2)
solution = problem.solve(p, budget=.01)
print(solution.status, solution.budget, solution.require())
print("time gradient", problem.vjp(p, np.eye(6)[-1]).require())
