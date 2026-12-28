"""Independent max-common-slack LP for two free nodes, fixed end stops."""

import json
import subprocess
import numpy as np
from scipy.optimize import linprog


def run(lower, upper, slope):
    # Equal half-metre steps give u = x_next-x. Interior row u+slope*x.
    a = np.array([[1.0, 0.0], [0.0, 1.0], [slope - 1.0, 1.0]])
    low = np.array([-1.0, -1.0, lower])
    high = np.array([1.0, 1.0, upper])
    mat = np.vstack((a, -a, -np.eye(2)))
    rhs = np.r_[high, -low, 0.0, 0.0]
    lp = linprog(
        [0, 0, -1],
        A_ub=np.c_[mat, np.ones(len(rhs))],
        b_ub=rhs,
        bounds=(None, None),
        method="highs",
    )
    assert lp.success
    expected = (
        "BoundaryOnly"
        if abs(lp.x[-1]) < 1e-10
        else ("Strict" if lp.x[-1] > 0 else "Infeasible")
    )
    payload = f"""0 .5 1 1.5
0 None None 0
0
0 L 1 0 -1 1
1 L 1 {slope} {lower} {upper}
2 L 1 0 -1 1
"""
    out = subprocess.check_output(
        ["target/debug/examples/cp7_driver", "--phase-one"], input=payload, text=True
    ).strip()
    assert out.split()[0] == expected, (out, expected, lower, upper, slope)
    if expected == "Strict":
        x = json.loads(out.split(" ", 1)[1])
        assert x[0] == x[-1] == 0
        slack = min(rhs - mat @ x[1:-1])
        assert slack > 0
        return slack
    return expected


if __name__ == "__main__":
    rng = np.random.default_rng(9201)
    cases = [
        run(float(left), float(left + w), float(s))
        for left, w, s in rng.uniform([-2, 0.1, -1], [2, 2, 2], size=(40, 3))
    ]
    cases.extend(run(0.0, 0.0, s) for s in (0.0, 0.5, 1.0))
    strict = [v for v in cases if not isinstance(v, str)]
    print(
        "strict",
        len(strict),
        "boundary",
        cases.count("BoundaryOnly"),
        "infeasible",
        cases.count("Infeasible"),
        "minimum witness slack",
        float(min(strict)),
    )
