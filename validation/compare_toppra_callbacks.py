"""Compare installed wheels with toppra 0.6.11 (setup_toppra.sh plus cvxpy).

Use --export FILE in the reference environment, then --reference FILE on
each target. Without either flag both distributions must be installed.
The duration request is below minimum time to expose the active cap.
The upstream forward pass subtracts SMALL (1e-5) for TOPPRAsd and
TINY (1e-8) for TOPPRA. Compare the native solution independently to
the analytic optimum and bound the cross-solver difference separately.
"""

import argparse
import json
from importlib.metadata import version
from itertools import product
from pathlib import Path

import numpy as np

GRID = np.array([0.0, 0.5, 1.0])
FAMILIES = (
    "JointVelocityConstraint",
    "JointVelocityConstraintVarying",
    "JointAccelerationConstraint",
    "JointTorqueConstraint",
    "SecondOrderConstraint",
    "LinearConstraint",
    "CanonicalLinearConstraint",
)


def fixture(c, family, scheme, calls):
    def dynamics(q, v, a):
        return a

    def velocity(s):
        return np.array([[-2.0, 2.0]])

    class CanonicalLinearConstraint(c.LinearConstraint):
        def compute_constraint_params(self, path, grid):
            bounds = np.tile([-0.3, 0.3], (len(grid), 1))
            return None, None, None, None, None, bounds, None

    class Paired(c.LinearConstraint):
        def compute_constraint_params(self, path, grid):
            a = np.ones((len(grid), 1))
            g = np.array([[2.0], [2.0], [0.5]])
            params = a, a * 0, a * 0, a[:, :, None], g, None, None
            if scheme == c.DiscretizationType.Interpolation:
                return c.canlinear_colloc_to_interpolate(*params, grid)
            return params

    base, args = {
        "JointVelocityConstraint": (c.JointVelocityConstraint, ([2.0],)),
        "JointVelocityConstraintVarying": (
            c.JointVelocityConstraintVarying,
            (velocity,),
        ),
        "JointAccelerationConstraint": (c.JointAccelerationConstraint, ([2.0],)),
        "JointTorqueConstraint": (
            c.JointTorqueConstraint,
            (dynamics, [[-2.0, 2.0]], [0.0]),
        ),
        "SecondOrderConstraint": (
            c.SecondOrderConstraint,
            (
                dynamics,
                lambda q: np.array([[1.0], [-1.0]]),
                lambda q: np.array([2.0, 2.0]),
                1,
            ),
        ),
        "LinearConstraint": (Paired, ()),
        "CanonicalLinearConstraint": (CanonicalLinearConstraint, ()),
    }[family]

    class Derated(base):
        def compute_constraint_params(self, path, gridpoints):
            params = list(super().compute_constraint_params(path, gridpoints))
            if family.startswith("JointVelocity"):
                params[6] = params[6] / 10
            elif family not in FAMILIES[-2:]:
                params[4] = params[4] / 10
            calls.append(params)
            return tuple(params)

    row = Derated(*args)
    row.set_discretization_type(scheme)
    return row


def solve(ta, family, scheme, algorithm, mode, backend):
    c = ta.constraint
    path = ta.SplineInterpolator(GRID, GRID[:, None])
    calls = []
    row = fixture(c, family, scheme, calls)
    constraints = [row, c.JointAccelerationConstraint([3.0], scheme)]
    if mode == "mixed":
        constraints.append(
            c.RobustLinearConstraint(
                c.JointAccelerationConstraint([1.0]), [0.0, 0.0, 0.1], scheme
            )
        )
    options = (
        {"backend": backend}
        if backend
        else {"solver_wrapper": "cvxpy" if mode == "mixed" else "seidel"}
    )
    solver = getattr(ta.algorithm, algorithm)(
        constraints, path, gridpoints=GRID, **options
    )
    if algorithm == "TOPPRAsd":
        solver.set_desired_duration(0.5)
    u, sd, _ = solver.compute_parameterization(float(mode == "failure"), 0.0)
    code = solver.problem_data.return_code.name
    assert len(calls) == 1, (family, len(calls))
    assert code == ("FailUncontrollable" if mode == "failure" else "Ok"), (
        family,
        mode,
        code,
    )
    if sd is None:
        return dict(code=code)
    x = sd**2
    a, b, bias, F, g, ub, xb = calls[0]
    residual = 0.0
    if a is not None:
        value = a[:-1] * u[:, None] + b[:-1] * x[:-1, None] + bias[:-1]
        lhs = ((F if F.ndim == 2 else F[:-1]) @ value[..., None])[..., 0]
        residual = max(residual, float(np.max(lhs - (g if g.ndim == 1 else g[:-1]))))
    for bounds, values in ((ub, u), (xb, x)):
        if bounds is not None:
            lo, hi = bounds[: len(values)].T
            residual = max(residual, float(max(lo - values)), float(max(values - hi)))
    if backend:
        tol = 2e-6 if backend == "cuda32" else 1e-12
        assert residual <= tol, (family, backend, residual)
        peak = {
            "JointVelocityConstraint": 0.4,
            "JointVelocityConstraintVarying": 0.4,
            "LinearConstraint": 2.0,
            "CanonicalLinearConstraint": 0.3,
        }.get(family, 0.2)
        np.testing.assert_allclose(x, [0, peak, 0], atol=tol, rtol=0)
        np.testing.assert_allclose(u, [peak, -peak], atol=tol, rtol=0)
    return dict(code=code, x=x.tolist(), u=u.tolist(), residual=residual)


def cases(ta, backend=None):
    results = {}
    for family, scheme, algorithm in product(
        FAMILIES, ta.constraint.DiscretizationType, ("TOPPRA", "TOPPRAsd")
    ):
        modes = ["ordinary"]
        if family == "JointAccelerationConstraint":
            modes.append("failure")
            if algorithm == "TOPPRA":
                modes.append("mixed")
        for mode in modes:
            key = "/".join((family, scheme.name, algorithm, mode))
            results[key] = solve(ta, family, scheme, algorithm, mode, backend)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--export", type=Path)
    group.add_argument("--reference", type=Path)
    parser.add_argument(
        "--backend", choices=("cpu", "cuda64", "cuda32"), action="append"
    )
    args = parser.parse_args()
    if args.reference:
        reference = json.loads(args.reference.read_text())
    else:
        import toppra

        reference = dict(version=version("toppra"), cases=cases(toppra))
    assert reference["version"] == "0.6.11"
    if args.export:
        args.export.write_text(json.dumps(reference, allow_nan=False))
        return
    import chronopath as cp
    import chronopath.toppra as ta

    for backend in args.backend or (
        ["cpu", "cuda64", "cuda32"] if cp.has_cuda() else ["cpu"]
    ):
        actual = cases(ta, backend)
        assert actual.keys() == reference["cases"].keys()
        errors, residuals = [], []
        for key, result in actual.items():
            expected = reference["cases"][key]
            assert result["code"] == expected["code"], key
            if result["code"] == "Ok":
                residuals.append(result["residual"])
                for field in ("u", "x"):
                    error = np.max(np.abs(np.subtract(result[field], expected[field])))
                    errors.append(error)
                    margin = 1e-5 if "/TOPPRAsd/" in key else 1e-8
                    allowance = (
                        2e-6
                        if backend == "cuda32"
                        else (1e-8 if key.endswith("/mixed") else 1e-12)
                    )
                    assert error <= margin + allowance, (key, field, error)
        print(
            backend,
            len(actual),
            "cases, max profile difference",
            max(errors),
            "max residual",
            max(residuals),
        )


if __name__ == "__main__":
    main()
