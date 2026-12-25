"""Run from repository root after building the profile example and pinned environment."""
from importlib.metadata import version
from io import StringIO
from pathlib import Path
import os
import subprocess
import sys
import numpy as np
import toppra as ta
from toppra import constraint as pc

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reference import solve, duration


def compare(nodes, v, a, start, end):
    args = [str(float(s)) for s in (v, a, start, end, *nodes)]
    raw = subprocess.check_output(["target/debug/examples/profile", *args], text=True).strip()
    path = ta.SplineInterpolator([0., 1.], [[0.], [1.]])
    constraints = [pc.JointVelocityConstraint([v]), pc.JointAccelerationConstraint(
        [a], discretization_scheme=pc.DiscretizationType.Collocation)]
    alg = ta.algorithm.TOPPRA(constraints, path, gridpoints=nodes, solver_wrapper="seidel")
    u, speeds, _, sets = alg.compute_parameterization(start, end, return_data=True)
    if abs(end*end-start*start) > 2*a:
        assert raw == "Infeasible" and speeds is None
        try:
            solve(nodes, a, v, start, end)
        except ValueError:
            print("infeasible", *args[:4], alg.problem_data.return_code)
            return
        raise AssertionError("reference accepted unreachable endpoints")
    assert speeds is not None and np.isfinite(speeds).all(), alg.problem_data.return_code
    data = np.loadtxt(StringIO(raw))
    rust = data[:, 2]
    x, t = solve(nodes, a, v, start, end)
    expected = np.column_stack([np.maximum(0., end**2-2*a*(1-nodes)),
                                np.minimum(v**2, end**2+2*a*(1-nodes))])
    h = np.diff(nodes)
    official = speeds**2
    errors = [np.max(abs(data[:, :2]-expected)), max(abs(rust-x)), abs(duration(rust,h)-t),
              np.max(abs(data[:, :2]-sets)), max(abs(rust-official)),
              abs(duration(rust,h)-duration(official,h)), max(abs(np.diff(official)-2*h*u))]
    print("profile", len(h), *args[:4], *map(float, errors))
    assert max(errors[:3]) < 1e-8
    assert max(errors[3:]) < 1e-4


def zero_inertia():
    # q=(s,(s-.5)^2), x0=x2=0. At s=.5, q2'=0 gives 2*x1 <= 1.
    # At s=0, |3*x0-x1|<=1, hence K0=[0,.5] when K1=[0,.5].
    nodes = np.array([0., .5, 1.])
    raw = subprocess.check_output(["target/debug/examples/profile", "2", "1", "0", "0",
                                   "0", ".5", "1"], text=True, env=dict(os.environ, CP_QUADRATIC="1"))
    rust = np.loadtxt(StringIO(raw))
    path = ta.SplineInterpolator(nodes, np.column_stack([nodes, (nodes-.5)**2]))
    constraints = [pc.JointVelocityConstraint([2., 2.]), pc.JointAccelerationConstraint(
        [1., 1.], discretization_scheme=pc.DiscretizationType.Collocation)]
    alg = ta.algorithm.TOPPRA(constraints, path, gridpoints=nodes, solver_wrapper="seidel")
    _, speeds, _, sets = alg.compute_parameterization(0., 0., return_data=True)
    expected = np.array([[0., .5, 0.], [0., .5, .5], [0., 0., 0.]])
    official = np.column_stack([sets, speeds**2])
    print("zero_inertia", np.max(abs(rust-expected)), np.max(abs(official-expected)))
    np.testing.assert_allclose(rust, expected, atol=1e-14, rtol=0)
    np.testing.assert_allclose(official, expected, atol=1e-6, rtol=0)


if __name__ == "__main__":
    assert version("toppra") == "0.6.2"
    zero_inertia()
    for n in (7, 10, 25):
        for v in (.8, 1., 1.2):
            compare(np.linspace(0., 1., n+1), v, 1., 0., 0.)
    uneven = np.array([0., .07, .2, .5, .85, 1.])
    for start, end in [(.2, .4), (.6, .1), (0., 1.5)]:
        compare(uneven, 2., 1., start, end)

    # Dense Phase 0 SLSQP would allocate quadratic storage here. Use the
    # exact triangular envelope instead for the long rest-to-rest profiles.
    for n, a in [(2000, 1.7), (5000, 1.)]:
        nodes = np.linspace(0., 1., n+1)
        raw = subprocess.check_output(["target/debug/examples/profile", "2", str(a),
                                       "0", "0", *map(str, nodes)], text=True)
        rust = np.loadtxt(StringIO(raw))[:, 2]
        path = ta.SplineInterpolator([0., 1.], [[0.], [1.]])
        constraints = [pc.JointVelocityConstraint([2.]), pc.JointAccelerationConstraint(
            [a], discretization_scheme=pc.DiscretizationType.Collocation)]
        alg = ta.algorithm.TOPPRA(constraints, path, gridpoints=nodes, solver_wrapper="seidel")
        _, speeds, _ = alg.compute_parameterization(0., 0.)
        assert speeds is not None and np.isfinite(speeds).all()
        expected = 2*a*np.minimum(nodes, 1.-nodes)
        excess = max(0., max(abs(np.diff(rust)/(2*np.diff(nodes))))-a)
        print("fine", n, a, max(abs(rust-expected)), excess, max(abs(rust-speeds**2)),
              abs(duration(rust, np.diff(nodes))-duration(speeds**2, np.diff(nodes))))
        assert max(abs(rust-expected)) < 1e-12 and excess < 3e-12
