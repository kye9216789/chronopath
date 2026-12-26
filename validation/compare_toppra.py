from io import StringIO
from pathlib import Path
import os
import subprocess
import sys
import numpy as np
import toppra as ta
from toppra import constraint as pc

from trajectory_oracle import AUTO_GRID, UNEVEN, check_version, straight_path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reference import solve, duration


def compare(nodes, v, a, start, end, tangent=1.):
    args = [str(float(s)) for s in (v, a, start, end, *nodes)]
    raw = subprocess.check_output(["target/debug/examples/profile", *args], text=True).strip()
    alg = straight_path(nodes, v, a, tangent)
    u, speeds, _, sets = alg.compute_parameterization(start, end, return_data=True)
    if abs(end*end-start*start) > 2*a:
        assert raw == "Infeasible" and speeds is None
        assert alg.problem_data.return_code.name == "FailUncontrollable"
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
    print("profile", len(h), tangent, *args[:4], *map(float, errors))
    assert np.isfinite(errors).all()
    assert max(errors[:3]) < 1e-8
    assert max(errors[3:]) < 1e-4


def zero_inertia():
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
    check_version()
    print("profile stages tangent v a start end K_exact x_ref T_ref K_ta x_ta T_ta dynamics")
    zero_inertia()
    for n in (7, 10, 25):
        for v in (.8, 1., 1.2):
            compare(np.linspace(0., 1., n+1), v, 1., 0., 0.)
    compare(AUTO_GRID, 2., 1., 0., 0.)
    for start, end in [(.2, .4), (.6, .1), (0., 1.5), (1.5, 0.)]:
        compare(UNEVEN, 2., 1., start, end)
    compare(UNEVEN, 2., 1., .6, .1, tangent=-1.)

    print("fine stages a x_exact excess x_ta T_ta")
    for n, a in [(2000, 1.7), (5000, 1.)]:
        nodes = np.linspace(0., 1., n+1)
        raw = subprocess.check_output(["target/debug/examples/profile", "2", str(a),
                                       "0", "0", *map(str, nodes)], text=True)
        rust = np.loadtxt(StringIO(raw))[:, 2]
        alg = straight_path(nodes, 2., a)
        _, speeds, _ = alg.compute_parameterization(0., 0.)
        assert speeds is not None and np.isfinite(speeds).all()
        expected = 2*a*np.minimum(nodes, 1.-nodes)
        excess = max(0., max(abs(np.diff(rust)/(2*np.diff(nodes))))-a)
        profile_error = max(abs(rust-speeds**2))
        time_error = abs(duration(rust, np.diff(nodes))-duration(speeds**2, np.diff(nodes)))
        print("fine", n, a, max(abs(rust-expected)), excess, profile_error, time_error)
        assert profile_error < 1e-4 and time_error < 1e-4
        assert max(abs(rust-expected)) < 1e-12 and excess < 3e-12
