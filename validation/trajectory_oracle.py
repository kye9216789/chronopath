from importlib.metadata import version

import numpy as np
import toppra as ta
from scipy.interpolate import make_interp_spline
from toppra import constraint as pc

UNEVEN = np.array([0., .07, .2, .5, .85, 1.])
AUTO_GRID = np.linspace(0., 1., 129)
REPLAY_SECONDS = {None: 2.0000003962, 1.: 2.0003964199, 3.: 3.0000081758}


def check_version():
    installed = version("toppra")
    if installed not in ("0.6.2", "0.6.11"):
        raise RuntimeError(f"Unpinned toppra {installed}")
    print("toppra", installed)


def straight_path(nodes, v, a, tangent=1., parametrizer=None, target=None):
    path = ta.SplineInterpolator([0., 1.], [[0.], [tangent]])
    constraints = [
        pc.JointVelocityConstraint([v]),
        pc.JointAccelerationConstraint([a], discretization_scheme=pc.DiscretizationType.Collocation),
    ]
    algorithm = ta.algorithm.TOPPRA if target is None else ta.algorithm.TOPPRAsd
    solver = algorithm(constraints, path, gridpoints=nodes, solver_wrapper="seidel",
                       parametrizer=parametrizer)
    if target is not None:
        solver.set_desired_duration(target)
    return solver


def verify_samples(trajectory, nodes, speeds, tangent, parametrizer):
    dt = 2 * np.diff(nodes) / (speeds[1:] + speeds[:-1])
    times = np.r_[0., np.cumsum(dt)]
    np.testing.assert_allclose(trajectory.path_interval, [0., times[-1]], atol=1e-12, rtol=0)
    switch = times[np.argmax(speeds)]
    sides = np.array([np.nextafter(switch, -np.inf), switch, np.nextafter(switch, np.inf)])
    samples = np.r_[times, times[:-1] + dt / 2, sides]
    if parametrizer == "ParametrizeConstAccel":
        stage = np.searchsorted(times[1:-1], samples, side="right")
        elapsed = samples - times[stage]
        accel = (np.diff(speeds) / dt)[stage]
        velocity = speeds[stage] + elapsed * accel
        position = nodes[stage] + elapsed * (speeds[stage] + velocity) / 2
        expected = [tangent * value for value in (position, velocity, accel)]
    else:
        endpoints = ([(1, tangent * speeds[0])], [(1, tangent * speeds[-1])])
        spline = make_interp_spline(times, tangent * nodes, bc_type=endpoints)
        expected = [spline(samples, nu=order) for order in range(3)]

    errors = []
    for order, reference in enumerate(expected):
        actual = trajectory(samples, order)
        np.testing.assert_allclose(actual, reference[:, None], atol=1e-9, rtol=0, equal_nan=False)
        np.testing.assert_allclose(trajectory(float(switch), order), actual[-2], atol=1e-12, rtol=0)
        errors.append(np.max(abs(actual[:, 0] - reference)))
    return errors, actual[-3:, 0]


def replay(name, parametrizer, nodes=None, start=0., end=0., tangent=1., target=None):
    solver = straight_path(nodes, 2., 1., tangent, parametrizer, target)
    trajectory = solver.compute_trajectory(start, end)
    data = solver.problem_data
    code = data.return_code.name
    if nodes is None:
        np.testing.assert_array_equal(data.gridpoints, AUTO_GRID)
    else:
        np.testing.assert_array_equal(data.gridpoints, nodes)
    if abs(end**2 - start**2) > 2:
        assert trajectory is None and code == "FailUncontrollable", (name, code)
        print(name, parametrizer, code)
        return
    assert trajectory is not None and code == "Ok", (name, code)
    grid, speeds = data.gridpoints, data.sd_vec
    assert np.isfinite(speeds).all() and (speeds >= 0).all()
    np.testing.assert_allclose(speeds[[0, -1]], [start, end], atol=1e-8, rtol=0)
    if target is None:
        envelope = np.minimum(start**2 + 2 * grid, end**2 + 2 * (1 - grid))
        np.testing.assert_allclose(speeds**2, envelope, atol=1e-6, rtol=0)
    if nodes is None:
        np.testing.assert_allclose(trajectory.duration, REPLAY_SECONDS[target], atol=1e-8, rtol=0)
    outcome = "fastest"
    if target is not None:
        met = abs(trajectory.duration - target) <= 1e-4
        assert met == (target >= 2.), (target, trajectory.duration)
        outcome = "target_met" if met else "impossible_target_returned_Ok"
    errors, sides = verify_samples(trajectory, grid, speeds, tangent, parametrizer)
    print(name, parametrizer, code, len(grid), trajectory.duration, outcome, *map(float, errors),
          *map(float, sides))


if __name__ == "__main__":
    check_version()
    print("case parametrizer code nodes seconds outcome max_q max_qd max_qdd left exact right")
    for parametrizer in ("ParametrizeConstAccel", "ParametrizeSpline"):
        replay("smoke", parametrizer)
        replay("uneven", parametrizer, UNEVEN, .2, .4)
        replay("reversed", parametrizer, UNEVEN, .6, .1, -1.)
        replay("infeasible_end", parametrizer, UNEVEN, end=1.5)
        replay("infeasible_start", parametrizer, UNEVEN, start=1.5)
        for target in (1., 3.):
            replay(f"TOPPRAsd_{target}s", parametrizer, target=target)
