import numpy as np
import pytest
import toppra as ta


@pytest.mark.parametrize("constructor", [ta.SplineInterpolator, ta.SimplePath, ta.UnivariateSpline])
@pytest.mark.parametrize("algorithm", [ta.algorithm.TOPPRA, ta.algorithm.TOPPRAsd])
@pytest.mark.parametrize("parametrizer", [ta.ParametrizeConstAccel, ta.ParametrizeSpline])
def test_installed_spline(constructor, algorithm, parametrizer):
    assert ta.__chronopath_compat__
    knots = np.linspace(0, 1, 5)
    points = knots[:, None]
    options = {"yd": np.ones_like(points)} if constructor is ta.SimplePath else {}
    path = constructor(knots, points, **options)
    np.testing.assert_allclose(path(knots), points, atol=1e-12)
    solver = algorithm(
        [ta.constraint.JointVelocityConstraint([2]), ta.constraint.JointAccelerationConstraint([1])],
        path,
        gridpoints=np.linspace(0, 1, 9),
        parametrizer=parametrizer,
    )
    duration = 2
    if algorithm is ta.algorithm.TOPPRAsd:
        duration = 3
        solver.set_desired_duration(duration)
    trajectory = solver.compute_trajectory()
    assert isinstance(trajectory, parametrizer)
    assert trajectory.duration == pytest.approx(duration)
    np.testing.assert_allclose(trajectory([0, trajectory.duration]), [[0], [1]], atol=1e-10)
