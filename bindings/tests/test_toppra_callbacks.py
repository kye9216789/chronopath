import os
from importlib.util import find_spec

import chronopath as cp
import chronopath.toppra as ta
import numpy as np
import pytest
from chronopath.retime import _node_rows
from chronopath.toppra import constraint as c

GRID = np.array([0.0, 0.5, 1.0])
PATH = ta.PiecewisePolynomialPath([0, 1], [[[1.0]], [[0.0]]])
BACKENDS = ["cpu", "cuda64", "cuda32"] if cp.has_cuda() else ["cpu"]
FRAMEWORKS = [
    name
    for name in ("torch", "jax")
    if os.getenv("CP63_FRAMEWORK", name) == name and find_spec(name)
]


def dynamics(q, v, a):
    return a


class CanonicalLinearConstraint(c.LinearConstraint):
    def compute_constraint_params(self, path, gridpoints):
        a = np.ones((len(gridpoints), 1))
        g = np.array([[2.0], [2.0], [0.5]])
        params = a, a * 0, a * 0, a[:, :, None], g, None, None
        if self.discretization_type == c.DiscretizationType.Interpolation:
            return c.canlinear_colloc_to_interpolate(*params, gridpoints)
        return params


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("algorithm", [ta.algorithm.TOPPRA, ta.algorithm.TOPPRAsd])
@pytest.mark.parametrize("scheme", list(c.DiscretizationType))
@pytest.mark.parametrize(
    "base,args,peak",
    [
        (c.JointVelocityConstraint, ([2],), 0.4),
        (c.JointVelocityConstraintVarying, (lambda s: np.array([[-2.0, 2.0]]),), 0.4),
        (c.JointAccelerationConstraint, ([2],), 0.2),
        (c.JointTorqueConstraint, (dynamics, [[-2.0, 2.0]], [0.0]), 0.2),
        (
            c.SecondOrderConstraint,
            (dynamics, lambda q: [[1.0], [-1.0]], lambda q: [2.0, 2.0], 1),
            0.2,
        ),
        (CanonicalLinearConstraint, (), 2.0),
    ],
)
def test_derating(base, args, peak, scheme, algorithm, backend):
    calls = []

    class Derated(base):
        def compute_constraint_params(self, path, gridpoints, scaling=-1):
            calls.append(scaling)
            params = list(super().compute_constraint_params(path, gridpoints))
            if base is not CanonicalLinearConstraint:
                index = 6 if params[0] is None else 4
                params[index] = params[index] / 10
            return params

    row = Derated(*args)
    row.set_discretization_type(scheme)
    if base is not CanonicalLinearConstraint:
        assert row.get_dof() == 1
    solver = algorithm(
        [row, c.JointAccelerationConstraint([3])], PATH, GRID, backend=backend
    )
    if algorithm is ta.algorithm.TOPPRAsd:
        solver.set_desired_duration(0.5)
    u, sd, _ = solver.compute_parameterization(0, 0)
    assert calls == [-1]
    assert solver.problem_data.return_code == ta.ParameterizationReturnCode.Ok
    tol = 2e-6 if backend == "cuda32" else 1e-12
    np.testing.assert_allclose(sd**2, [0, peak, 0], atol=tol, rtol=0)
    np.testing.assert_allclose(u, [peak, -peak], atol=tol, rtol=0)


def test_interpolation_pairs_exactly_once():
    row = CanonicalLinearConstraint(discretization_scheme=1)
    stages = np.array(_node_rows(PATH, [row], GRID))
    np.testing.assert_array_equal(stages[:, :, 3], [[2, 2], [2, 0.5], [0.5, 0.5]])
    raw = c.LinearConstraint(
        lambda p, s: CanonicalLinearConstraint().compute_constraint_params(p, s),
        discretization_scheme=1,
    )
    np.testing.assert_array_equal(_node_rows(PATH, [raw], GRID)[:-1], stages[:-1])


@pytest.mark.parametrize("scheme", list(c.DiscretizationType))
@pytest.mark.parametrize("backend", BACKENDS)
def test_mixed_robust(scheme, backend):
    calls = []

    class Limited(c.JointAccelerationConstraint):
        def compute_constraint_params(self, path, gridpoints, scaling):
            calls.append(scaling)
            a, b, bias, F, g, ub, xb = super().compute_constraint_params(
                path, gridpoints, scaling
            )
            return a, b, bias, F, g / 10, ub, xb

    robust = c.RobustLinear(c.JointAccelerationConstraint([1]), [0, 0, 0.1], scheme)
    result = cp.retime(
        PATH, [Limited([2], scheme), robust], gridpoints=GRID, backend=backend
    )
    assert calls == [-1]
    assert result.status == "Ok"
    assert result.profile.x[1] == pytest.approx(
        0.2, rel=0, abs=2e-6 if backend == "cuda32" else 1e-12
    )


def test_callback_error_is_not_retried():
    calls = []

    class Broken(c.JointVelocityConstraint):
        def compute_constraint_params(self, path, gridpoints):
            calls.append(path)
            raise TypeError("callback failure")

    with pytest.raises(TypeError, match="callback failure"):
        cp.retime(PATH, [Broken([1])], gridpoints=GRID)
    assert len(calls) == 1


@pytest.mark.parametrize("framework", FRAMEWORKS)
@pytest.mark.parametrize(
    "base", [c.JointVelocityConstraint, c.JointAccelerationConstraint]
)
def test_reject_tensor_callbacks(framework, base):
    if framework == "torch":
        import torch

        array = torch.tensor
    else:
        import jax.numpy as jnp

        array = jnp.asarray

    bounds = array([[0.0, 1.0]])

    class Override(base):
        def compute_constraint_params(self, path, gridpoints):
            return (None,) * 6 + (bounds,)

    row = Override([2])
    tensor_path = ta.PiecewisePolynomialPath(
        array([0.0, 1.0]), array([[[1.0]], [[0.0]]])
    )
    for mu in (0.0, 0.01):
        with pytest.raises(
            NotImplementedError, match="canonical callbacks require host geometry"
        ):
            cp.retime(tensor_path, [row], gridpoints=GRID, mu=mu)
    cases = [bounds, [0.0, array(0.2)], ([array(0.0), 0.2],)]
    if framework == "torch":

        class TensorSubclass(torch.Tensor):
            pass

        cases.append(bounds.as_subclass(TensorSubclass))
    for bounds in cases:
        with pytest.raises(
            NotImplementedError, match="canonical callbacks must return host arrays"
        ):
            cp.retime(PATH, [row], gridpoints=GRID)


@pytest.mark.parametrize("mu", [0.0, 0.01])
def test_declared_canonical_bounds(mu):
    calls = []

    class Bounds(c.Constraint):
        constraint_type = c.ConstraintType.CanonicalLinear

        def compute_constraint_params(self, path, gridpoints):
            calls.append(path)
            return (None,) * 5 + ([-0.2, 0.2], [0.0, 1.0])

    result = cp.retime(PATH, [Bounds()], gridpoints=GRID, mu=mu)
    assert result.status == "Ok"
    assert len(calls) == 1
    assert 0 < result.profile.x[1] <= 0.2


@pytest.mark.parametrize(
    "base,args",
    [
        (c.JointAccelerationConstraint, ([2],)),
        (c.JointTorqueConstraint, (dynamics, [[-2.0, 2.0]], [0.0])),
        (
            c.SecondOrderConstraint,
            (dynamics, lambda q: [[1.0], [-1.0]], lambda q: [2.0, 2.0], 1),
        ),
    ],
)
def test_exported_interpolation_on_curved_path(base, args):
    class Override(base):
        def compute_constraint_params(self, path, gridpoints):
            return super().compute_constraint_params(path, gridpoints)

    path = ta.PiecewisePolynomialPath([0, 1], [[[1.0]], [[1.0]], [[0.0]]])
    grid = np.array([0.0, 0.25, 1.0])
    row = Override(*args)
    row.set_discretization_type(1)
    stages = np.array(_node_rows(path, [row], grid))
    np.testing.assert_array_equal(stages[0, :, 0], [1, -1, 2.5, -2.5])
    np.testing.assert_array_equal(stages[1, :, 0], [1.5, -1.5, 6, -6])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("algorithm", [ta.algorithm.TOPPRA, ta.algorithm.TOPPRAsd])
def test_bound_donor_and_forwarded_interpolation(algorithm, backend):
    class Forward(c.LinearConstraint):
        def compute_constraint_params(self, path, gridpoints):
            return super().compute_constraint_params(path, gridpoints)

    receiver = c.JointAccelerationConstraint([2.0], 0)
    donor = c.JointAccelerationConstraint([0.2], 0)
    receiver.compute_constraint_params = donor.compute_constraint_params
    forwarded = Forward(
        [1.0],
        [0.0],
        [0.0],
        [[1.0], [-1.0]],
        [[2.0, 2.0], [0.5, 2.0], [2.0, 2.0]],
        discretization_scheme=1,
    )
    tol = 2e-6 if backend == "cuda32" else 1e-12
    for row, peak in ((receiver, 0.2), (forwarded, 0.5)):
        solver = algorithm([row], PATH, GRID, backend=backend)
        if algorithm is ta.algorithm.TOPPRAsd:
            solver.set_desired_duration(0.5)
        u, sd, _ = solver.compute_parameterization(0, 0)
        assert solver.problem_data.return_code == ta.ParameterizationReturnCode.Ok
        np.testing.assert_allclose(u, [peak, -peak], atol=tol, rtol=0)
        np.testing.assert_allclose(sd**2, [0, peak, 0], atol=tol, rtol=0)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "base", [c.JointVelocityConstraint, c.JointVelocityConstraintVarying]
)
@pytest.mark.parametrize(
    "slope,limits,expected",
    [
        ([1.0, 1.0], [[1.0, 2.0], [0.0, 0.5]], [1.0, 0.25]),
        ([-1.0], [[0.5, 2.0]], [np.inf, -np.inf]),
    ],
)
def test_empty_velocity_intervals(backend, base, slope, limits, expected):
    class Passthrough(base):
        def compute_constraint_params(self, path, gridpoints):
            return super().compute_constraint_params(path, gridpoints)

    path = ta.PiecewisePolynomialPath([0, 1], [[slope], [np.zeros_like(slope)]])
    row = Passthrough(limits if base is c.JointVelocityConstraint else lambda s: limits)
    bounds = row.compute_constraint_params(path, GRID)[-1]
    np.testing.assert_array_equal(bounds, np.tile(expected, (len(GRID), 1)))
    rows = [row, c.JointAccelerationConstraint(np.ones(len(slope)))]
    for mu in (0.0, 0.01):
        result = cp.retime(path, rows, gridpoints=GRID, mu=mu, backend=backend)
        assert result.status == "Infeasible"
    for algorithm in (ta.algorithm.TOPPRA, ta.algorithm.TOPPRAsd):
        solver = algorithm(rows, path, GRID, backend=backend)
        if algorithm is ta.algorithm.TOPPRAsd:
            solver.set_desired_duration(1.0)
        assert solver.compute_trajectory() is None
        assert (
            solver.problem_data.return_code
            == ta.ParameterizationReturnCode.FailUncontrollable
        )
        np.testing.assert_array_equal(
            solver.compute_feasible_sets(), np.full((3, 2), np.nan)
        )


@pytest.mark.parametrize("key", ["ubound", "xbound"])
@pytest.mark.parametrize("mu", [0.0, 0.01])
def test_empty_and_invalid_interior_bounds(key, mu):
    bounds = np.tile([-1.0, 1.0], (len(GRID), 1))
    rows = [c.LinearConstraint(**{key: bounds}), c.JointAccelerationConstraint([2])]
    for value in ([1.0, 0.25], [np.inf, np.inf], [-np.inf, -np.inf]):
        bounds[1] = value
        assert cp.retime(PATH, rows, gridpoints=GRID, mu=mu).status == "Infeasible"
    bounds[1] = [np.nan, 0.25]
    assert cp.retime(PATH, rows, gridpoints=GRID, mu=mu).status == "InvalidInput"


def test_varying_velocity_uses_path_domain():
    grid = GRID + 2
    path = ta.PiecewisePolynomialPath([2, 3], [[[1.0]], [[2.0]]])
    calls = []

    def limits(s):
        calls.append(s)
        if not 2 <= s <= 3:
            raise ValueError("outside path")
        return [1.0]

    row = c.JointVelocityConstraintVarying(limits)
    assert not calls
    result = cp.retime(path, [row, c.JointAccelerationConstraint([2])], gridpoints=grid)
    assert result.status == "Ok"
    np.testing.assert_allclose(result.profile.x, [0, 1, 0])
    assert row.get_dof() == 1
    np.testing.assert_array_equal(calls, grid)
    assert c.JointVelocityConstraintVarying(limits).get_dof() is None
    assert c.JointVelocityConstraintVarying(lambda s: [1.0]).get_dof() == 1


def test_variadic_scaling():
    class Variadic(c.LinearConstraint):
        def compute_constraint_params(self, path, gridpoints, *scaling):
            assert not scaling
            return (None,) * 5 + ([-0.2, 0.2], None)

    result = cp.retime(PATH, [Variadic()], gridpoints=GRID)
    np.testing.assert_allclose(result.profile.x, [0, 0.2, 0])
