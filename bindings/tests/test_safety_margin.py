import os
from importlib.util import find_spec

import numpy as np
import pytest

import chronopath as cp
import chronopath.toppra as ta
from chronopath._margin import MarginError, _x_band
from chronopath.nurbs import DynamicNurbsPath
from chronopath.robot import RobotModel, example_urdf
from chronopath.toppra import constraint as c

LINE = ta.PolynomialPath([0, 1])
ACC = c.JointAccelerationConstraint([1])
BACKENDS = ["cpu"] + (["cuda", "cuda64", "cuda32"] if cp.has_cuda() else [])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("certify", ["sample", "enclose"])
def test_solve_once_and_verify_original(backend, certify):
    velocity = c.JointVelocityConstraint([[-2, 1]])
    acceleration = c.JointAccelerationConstraint([[-3, 1]], 0)
    limits = (velocity, acceleration)
    args = dict(
        gridpoints=[0, 0.5, 1],
        v_end="free",
        safety_margin=np.float64(0.25),
        return_data=True,
    )
    result = cp.retime(LINE, iter(limits), backend=backend, certify=certify, **args)
    ref = cp.retime(LINE, limits, **args)
    assert result.status == ref.status == "Ok"
    assert result.diagnostics.safety_margin == 0.25
    assert result.diagnostics.internode.worst_sampled_margin == pytest.approx(
        0.25, abs=2e-6
    )
    np.testing.assert_allclose(result.profile.x, [0, 0.5625, 0.5625], atol=2e-6)
    np.testing.assert_allclose(result.profile.x, ref.profile.x, atol=2e-6)
    np.testing.assert_allclose(result.diagnostics.X[:, 1], 0.5625, atol=2e-6)
    np.testing.assert_allclose(result.data["feasible"], result.diagnostics.X)
    np.testing.assert_array_equal(velocity.vlim, [[-2, 1]])
    np.testing.assert_array_equal(acceleration.alim, [[-3, 1]])
    assert acceleration.discretization_type == 0


@pytest.mark.parametrize("backend", BACKENDS)
def test_asymmetric_acceleration_and_batch(backend):
    limits = [c.JointAccelerationConstraint([[-2, 1]])]
    results = cp.retime(
        [LINE, ta.PolynomialPath([0, -1])],
        limits,
        backend=backend,
        gridpoints=[0, 1],
        v_end="free",
        safety_margin=0.25,
        certify="sample",
    )
    for result, u in zip(results, [0.75, 1.5]):
        assert result.profile.u[0] == pytest.approx(u, abs=2e-6)
        assert result.diagnostics.internode.worst_sampled_margin == pytest.approx(
            u / 3, abs=2e-6
        )
    saturated = cp.retime(
        LINE,
        limits,
        backend=backend,
        gridpoints=[0, 1],
        v_end=(1.25, None),
        safety_margin=0.25,
    )
    assert (
        saturated.status == "Infeasible" and saturated.diagnostics.safety_margin == 0.25
    )


def test_last_executed_control():
    path = ta.PolynomialPath([0, 0, 1])
    result = cp.retime(
        path,
        [c.JointAccelerationConstraint([2], 0)],
        gridpoints=[0, 1],
        v_end=(0, 1),
        safety_margin=0.25,
        certify="sample",
    )
    assert result.status == "Ok" and result.profile.u[-1] == 0.5
    assert result.diagnostics.internode.verdict == "violated"
    assert result.diagnostics.internode.worst_sampled_margin == pytest.approx(-1)


@pytest.mark.parametrize("backend", BACKENDS)
def test_varying_callback(backend):
    def limits(s):
        return [2 - s]

    varying = c.JointVelocityConstraintVarying(limits)
    provider = varying.vlim_interval = object()
    result = cp.retime(
        LINE,
        [varying, ACC],
        gridpoints=[0, 1],
        backend=backend,
        v_end="free",
        safety_margin=0.25,
        certify="sample",
    )
    assert result.profile.x[-1] == pytest.approx(0.5625, abs=2e-6)
    assert result.diagnostics.internode.worst_sampled_margin == pytest.approx(
        0.25, abs=2e-6
    )
    assert (
        varying.vlim_func is limits
        and varying.vlim_interval is provider
        and varying.dof is None
    )


@pytest.mark.parametrize(
    "bad",
    [
        True,
        False,
        np.bool_(False),
        np.datetime64("2026-01-01"),
        np.timedelta64(0, "s"),
        np.timedelta64(0, "ns"),
        -1,
        1,
        1.1,
        np.inf,
        np.nan,
        None,
        ".1",
        [],
    ],
)
def test_bad_margin(bad):
    with pytest.raises(ValueError, match="safety_margin"):
        cp.retime(LINE, [ACC], safety_margin=bad)


def test_unsupported_families_and_overrides():
    robot = RobotModel.from_urdf_string(example_urdf("planar2"))
    overridden = c.JointVelocityConstraint([1])
    overridden.compute_constraint_params = c.JointVelocityConstraint(
        [2]
    ).compute_constraint_params
    for obj in (
        c.JointVelocityConstraint([[1, 2]]),
        c.JointAccelerationConstraint([[-2, -1]]),
        c.JointVelocityConstraintVarying(lambda s: [[s, 2]]),
        c.LinearConstraint(),
        c.ConicConstraint(),
        c.RobustLinear(ACC, [0] * 3),
        c.JointTorqueConstraint(robot, [1] * robot.dof),
        overridden,
    ):
        with pytest.raises(ValueError, match="safety_margin"):
            cp.retime(LINE, [ACC, obj], gridpoints=[0, 1], safety_margin=0.1)
    result = cp.retime(LINE, [ACC], gridpoints=[0,.5,1], mu=0.01, safety_margin=0.1, certify="enclose")
    assert result.status == "Ok" and result.diagnostics.safety_margin == 0.1


def test_zero_bypass_and_facade():
    rows = [c.LinearConstraint([1], [0], [0], [[1], [-1]], [1, 1])]
    args = dict(gridpoints=[0, 1], v_end="free", return_data=True)
    assert (
        cp.retime(LINE, rows, **args).data
        == cp.retime(LINE, rows, safety_margin=0, **args).data
    )
    solver = ta.algorithm.TOPPRA([ACC], LINE, [0, 0.5, 1])
    u, sd, _ = solver.compute_parameterization(0, "free", safety_margin=0.5)
    np.testing.assert_allclose(u, 0.5)
    assert sd[-1] == pytest.approx(1)
    assert solver.compute_trajectory(
        0, "free", safety_margin=0.5
    ).duration == pytest.approx(2)


def cap(bounds, policy="speed_cap"):
    return c.LinearConstraint(xbound=bounds, margin_policy=policy)


@pytest.mark.parametrize("bad", [True, None, 0, [], "ignore", "KEEP", np.str_("keep")])
def test_policy_literal_and_revalidation(bad):
    with pytest.raises(MarginError):
        cap([0, 4], bad)
    with pytest.raises(MarginError):
        c.JointTorqueConstraint(None, [2], margin_policy=bad)
    row = cap([0, 4])
    row.margin_policy = bad
    for margin in (0, 0.1):
        with pytest.raises(MarginError):
            cp.retime(LINE, [row], safety_margin=margin)


def test_preflight_before_sampling():
    def unexpected(*args):
        pytest.fail("unexpected callback")

    class Derived(c.LinearConstraint):
        pass

    raw = c.LinearConstraint(unexpected, margin_policy="speed_cap")
    varying = c.JointVelocityConstraintVarying(unexpected)
    missing = cap([0, 4])
    del missing.margin_policy
    extra = cap([0, 4])
    extra.n_extra_vars = 1
    invalid = [
        missing,
        extra,
        Derived(xbound=[0, 4], margin_policy="speed_cap"),
        c.LinearConstraint(unexpected, margin_policy="keep"),
        c.LinearConstraint(unexpected, xbound=[0, 4], margin_policy="speed_cap"),
        c.LinearConstraint(ubound=[0, 1], xbound=[0, 4], margin_policy="speed_cap"),
        c.LinearConstraint([1], [0], [0], [[1]], [1], margin_policy="speed_cap"),
        cap(None),
        c.SecondOrderConstraint(unexpected, unexpected, unexpected, 1),
        c.RobustLinear(ACC, [0.1] * 3),
    ]
    for name in ("blocks", "_raw_params", "compute_constraint_params", "limits"):
        row = cap([0, 4])
        setattr(row, name, unexpected)
        invalid.append(row)
    for row in invalid:
        with pytest.raises(MarginError):
            cp.retime(LINE, [varying, raw, row], gridpoints=[0, 1], safety_margin=0.1)


@pytest.mark.parametrize("mu", [0, 0.01])
@pytest.mark.parametrize("margin,upper", [(0, 4), (0.03, 3.7636), (0.25, 2.25)])
@pytest.mark.parametrize("end", [0.5, "free", (0.25, 1.8)])
def test_manual_caps(mu, margin, upper, end):
    bounds = np.array([[-1.0, 4], [0.1, 4], [0, 4]])
    original = bounds.copy()
    row = cap(bounds)
    args = dict(gridpoints=[0, 0.5, 1], v_start=0.5, v_end=end, mu=mu)
    expected = original.copy()
    expected[:, 1] = upper
    manual = cp.retime(LINE, [cap(expected, "reject")], **args)
    result = cp.retime(LINE, [row], safety_margin=margin, **args)
    assert result.status == manual.status == "Ok"
    np.testing.assert_allclose(result.profile.x, manual.profile.x, atol=1e-9, rtol=1e-9)
    if not mu:
        assert result.profile.x[1] == pytest.approx(upper)
    assert row.params[-1] is bounds and not hasattr(row, "_solve_margin")
    np.testing.assert_array_equal(bounds, original)


@pytest.mark.parametrize("margin", [np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0)])
def test_margin_rounding(margin):
    lo, hi, valid = _x_band(
        np.array([-1.0, 0.0]), np.array([4.0, 4.0]), margin, "speed_cap", xp=np
    )
    np.testing.assert_array_equal(lo, [-1, 0])
    np.testing.assert_array_equal(hi, 4 * (1 - margin) ** 2)
    assert valid.all()


@pytest.mark.parametrize(
    "sides",
    [
        [1, 0],
        [0, np.inf],
        [np.nan, 1],
        [1j, 2],
        ["0", "4"],
        [False, True],
        [False, 4],
        [4],
        [[0, 4]],
    ],
)
@pytest.mark.parametrize("policy", ["keep", "speed_cap"])
def test_cap_domain(sides, policy):
    with pytest.raises(MarginError):
        cp.retime(LINE, [cap(sides, policy)], gridpoints=[0, 1], safety_margin=0.25)


@pytest.mark.parametrize("mu", [0, 0.01])
@pytest.mark.parametrize("hook", ["_sample_limit", "_limit_transform"])
def test_varying_hook_shadow_precedes_callbacks(mu, hook):
    calls = []

    def raw(path, grid):
        calls.append("raw")
        return (None,) * 6 + ([0.0, 9.0],)

    varying = c.JointVelocityConstraintVarying(lambda s: calls.append(s) or [2.0])
    setattr(varying, hook, lambda value: calls.append(hook) or [2.0])
    first = c.LinearConstraint(raw, margin_policy="speed_cap")
    with pytest.raises(MarginError):
        cp.retime(
            LINE, [first, varying], gridpoints=[0, 0.5, 1], safety_margin=0.25, mu=mu
        )
    assert calls == []


@pytest.mark.parametrize("mu", [0, 0.01])
@pytest.mark.parametrize("policy", ["keep", "speed_cap"])
@pytest.mark.parametrize(
    "sides",
    [
        [0.0, np.array(True)],
        [[0.0, 4.0], np.array([False, True]), [0.0, 4.0]],
        np.ma.array([0.0, 4.0], mask=[False, True]),
        [0.0, np.ma.array(4.0, mask=False)],
        [0.0, np.array(4.0, dtype=object)],
        [0.0, np.array(4j)],
        [0.0, np.array("4")],
    ],
)
def test_cap_leaves_before_coercion(mu, policy, sides):
    calls = []

    def raw(path, grid):
        calls.append(path)
        return (None,) * 6 + (sides,)

    args = dict(gridpoints=[0, 0.5, 1], safety_margin=0.25, mu=mu)
    with pytest.raises(MarginError):
        cp.retime(LINE, [cap(sides, policy)], **args)
    with pytest.raises(MarginError):
        cp.retime(LINE, [c.LinearConstraint(raw, margin_policy=policy)], **args)
    assert calls == ([LINE] if policy == "speed_cap" else [])


@pytest.mark.parametrize("mu", [0, 0.01])
@pytest.mark.parametrize("policy", ["keep", "speed_cap"])
@pytest.mark.parametrize(
    "sides",
    [
        [0.0, 4.0, 5.0],
        lambda z: [0.0, 4.0],
        [[0.0, 4.0]] * 2,
        4.0,
        np.zeros((3, 1, 2)),
        [0.0, np.array(True)],
        np.ma.array([0.0, 4.0], mask=[False, True]),
    ],
)
def test_static_cap_precedes_raw_callback(mu, policy, sides):
    calls = []

    def raw(path, grid):
        calls.append(path)
        return (None,) * 6 + ([0.0, 9.0],)

    first = c.LinearConstraint(raw, margin_policy="speed_cap")
    with pytest.raises(MarginError):
        cp.retime(
            LINE,
            [first, cap(sides, policy)],
            gridpoints=[0, 0.5, 1],
            safety_margin=0.25,
            mu=mu,
        )
    assert calls == []


@pytest.mark.parametrize("mu", [0, 0.01])
def test_generated_grid_cap_count_precedes_sampling(mu):
    varying = c.JointVelocityConstraintVarying(lambda s: pytest.fail("sampled"))
    with pytest.raises(MarginError, match="gridpoint"):
        cp.retime(LINE, [varying, cap([[0.0, 4.0]])], safety_margin=0.25, mu=mu)


@pytest.mark.parametrize("mu", [0, 0.01])
def test_closed_and_empty_caps(mu):
    args = dict(gridpoints=[0, 1], safety_margin=0.25, v_end=1.5, mu=mu)
    for sides in ([np.nextafter(2.25, 3), 4], [-2, -1]):
        result = cp.retime(LINE, [cap([sides, [0, 4]])], v_start=1.5, **args)
        assert result.status == "Infeasible"
    for high in (np.nextafter(0.0, 1.0), np.nextafter(0.0, -1.0)):
        tiny = cap([[min(0.0, high), high], [0, 9]])
        assert (
            cp.retime(LINE, [tiny], **{**args, "safety_margin": 0.5}).status
            == "Infeasible"
        )
    result = cp.retime(LINE, [cap([[0, 0], [2.25, 4]])], **args)
    assert result.status == "Ok"
    np.testing.assert_array_equal(result.profile.x, [0, 2.25])


@pytest.mark.parametrize("mu", [0, 0.01])
def test_raw_once_and_no_hidden_rows(mu):
    calls = []

    def raw(path, grid):
        calls.append(path)
        return (None,) * 6 + ([0.0, 4.0],)

    row = c.LinearConstraint(raw, margin_policy="speed_cap")
    args = dict(gridpoints=[0, 0.5, 1], safety_margin=0.25, v_end="free", mu=mu)
    paths = [LINE] if mu else [LINE, ta.PolynomialPath([0, 2])]
    for _ in range(2):
        results = (
            [cp.retime(LINE, [row], **args)] if mu else cp.retime(paths, [row], **args)
        )
        assert all(r.status == "Ok" for r in results)
        assert row.params[0] is raw
    assert calls == paths * 2
    for fields in (
        None,
        [None] * 6 + [[0.0, 4.0]],
        (None,) * 5,
        (None,) * 7,
        (None,) * 5 + ([-1.0, 1.0], [0.0, 4.0]),
    ):
        bad = c.LinearConstraint(lambda p, z: fields, margin_policy="speed_cap")
        with pytest.raises(MarginError):
            cp.retime(LINE, [bad], **args)
    if mu:
        bad = c.LinearConstraint(
            lambda p, z: (None,) * 6 + (np.ones(2, np.float32),),
            margin_policy="speed_cap",
        )
        with pytest.raises(ValueError, match="FP64"):
            cp.retime(LINE, [bad], **args)


@pytest.mark.parametrize("method", ["sample", "enclose"])
@pytest.mark.parametrize("mu", [0, 0.01])
def test_original_cap_verification(method, mu):
    args = dict(
        gridpoints=[0, 1],
        v_start=1.5,
        v_end=1.5,
        safety_margin=0.25,
        certify=method,
        mu=mu,
    )
    row = cap([0.0, 4.0])
    for current in (
        row,
        c.LinearConstraint(
            lambda p, z: (None,) * 6 + ([0.0, 4.0],), margin_policy="speed_cap"
        ),
    ):
        result = cp.retime(LINE, [current], **args)
        report = result.diagnostics.internode
        assert report == cp.verify_between_nodes(
            LINE, result.trajectory, [current], method=method
        )
        assert report.worst_sampled_margin == pytest.approx(1.75)
        assert (
            cp.verify_between_nodes(
                LINE, result.trajectory, [cap([0, 2.25])], method=method
            ).worst_sampled_margin
            == 0
        )
        if current is not row:
            assert report.verdict == "sampled"
    if method == "enclose":
        current.continuous_bounds = lambda p, a, b: (None,) * 6 + (
            ([0.0, 4.0], [0.0, 4.0]),
        )
        assert (
            cp.retime(LINE, [current], **args).diagnostics.internode.verdict == "proven"
        )
    with pytest.raises(ValueError):
        cp.retime(LINE, [cap([[0.0, 4.0]] * 2)], **args)

    def dip(p, z):
        return (None,) * 6 + (
            np.stack((np.zeros_like(z), np.where(abs(z - 0.25) < 0.01, 1.0, 4.0)), -1),
        )

    hidden = c.LinearConstraint(dip, margin_policy="speed_cap")
    report = cp.retime(LINE, [hidden], **args).diagnostics.internode
    assert (
        report.verdict == "violated"
        and report.worst_sampled_margin == pytest.approx(-1.25)
    )


@pytest.mark.parametrize("mu", [0, 0.01])
def test_mixed_keep_split_and_torque(mu):
    args = dict(gridpoints=[0, 0.5, 1], safety_margin=0.25, v_end="free", mu=mu)
    fields = ([1.0], [0.1], [0.25], [[1.0], [-1.0]], [10.0, 10.0], [-6.0, 6.0])
    mixed = c.LinearConstraint(*fields, [0.0, 4.0], 1, margin_policy="keep")
    kept = c.LinearConstraint(*fields, None, 1, margin_policy="keep")
    ref = cp.retime(LINE, [mixed], **{**args, "safety_margin": 0.0})
    result = cp.retime(LINE, [mixed], **args)
    split = cp.retime(LINE, [kept, cap([0.0, 4.0])], **args)
    np.testing.assert_allclose(result.profile.x, ref.profile.x)
    assert result.profile.x[-1] > 3.5 and split.profile.x[-1] <= 2.25
    assert mixed.discretization_type == 1

    def inverse(q, v, a):
        return a + 0.5

    with pytest.raises(MarginError):
        c.JointTorqueConstraint(inverse, [2.0], margin_policy="speed_cap")
    torque = c.JointTorqueConstraint(inverse, [2.0], 0.25, 1, margin_policy="keep")
    result = cp.retime(LINE, [torque], **args)
    ref = cp.retime(LINE, [torque], **{**args, "safety_margin": 0.0})
    np.testing.assert_allclose(result.profile.x, ref.profile.x)
    if not mu:
        np.testing.assert_allclose(result.profile.u, 1.25)
    torque.margin_policy = "speed_cap"
    with pytest.raises(MarginError):
        cp.retime(LINE, [torque], **args)


DEVICE = "cuda" if os.environ.get("CP_JERK_BACKEND", "").endswith("-cuda") else "cpu"
GRID = (0.0, 0.5, 1.0)


def tensor_solve(path, bounds, margin=0.25, policy="speed_cap", end=0.5):
    return cp.retime(
        path,
        [cap(bounds, policy)],
        gridpoints=GRID,
        v_start=0.5,
        v_end=end,
        mu=0.01,
        backend=DEVICE,
        safety_margin=margin,
    )


def manual_time(upper, end=0.5):
    return cp.retime(
        LINE,
        [cap([0.0, upper], "reject")],
        gridpoints=GRID,
        v_start=np.float64(0.5),
        v_end=end,
        mu=0.01,
    ).profile.T


def check_tensor_caps(array, xp):
    small = np.nextafter(0.0, 1.0)
    lo, hi = array([0.0, -1.0, 0.0, small]), array([small, -small, 0.0, 0.0])
    _, _, valid = _x_band(lo, hi, 0.5, "speed_cap", xp=xp)
    assert valid.tolist() == [False, False, True, False]
    path = DynamicNurbsPath(array([0.0, 0.0, 1.0, 1.0]), 1, array([[0.0], [1.0]]))
    for margin, policy, upper in (
        (0.0, "speed_cap", 4.0),
        (0.25, "keep", 4.0),
        (0.03, "speed_cap", 3.7636),
    ):
        for end in (0.5, "free", (0.25, 1.8)):
            result = tensor_solve(path, array([[0.0, 4.0]] * 3), margin, policy, end)
            assert result.diagnostics.converged
            assert float(result.profile.T) == pytest.approx(
                manual_time(upper, end), abs=1e-9
            )
    for bad in ([0.0, np.nan], [0.0, np.inf], [3.0, 4.0], [4.0, 3.0]):
        assert not tensor_solve(path, array(bad)).diagnostics.converged
    with pytest.raises(MarginError):
        tensor_solve(LINE, array([0.0, 4.0]))
    with pytest.raises(MarginError):
        tensor_solve(path, [0.0, 4.0])
    with pytest.raises(ValueError, match="FP64"):
        tensor_solve(path, xp.asarray([0.0, 4.0], dtype=xp.float32))
    with pytest.raises(MarginError):
        cp.retime(
            path,
            [cap(array([0.0, 4.0]))],
            gridpoints=array(GRID),
            mu=0.01,
            backend=DEVICE,
        )
    return path


def time_derivative(h=1e-5):
    return (manual_time((4.0 + h) * 0.5625) - manual_time((4.0 - h) * 0.5625)) / (2 * h)


if find_spec("torch"):

    def test_torch_caps():
        import torch

        def array(v):
            return torch.tensor(v, device=DEVICE, dtype=torch.float64)

        path = check_tensor_caps(array, torch)
        bounds = array([0.0, 4.0]).requires_grad_()
        time = tensor_solve(path, bounds).profile.T
        (grad,) = torch.autograd.grad(time, bounds)
        assert grad[1].item() == pytest.approx(time_derivative(), abs=1e-7)
        if DEVICE == "cuda":
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                bounds = bounds.detach()
                tensor_solve(path, bounds)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    captured = tensor_solve(path, bounds)
                for high in (3.0, 5.0):
                    bounds[1].fill_(high)
                    graph.replay()
                    assert captured.diagnostics.converged
                    assert captured.profile.T.item() == pytest.approx(
                        manual_time(high * 0.5625), abs=1e-9
                    )


if find_spec("jax"):

    def test_jax_caps():
        import jax
        import jax.numpy as jnp

        jax.config.update("jax_enable_x64", True)
        path = check_tensor_caps(lambda v: jnp.asarray(v, jnp.float64), jnp)

        @jax.jit
        def solve(bounds):
            result = tensor_solve(path, bounds)
            return result.profile.T, result.diagnostics.converged

        for high in (3.0, 5.0):
            time, ok = solve(jnp.array([0.0, high]))
            assert ok and float(time) == pytest.approx(
                manual_time(high * 0.5625), abs=1e-9
            )
        assert not solve(jnp.array([0.0, np.nan]))[1]
        grad = jax.grad(lambda x: solve(x)[0])(jnp.array([0.0, 4.0]))
        assert float(grad[1]) == pytest.approx(time_derivative(), abs=1e-7)


@pytest.mark.parametrize("method", ["sample", "enclose"])
def test_cap_keeps_final_control_check(method):
    path = ta.PolynomialPath([0, 0, 1])
    constraints = [c.JointAccelerationConstraint([2], 0), cap([0, 4])]
    result = cp.retime(
        path,
        constraints,
        gridpoints=[0, 1],
        v_end=(0, 1),
        safety_margin=0.25,
        certify=method,
    )
    report = result.diagnostics.internode
    assert report == cp.verify_between_nodes(
        path, result.trajectory, constraints, method=method
    )
    assert (
        report.verdict == "violated"
        and report.worst_sampled_margin == pytest.approx(-1)
    )


def test_varying_dof_isolation():
    varying = c.JointVelocityConstraintVarying(lambda s: [3.0] * dof)
    for dof in (1, 2, 1):
        path = ta.PolynomialPath([[0, 1]] * dof)
        result = cp.retime(
            path,
            [varying, cap([0.0, 4.0])],
            gridpoints=GRID,
            safety_margin=0.25,
            v_end="free",
        )
        assert result.profile.x[-1] == pytest.approx(2.25)
        assert varying.dof is None
