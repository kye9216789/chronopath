from dataclasses import replace

import numpy as np
import pytest

import chronopath as cp
from chronopath.dynamics import (
    rnea,
    torque_coefficients,
    torque_problem,
    torque_rows,
    verify_torques,
)
from chronopath.nurbs import DynamicNurbsPath
from chronopath.robot import Joint, Link, RobotModel, example_urdf
from chronopath.trajectory import evaluate


def robot(name):
    return RobotModel.from_urdf_string(example_urdf(name))


def test_planar_closed_form():
    q, v, h = np.random.default_rng(65).normal(size=(3, 2, 100))
    coupling = 1.2 * 0.8 * 0.3
    d = 0.036 + 1.2 * 0.3**2
    a = 0.11 + 2 * 0.4**2 + 1.2 * 0.8**2 + d
    c, s = coupling * np.cos(q[1]), coupling * np.sin(q[1])
    g2 = 9.81 * 1.2 * 0.3 * np.cos(q.sum(0))
    g1 = 9.81 * (2 * 0.4 + 1.2 * 0.8) * np.cos(q[0]) + g2
    first = (a + 2 * c) * h[0] + (d + c) * h[1] - s * v[1] * (2 * v[0] + v[1]) + g1
    second = (d + c) * h[0] + d * h[1] + s * v[0] ** 2 + g2
    np.testing.assert_allclose(
        rnea(robot("planar2"), q.T, v.T, h.T),
        np.stack((first, second), 1),
        atol=3e-14,
        rtol=0,
    )


@pytest.mark.parametrize("name", ["planar2", "spatial3", "serial7", "branched"])
def test_affine_and_mass(name):
    r = robot(name)
    rng = np.random.default_rng(1)
    q, v, h = rng.uniform(-1, 1, (3, 128, r.dof))
    u, x = rng.uniform(-2, 2, (128, 1)), rng.uniform(0, 2, (128, 1))
    x[0] = 0
    a, b, c = torque_coefficients(r, q, v, h)
    np.testing.assert_allclose(
        a * u + b * x + c, rnea(r, q, v * np.sqrt(x), v * u + h * x), rtol=0, atol=9e-14
    )
    mass = rnea(
        r,
        np.tile(q[0], (r.dof, 1)),
        np.zeros((r.dof, r.dof)),
        np.eye(r.dof),
        gravity=[0] * 3,
    )
    np.testing.assert_allclose(mass, mass.T, atol=1e-14, rtol=0)
    assert np.linalg.eigvalsh(mass).min() > 0
    if name == "branched":
        assert r.joint_names == ("j0", "j2", "j3", "j4")
        assert not mass[1, 2:].any()


MJCF = """<mujoco><option gravity="0 -10 0"/><worldbody><body name="b">
<joint name="hinge" pos="1 0 0"/><inertial mass="2" pos="2 0 0"
quat="0.7071067811865476 0.7071067811865476 0 0" diaginertia="2 3 4"/>
</body></worldbody></mujoco>"""


def test_offset_pivot_and_inertial_frame(tmp_path):
    path = tmp_path / "model.xml"
    path.write_text(MJCF)
    r = RobotModel.from_mjcf(path)
    np.testing.assert_allclose(rnea(r, [0], [3], [2]), [30], rtol=0, atol=1e-14)
    np.testing.assert_allclose(rnea(r, [np.pi / 2], [3], [2]), [10], rtol=0, atol=1e-14)
    path.write_text(example_urdf("branched"))
    assert RobotModel.from_urdf(path).joint_names == robot("branched").joint_names


@pytest.mark.parametrize(
    "before,after",
    [
        ("<worldbody>", "<tendon/><worldbody>"),
        ("<worldbody>", "<equality/><worldbody>"),
        ("<joint", "<freejoint/><joint"),
        ("<joint", '<joint type="ball"'),
        ("<joint", '<joint type="free"'),
        ("<joint", '<joint damping="1"'),
        ("<joint", '<joint axis="0 0 0"'),
        ("<joint", "<joint/><joint"),
        ('mass="2"', 'mass="nan"'),
        ('mass="2"', 'mass="-1"'),
        ('pos="2 0 0"', ""),
        ('diaginertia="2 3 4"', ""),
        ("2 3 4", "1 1 3"),
        ("2 3 4", "-1 2 2"),
        ("0.7071067811865476", "0.2"),
        ("0 -10 0", "0 inf 0"),
    ],
)
def test_invalid_mjcf(before, after):
    with pytest.raises(ValueError):
        RobotModel.from_mjcf_string(MJCF.replace(before, after))


@pytest.mark.parametrize(
    "before,after",
    [
        *[
            ("revolute", kind)
            for kind in ("floating", "planar", "continuous", "spherical")
        ],
        ("<robot ", '<robot units="mm" '),
        ("</joint>", "<mimic joint='j0'/></joint>"),
        ('link="base"', 'link="l1"'),
        ('link="base"', 'link="absent"'),
        ('link="l1"', 'link="l0"'),
        ('name="l1"', 'name="l0"'),
        ('xyz="0 -1 0"', 'xyz="0 -2 0"'),
        ('rpy="0 0 0"', 'rpy="inf 0 0"'),
        ('ixy="0"', ""),
        ('ixy="0"', 'ixy="nan"'),
        ('<mass value="2" />', ""),
        ("</joint>", "<dynamics damping='1'/></joint>"),
    ],
)
def test_invalid_urdf(before, after):
    xml = example_urdf("planar2")
    assert before in xml
    with pytest.raises(ValueError):
        RobotModel.from_urdf_string(xml.replace(before, after, 1))


def test_invalid_frames_and_states():
    with pytest.raises(ValueError):
        Joint("j", "a", "b", "fixed", rotation=-np.eye(3))
    with pytest.raises(ValueError):
        Link("left", 1, [0] * 3, np.triu(np.ones((3, 3))))
    for q in [[0], [0, np.inf], [[0, 0]]]:
        with pytest.raises(ValueError):
            rnea(robot("planar2"), q, [0, 0], [0, 0])


def test_dry_friction_and_replay():
    r = robot("planar2")
    v = np.array([[1.0, -1.0], [0.0, 0.0], [-1.0, 1.0]])
    q = np.zeros_like(v)
    lo, hi = np.array([[-5, -10], [-6, -12], [-7, -14]]), [9, 12]
    rows = torque_rows(r, q, v, q, lo, hi, coulomb=[1, 2], gravity=[0] * 3)
    np.testing.assert_array_equal(
        rows[..., 2:],
        [[[-6, 8], [-8, 14]], [[-5, 8], [-10, 10]], [[-6, 10], [-16, 10]]],
    )
    zero = torque_rows(r, q, v, q, lo, hi, coulomb=2, reversal="zero", gravity=[0] * 3)
    np.testing.assert_array_equal(zero[1, :, 2], lo[1])
    for kw in (
        dict(coulomb=1, reversal="error"),
        dict(viscous=1),
        dict(coulomb=-1),
        dict(coulomb=100),
        dict(reversal="bad"),
    ):
        with pytest.raises(ValueError):
            torque_rows(r, q, v, q, lo, hi, **kw)
    result = verify_torques(r, q, v, q, -1, [2, 3], gravity=[0] * 3, coulomb=[1, 2])
    assert not result.feasible
    np.testing.assert_allclose(result.peak_ratios, [1, 2])


@pytest.mark.parametrize(
    "cuda",
    [
        False,
        pytest.param(
            True, marks=pytest.mark.skipif(not cp.has_cuda(), reason="CUDA unavailable")
        ),
    ],
)
@pytest.mark.parametrize("name", ["planar2", "serial7", "branched"])
def test_dense_time_replay(name, cuda):
    r = robot(name)
    s = np.linspace(0, 1, 65)
    controls = np.outer([0.0, 0.17, 0.43, 0.6], np.linspace(0.7, 1.2, r.dof))
    path = DynamicNurbsPath(
        np.repeat([0.0, 1.0], 4), 3, controls, np.array([1.0, 1.1, 0.9, 1.0])
    )
    rows = torque_rows(r, *path.jets(s, 2), -30, 30)
    spec, p = torque_problem(s, rows, mu=1.0e-4)
    y = spec.solve(p).require()
    if cuda:
        gpu = replace(spec, backend="cuda").solve(p).require()
        assert np.max(abs(gpu - y)) < 1e-11
        y = gpu
    assert y.dtype == np.float64 and y[-1] > 0
    traj = evaluate(path, s, y, np.linspace(0, y[-1], 4097))
    assert traj.valid.all()
    result = verify_torques(r, *traj[:3], -30, 30)
    assert result.feasible and result.peak_ratios.max() < 1


def test_varying_one_sided_limits():
    r = robot("planar2")
    s = np.linspace(0, 1, 9)
    q = np.outer(s, [0.4, 0.7])
    v = np.broadcast_to([0.4, 0.7], q.shape)
    lo = np.column_stack((-30 + s, np.full_like(s, -np.inf)))
    rows = torque_rows(r, q, v, np.zeros_like(q), lo, [np.inf, 5])
    assert np.isneginf(rows[:, 1, 2]).all() and np.isposinf(rows[:, 0, 3]).all()
    spec, p = torque_problem(s, rows)
    assert np.isfinite(p).all()
    y = spec.solve(p).require()
    for side in (0, 1):
        a, b, left, h = rows[side : side + 8].transpose(2, 0, 1)
        torque = a * y[9:-1, None] + b * y[side : side + 8, None]
        assert ((torque >= left) & (torque <= h)).all()
    with pytest.raises(ValueError):
        torque_rows(r, q, v, q, np.nan, 5)


def test_spatial_gravity_from_potential():
    r = robot("spatial3")
    q = np.array([0.35, -0.41, 0.16])

    def potential(q):
        position, orientation = np.zeros(3), np.eye(3)
        energy = 0
        for theta, joint, link in zip(q, r.joints, r.links[1:]):
            position = position + orientation @ joint.translation
            x, y, z = joint.axis
            skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
            turn = (
                np.cos(theta) * np.eye(3)
                + (1 - np.cos(theta)) * np.outer(joint.axis, joint.axis)
                + np.sin(theta) * skew
            )
            orientation = orientation @ joint.rotation @ turn
            energy -= link.mass * r.gravity @ (position + orientation @ link.com)
        return energy

    gradient = [
        potential(q + 1e-20j * direction).imag / 1e-20 for direction in np.eye(3)
    ]
    np.testing.assert_allclose(
        rnea(r, q, [0] * 3, [0] * 3), gradient, rtol=0, atol=4e-15
    )


def test_replay_minimum_effort():
    r = robot("planar2")
    q = np.zeros((1, 2))
    v = np.array([[1.0, -1.0]])
    result = verify_torques(
        r, q, v, q, [1, -np.inf], [np.inf, -3], gravity=[0] * 3, coulomb=[2, 2]
    )
    np.testing.assert_allclose(result.peak_ratios, [0.5, 1.5])
    assert not result.feasible
