from dataclasses import replace
from itertools import combinations_with_replacement
import xml.etree.ElementTree as ET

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


def sample_path(dof):
    controls = np.outer([0.0, 0.17, 0.43, 0.6], np.linspace(0.7, 1.2, dof))
    return DynamicNurbsPath(
        np.repeat([0.0, 1.0], 4), 3, controls, np.array([1.0, 1.1, 0.9, 1.0])
    )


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
    rows = torque_rows(
        r, q, v, q, lo, hi, coulomb=[1, 2], gravity=[0] * 3, stops=[False] * 3
    )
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


cuda_cases = pytest.mark.parametrize(
    "cuda",
    [
        False,
        pytest.param(
            True, marks=pytest.mark.skipif(not cp.has_cuda(), reason="CUDA unavailable")
        ),
    ],
)


@cuda_cases
@pytest.mark.parametrize("name", ["planar2", "serial7", "branched"])
def test_dense_time_replay(name, cuda):
    r = robot(name)
    s = np.linspace(0, 1, 65)
    path = sample_path(r.dof)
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


@pytest.mark.parametrize(
    "mass,moments",
    [
        ("2", "1 1 0"),
        ("2", "0 0 0"),
        ("0", "0 0 0"),
        ("2", "-1e-15 1 1"),
        ("1e-15", "1 1 1"),
        ("2", "1e-15 1 1"),
        ("2", "1 1 1 1 0 0"),
    ],
)
def test_moving_mjcf_requires_positive_mass_and_principal_moments(mass, moments):
    tensor = "diaginertia" if len(moments.split()) == 3 else "fullinertia"
    xml = f"""<mujoco><worldbody><body name="arm"><joint name="j"/>
    <inertial mass="{mass}" pos="0 0 0" {tensor}="{moments}"/>
    </body></worldbody></mujoco>"""
    with pytest.raises(ValueError):
        RobotModel.from_mjcf_string(xml)


def test_welded_descendants_follow_moving_parent():
    xml = """<mujoco><worldbody>
    <body name="base"><inertial mass="0" pos="0 0 0" diaginertia="0 0 0"/>
    <body name="arm"><joint pos="1 0 0"/>
    <inertial mass="2" pos="2 0 0" diaginertia="1 1 1"/>
    <body name="tool"><inertial mass="1" pos="3 0 0" diaginertia="2e-15 2e-15 2e-15"/>
    </body></body></body></worldbody></mujoco>"""
    r = RobotModel.from_mjcf_string(xml)
    np.testing.assert_allclose(rnea(r, [0], [0], [1]), [7], atol=4e-15, rtol=0)
    with pytest.raises(ValueError, match="moving body tool"):
        RobotModel.from_mjcf_string(xml.replace("2e-15 2e-15 2e-15", "0 0 0"))
    with pytest.raises(ValueError):
        Link("bad", 1, [0] * 3, np.diag([-1.0e-15, 1, 1]))


@pytest.mark.parametrize("kind", ["revolute", "prismatic"])
@pytest.mark.parametrize(
    "field,value",
    [
        ("name", None),
        ("name", " "),
        ("limit", None),
        ("effort", None),
        ("velocity", None),
        ("effort", "-1"),
        ("velocity", "-1"),
        ("effort", "inf"),
        ("velocity", "nan"),
        ("lower", "4"),
    ],
)
def test_required_urdf_fields(kind, field, value):
    root = ET.fromstring(example_urdf("branched"))
    joint = root.find(f"joint[@type='{kind}']")
    limit = joint.find("limit")
    if field == "limit":
        joint.remove(limit)
    else:
        element = root if field == "name" else limit
        if value is None:
            del element.attrib[field]
        else:
            element.set(field, value)
    with pytest.raises(ValueError):
        RobotModel.from_urdf_string(ET.tostring(root))


@cuda_cases
@pytest.mark.parametrize("policy,fc", [("tighten", 5.0), ("zero", 8.0), ("error", 5.0)])
def test_rest_to_rest_friction(policy, fc, cuda):
    r = robot("planar2")
    path = sample_path(r.dof)
    s = np.linspace(0, 1, 65)
    kwargs = dict(coulomb=fc, reversal=policy)
    rows = torque_rows(r, *path.jets(s, 2), -30, 30, **kwargs)
    spec, p = torque_problem(s, rows, mu=1.0e-4, backend="cuda" if cuda else "cpu")
    y = spec.solve(p).require()
    times = np.linspace(0, y[-1], 4097)
    traj = evaluate(path, s, y, times)
    assert traj.valid.all()
    tangent = path(cp.clock.evaluate(s, y, times).s, 1)
    motion = verify_torques(r, *traj[:3], -30, 30, direction=tangent, **kwargs)
    assert motion.feasible and motion.peak_ratios.max() < 1
    if policy != "error":
        static = verify_torques(r, *traj[:3], -30, 30, **kwargs)
        assert static.feasible and static.peak_ratios.max() < 1


def test_slide_at_rest_requires_distinct_motion_and_static_checks():
    r = RobotModel.from_mjcf_string("""<mujoco><option gravity="0 0 0"/>
    <worldbody><body name="b"><joint type="slide"/>
    <inertial mass="1" pos="0 0 0" diaginertia="1 1 1"/>
    </body></worldbody></mujoco>""")
    s = np.linspace(0, 1, 17)
    path = DynamicNurbsPath(np.repeat([0.0, 1.0], 2), 1, np.array([[0.0], [1.0]]))
    jets = path.jets(s, 2)
    kwargs = dict(tau_min=-0.5, tau_max=2.0, coulomb=1.0)
    static_rows = torque_rows(r, *jets, **kwargs)
    np.testing.assert_array_equal(static_rows[-1, 0], [1, 0, 0.5, 1])
    spec, p = torque_problem(s, static_rows)
    assert spec.solve(p).status == ("Phase(Infeasible)",)
    motion_rows = torque_rows(r, *jets, stops=np.zeros_like(s, dtype=bool), **kwargs)
    spec, p = torque_problem(s, motion_rows)
    y = spec.solve(p).require()
    traj = evaluate(path, s, y, np.linspace(0, y[-1], 4097))
    assert traj.valid.all()
    motion = verify_torques(r, *traj[:3], direction=np.ones_like(traj.q), **kwargs)
    assert motion.feasible and motion.peak_ratios.max() < 1
    assert not verify_torques(r, *traj[:3], **kwargs).feasible
    kwargs["tau_min"] = -2.0
    spec, p = torque_problem(s, torque_rows(r, *jets, **kwargs))
    y = spec.solve(p).require()
    traj = evaluate(path, s, y, np.linspace(0, y[-1], 4097))
    assert traj.valid.all()
    static = verify_torques(r, *traj[:3], **kwargs)
    assert static.feasible and static.peak_ratios.max() < 1


def test_extra_stop_and_direction_validation():
    r = robot("planar2")
    s = np.linspace(0, 1, 5)
    jets = sample_path(r.dof).jets(s, 2)
    stops = [True, False, True, False, True]
    rows = torque_rows(r, *jets, -30, 30, coulomb=2, stops=stops)
    np.testing.assert_allclose(
        rows[..., 3] - rows[..., 2], np.tile([56, 60, 56, 60, 56], (2, 1)).T
    )
    spec, p = torque_problem(s, rows, stops=stops)
    assert spec.solve(p).require()[2] == 0
    for invalid in ([0] * 5, [True, False]):
        with pytest.raises(ValueError):
            torque_rows(r, *jets, -30, 30, stops=invalid)
    for invalid in ([True] * 5, [False] * 5):
        with pytest.raises(ValueError):
            torque_problem(s, rows, stops=invalid)
    for invalid in (np.nan * jets[1], -jets[1], jets[1][:-1]):
        with pytest.raises(ValueError):
            verify_torques(r, *jets, -30, 30, direction=invalid)


@pytest.mark.parametrize(
    "lo,hi", [(5, np.inf), (-np.inf, -5), (0.5, np.inf), (-np.inf, -0.5)]
)
def test_unreachable_one_sided_rows(lo, hi):
    rows = np.tile([[1.0, 0, -10, 10], [0, 0, lo, hi]], (5, 1, 1))
    with pytest.raises(ValueError, match="infeasible torque rows"):
        torque_problem(np.linspace(0, 1, 5), rows)


def test_one_sided_overflow():
    rows = np.tile([[1.0, 0, -10, 10], [0, 1.0e308, -1, np.inf]], (5, 1, 1))
    with pytest.raises(ValueError, match="one-sided bound exceeds FP64 range"):
        torque_problem(np.linspace(0, 1, 5), rows)


def full_inertia_model(axis, moments):
    return RobotModel.from_mjcf_string(f"""<mujoco><worldbody><body name="arm">
    <joint name="j" axis="{axis}"/>
    <inertial mass="2" pos="0 0 0" fullinertia="{moments}"/>
    </body></worldbody></mujoco>""")


@pytest.mark.parametrize(
    "axis,moments",
    [
        (
            "0.457495710997814 0.457495710997814 0.7624928516630234",
            "34 34 18 -9 -15 -15",
        ),
        (
            "0.0827605888602368 0.6620847108818944 0.7448452997421311",
            "144.99999999999997 82 65 -8 -9 -72",
        ),
    ],
)
def test_nonpositive_full_inertia(axis, moments):
    with pytest.raises(ValueError, match="principal moments"):
        full_inertia_model(axis, moments)


def test_rank_two_inertia_sweep():
    for triple in combinations_with_replacement(range(1, 10), 3):
        v = np.array(triple)
        matrix = (v @ v) * np.eye(3, dtype=int) - np.outer(v, v)
        np.testing.assert_array_equal(matrix @ v, np.zeros(3, dtype=int))
        Link("stationary", 2, [0] * 3, matrix)
        axis = " ".join(map(str, v / np.linalg.norm(v)))
        entries = matrix[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
        with pytest.raises(ValueError, match="moving body"):
            full_inertia_model(axis, " ".join(map(str, entries)))


def test_indefinite_link_and_urdf_before_rotation():
    matrix = np.array([[144.99999999999997, -8, -9], [-8, 82, -72], [-9, -72, 65]])
    with pytest.raises(ValueError, match="principal moments"):
        Link("bad", 2, [0] * 3, matrix)
    root = ET.fromstring(example_urdf("spatial3"))
    tensor = root.find("link/inertial/inertia")
    tensor.attrib.update(
        ixx="144.99999999999997", iyy="82", izz="65", ixy="-8", ixz="-9", iyz="-72"
    )
    with pytest.raises(ValueError, match="local frame"):
        RobotModel.from_urdf_string(ET.tostring(root))


def test_full_inertia_at_threshold_and_triangle_boundary():
    with pytest.raises(ValueError, match="moving body"):
        full_inertia_model("1 0 0", "1e-15 1 1 0 0 0")
    above = np.nextafter(1e-15, np.inf)
    full_inertia_model("1 0 0", f"{above} 1 1 0 0 0")
    Link("planar", 1, [0] * 3, np.diag([1.0, 1.0, 2.0]))
    with pytest.raises(ValueError, match="principal moments"):
        Link("impossible", 1, [0] * 3, np.diag([1.0, 1.0, np.nextafter(2.0, np.inf)]))


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("nodes", [[0.0, 1e308, 1.5e308], [-1e308, 1e308, 1.1e308]])
def test_doubled_span_overflow(nodes):
    rows = np.tile([[1.0, 0, -10, 10], [0, 0, 0, np.inf]], (3, 1, 1))
    with pytest.raises(ValueError, match="finite doubled grid spans"):
        torque_problem(nodes, rows)


def planar_inertias(angle, moment):
    yield (
        RobotModel.from_urdf_string,
        f"""
    <robot name="plate"><link name="base"/><link name="body"><inertial>
    <origin rpy="{angle} 0 0"/><mass value="1"/>
    <inertia ixx="1" iyy="1" izz="{moment}" ixy="0" ixz="0" iyz="0"/>
    </inertial></link><joint name="axis" type="revolute">
    <parent link="base"/><child link="body"/><axis xyz="0 0 1"/>
    <limit effort="10" velocity="10"/></joint></robot>""",
    )
    yield (
        RobotModel.from_mjcf_string,
        f"""
    <mujoco><worldbody><body name="body"><joint name="axis"/>
    <inertial mass="1" pos="0 0 0" diaginertia="1 1 {moment}"
    quat="{np.cos(angle / 2)} {np.sin(angle / 2)} 0 0"/>
    </body></worldbody></mujoco>""",
    )


@pytest.mark.parametrize("moment", [2.0, np.nextafter(2.0, 0.0)])
def test_rotated_planar_inertia(moment):
    for angle in np.r_[np.pi / 2, np.linspace(-np.pi, np.pi, 100)]:
        for load, xml in planar_inertias(angle, moment):
            torque = rnea(load(xml), [0.3], [0.7], [2.0])
            expected = 2 * (np.sin(angle) ** 2 + moment * np.cos(angle) ** 2)
            np.testing.assert_allclose(torque, [expected], rtol=3e-15)


@pytest.mark.parametrize("moment", [-1.0, np.nextafter(2.0, np.inf)])
def test_nonphysical_planar_source(moment):
    with pytest.raises(ValueError):
        Link("body", 1, [0] * 3, np.diag([1, 1, moment]))
    for load, xml in planar_inertias(np.pi / 2, moment):
        with pytest.raises(ValueError):
            load(xml)
