"""Fixed-base SI trees. Joint coordinates follow parent-before-child traversal."""

from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

GRAVITY = (0.0, 0.0, -9.81)
MJ_MINVAL = 1e-15
ZERO = (0.0, 0.0, 0.0)


def _array(value, shape, name):
    a = np.array(value, dtype=np.float64)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"expected finite {name} with shape {shape}")
    a.setflags(write=False)
    return a


def _unit(value, size, name):
    a = _array(value, (size,), name)
    norm = np.linalg.norm(a)
    if abs(norm - 1) > 1e-12:
        raise ValueError(f"expected unit {name}")
    return _array(a / norm, a.shape, name)


def _name(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected nonempty name")
    return value


def _principal_minors(a, b, c, d, e, f):
    ab = a * b - d * d
    det = ab * c + 2 * d * e * f - a * f * f - b * e * e
    return a, ab, det, b, c, a * c - e * e, b * c - f * f


def _inertia_entries(matrix):
    return tuple(map(Fraction, matrix[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]))


def _physical_inertia(matrix):
    a, b, c, d, e, f = _inertia_entries(matrix)
    half_trace = (a + b + c) / 2
    second_moments = (half_trace - a, half_trace - b, half_trace - c, -d, -e, -f)
    return (
        min(_principal_minors(a, b, c, d, e, f)) >= 0
        and min(_principal_minors(*second_moments)) >= 0
    )


def _above_mj_minval(matrix):
    a, b, c, d, e, f = _inertia_entries(matrix)
    eps = Fraction(MJ_MINVAL)
    leading = _principal_minors(a - eps, b - eps, c - eps, d, e, f)[:3]
    return min(leading) > 0


@dataclass(frozen=True, eq=False)
class Link:
    """COM and inertia about the COM, both in link coordinates."""

    name: str
    mass: float
    com: np.ndarray
    inertia: np.ndarray

    def __post_init__(self):
        _name(self.name)
        mass = float(self.mass)
        if not np.isfinite(mass) or mass < 0:
            raise ValueError("expected finite nonnegative mass")
        matrix = _array(self.inertia, (3, 3), "inertia")
        if not np.array_equal(matrix, matrix.T):
            raise ValueError("expected symmetric inertia")
        if matrix.any() and (not mass or not _physical_inertia(matrix)):
            raise ValueError("nonphysical principal moments of inertia in local frame")
        object.__setattr__(self, "mass", mass)
        object.__setattr__(self, "com", _array(self.com, (3,), "COM"))
        object.__setattr__(self, "inertia", matrix)


@dataclass(frozen=True, eq=False)
class Joint:
    """Child pose in parent at zero, with axis and pivot in child coordinates."""

    name: str
    parent: str
    child: str
    kind: str
    translation: np.ndarray = ZERO
    rotation: np.ndarray = field(default_factory=lambda: np.eye(3))
    axis: np.ndarray = (1.0, 0.0, 0.0)
    pivot: np.ndarray = ZERO

    def __post_init__(self):
        for name in (self.name, self.parent, self.child):
            _name(name)
        if self.kind not in ("fixed", "revolute", "prismatic"):
            raise ValueError(f"unsupported joint type {self.kind}")
        R = _array(self.rotation, (3, 3), "rotation")
        if (
            np.max(abs(R)) > 1 + 1e-12
            or np.max(abs(R.T @ R - np.eye(3))) > 1e-12
            or np.linalg.det(R) < 0
        ):
            raise ValueError("expected proper rotation")
        object.__setattr__(self, "rotation", R)
        object.__setattr__(self, "axis", _unit(self.axis, 3, "joint axis"))
        for name in ("translation", "pivot"):
            object.__setattr__(self, name, _array(getattr(self, name), (3,), name))


@dataclass(frozen=True, eq=False)
class RobotModel:
    links: tuple[Link, ...]
    joints: tuple[Joint, ...]
    gravity: np.ndarray = GRAVITY

    def __post_init__(self):
        links, joints = tuple(self.links), tuple(self.joints)
        by_name = {link.name: link for link in links}
        children = {j.child for j in joints}
        roots = by_name.keys() - children
        if (
            len(by_name) != len(links)
            or len(roots) != 1
            or len(joints) != len(links) - 1
            or len(children) != len(joints)
            or len({j.name for j in joints}) != len(joints)
            or not children <= by_name.keys()
        ):
            raise ValueError("expected unique links and joints in one rooted tree")
        outgoing = {name: [] for name in by_name}
        for j in joints:
            if j.parent not in outgoing:
                raise ValueError(f"unknown parent {j.parent}")
            outgoing[j.parent].append(j)
        root = roots.pop()
        stack = outgoing[root][::-1]
        ordered = []
        while stack:
            joint = stack.pop()
            ordered.append(joint)
            stack.extend(reversed(outgoing[joint.child]))
        if len(ordered) != len(joints):
            raise ValueError("disconnected or cyclic tree")
        object.__setattr__(
            self, "links", (by_name[root], *(by_name[j.child] for j in ordered))
        )
        object.__setattr__(self, "joints", tuple(ordered))
        object.__setattr__(self, "gravity", _array(self.gravity, (3,), "gravity"))

    @property
    def joint_names(self):
        return tuple(j.name for j in self.joints if j.kind != "fixed")

    @property
    def dof(self):
        return len(self.joint_names)

    @classmethod
    def from_urdf(cls, path, *, gravity=GRAVITY):
        return cls.from_urdf_string(Path(path).read_bytes(), gravity=gravity)

    @classmethod
    def from_urdf_string(cls, xml, *, gravity=GRAVITY):
        root = _parse(xml, "robot", "name", "link joint material")
        _name(root.get("name"))
        joints = []
        for j in root.findall("joint"):
            _check(j, "name type", "parent child origin axis limit dynamics")
            for tag in ("parent", "child"):
                _check(_one(j, tag), "link")
            axis = _one(j, "axis", optional=True)
            if axis is not None:
                _check(axis, "xyz")
            dynamics = _one(j, "dynamics", optional=True)
            if dynamics is not None:
                _check(dynamics, "friction damping")
                if any(float(v) != 0 for v in dynamics.attrib.values()):
                    raise ValueError("nonzero URDF friction or damping")
            moving = j.get("type") in ("revolute", "prismatic")
            limit = _one(j, "limit", optional=not moving)
            if limit is not None:
                _check(limit, "lower upper velocity effort")
                _finite_attributes(limit)
                if moving:
                    for key in ("effort", "velocity"):
                        if float(_required(limit, key)) < 0:
                            raise ValueError(f"negative joint {key} limit")
                    if float(limit.get("lower", "-inf")) > float(
                        limit.get("upper", "inf")
                    ):
                        raise ValueError("reversed joint limits")
            joints.append(
                Joint(
                    j.get("name"),
                    j.find("parent").get("link"),
                    j.find("child").get("link"),
                    j.get("type"),
                    *_origin(j),
                    (1, 0, 0) if axis is None else _vec(axis, "xyz"),
                )
            )
        links = []
        children = {j.child for j in joints}
        for link in root.findall("link"):
            _check(link, "name", "inertial visual collision")
            name = link.get("name")
            if link.find("inertial") is None and name not in children:
                links.append(_base(name))
                continue
            inertial = _one(link, "inertial")
            _check(inertial, "", "origin mass inertia")
            mass = _one(inertial, "mass")
            _check(mass, "value")
            tensor = _one(inertial, "inertia")
            keys = "ixx iyy izz ixy ixz iyz"
            _check(tensor, keys)
            com, R = _origin(inertial)
            links.append(
                _inertial_link(
                    name,
                    _required(mass, "value"),
                    com,
                    [float(_required(tensor, k)) for k in keys.split()],
                    R,
                )
            )
        return cls(links, joints, gravity)

    @classmethod
    def from_mjcf(cls, path, *, gravity=None):
        return cls.from_mjcf_string(Path(path).read_bytes(), gravity=gravity)

    @classmethod
    def from_mjcf_string(cls, xml, *, gravity=None):
        root = _parse(xml, "mujoco", "model", "compiler option worldbody")
        compiler = _one(root, "compiler", optional=True)
        if compiler is not None:
            _check(compiler, "angle coordinate inertiafromgeom")
            if (
                compiler.get("angle", "degree") not in ("degree", "radian")
                or compiler.get("coordinate", "local") != "local"
                or compiler.get("inertiafromgeom", "auto") not in ("false", "auto")
            ):
                raise ValueError("expected local MJCF frames and explicit inertias")
        option = _one(root, "option", optional=True)
        if option is not None:
            _check(option, "gravity")
            g = _vec(option, "gravity", GRAVITY)
            if gravity is None:
                gravity = g
        world = _one(root, "worldbody")
        _check(world, "", "body")
        links, joints = [_base("world")], []

        def visit(body, parent, moving=False):
            _check(body, "name pos quat", "joint inertial body")
            name = _name(body.get("name"))
            j = _one(body, "joint", optional=True)
            moving = moving or j is not None
            inertial = _one(body, "inertial")
            _check(inertial, "mass pos quat diaginertia fullinertia")
            if "fullinertia" in inertial.attrib:
                if {"quat", "diaginertia"} & inertial.attrib.keys():
                    raise ValueError("fullinertia requires body axes")
                values = _vec(inertial, "fullinertia", size=6)
                moments = None
            else:
                moments = _vec(inertial, "diaginertia")
                values = [*moments, 0, 0, 0]
            link = _inertial_link(
                name,
                _required(inertial, "mass"),
                _vec(inertial, "pos"),
                values,
                _quat(inertial),
            )
            if moving and (
                link.mass <= MJ_MINVAL
                or (moments is not None and moments.min() <= MJ_MINVAL)
                or not _above_mj_minval(link.inertia)
            ):
                raise ValueError(
                    f"moving body {name} requires mass and principal moments above {MJ_MINVAL}"
                )
            links.append(link)
            pose = (_vec(body, "pos", ZERO), _quat(body))
            if j is None:
                joint = Joint(f"{name}_fixed", parent, name, "fixed", *pose)
            else:
                _check(j, "name type pos axis")
                kind = {"hinge": "revolute", "slide": "prismatic"}.get(
                    j.get("type", "hinge")
                )
                if kind is None:
                    raise ValueError("unsupported MJCF joint")
                joint = Joint(
                    j.get("name", name),
                    parent,
                    name,
                    kind,
                    *pose,
                    _vec(j, "axis", (0, 0, 1)),
                    _vec(j, "pos", ZERO),
                )
            joints.append(joint)
            for child in body.findall("body"):
                visit(child, name, moving)

        for body in world.findall("body"):
            visit(body, "world")
        return cls(links, joints, GRAVITY if gravity is None else gravity)


def _base(name):
    return Link(name, 0, ZERO, np.zeros((3, 3)))


def _parse(xml, tag, attrs, children):
    try:
        root = ET.fromstring(xml)
    except ET.ParseError as e:
        raise ValueError("invalid robot XML") from e
    if root.tag != tag:
        raise ValueError(f"expected {tag}")
    _check(root, attrs, children)
    return root


def _check(node, attrs, children=""):
    unknown = (node.attrib.keys() - set(attrs.split())) | (
        {c.tag for c in node} - set(children.split())
    )
    if unknown:
        raise ValueError(f"unsupported {node.tag} fields {sorted(unknown)}")


def _one(node, tag, optional=False):
    values = node.findall(tag)
    if not values and optional:
        return None
    if len(values) != 1:
        raise ValueError(f"expected one {tag} in {node.tag}")
    return values[0]


def _required(node, key):
    if key not in node.attrib:
        raise ValueError(f"missing {node.tag} {key}")
    return node.attrib[key]


def _finite_attributes(node):
    if not all(np.isfinite(float(v)) for v in node.attrib.values()):
        raise ValueError(f"nonfinite {node.tag}")


def _vec(node, key, default=None, size=3):
    if default is not None and key not in node.attrib:
        return default
    return _array(_required(node, key).split(), (size,), key)


def _origin(node):
    origin = _one(node, "origin", optional=True)
    if origin is None:
        return ZERO, np.eye(3)
    _check(origin, "xyz rpy")
    angles = _vec(origin, "rpy", ZERO)
    a, b, c = np.cos(angles)
    x, y, z = np.sin(angles)
    return _vec(origin, "xyz", ZERO), np.array(
        [
            [b * c, x * y * c - a * z, a * y * c + x * z],
            [b * z, x * y * z + a * c, a * y * z - x * c],
            [-y, x * b, a * b],
        ]
    )


def _quat(node):
    w, x, y, z = _unit(_vec(node, "quat", (1, 0, 0, 0), 4), 4, "quaternion")
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def _inertial_link(name, mass, com, values, R):
    a, b, c, d, e, f = values
    source = np.array([[a, d, e], [d, b, f], [e, f, c]])
    link = Link(name, mass, com, source)
    if not np.array_equal(R, np.eye(3)):
        matrix = R @ link.inertia @ R.T
        symmetric = np.triu(matrix) + np.triu(matrix, 1).T
        object.__setattr__(link, "inertia", _array(symmetric, (3, 3), "inertia"))
    return link


def example_urdf(model):
    """Deterministic SI fixtures for planar2, spatial3, serial7 and branched."""
    if model not in ("planar2", "spatial3", "serial7", "branched"):
        raise ValueError("unknown example robot")
    tree = ET.Element("robot", name=model)
    ET.SubElement(tree, "link", name="base")
    count = {"planar2": 2, "spatial3": 3, "serial7": 7, "branched": 5}[model]
    for i in range(count):
        parent = i - 1
        kind = "revolute"
        if model == "branched":
            parent = [-1, 0, 1, 0, 3][i]
            kind = ["revolute", "fixed", "prismatic", "prismatic", "revolute"][i]
        xyz = "0.19 -0.03 0.12" if i else "0 0 0.1"
        axis = ["0 0 1", "0 1 0", "0.6 0 0.8"][i % 3]
        rpy, irpy = "0.11 -0.17 0.23", "-0.2 0.1 0.3"
        mass, com = str(1.1 - 0.1 * i), "0.08 0.01 -0.02"
        moments = "0.012 0.016 0.019 0.001 -0.002 0.0008"
        if model == "planar2":
            xyz = "0.8 0 0" if i else "0 0 0"
            axis, rpy, irpy = "0 -1 0", "0 0 0", "0 0 0"
            mass, com = ("1.2", "0.3 0 0") if i else ("2", "0.4 0 0")
            moments = "0.01 0.036 0.036 0 0 0" if i else "0.01 0.11 0.11 0 0 0"
        link = ET.SubElement(tree, "link", name=f"l{i}")
        inertial = ET.SubElement(link, "inertial")
        ET.SubElement(inertial, "origin", xyz=com, rpy=irpy)
        ET.SubElement(inertial, "mass", value=mass)
        ET.SubElement(
            inertial,
            "inertia",
            dict(zip("ixx iyy izz ixy ixz iyz".split(), moments.split())),
        )
        joint = ET.SubElement(tree, "joint", name=f"j{i}", type=kind)
        ET.SubElement(joint, "origin", xyz=xyz, rpy=rpy)
        ET.SubElement(joint, "parent", link="base" if parent < 0 else f"l{parent}")
        ET.SubElement(joint, "child", link=f"l{i}")
        if kind != "fixed":
            ET.SubElement(joint, "axis", xyz=axis)
            ET.SubElement(
                joint, "limit", lower="-3", upper="3", velocity="10", effort="100"
            )
    return ET.tostring(tree, encoding="unicode")
