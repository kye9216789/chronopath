from fractions import Fraction
from functools import lru_cache
from math import factorial

import numpy as np
import pytest

import chronopath as cp
from chronopath.toppra import constraint as c

BACKENDS = ["cpu", "cuda64", "cuda"] if cp.has_cuda() else ["cpu"]
PAIR = np.array([0.0, 1.0]), np.ones(2)


@lru_cache(None)
def trig_box(s):
    theta = Fraction(s) - Fraction(1, 8)
    error = abs(theta) ** 25 / factorial(25)

    def series(start):
        center = sum(
            (-1) ** (k // 2) * theta**k / factorial(k) for k in range(start, 25, 2)
        )
        return [
            np.nextafter(float(center - error), -np.inf),
            np.nextafter(float(center + error), np.inf),
        ]

    return np.array([series(1), series(0)])


def body_bounds(a, b):
    endpoints = np.stack([trig_box(a), trig_box(b)])
    si, co = np.stack((endpoints[:, :, 0].min(0), endpoints[:, :, 1].max(0)), axis=1)
    if a <= 0.125 <= b:
        co[1] = max(1.0, co[1])
    d = np.zeros((6, 2))
    d[0], d[1], d[2], d[5] = co, -si[::-1], 0.25, 1.0
    bend = np.zeros_like(d)
    bend[0], bend[1] = d[1], -co[::-1]
    return d, bend


class Body:
    path_interval = (0.0, 1.0)
    dof = 6

    def __call__(self, s, order):
        theta = s - 0.125
        boxes = np.stack([trig_box(k) for k in s.flat]).reshape(s.shape + (2, 2))
        si, co = np.moveaxis(
            np.clip(
                np.stack([np.sin(theta), np.cos(theta)], -1),
                boxes[..., 0],
                boxes[..., 1],
            ),
            -1,
            0,
        )
        zero = np.zeros_like(s)
        return np.stack(
            (
                (si, co, s / 4, zero, zero, s),
                (co, -si, zero + 0.25, zero, zero, zero + 1.0),
                (-si, -co, zero, zero, zero, zero),
            )[order],
            -1,
        )

    @staticmethod
    def pose(s):
        theta = s - 0.125
        co, si = np.cos(theta), np.sin(theta)
        return np.array(
            [
                [co, -si, 0.0, s],
                [si, co, 0.0, 0.0],
                [0.0, 0.0, 1.0, s / 4],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )


def body():
    return cp.EnclosedPath(
        Body(),
        breaks=PAIR[0],
        joins=(),
        bounds=body_bounds,
        frame="body",
        pose=Body.pose,
    )


def limits(tight=None):
    v = np.array([1.0 + 1e-12] * 3 + [2.0] * 3)
    a = v.copy()
    if tight == "velocity":
        v[0] = 0.999
    if tight == "acceleration":
        a[1] = 0.999
    return [c.JointVelocityConstraint(v), c.JointAccelerationConstraint(a)]


@pytest.mark.parametrize("backend", BACKENDS)
def test_retime_body(backend):
    path = body()
    result = cp.retime(
        path,
        limits(),
        gridpoints=PAIR[0],
        v_start=1.0,
        v_end=1.0,
        certify="enclose",
        backend=backend,
    )
    assert result.status == "Ok"
    assert result.diagnostics.safety_margin == 0.0
    assert result.diagnostics.internode.verdict == "proven"
    assert result.profile.T == 1.0
    np.testing.assert_array_equal(result.profile.x, PAIR[1])
    assert (
        cp.verify_between_nodes(path, result.profile, limits(), depth=0).verdict
        == "proven"
    )
    with pytest.raises(ValueError, match="float64"):
        cp.verify_between_nodes(
            path, (PAIR[0], result.profile.x.astype(np.float32)), limits()
        )


@pytest.mark.parametrize("tight", ["velocity", "acceleration"])
def test_hidden_extremum(tight):
    path = body()
    rows = limits(tight)
    coarse = cp.verify_between_nodes(path, PAIR, rows, samples=1)
    assert coarse.worst_sampled_margin > 0 and coarse.verdict == "sampled"
    fine = cp.verify_between_nodes(path, PAIR, rows, samples=7)
    assert fine.verdict == "violated" and fine.witness == 0.125
    assert fine.worst_sampled_margin == pytest.approx(-0.001)


@pytest.mark.parametrize("d,frame", [(3, "spatial"), (6, "body")])
def test_constant_screw(d, frame):
    xi = np.array([0.25, 0.0, 0.5, 0.0, 0.0, 1.0])[-d:]

    def pose(s):
        co, si = np.cos(s), np.sin(s)
        g = np.array(
            [
                [co, -si, 0.0, 0.25 * si],
                [si, co, 0.0, 0.25 * (1.0 - co)],
                [0.0, 0.0, 1.0, 0.5 * s],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        return g[:3, :3] if d == 3 else g

    class Screw:
        dof = d
        path_interval = (0.0, 1.0)

        def __call__(self, s, order):
            return (s, np.ones_like(s), np.zeros_like(s))[order][..., None] * xi

    path = cp.EnclosedPath(
        Screw(),
        breaks=PAIR[0],
        joins=(),
        bounds=lambda a, b: (np.stack([xi, xi], 1), np.zeros((d, 2))),
        frame=frame,
        pose=pose,
    )
    assert (
        cp.verify_between_nodes(
            path,
            (PAIR[0], np.array([1.0, 2.0])),
            [c.JointAccelerationConstraint(np.ones(d))],
        ).verdict
        == "proven"
    )
    with pytest.raises(ValueError, match="torque"):
        cp.verify_between_nodes(
            path, PAIR, [c.JointTorqueConstraint(lambda *args: xi, np.ones(d))]
        )


def test_frame_contract():
    for kwargs in (
        dict(frame="world"),
        dict(frame="body"),
        dict(frame="spatial", pose=lambda s: np.eye(3)),
        dict(frame="body", pose=lambda s: np.diag([-1.0, 1.0, 1.0, 1.0])),
        dict(frame="body", pose=lambda s: np.diag([1.0, 1.0, 1.0, 0.0])),
        dict(pose=Body.pose),
    ):
        with pytest.raises(ValueError):
            cp.EnclosedPath(
                Body(), breaks=PAIR[0], joins=(), bounds=body_bounds, **kwargs
            )


@pytest.mark.parametrize("frame", [np.array("body", dtype="U7"), np.str_("body")])
def test_plain_frame(frame):
    with pytest.raises(ValueError, match="frame"):
        cp.EnclosedPath(
            Body(),
            breaks=PAIR[0],
            joins=(),
            bounds=body_bounds,
            frame=frame,
            pose=Body.pose,
        )


@pytest.mark.parametrize("certify", [None, "sample", "enclose"])
@pytest.mark.parametrize("wrapped", [False, True])
def test_retime_rejects_lie_torque_before_dynamics(certify, wrapped):
    def inv_dyn(q, v, a):
        pytest.fail("inv_dyn called on Lie coordinates")

    row = c.JointTorqueConstraint(inv_dyn, np.ones(6))
    if wrapped:
        row = c.RobustLinearConstraint(row, np.zeros(3))
    with pytest.raises(ValueError, match="joint torque"):
        cp.retime(body(), limits() + [row], gridpoints=PAIR[0], certify=certify)
