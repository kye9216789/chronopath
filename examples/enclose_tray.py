"""A 1 kg horizontal slide carries a level tray with SE(3) pose (I, (q,0,0)).

Gravity is (0,0,-10) m/s². The proof covers unit-mass joint effort with
zero friction and the tray's Coulomb cone only. It says nothing about
tipping, compliance or other unmodeled contact physics.
"""

import numpy as np

import chronopath as cp
from chronopath.toppra.constraint import ConicConstraint, JointTorqueConstraint


class Slide:
    dof = 1
    path_interval = (0.0, 1.5)

    def __call__(self, s, order):
        return (s, np.ones_like(s), np.zeros_like(s))[order][..., None]


def slide_path():
    return cp.EnclosedPath(
        Slide(),
        frame="joint",
        breaks=Slide.path_interval,
        joins=(),
        bounds=lambda a, b: (np.ones((1, 2)), np.zeros((1, 2))),
    )


def fixed(*fields):
    return tuple((v, v) for v in fields) + (None, None)


class TrayCone(ConicConstraint):
    """For q=s the tangential load is (u,0) and normal load is 10."""

    def __init__(self, friction):
        self.friction = friction

    def continuous_params(self, path, s):
        zero = np.zeros((len(s), 1))
        projection = np.zeros((len(s), 1, 3, 2))
        projection[:, :, 0, 0] = path(s, 1)
        projection[:, :, 1, 0] = path(s, 2)
        return zero, zero, zero - 10.0 * self.friction, projection, None, None

    compute_constraint_params = continuous_params

    def bounds(self, path, a, b):
        zero = np.zeros(1)
        projection = np.zeros((1, 3, 2))
        projection[0, 0, 0] = 1.0
        return fixed(zero, zero, zero - 10.0 * self.friction, projection)


def constraints(bounded, effort=2.0, friction=0.5):
    torque = JointTorqueConstraint(lambda q, v, a: a, np.array([effort]))
    cone = TrayCone(friction)
    if bounded:
        torque.continuous_bounds = lambda path, a, b: fixed(
            np.ones(1),
            np.zeros(1),
            np.zeros(1),
            np.array([[1.0], [-1.0]]),
            np.full(2, effort),
        )
        cone.continuous_bounds = cone.bounds
    return torque, cone


def solve(path, rows, **options):
    return cp.retime(
        path,
        rows,
        gridpoints=np.array(path.path_interval),
        v_start=0.0,
        v_end=2.0,
        certify="enclose",
        **options,
    )


def main():
    from chronopath.validation import EnclosureError

    path = slide_path()
    missing = constraints(False)
    result = solve(path, missing)
    assert result.status == cp.RetimeStatus.Ok
    report = result.diagnostics.internode
    assert report.verdict == "sampled" and report.proven_count == 0
    names = {issue.constraint_type for issue in report.unproven_constraints}
    assert names == {"JointTorqueConstraint", "TrayCone"}
    print(report.verdict, sorted(names))
    try:
        solve(path, missing, strict_enclose=True)
    except EnclosureError as error:
        print(error)
    else:
        raise AssertionError("missing bounds must prevent proof")

    certified = solve(path, constraints(True), strict_enclose=True)
    assert certified.status == cp.RetimeStatus.Ok
    np.testing.assert_array_equal(result.profile.x, certified.profile.x)
    assert certified.diagnostics.internode.verdict == "proven"
    print("proven", certified.diagnostics.internode.proven_count)
    tighter = cp.verify_between_nodes(
        path, certified.trajectory, constraints(True, friction=0.0625)
    )
    assert tighter.verdict == "violated"
    print(tighter.verdict, tighter.stages[0].witness_row)


if __name__ == "__main__":
    main()
