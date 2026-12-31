import pickle
import runpy
import subprocess
import sys
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest

import chronopath as cp
import chronopath.toppra as ta
from chronopath.retime import EnclosureError
from chronopath.toppra import constraint as c
from chronopath.validation import EnclosureError as ValidationError, StageReport


EXAMPLE = Path(__file__).resolve().parents[2] / "examples/enclose_tray.py"
tray = runpy.run_path(str(EXAMPLE))
solve = tray["solve"]
constraints = tray["constraints"]
path = tray["slide_path"]()
profile = np.array([0.0, 1.5]), np.ones(2)
velocity = c.JointVelocityConstraint([2.0])


def test_legacy_constructors():
    stage = StageReport(0, "violated", -1.0, 0.5, Fraction(1, 2), ("join",), "row")
    report = cp.InterNodeReport((stage,))
    assert stage.issues == ()
    assert report.witness == 0.5 and stage.exact_witness == Fraction(1, 2)
    assert report.violated_count == report.violated_stages == 1
    assert report.sampled_count == report.sampled_stages == 0
    assert report.proven_count == report.proven_stages == 0
    assert EnclosureError is ValidationError


@pytest.mark.parametrize("strict", [0, 1, "true", np.bool_(True), None])
def test_requires_bool(strict):
    with pytest.raises(TypeError, match="strict_enclose"):
        solve(path, constraints(True), strict_enclose=strict)
    with pytest.raises(TypeError, match="strict_enclose"):
        cp.verify_between_nodes(path, profile, [velocity], strict_enclose=strict)


def test_requires_enclose():
    for mode in [None, "sample"]:
        with pytest.raises(ValueError, match="certify"):
            cp.retime(path, [velocity], certify=mode, strict_enclose=True)
    with pytest.raises(ValueError, match="method"):
        cp.verify_between_nodes(
            path, profile, [velocity], method="sample", strict_enclose=True
        )
    report = cp.verify_between_nodes(path, profile, [velocity], method="sample")
    assert report.unproven_constraints[0].code == "unassessed"


def test_missing_contracts_and_violated_row():
    torque, cone = constraints(False)
    other = c.LinearConstraint(xbound=np.array([0.0, 0.75]))
    rows = [torque, velocity, cone, other]
    pair = np.array([0.0, 0.5, 1.5]), np.ones(3)
    report = cp.verify_between_nodes(path, pair, rows)
    assert report.violated_count == 2
    assert report.stages[0].reasons == ("missing continuous_bounds",)
    assert report.stages[0].witness_row.startswith("LinearConstraint[3] x")
    with pytest.raises(EnclosureError, match="violated") as caught:
        cp.verify_between_nodes(path, pair, iter(rows), strict_enclose=True)
    error = caught.value
    assert error.report == report and error.reports == (report,)
    assert error.result is None and error.failing_indices == ()
    assert error.unproven_constraints == report.unproven_constraints
    issues = {i.index: i for i in error.unproven_constraints}
    assert all(i.stages == (0, 1) for i in issues.values())
    assert issues[0].constraint_type == "JointTorqueConstraint"
    assert issues[2].constraint_type == "TrayCone"
    assert issues[0].code == issues[2].code == "missing_continuous_bounds"
    assert issues[1].code == "unassessed"
    assert issues[3].code == "violated" and issues[3].row == (1, 1)


def test_loose_torque_and_robust_wrapper():
    torque, cone = constraints(True)
    robust = c.RobustLinearConstraint(torque, np.full(3, 0.1))
    assert (
        cp.verify_between_nodes(
            path, profile, [robust], strict_enclose=True
        ).proven_count
        == 1
    )
    exact = torque.continuous_bounds
    torque.continuous_bounds = lambda *args: (
        (np.ones(1), np.full(1, 20.0)),
        *exact(*args)[1:],
    )
    with pytest.raises(EnclosureError, match="sampled.*unresolved") as caught:
        solve(path, [cone, torque], strict_enclose=True)
    error = caught.value
    assert error.result.status == cp.RetimeStatus.Ok
    assert error.result.diagnostics.internode is error.report
    assert error.report.sampled_count == 1
    assert {(i.index, i.code) for i in error.unproven_constraints} == {
        (1, "loose_bounds"),
        (0, "unassessed"),
    }
    del torque.continuous_bounds
    summary = cp.verify_between_nodes(path, profile, [robust]).unproven_constraints
    assert summary[0].constraint_type == "RobustLinearConstraint"
    assert summary[0].code == "missing_continuous_bounds"


def test_invalid_providers_propagate():
    torque, cone = constraints(True)
    cone.set_discretization_type(c.DiscretizationType.Interpolation)
    cone.continuous_params = None
    with pytest.raises(ValueError, match="continuous canonical"):
        cp.verify_between_nodes(path, profile, [cone], strict_enclose=True)
    torque.continuous_bounds = lambda *args: ()
    with pytest.raises(ValueError, match="wrong number"):
        solve(path, [torque], strict_enclose=True)
    bad = replace(path, bounds=lambda a, b: (np.zeros((1, 2)), np.zeros((1, 2))))
    with pytest.raises(ValueError, match="inconsistent"):
        cp.verify_between_nodes(bad, profile, [velocity], strict_enclose=True)


@pytest.mark.parametrize(
    "join, code", [(False, "violated"), (None, "path_join_unknown")]
)
def test_path_blockers(join, code):
    view = replace(path, breaks=(0.0, 0.5, 1.5), joins=((join, True),))
    with pytest.raises(EnclosureError) as caught:
        cp.verify_between_nodes(view, profile, [velocity], strict_enclose=True)
    issue = caught.value.unproven_constraints[0]
    assert (issue.index, issue.kind, issue.code) == (None, "path", code)
    assert caught.value.report.stages[0].exact_witness == (
        Fraction(1, 2) if join is False else None
    )


def test_clock_escape():
    curve = ta.ParametrizeConstAccel(path, np.array([0.0, 0.21]), np.array([1.0, 0.0]))
    with pytest.raises(EnclosureError) as caught:
        cp.verify_between_nodes(path, curve, [velocity], strict_enclose=True)
    issue = caught.value.unproven_constraints[0]
    assert (issue.index, issue.kind, issue.code) == (None, "clock", "clock_uncertain")
    assert "outside profile" in issue.detail


def test_missing_bounds_preserve_clock_blocker():
    curve = ta.ParametrizeConstAccel(path, np.array([0.0, 0.21]), np.array([1.0, 0.0]))
    rows = [*constraints(False, effort=4.0), velocity]
    with pytest.raises(EnclosureError) as caught:
        cp.verify_between_nodes(path, curve, rows, strict_enclose=True)
    stage = caught.value.report.stages[0]
    assert stage.verdict == "sampled" and stage.reasons == (
        "missing continuous_bounds",
    )
    assert {(i.index, i.kind, i.code) for i in caught.value.unproven_constraints} == {
        (None, "clock", "clock_uncertain"),
        (0, "constraint", "missing_continuous_bounds"),
        (1, "constraint", "missing_continuous_bounds"),
        (2, "constraint", "unassessed"),
    }


def test_missing_bounds_preserve_path_blocker():
    _, cone = constraints(False)
    with pytest.raises(EnclosureError) as caught:
        cp.verify_between_nodes(tray["Slide"](), profile, [cone], strict_enclose=True)
    stage = caught.value.report.stages[0]
    assert stage.reasons == ("TrayCone[0]: missing continuous_bounds",)
    assert {(i.index, i.kind, i.code) for i in caught.value.unproven_constraints} == {
        (None, "path", "missing_path_coverage"),
        (0, "constraint", "missing_continuous_bounds"),
    }


def test_uncertified_domain_skips_box_providers():
    plain = tray["Slide"]()
    curve = ta.ParametrizeConstAccel(plain, np.array([0.0, 0.21]), np.array([1.0, 0.0]))
    _, cone = constraints(False, effort=4.0)
    varying = c.JointVelocityConstraintVarying(
        lambda s: [3.0], vlim_interval=lambda a, b: pytest.fail("outside coverage")
    )
    report = cp.verify_between_nodes(plain, curve, [cone, varying])
    assert {(i.index, i.code) for i in report.unproven_constraints} == {
        (None, "clock_uncertain"),
        (None, "missing_path_coverage"),
        (0, "missing_continuous_bounds"),
        (1, "unassessed"),
    }


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize(
    "name", ["continuous_bounds", "continuous_params", "vlim_interval"]
)
def test_noncallable_provider_with_missing_bounds(strict, name):
    torque, cone = constraints(False, effort=4.0)
    rows = [torque, cone]
    if name == "vlim_interval":
        rows.append(c.JointVelocityConstraintVarying(lambda s: [3.0]))
    setattr(torque if name == "continuous_bounds" else rows[-1], name, 42)
    with pytest.raises(TypeError, match=name):
        solve(path, rows, strict_enclose=strict)
    with pytest.raises(TypeError, match=name):
        cp.verify_between_nodes(path, profile, rows, strict_enclose=strict)


@pytest.mark.parametrize("curve", [path, ta.PolynomialPath([0.0, 1.0], 0.0, 1.5)])
def test_exact_violation_and_error_pickle(curve):
    row = c.LinearConstraint(xbound=np.array([0.0, 0.5]))
    with pytest.raises(EnclosureError) as caught:
        cp.verify_between_nodes(curve, profile, [row], strict_enclose=True)
    error = caught.value
    assert [(i.code, i.row) for i in error.unproven_constraints] == [
        ("violated", (1, 1))
    ]
    restored = pickle.loads(pickle.dumps(error))
    assert type(restored) is EnclosureError and str(restored) == str(error)
    assert vars(restored) == vars(error)


def test_batch_preserves_missing_evidence_and_checks_later_lanes():
    class Fast(tray["Slide"]):
        def __call__(self, s, order):
            return 4.0 * super().__call__(s, order)

    def bounds(a, b):
        return np.array([[1.0, 4.0]]), np.zeros((1, 2))

    loose = replace(path, bounds=bounds)
    fast = replace(loose, path=Fast())
    options = dict(
        gridpoints=profile[0],
        v_start=1.0,
        v_end=1.0,
        certify="enclose",
        strict_enclose=True,
    )
    failed = cp.retime(fast, [velocity], **options)
    assert (
        failed.status == cp.RetimeStatus.Infeasible
        and failed.diagnostics.internode is None
    )
    with pytest.raises(EnclosureError) as caught:
        cp.retime([loose, fast, path, loose], [velocity], **options)
    error = caught.value
    assert error.failing_indices == (0, 3) and error.report is None
    assert error.reports == tuple(r.diagnostics.internode for r in error.result)
    assert [r.verdict if r else None for r in error.reports] == [
        "sampled",
        None,
        "proven",
        "sampled",
    ]
    assert [r.status for r in error.result] == ["Ok", "Infeasible", "Ok", "Ok"]


def test_margin_uses_original_limits():
    view = replace(
        path, bounds=lambda a, b: (np.array([[1.0, 1.95]]), np.zeros((1, 2)))
    )
    result = cp.retime(
        view,
        [velocity],
        gridpoints=profile[0],
        v_start=1.0,
        v_end=1.0,
        safety_margin=0.1,
        certify="enclose",
        strict_enclose=True,
    )
    assert result.status == "Ok" and result.diagnostics.internode.proven_count == 1
    assert result.diagnostics.internode.worst_sampled_margin == 1.0


def test_hidden_analytic_violation():
    curve = ta.PolynomialPath([0.0, 1.0, 3.0, -2.0])
    assert 1 + 6 * 0.5 - 6 * 0.5**2 > 2.4
    rows = [c.JointVelocityConstraint([2.4]), c.JointAccelerationConstraint([10.0])]
    with pytest.raises(EnclosureError, match="violated") as caught:
        cp.verify_between_nodes(
            curve, ([0, 1], [1, 1]), rows, samples=2, strict_enclose=True
        )
    stage = caught.value.report.stages[0]
    assert stage.sampled_margin > 0 and stage.exact_witness is not None
    assert {(i.kind, i.code) for i in stage.issues} == {
        ("native", "violated"),
        ("constraint", "unassessed"),
    }


def test_strict_violation_preserves_solver_success():
    curve = ta.PolynomialPath([0.0, 1.0, 3.0, -2.0])
    rows = [c.JointVelocityConstraint([2.4])]
    options = dict(gridpoints=[0.0, 1.0], v_start=1.0, v_end=1.0, certify="enclose")
    expected = cp.retime(curve, rows, **options)
    with pytest.raises(EnclosureError, match="violated") as caught:
        cp.retime(curve, rows, strict_enclose=True, **options)
    error = caught.value
    assert error.result.status == expected.status == cp.RetimeStatus.Ok
    assert error.report == expected.diagnostics.internode
    assert error.report.witness == 0.5
    assert any(
        i.index == i.row == 0 and i.code == "violated"
        for i in error.unproven_constraints
    )


def test_paired_tray_replay():
    times = {False: [], True: []}
    for seed in range(50):
        rng = np.random.default_rng(seed)
        effort, friction = rng.integers(25, 49) / 16, rng.integers(3, 10) / 16
        pair = []
        for bounded in (False, True) if seed % 2 == 0 else (True, False):
            rows = constraints(bounded, effort, friction)
            start = perf_counter()
            result = solve(path, rows)
            times[bounded].append(perf_counter() - start)
            assert result.status == cp.RetimeStatus.Ok and result.trajectory is not None
            report = result.diagnostics.internode
            assert report.verdict == ("proven" if bounded else "sampled")
            assert report.proven_count == int(bounded)
            assert report.sampled_count == int(not bounded)
            assert len(report.unproven_constraints) == (0 if bounded else 2)
            pair.append(result.profile)
        for a, b in zip(*pair):
            np.testing.assert_array_equal(a, b)
    for bounded, samples in times.items():
        print(f"{bounded=}, {len(samples)} solves in {sum(samples):.6f}s")


def test_tray_script():
    run = subprocess.run(
        [sys.executable, "-I", str(EXAMPLE)], check=True, text=True, capture_output=True
    )
    assert (
        "sampled" in run.stdout
        and "proven 1" in run.stdout
        and "violated TrayCone" in run.stdout
    )
