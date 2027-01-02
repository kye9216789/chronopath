import numpy as np
import pytest

import chronopath as cp


def rows(s):
    one = np.ones((len(s), 1))
    return dict(
        velocity=(one, -2 * one, 2 * one),
        linear=(one, 0 * one, 0 * one, -one, one.copy()),
    )


def refine(evaluate, grid=(0.0, 1.0), start=1.0, mu=0.003, **options):
    return cp.refine_constraints(grid, evaluate, start=start, mu=mu, **options)


@pytest.mark.parametrize("family", ["linear", "velocity"])
def test_safe_endpoints_hidden_middle_and_original_rows(family):
    def peak(s):
        fields = rows(s)
        fields[family][-1][s == 0.5] = 0.2 if family == "linear" else 0.98
        return fields

    result = refine(peak)
    assert result.status == "sampled"
    first = result.checks[0]
    assert first.discretization == "collocation"
    (issue,) = first.violations
    assert (issue.stage, issue.position, issue.family, issue.row) == (0, 0.5, family, 0)
    assert issue.excess == pytest.approx(issue.value - issue.bound)
    np.testing.assert_array_equal(result.grid, [0.0, 0.5, 1.0])
    x, u = result.profile[:3], result.profile[3:-1]
    assert x[0] == pytest.approx(1.0)
    np.testing.assert_allclose(np.diff(x), u)
    assert result.profile[-1] == pytest.approx(
        sum(1 / (np.sqrt(x[:-1]) + np.sqrt(x[1:])))
    )
    assert x[-1] > 0
    for i in range(2):
        s = np.linspace(result.grid[i], result.grid[i + 1], 1025)
        fields = peak(s)
        xx = x[i] + 2 * u[i] * (s[:, None] - s[0])
        v, lo, hi = fields["velocity"]
        assert np.all((lo <= v * np.sqrt(xx)) & (v * np.sqrt(xx) <= hi))
        a, b, c, lo, hi = fields["linear"]
        value = a * u[i] + b * xx + c
        assert np.all((lo <= value) & (value <= hi))


def test_grid_infeasible_recovers_with_two_accelerations():
    def opposite(s):
        fields = rows(s)
        fields["linear"][-2][s == 0] = 0.5
        fields["linear"][-1][s == 1] = -0.5
        return fields

    result = refine(opposite)
    assert result.checks[0].violations[0].position == 1
    assert result.checks[1].solver_status == "grid_infeasible"
    assert result.status == "sampled"
    assert result.profile[3] >= 0.5 and result.profile[4] <= -0.5


def test_discontinuous_bound_checks_incoming_and_final_acceleration():
    def step(s):
        fields = rows(s)
        fields["linear"][-1][s >= 0.5] = 0.1
        fields["linear"][-1][s == 1] = -0.1
        return fields

    result = refine(step, grid=(0.0, 0.5, 1.0))
    assert {(v.stage, v.position) for v in result.checks[0].violations} == {
        (0, 0.5),
        (1, 1.0),
    }
    assert result.status == "sampled"
    assert result.profile[3] <= 0.1 and result.profile[4] <= -0.1


@pytest.mark.parametrize(
    "limit,status",
    [({"max_rounds": 0}, "round_limit"), ({"max_nodes": 3}, "node_limit")],
)
def test_budget_retains_last_stage_lower_witness(limit, status):
    def hidden(s):
        fields = rows(s)
        fields["linear"][2][s == 0.75] = -3
        return fields

    result = refine(hidden, grid=(0.0, 0.5, 1.0), **limit)
    assert result.status == status and result.profile is None
    (issue,) = result.checks[-1].violations
    assert (issue.position, issue.stage, issue.bound) == (0.75, 1, -1)
    assert issue.excess == pytest.approx(issue.bound - issue.value)


def test_start_stop_infeasible_and_unbounded():
    assert refine(rows, start=0).profile[0] == 0
    failed = refine(rows, start=3, max_rounds=1)
    assert failed.status == "round_limit" and failed.profile is None
    assert all(c.solver_status == "grid_infeasible" for c in failed.checks)

    def unconstrained(s):
        z = np.zeros((len(s), 1))
        return dict(linear=(z, z, z, z - 1, z + 1))

    result = refine(unconstrained)
    assert result.status == "solver_failure" and result.profile is None
    assert result.checks[-1].solver_status == "unbounded"


def test_narrow_violation_may_be_missed():
    def narrow(s):
        fields = rows(s)
        fields["velocity"][-1][s == 0.125] = 0.5
        return fields

    assert refine(narrow, interior_samples=3).status == "sampled"
    assert refine(narrow, interior_samples=7, max_rounds=0).status == "round_limit"
    split = refine(narrow, grid=(0.0, 0.125, 1.0), interior_samples=3, max_rounds=0)
    assert split.checks[0].solver_status == "grid_infeasible"
    assert split.profile is None


@pytest.mark.parametrize(
    "options",
    [
        dict(grid=[0, 0]),
        dict(grid=[0, np.inf]),
        dict(start=-1),
        dict(start=True),
        dict(end=0),
        dict(mu=0),
        dict(mu=np.nan),
        dict(atol=-1),
        dict(atol=np.inf),
        dict(max_rounds=-1),
        dict(interior_samples=0),
        dict(max_nodes=1),
        dict(max_nodes=3.5),
    ],
)
def test_invalid_options(options):
    with pytest.raises(ValueError):
        refine(rows, **options)


@pytest.mark.parametrize(
    "invalid",
    [
        None,
        {},
        dict(other=()),
        dict(linear=()),
        dict(velocity=(np.ones(2),) * 3),
        dict(velocity=(np.ones((2, 1), dtype=np.float32),) * 3),
        dict(velocity=(np.ones((2, 1)), np.ones((2, 1)), np.zeros((2, 1)))),
    ],
)
def test_invalid_rows(invalid):
    with pytest.raises(ValueError):
        refine(lambda s: invalid)


def test_requires_evaluator_and_checks_fresh_samples():
    with pytest.raises(ValueError, match="callable"):
        refine(rows([0, 1]))

    def bad(s):
        fields = rows(s)
        fields["linear"][0][s == 0.5] = np.nan
        return fields

    with pytest.raises(ValueError, match="finite"):
        refine(bad)
    with pytest.raises(ValueError, match="constant"):
        refine(lambda s: rows(s) if len(s) == 2 else dict(linear=rows(s)["linear"]))


def test_local_split_and_unsampled_nodes_are_reevaluated():
    calls = []

    def local(s):
        calls.append(s.copy())
        fields = rows(s)
        fields["linear"][-1][s == 0.75] = 0.2
        return fields

    result = refine(local, grid=(0.0, 0.5, 1.0), max_nodes=4)
    assert result.status == "sampled"
    np.testing.assert_array_equal(result.grid, [0.0, 0.5, 0.75, 1.0])
    assert any(np.array_equal(s, result.grid) for s in calls)
    assert len(calls[-1]) > len(result.grid)
    assert np.all(result.profile[5:7] <= 0.2)


def test_signed_velocity_and_affine_terms():
    def signed(s):
        t = s[:, None]
        one = np.ones_like(t)
        low = np.where(t == 0.5, -0.99, -2.0)
        return dict(
            velocity=(-one, low, 2 * one),
            linear=(one, 0.1 * one, 0.2 * one, -2 * one, one),
        )

    result = refine(signed)
    assert result.status == "sampled"
    (issue,) = result.checks[0].violations
    assert issue.family == "velocity" and issue.bound == -0.99
    assert np.sqrt(result.profile[1]) <= 0.99
    x, u = result.profile[:3], result.profile[3:-1]
    assert np.all(u + 0.1 * np.maximum(x[:-1], x[1:]) + 0.2 <= 1)


@pytest.mark.parametrize(
    "samples", [np.uint8(254), np.uint8(255), np.int8(126), np.int8(127), np.uint64(31)]
)
def test_numpy_budgets_match_python_int_and_cover_each_stage(samples):
    def check(k):
        calls = []

        def varying(s):
            calls.append(s.copy())
            fields = rows(s)
            fields["velocity"][-1][:, 0] = 0.5 + 100 * (s - 0.75) ** 2
            fields["linear"][-1][:, 0] = 1 - 0.9 * s**10
            return fields

        result = refine(
            varying,
            grid=(0.0, 0.5, 1.0),
            interior_samples=k,
            max_rounds=type(k)(0),
            max_nodes=type(k)(3),
        )
        assert result.status == "round_limit" and result.profile is None
        expected = np.linspace(0.0, 1.0, 2 * (int(k) + 1) + 1)
        assert len(calls) == 3
        for points in calls[1:]:
            np.testing.assert_allclose(points, expected, rtol=0, atol=2e-16)
        return [c.violations for c in result.checks]

    assert check(samples) == check(int(samples))


@pytest.mark.parametrize("name", ["interior_samples", "max_rounds", "max_nodes"])
@pytest.mark.parametrize(
    "value", [True, np.bool_(True), np.int8(-1), np.uint64(2**64 - 1)]
)
def test_invalid_integer_budgets(name, value):
    with pytest.raises(ValueError, match="budget"):
        refine(rows, **{name: value})


def test_unrepresentable_sample_array():
    with pytest.raises(ValueError, match="sample array"):
        refine(rows, grid=(0.0, 0.5, 1.0), interior_samples=np.iinfo(np.intp).max // 8)


@pytest.mark.parametrize("family, count", [("velocity", 3), ("linear", 5)])
@pytest.mark.parametrize("position", [0.5, 0.75])
@pytest.mark.parametrize("value", [np.nan, 0.1])
def test_masked_coefficients_and_bounds_rejected(family, count, position, value):
    for index in range(count):

        def missing(s):
            fields = rows(s)
            arrays = list(fields[family])
            mask = (s == position)[:, None]
            arrays[index] = np.ma.array(np.where(mask, value, arrays[index]), mask=mask)
            fields[family] = tuple(arrays)
            return fields

        with pytest.raises(ValueError, match="masked"):
            refine(missing, grid=(0.0, 0.5, 1.0))


def test_masked_grid_and_complete_masked_arrays():
    grid = np.ma.array([0.0, 0.5, 1.0], mask=[False, True, False])
    for invalid in (grid, list(grid)):
        with pytest.raises(ValueError, match="masked"):
            refine(rows, grid=invalid)

    def complete(s):
        return {
            k: tuple(np.ma.array(a, mask=False) for a in v) for k, v in rows(s).items()
        }

    grid.mask = False
    np.testing.assert_array_equal(
        refine(complete, grid=grid).profile, refine(rows, grid=grid.data).profile
    )
