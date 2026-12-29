"""Synthetic fixtures for historical integer search schedules in the offline pilot."""

import numpy as np
import pytest

from scripts import household_search_history as pilot


def test_integer_fit_fixings_preserve_fractional_choices_and_auxiliaries():
    fix = pilot.integer_fit_fixings
    lp = np.array([0, 0, 0, 1, 1, 1, 0.2, 0.8, 0, 1, 42.0])
    binary = np.arange(len(lp)) < 8
    mask = fix(lp, binary, width=1)
    assert mask[:3].sum() == mask[3:6].sum() == 2
    assert not mask[6:].any()
    np.testing.assert_array_equal(mask, fix(lp, binary, width=1))
    assert not fix(lp, binary).any()
    np.testing.assert_array_equal(binary, np.arange(len(lp)) < 8)


@pytest.mark.parametrize("value", [-0.1, 1.1, np.inf, np.nan])
def test_integer_fit_fixings_check_binary_relaxation(value):
    with pytest.raises(ValueError):
        pilot.integer_fit_fixings(np.array([value]), np.array([True]))


@pytest.mark.parametrize(
    "lower,candidate,accepted",
    [
        (-104, -100, True),
        (-105, -100, False),
        (96, 100, True),
        (0, 0, True),
        (-1, 0, False),
        (101, 100, False),
        (-np.inf, 1, False),
    ],
)
def test_integer_fit_gap_uses_full_bound_and_absolute_objective(
    lower, candidate, accepted
):
    assert pilot.meets_integer_fit_gap(lower, candidate, 0.04) is accepted


def test_restricted_fit_preserves_exact_totals():
    opt = pytest.importorskip("scipy.optimize")
    costs = np.array([-1.0, -2.0, 3.0])
    upper = np.array([1.0, 1.0, np.inf])
    result = pilot.try_restricted_integer_fit(
        costs,
        np.array([True, True, False]),
        upper,
        [opt.LinearConstraint([[1, 1, 0]], 1, 1)],
    )
    np.testing.assert_array_equal(result, [0, 1, 0])
    np.testing.assert_array_equal(upper, [1, 1, np.inf])


@pytest.mark.parametrize(
    "failure",
    ["relaxation", "timeout", "gap", "infeasible", "missing_bound", "missing_cost"],
)
def test_restricted_fit_requests_full_solve_on_failure(monkeypatch, failure):
    from types import SimpleNamespace

    opt = pytest.importorskip("scipy.optimize")
    relaxed = SimpleNamespace(
        success=failure != "relaxation",
        x=np.array([0.5]),
        fun=None if failure == "missing_bound" else -1,
    )
    fit = SimpleNamespace(
        status=1,
        x=None if failure == "timeout" else np.array([1.0]),
        fun={"gap": -0.5, "missing_cost": None}.get(failure, -1),
    )
    attempts = iter([relaxed, fit])
    monkeypatch.setattr(opt, "milp", lambda *a, **kw: next(attempts))
    assert (
        pilot.try_restricted_integer_fit(
            np.array([-1.0]),
            np.array([True]),
            np.ones(1),
            [opt.LinearConstraint([[1]], 0, 0 if failure == "infeasible" else 1)],
        )
        is None
    )


@pytest.mark.parametrize(
    "size,tenure,selected", [(0, 1, 0), (8, 2, 0), (2, 0, 1), (1, 1, 0.5)]
)
def test_size_reference_rejects_invalid_binary_copies(size, tenure, selected):
    ref = pilot.SizeFitReference(
        np.array([size]), np.array([tenure]), np.array([selected])
    )
    with pytest.raises(ValueError, match="each copy"):
        ref.validate(1)
    with pytest.raises(ValueError, match="each copy"):
        ref.validate(2)


def test_size_retries_keep_full_guards_and_release_temporary_count(monkeypatch):
    from types import SimpleNamespace

    opt = pytest.importorskip("scipy.optimize")
    solver = opt.milp
    trials = []

    def force_retries(*args, **kwargs):
        # The first integer attempt and both pinned-count attempts time out.
        # Solve the fourth integer problem with the actual solver.
        if kwargs.get("integrality") is not None:
            trials.append(kwargs)
            if len(trials) < 4:
                return SimpleNamespace(status=1, x=None)
        return solver(*args, **kwargs)

    monkeypatch.setattr(opt, "milp", force_retries)
    # One size-five home, a continuous auxiliary between copies, and
    # two size-two rentals. Both four- and three-person searches must
    # keep the size-five home. The rental LP optimum is two, anchor zero.
    ref = pilot.SizeFitReference(
        np.array([5, 2, 2]), np.array([1, 2, 2]), np.array([1, 0, 0])
    )
    constraints = [opt.LinearConstraint([[1, 0, 0, 0]], 1, 1)]
    result = pilot.try_restricted_integer_fit(
        np.array([-100.0, 1, -1, -1]),
        np.array([True, False, True, True]),
        np.array([1.0, np.inf, 1, 1]),
        constraints,
        size_reference=ref,
    )
    assert len(trials) == 4 and len(constraints) == 1
    assert all(t["constraints"][0] is constraints[0] for t in trials)
    for target, trial in zip([2, 2, 1], trials[1:], strict=True):
        assert trial["bounds"].lb[0] == trial["bounds"].ub[0] == 1
        assert trial["bounds"].ub[1] == np.inf
        temporary = trial["constraints"][1]
        assert temporary.lb[0] == temporary.ub[0] == target
    assert result[0] == 1 and result[2:].sum() == 1


@pytest.mark.parametrize("local_cost", ["actual", None, np.nan])
def test_size_retries_discard_uncertified_local_optima(monkeypatch, local_cost):
    from types import SimpleNamespace

    opt = pytest.importorskip("scipy.optimize")
    solver = opt.milp
    trials = []

    def timeout_first(*args, **kwargs):
        trials.append(kwargs)
        if len(trials) == 2:
            return SimpleNamespace(status=1, x=None)
        result = solver(*args, **kwargs)
        if len(trials) > 2 and local_cost != "actual":
            result.fun = local_cost
        return result

    monkeypatch.setattr(opt, "milp", timeout_first)
    # Every local relaxation would fix the expensive size-five choice.
    # Its own optimum cannot certify it against the full objective.
    result = pilot.try_restricted_integer_fit(
        np.array([10.0, 1.0]),
        np.ones(2, dtype=bool),
        np.ones(2),
        [opt.LinearConstraint([[1, 1]], 1, 1)],
        size_reference=pilot.SizeFitReference(
            np.array([5, 5]), np.array([1, 1]), np.array([1, 0])
        ),
    )
    assert result is None
    assert len(trials) == 4
    assert all("integrality" not in trial for trial in trials[2:])


def test_regional_copy_cost_prices_future_overlap_once():
    used = np.array([0, 0, 0, 1, 2, 7])
    reserved = np.array([0, 1, 6, 1, 0, 1])
    charge = pilot.regional_copy_cost(used, reserved)
    np.testing.assert_array_equal(charge, [0, 12, 12, 12, 14, 24])
    np.testing.assert_array_equal(8 - used - reserved, [8, 7, 2, 6, 6, 0])
    np.testing.assert_array_equal(
        pilot.regional_copy_cost(used, np.zeros_like(used)),
        2 * used + 10 * (used > 0),
    )


@pytest.mark.parametrize(
    "used,reserved",
    [
        ([-1], [0]),
        ([1], [-1]),
        ([1, 2], [0]),
        ([[1]], [[0]]),
        ([0.0], [0]),
        ([1], [True]),
    ],
)
def test_regional_copy_cost_rejects_invalid_counts(used, reserved):
    with pytest.raises(ValueError, match="copy counts"):
        pilot.regional_copy_cost(np.array(used), np.array(reserved))


def test_recovery_keeps_both_large_copy_endpoints_and_releases_auxiliaries():
    opt = pytest.importorskip("scipy.optimize")
    # One of the two large copies must remain selected. The small homes
    # can exchange places and the deviation must be recalculated.
    upper = np.array([1, np.inf, 1, 1, 1])
    initial = np.array([1, 1, 0, 1, 0])
    binary = np.array([True, False, True, True, True])
    sizes = np.array([5, 5, 3, 3])
    rows = [
        opt.LinearConstraint([[1, 0, 1, 1, 1]], 2, 2),
        opt.LinearConstraint([[0, 1, 0, -1, 0]], 0, np.inf),
    ]
    lo, hi = pilot.recovery_bounds(binary, upper, rows, initial, sizes, through_size=3)
    np.testing.assert_array_equal(lo, [1, 0, 0, 0, 0])
    np.testing.assert_array_equal(hi, [1, np.inf, 0, 1, 1])
    result = opt.milp(
        [1, 1, 0, 1, 0],
        bounds=opt.Bounds(lo, hi),
        integrality=binary,
        constraints=rows,
    )
    np.testing.assert_array_equal(result.x, [1, 0, 0, 0, 1])
    np.testing.assert_array_equal(upper, [1, np.inf, 1, 1, 1])
    np.testing.assert_array_equal(initial, [1, 1, 0, 1, 0])
    np.testing.assert_array_equal(binary, [True, False, True, True, True])


@pytest.mark.parametrize(
    "candidate",
    [[0.5, 0.5], [0, 0], [1, 1], [1, -1e-10], [0, np.nan], [0, np.inf]],
)
def test_recovery_rejects_invalid_incumbent_before_pinning(candidate):
    opt = pytest.importorskip("scipy.optimize")
    with pytest.raises(ValueError, match="starting selection"):
        pilot.recovery_bounds(
            np.array([True, False]),
            np.ones(2),
            [opt.LinearConstraint([[1, 1]], 1, 1)],
            np.array(candidate),
            np.array([4]),
            through_size=3,
        )


@pytest.mark.parametrize(
    "size,limit",
    [([8], 3), ([0], 3), ([1, 2], 3), ([2], True), ([1], 0), ([1], 8)],
)
def test_recovery_requires_one_valid_size_per_binary_column(size, limit):
    with pytest.raises(ValueError, match="recovery size"):
        pilot.recovery_bounds(
            np.array([True, False]),
            np.ones(2),
            [],
            np.array([1, 0]),
            np.array(size),
            through_size=limit,
        )


@pytest.mark.parametrize("width", [0, 1, 3, 180])
def test_recovery_fixes_only_endpoints_shared_with_the_feasible_incumbent(width):
    fix = pilot.integer_fit_fixings
    binary = np.array([True] * 9 + [False, False])
    relaxation = np.array([1, 1, 0, 0, 0.2, 0.8, 0, 1, 1, 0, 7.25])
    anchor = np.array([1, 0, 0, 1, 0, 1, 0, 1, 1, 1, 8.0])
    usual = fix(relaxation, binary, width=width)
    fixed = fix(relaxation, binary, width=width, incumbent=anchor)
    np.testing.assert_array_equal(fixed, usual & (np.rint(relaxation) == anchor))
    assert not fixed[[1, 3, 4, 5, 9, 10]].any()
    if width == 0:
        assert np.flatnonzero(fixed).tolist() == [0, 2, 6, 7, 8]


@pytest.mark.parametrize("bad", [[1], [0.5, 0], [2, 0], [np.nan, 0], [[1, 0]]])
def test_recovery_rejects_misaligned_or_non_binary_incumbent(bad):
    with pytest.raises(ValueError, match="incumbent"):
        pilot.integer_fit_fixings(
            np.array([0.0, 1.0]), np.ones(2, bool), incumbent=np.asarray(bad)
        )


def test_endpoint_recovery_can_exchange_large_copies_and_retains_the_incumbent():
    opt = pytest.importorskip("scipy.optimize")
    # The LP chooses half of column 0 and none of column 1. Pinning column 1
    # at zero would make the first equation impossible for whole households.
    binary = np.array([True] * 5 + [False])
    sizes = np.array([5, 6, 7, 7, 1])
    costs = np.array([-0.02, 0, 0, 0, -100, 1])
    upper = np.array([1, 1, 1, 1, 1, np.inf])
    anchor = np.array([0, 1, 1, 0, 1, 1])
    rows = [
        opt.LinearConstraint([[2, 1, 0, 0, 0, 0]], 1, 1),
        opt.LinearConstraint([[0, 0, 1, 1, 0, 0]], 1, 1),
        opt.LinearConstraint([[0, 0, 1, 0, 0, -1]], 0, 0),
    ]
    result, trials = pilot.try_endpoint_recovery(
        costs, binary, upper, rows, anchor, sizes
    )
    np.testing.assert_array_equal(result, [0, 1, 0, 1, 1, 0])
    assert [t.stage for t in trials] == ["lp", "endpoint0"]
    assert [t.free for t in trials] == [5, 4]
    assert trials[0].objective == pytest.approx(-100.01)
    assert trials[-1].rounded == -100
    np.testing.assert_array_equal(upper, [1, 1, 1, 1, 1, np.inf])
    np.testing.assert_array_equal(anchor, [0, 1, 1, 0, 1, 1])


@pytest.mark.parametrize(
    "case",
    [
        "no_lp",
        "no_solution",
        "solver_gap",
        "rounded_gap",
        "infeasible",
        "tie",
        "retry",
        "missing_bound",
        "missing_cost",
    ],
)
def test_endpoint_recovery_never_weakens_acceptance_on_retry(monkeypatch, case):
    opt = pytest.importorskip("scipy.optimize")
    calls = []
    anchor = np.array([1, 0, 1])
    costs = np.array([10, 0, -100])
    rows = [opt.LinearConstraint([[1, 1, 0]], 1, 1)]

    def solve(cost, *, bounds, **kwargs):
        calls.append(bounds)
        assert (bounds.lb <= anchor).all() and (bounds.ub >= anchor).all()
        if len(calls) == 1:
            return opt.OptimizeResult(
                status=1 if case == "no_lp" else 0,
                success=case != "no_lp",
                x=np.array([0, 1, 1]),
                fun={"rounded_gap": -105, "missing_bound": None}.get(case, -100),
            )
        assert kwargs["constraints"] is rows
        assert kwargs["options"]["mip_rel_gap"] == 0.04
        if case == "no_solution" or len(calls) == 2:
            return opt.OptimizeResult(status=1, x=None, fun=None)
        x = {"infeasible": [0, 0, 1], "tie": anchor}.get(case, [0, 1, 1])
        value = {"solver_gap": -95, "rounded_gap": -104, "missing_cost": None}.get(
            case, -100
        )
        return opt.OptimizeResult(status=1, x=np.array(x, float), fun=value)

    monkeypatch.setattr(opt, "milp", solve)
    result, trials = pilot.try_endpoint_recovery(
        costs, np.ones(3, bool), np.ones(3), rows, anchor, np.array([7, 7, 3])
    )
    assert len(trials) == (1 if case in {"no_lp", "missing_bound"} else 3)
    if case == "retry":
        np.testing.assert_array_equal(result, [0, 1, 1])
        assert trials[-1].stage == "endpoint180"
        assert [t.free for t in trials] == [3, 2, 3]
    else:
        assert result is None


def test_endpoint_recovery_checks_the_start_before_solving():
    opt = pytest.importorskip("scipy.optimize")
    with pytest.raises(ValueError, match="starting selection"):
        pilot.try_endpoint_recovery(
            np.array([1.0]),
            np.array([True]),
            np.ones(1),
            [opt.LinearConstraint([[1]], 1, 1)],
            np.array([0]),
            np.array([7]),
        )
