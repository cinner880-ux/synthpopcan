"""Synthetic fixtures for guarded household exchanges in the offline pilot."""

import numpy as np
import pytest

from scripts import household_exchange as pilot


@pytest.fixture
def exchange_inputs():
    pytest.importorskip("scipy.optimize")
    # Only the pair of fresh candidates can replace the two local ones.
    return {
        "current": np.array([1, 1, 0, 0, 1, 0]),
        "regional": np.array([2, 1, 0, 0, 3, 0]),
        "weights": np.ones(6),
        "sizes": np.array([2, 2, 2, 2, 7, 7]),
        "eligible": np.ones(6, dtype=bool),
        "controls": np.array([[0, 2, 1, 1, 0, 0], [2, 0, 1, 1, 0, 0]]),
    }


def test_group_exchange_releases_shared_id_and_freezes_large_households(
    exchange_inputs,
):
    f = pilot.diversify_small_households
    y = f(**exchange_inputs)
    np.testing.assert_array_equal(y, [0, 0, 1, 1, 1, 0])
    before = exchange_inputs["current"]
    np.testing.assert_array_equal(before, [1, 1, 0, 0, 1, 0])
    np.testing.assert_array_equal(
        exchange_inputs["controls"] @ y, exchange_inputs["controls"] @ before
    )
    usage = exchange_inputs["regional"]
    assert np.count_nonzero(usage - before + y) == np.count_nonzero(usage) + 1


@pytest.mark.parametrize(
    "key,value", [("eligible", False), ("weights", 0), ("regional", 1)]
)
def test_group_exchange_requires_fresh_supported_replacements(
    exchange_inputs, key, value
):
    exchange_inputs[key][2] = value
    actual = pilot.diversify_small_households(**exchange_inputs)
    np.testing.assert_array_equal(actual, exchange_inputs["current"])


def test_group_exchange_cannot_move_local_repeats(exchange_inputs):
    exchange_inputs["current"][0] = 2
    exchange_inputs["regional"][0] = 3
    actual = pilot.diversify_small_households(**exchange_inputs)
    np.testing.assert_array_equal(actual, exchange_inputs["current"])


@pytest.mark.parametrize("moved", [24, 25, 26])
def test_adaptive_exchange_skips_only_when_guarded_search_is_ready(moved, monkeypatch):
    from types import SimpleNamespace

    pytest.importorskip("scipy.optimize")
    before = np.repeat([1, 0, 0], moved)
    current = np.repeat([0, 1, 0], moved)
    calls = []

    def solve(*args, **kwargs):
        calls.append(True)
        return SimpleNamespace(x=None)

    monkeypatch.setattr("scipy.optimize.milp", solve)
    args = dict(
        current=current,
        regional=current * 2,
        weights=np.ones(current.size),
        sizes=np.ones_like(current),
        eligible=np.ones(current.size, dtype=bool),
        controls=np.ones((1, current.size), dtype=int),
    )
    result = pilot.diversify_small_households(**args, before_first_pass=before)
    assert len(calls) == int(moved < 25)
    np.testing.assert_array_equal(result, current)
    assert not np.shares_memory(result, current)
    pilot.diversify_small_households(**args)
    assert len(calls) == 1 + int(moved < 25)


@pytest.mark.parametrize(
    "before", [[1], [1, 0, 0], [2, 0, 0], [-1, 1, 2], [1.0, 1.0, 0.0]]
)
def test_guarded_trigger_rejects_invalid_first_pass(before):
    with pytest.raises(ValueError, match="repeated local IDs"):
        pilot.ready_for_guarded_search(np.array(before), np.array([0, 1, 1]))


@pytest.mark.parametrize("field", ["eligible", "sizes", "weights", "controls"])
def test_adaptive_exchange_rechecks_first_pass(exchange_inputs, field):
    before = np.array([0, 0, 1, 1, 1, 0])
    if field == "controls":
        exchange_inputs[field][0, 2] = 0
    else:
        exchange_inputs[field][2] = {"eligible": False, "sizes": 5, "weights": 0}[field]
    with pytest.raises(ValueError, match="protected"):
        pilot.diversify_small_households(**exchange_inputs, before_first_pass=before)


def test_adaptive_exchange_cannot_skip_first_pass(exchange_inputs):
    with pytest.raises(ValueError, match="second pass"):
        pilot.diversify_small_households(
            **exchange_inputs,
            shared_only=True,
            before_first_pass=exchange_inputs["current"],
        )


def test_group_exchange_checks_solver_result(exchange_inputs, monkeypatch):
    from types import SimpleNamespace

    f = pilot.diversify_small_households
    monkeypatch.setattr(
        "scipy.optimize.milp", lambda *args, **kwargs: SimpleNamespace(x=None)
    )
    np.testing.assert_array_equal(f(**exchange_inputs), exchange_inputs["current"])
    monkeypatch.setattr(
        "scipy.optimize.milp", lambda *args, **kwargs: SimpleNamespace(x=np.zeros(4))
    )
    with pytest.raises(ValueError, match="preserve"):
        f(**exchange_inputs)


def test_group_exchange_rejects_missing_local_usage_and_bad_limits(exchange_inputs):
    f = pilot.diversify_small_households
    with pytest.raises(ValueError, match="limits"):
        f(**exchange_inputs, seconds=0)
    exchange_inputs["regional"][0] = 0
    with pytest.raises(ValueError, match="regional"):
        f(**exchange_inputs)


def test_shared_only_pass_keeps_unique_candidates(exchange_inputs):
    f = pilot.diversify_small_households
    np.testing.assert_array_equal(
        f(**exchange_inputs, shared_only=True), exchange_inputs["current"]
    )
    exchange_inputs["regional"][1] = 2
    np.testing.assert_array_equal(
        f(**exchange_inputs, shared_only=True), [0, 0, 1, 1, 1, 0]
    )


@pytest.fixture
def local_inputs():
    return {
        "before": np.array([1, 1, 0]),
        "after": np.array([1, 0, 1]),
        "incomes": np.array([-1000, 81000, 60000]),
        "reports": np.array([1, 1, 2]),
        "adults": np.array([1, 2, 2]),
        "values": np.array([99999999, 400000, 405000]),
        "shelter": np.array([850, 800, 820]),
        "mortgage": np.array([9, 0, 1]),
    }


def test_local_exchange_compares_person_means_and_full_housing_distributions(
    local_inputs,
):
    changes = pilot.local_exchange_changes(**local_inputs)
    assert changes == pytest.approx(
        {
            "income": 40000 - 59000 / 3,
            "coverage_pp": 100 / 3,
            "price": 5000,
            "value_coverage_pp": 0,
            "shelter_cost": 10,
            "shelter_tv": 50,
            "value_tv": 50,
            "mortgage_pp": 50,
        }
    )
    assert not pilot.within_local_limits(changes)


def test_local_exchange_preserves_missing_and_inapplicable_values(local_inputs):
    local_inputs["values"][:] = [99999999, 88888888, 88888888]
    local_inputs["incomes"][:] = 0
    local_inputs["reports"][:] = 0
    compare = pilot.local_exchange_changes
    changes = compare(**local_inputs)
    assert changes["price"] == changes["income"] == changes["value_tv"] == 0
    local_inputs["values"][2] = 400000
    local_inputs["reports"][2] = 1
    changes = compare(**local_inputs)
    assert changes["price"] == changes["income"] == float("inf")
    assert changes["value_coverage_pp"] == 50
    assert not pilot.within_local_limits(changes)


def test_local_limits_include_boundaries_and_reject_unknown_changes(local_inputs):
    local_inputs["after"] = local_inputs["before"].copy()
    changes = pilot.local_exchange_changes(**local_inputs)
    check = pilot.within_local_limits
    assert check(changes)
    assert check(dict(changes, income=500, price=5000, value_tv=4, coverage_pp=0.2))
    assert not check(dict(changes, shelter_cost=10.01))
    assert not check(dict(changes, shelter_tv=4.01))
    assert not check(dict(changes, income=np.nan))
    assert not check(dict(changes, mortgage_pp=-1))
    assert not check({})


@pytest.mark.parametrize(
    "field,values",
    [
        ("before", [1, 0, 0]),
        ("reports", [1, 3, 2]),
        ("adults", [1, 1, 2]),
        ("mortgage", [2, 1, 0]),
        ("shelter", [100]),
        ("incomes", [1.5, 2.0, 0.0]),
    ],
)
def test_local_exchange_rejects_misaligned_data(local_inputs, field, values):
    local_inputs[field] = np.array(values)
    with pytest.raises(ValueError):
        pilot.local_exchange_changes(**local_inputs)


def test_local_exchange_uses_current_regional_counts_and_original_limits(local_inputs):
    local_inputs["after"] = local_inputs["before"]
    good = pilot.local_exchange_changes(**local_inputs)
    choose = pilot.choose_local_exchange
    current = np.array([1, 1, 0, 0, 0])
    usage = np.array([2, 2, 8, 0, 0])
    choices = [
        ("excessive shift", np.array([0, 0, 0, 1, 1]), dict(good, income=501)),
        ("excessive reuse", np.array([0, 0, 1, 1, 0]), good),
        ("first", np.array([1, 0, 0, 1, 0]), good),
        ("tie", np.array([0, 1, 0, 0, 1]), good),
    ]
    label, selected, gain = choose(current, usage, choices)
    assert (label, gain) == ("first", 1)
    np.testing.assert_array_equal(selected, choices[2][1])
    np.testing.assert_array_equal(usage, [2, 2, 8, 0, 0])
    label, selected, gain = choose(current, np.array([2, 2, 8, 1, 1]), choices)
    assert (label, gain) == ("base", 0)
    np.testing.assert_array_equal(selected, current)


def test_local_exchange_rejects_moving_repeats_or_undercounted_usage():
    choose = pilot.choose_local_exchange
    current = np.array([2, 0])
    with pytest.raises(ValueError, match="repeat"):
        choose(current, current, [("split", np.array([1, 1]), {})])
    with pytest.raises(ValueError, match="copy limit"):
        choose(current, np.array([1, 0]), [])


@pytest.fixture
def search_inputs():
    pytest.importorskip("scipy.optimize")
    return {
        "changes": np.array([[1, 1, 1, 1], [0, 2, 1, 1], [100, 100, 90, 111]]),
        "bounds": np.array([0, 0, 1]),
        "housing": (np.array([[1, 1, 1, 0], [0, 0, 0, 1]]), np.ones((1, 4))),
        "household_count": 25,
        "shared_count": 2,
    }


@pytest.mark.parametrize("strategy", ["standard", "signed", "direct"])
def test_signed_search_preserves_controls_at_housing_and_income_bounds(
    search_inputs, strategy
):
    delta, statuses = pilot.search_local_exchange(**search_inputs, strategy=strategy)
    np.testing.assert_array_equal(delta, [-1, -1, 1, 1])
    assert statuses == [0]


@pytest.mark.parametrize("strategy", ["standard", "signed", "direct"])
@pytest.mark.parametrize("tighten", ["housing", "income"])
def test_signed_search_rejects_changes_over_either_limit(
    search_inputs, tighten, strategy
):
    if tighten == "housing":
        search_inputs["household_count"] = 24
    else:
        search_inputs["bounds"][-1] = 0
    delta, _ = pilot.search_local_exchange(**search_inputs, strategy=strategy)
    np.testing.assert_array_equal(delta, np.zeros(4))


def test_signed_search_never_accepts_unbalanced_category_data(search_inputs):
    search_inputs["housing"][0][1, 0] = 1
    with pytest.raises(ValueError, match="category"):
        pilot.search_local_exchange(**search_inputs)


def test_separate_exchange_budgets(search_inputs, monkeypatch):
    from types import SimpleNamespace

    calls = []

    def timeout(*args, options, **kwargs):
        calls.append(options["time_limit"])
        return SimpleNamespace(status=1, x=None)

    monkeypatch.setattr("scipy.optimize.milp", timeout)
    for strategy in ("signed", "direct"):
        delta, _ = pilot.search_local_exchange(
            **search_inputs, strategy=strategy, seconds=5.6
        )
        assert not delta.any()
    assert len(calls) == 3
    assert all(
        0 < actual <= limit + 1e-9
        for actual, limit in zip(calls, (2.88, 2.72, 5.6), strict=True)
    )
    with pytest.raises(ValueError, match="strategy|standard"):
        pilot.search_local_exchange(
            **search_inputs, strategy="direct", direct_restart=True
        )


def test_signed_search_checks_time_limit_incumbents(search_inputs, monkeypatch):
    from types import SimpleNamespace

    calls = []

    def timeout(*args, options, **kwargs):
        calls.append(options["time_limit"])
        return SimpleNamespace(status=1, x=None)

    monkeypatch.setattr("scipy.optimize.milp", timeout)
    delta, status = pilot.search_local_exchange(**search_inputs)
    assert sum(calls) <= 8 and status == [1, 1, 1]
    assert not delta.any()
    monkeypatch.setattr(
        "scipy.optimize.milp",
        lambda *a, **kw: SimpleNamespace(status=1, x=np.array([1, 0, 1, 0])),
    )
    with pytest.raises(ValueError, match="invalid household exchange"):
        pilot.search_local_exchange(**search_inputs)


@pytest.mark.parametrize("tighten", ["neither", "housing", "income"])
def test_direct_restart_reuses_budget_and_preserves_limits(
    search_inputs, monkeypatch, tighten
):
    from types import SimpleNamespace

    import scipy.optimize

    if tighten == "housing":
        search_inputs["household_count"] = 24
    elif tighten == "income":
        search_inputs["bounds"][-1] = 0
    original = scipy.optimize.milp
    budgets = []

    def restart(*args, options, **kwargs):
        budgets.append(options["time_limit"])
        if len(budgets) < 3:
            return SimpleNamespace(status=1, x=None)
        return original(*args, options=options, **kwargs)

    monkeypatch.setattr(scipy.optimize, "milp", restart)
    delta, status = pilot.search_local_exchange(**search_inputs, direct_restart=True)
    assert status == [1, 1, 0]
    assert sum(budgets) <= 8 and budgets[-1] <= 2.4
    expected = [-1, -1, 1, 1] if tighten == "neither" else np.zeros(4)
    np.testing.assert_array_equal(delta, expected)


def test_direct_restart_rechecks_timeout_incumbent(search_inputs, monkeypatch):
    from types import SimpleNamespace

    attempts = iter([None, None, np.array([0, 1, 1, 0])])
    monkeypatch.setattr(
        "scipy.optimize.milp",
        lambda *a, **kw: SimpleNamespace(status=1, x=next(attempts)),
    )
    with pytest.raises(ValueError, match="invalid household exchange"):
        pilot.search_local_exchange(**search_inputs, direct_restart=True)


def test_signed_search_enforces_household_total_even_without_count_row(search_inputs):
    search_inputs["changes"] = np.zeros((1, 4))
    search_inputs["bounds"] = np.zeros(1)
    search_inputs["shared_count"] = 3
    delta, _ = pilot.search_local_exchange(**search_inputs)
    assert delta.sum() == 0 and (delta == 1).sum() == 1


@pytest.fixture
def refinement():
    pytest.importorskip("scipy.optimize")
    return dict(
        reference=np.array([1, 0, 0, 2, 1]),
        current=np.array([0, 1, 0, 2, 1]),
        regional=np.array([1, 3, 0, 2, 1]),
        weights=np.ones(5),
        sizes=np.array([1, 1, 1, 1, 5]),
        eligible=np.ones(5, dtype=bool),
        controls=np.ones((1, 5), dtype=int),
        monetary=np.array([[0, 1, 2, 1, 1], [0] * 5, [0] * 5]),
        limits=np.array([2, 0, 0]),
        housing=(np.ones((1, 5)), np.ones((1, 5))),
    )


def test_recovery_orders_keep_full_fallback_schedule():
    schedule = pilot.recovery_schedule
    standard = ((1, 1.75, None), (2, 1.75, None), (4, 1.75, None))
    assert schedule(100, 100) == ()
    assert schedule(102, 100) == standard
    assert schedule(102, 100, strategy="screen") == (
        (1, 0.35, None),
        (2, 0.55, None),
        *standard,
    )
    assert schedule(101, 100, strategy="two-first") == standard
    assert schedule(102, 100, strategy="two-first") == ((2, 1.75, 5), *standard)
    with pytest.raises(ValueError, match="recovery strategy"):
        schedule(102, 100, strategy="unknown")


def test_refinement_concentrates_on_shared_ids_and_preserves_repeats(refinement):
    result = pilot.refine_shared_households(**refinement)
    np.testing.assert_array_equal(result, [0, 0, 1, 2, 1])
    np.testing.assert_array_equal(refinement["current"], [0, 1, 0, 2, 1])


@pytest.mark.parametrize(
    "restriction", ["income", "housing", "support", "large", "control"]
)
def test_refinement_respects_original_limits_and_eligibility(refinement, restriction):
    if restriction == "income":
        refinement["limits"][0] = 1
    elif restriction == "housing":
        refinement["housing"] = (
            np.array([[1, 1, 0, 1, 1], [0, 0, 1, 0, 0]]),
            np.ones((1, 5)),
        )
    elif restriction == "support":
        refinement["weights"][2] = 0
    elif restriction == "large":
        refinement["sizes"][2] = 5
    else:
        refinement["controls"][0, 2] = 2
    result = pilot.refine_shared_households(**refinement)
    np.testing.assert_array_equal(result, refinement["current"])


def test_refinement_validates_incumbent_after_timeout(refinement, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(
        "scipy.optimize.milp", lambda *a, **kw: SimpleNamespace(status=1, x=np.ones(4))
    )
    with pytest.raises(ValueError, match="invalid shared"):
        pilot.refine_shared_households(**refinement)


@pytest.fixture
def housing_matches():
    # One displaced household among 25. Candidate 3 restores
    # housing and income without changing the household's controls.
    return dict(
        reference=np.array([6, 1, 0, 0, 6, 6, 6]),
        current=np.array([6, 0, 1, 0, 6, 6, 6]),
        regional=np.array([6, 1, 1, 0, 6, 6, 6]),
        weights=np.ones(7),
        matches=np.array([[2, 3]]),
        incomes=np.array([20000, 30000, 32000, 30000, 0, 0, 0]),
        reports=np.ones(7, dtype=int),
        adults=np.ones(7, dtype=int),
        values=np.array([100000, 300000, 400000, 300000, 0, 0, 0]),
        shelter=np.array([800, 900, 1100, 900, 0, 0, 0]),
        mortgage=np.ones(7, dtype=int),
    )


def test_housing_match_preserves_regional_usage_distribution(housing_matches):
    data = housing_matches
    old = data["current"].copy()
    data["matches"] = np.array([[2, 3], [2, 3]])
    new = pilot.reduce_housing_drift(**data)
    np.testing.assert_array_equal(new, [6, 0, 0, 1, 6, 6, 6])
    np.testing.assert_array_equal(old, data["current"])
    usage = data["regional"]
    np.testing.assert_array_equal(np.sort(usage + new - old), np.sort(usage))


@pytest.mark.parametrize(
    "field, index, value",
    [
        ("weights", 3, 0),
        ("regional", 2, 2),
        ("regional", 3, 1),
        ("incomes", 3, 33000),
        ("shelter", 3, 1120),
        ("values", 3, 88888888),
        ("mortgage", 3, 0),
        ("reports", 3, 0),
        ("adults", 3, 2),
    ],
)
def test_housing_match_protects_all_measures(housing_matches, field, index, value):
    housing_matches[field][index] = value
    if field == "reports":
        housing_matches["incomes"][index] = 0
    actual = pilot.reduce_housing_drift(**housing_matches)
    np.testing.assert_array_equal(actual, housing_matches["current"])


def test_housing_match_rejects_invalid_index(housing_matches):
    housing_matches["matches"][0, 1] = -1
    with pytest.raises(ValueError, match="candidate pairs"):
        pilot.reduce_housing_drift(**housing_matches)


def test_regional_selection_resolves_competing_uses_in_any_order():
    pytest.importorskip("scipy.optimize")
    choose = pilot.select_regional_exchanges
    # The flexible area can leave the first ID to the area that needs it.
    x = np.array([1, 0, 0])
    y = np.array([0, 1, 0])
    a = choose({"a": [x, y, x], "b": [x]}, max_squared_usage=2)
    b = choose({"b": [x], "a": [y, x]}, max_squared_usage=2)
    for result in (a, b):
        np.testing.assert_array_equal(result["a"], y)
        np.testing.assert_array_equal(result["b"], x)


def test_regional_selection_agrees_with_enumeration():
    pytest.importorskip("scipy.optimize")
    from itertools import product

    choose = pilot.select_regional_exchanges
    options = {
        "a": [np.array([1, 1, 0, 0, 0]), np.array([0, 0, 1, 1, 0])],
        "b": [np.array([1, 1, 0, 0, 0]), np.array([0, 1, 0, 0, 1])],
        "c": [np.array([2, 0, 1, 0, 0]), np.array([2, 0, 0, 1, 0])],
    }
    valid = [sum(rows) for rows in product(*options.values())]

    def score(x):
        return (np.count_nonzero(x), -(x @ x))

    expected = max(score(x) for x in valid if max(x) <= 3 and x @ x <= 15)
    actual = choose(options, max_squared_usage=15, copy_limit=3)
    assert score(sum(actual.values())) == expected


def test_regional_selection_counts_possible_areas_once_per_id(monkeypatch):
    optimize = pytest.importorskip("scipy.optimize")
    solve = optimize.milp
    sizes = []

    def record_size(cost, **kwargs):
        sizes.append(len(cost))
        return solve(cost, **kwargs)

    monkeypatch.setattr(optimize, "milp", record_size)
    # Each ID occurs in two options per area but can be selected at most
    # twice regionally. The optimum shares one ID and covers all three.
    rows = [np.ones(3, dtype=int) - row for row in np.eye(3, dtype=int)]
    result = pilot.select_regional_exchanges(
        {"a": rows, "b": rows}, max_squared_usage=6
    )
    assert sizes == [6 + 3 * 2]
    np.testing.assert_array_equal(np.sort(sum(result.values())), [1, 1, 2])


def test_regional_selection_rejects_infeasible_budget():
    pytest.importorskip("scipy.optimize")
    with pytest.raises(RuntimeError, match="selection failed"):
        pilot.select_regional_exchanges({"fixed": [np.array([2])]}, max_squared_usage=3)


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [np.array([1]), np.array([0])],
        [np.array([2, 0]), np.array([1, 1])],
        [np.array([-1])],
        [np.array([1.0])],
    ],
)
def test_regional_selection_checks_local_options(rows):
    pytest.importorskip("scipy.optimize")
    with pytest.raises(ValueError):
        pilot.select_regional_exchanges({"a": rows}, max_squared_usage=100)


@pytest.mark.parametrize("tenant_before", [800, 700])
def test_tenure_guard_rejects_hidden_cost_drift(housing_matches, tenant_before):
    # An owner cost rises from 800 to 900. Reducing a tenant cost offsets
    # it in the pooled mean but worsens the tenant mean or distribution.
    data = housing_matches
    data.update(
        reference=np.array([1, 1, 0, 0, 0, 1, 0, 6, 6, 6, 4]),
        current=np.array([0, 0, 1, 0, 1, 0, 1, 6, 6, 6, 4]),
        shelter=np.array([800, 900, 900, 800, 900, tenant_before, 800, 0, 0, 0, 0]),
        weights=np.ones(11),
        reports=np.ones(11, dtype=int),
        adults=np.ones(11, dtype=int),
        incomes=np.full(11, 30000),
    )
    tenure = np.array([1, 2, 2, 2, 1, 2, 2, 1, 1, 1, 1])
    data["values"] = np.where(tenure == 1, 300000, 99999999)
    data["mortgage"] = np.where(tenure == 1, 1, 9)
    data["regional"] = data["current"].copy()
    match = pilot.reduce_housing_drift
    assert match(**data)[3] == 1
    np.testing.assert_array_equal(match(**data, tenure=tenure), data["current"])


def test_tenure_guard_accepts_improvement_and_checks_counts(housing_matches):
    tenure = np.ones(7, dtype=int)
    match = pilot.reduce_housing_drift
    assert match(**housing_matches, tenure=tenure)[3] == 1
    tenure[3] = 2
    np.testing.assert_array_equal(
        match(**housing_matches, tenure=tenure), housing_matches["current"]
    )
    tenure[2] = 2
    with pytest.raises(ValueError, match="tenure"):
        match(**housing_matches, tenure=tenure)
