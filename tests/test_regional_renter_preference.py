"""Two-person tenure preference in the offline bounded household fit."""

from itertools import product
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

# Use the same thread count as the other household fits. HiGHS shares a
# scheduler across solves, including when pytest runs these modules first.
pytestmark = pytest.mark.filterwarnings(
    "ignore:Unrecognized options detected.*threads:RuntimeWarning"
)

scripts = Path(__file__).parents[1] / "scripts"
study = run_path(str(scripts / "regional_renter_preference.py"))
preference = study["renter_preference"]
weight = study["renter_weight"]
bounds = study["two_person_bounds"]
count_bounds = study["renter_count_bounds"]
all_sizes = study["household_size_bounds"]


def test_child_guard_implies_bonfield_minimum():
    assert count_bounds(370, 43, 3, 0.06945268410385332) == (43, 361)


@pytest.mark.parametrize("rate", [0.0, 0.06945268410385332, 0.25, 0.5, 1.0])
def test_count_bounds_match_whole_household_enumeration(rate):
    for total in range(1, 21):
        assert count_bounds(total, 0, 0, rate) == (0, total)
        for homes in range(1, total + 1):
            for children in range(homes + 1):
                radius = abs(children / homes - rate)
                feasible = [
                    n
                    for n in range(1, total + 1)
                    if any(abs(c / n - rate) <= radius + 1e-12 for c in range(n + 1))
                ]
                assert count_bounds(total, homes, children, rate) == (
                    min(feasible),
                    max(feasible),
                )


@pytest.mark.parametrize(
    "args",
    [
        (-1, 0, 0, 0.2),
        (1, 2, 1, 0.2),
        (2, 1, 2, 0.2),
        (2, 1, -1, 0.2),
        (2, 1.0, 0, 0.2),
        (2, True, 0, 0.2),
        (2, 1, 0, np.nan),
        (2, 1, 0, -0.1),
        (2, 1, 0, 1.1),
    ],
)
def test_invalid_count_bound_inputs_rejected(args):
    with pytest.raises(ValueError):
        count_bounds(*args)


def test_use_published_share_with_exact_profile_size_margin():
    # The published leaves sum to 915 in Morin-Heights, against a target of 990.
    row, target = preference(
        np.array([1, 2, 2, 3, 2]),
        np.array([2, 1, 2, 2, 2]),
        two_person_total=np.int64(990),
        owners=830,
        renters=85,
    )
    np.testing.assert_array_equal(row, [False, False, True, False, True])
    assert target == pytest.approx(990 * 85 / 915)
    assert not target.is_integer()
    assert row @ np.array([2, 890, 90, 66, 10]) == 100


@pytest.mark.parametrize("published_owners,published_renters", [(125, 0), (0, 125)])
def test_published_zeros_do_not_exclude_any_candidates(
    published_owners, published_renters
):
    row, target = preference(
        np.array([2, 2]),
        np.array([1, 2]),
        two_person_total=130,
        owners=published_owners,
        renters=published_renters,
    )
    np.testing.assert_array_equal(row, [False, True])
    assert target == (130 if published_renters else 0)


@pytest.mark.parametrize(
    "total,owners,renters",
    [(1, 0, 0), (-1, 0, 10), (2, 3, -1), (4, None, 10), (4, 1.5, 10), (True, 3, 2)],
)
def test_require_reported_leaves_and_positive_denominator(total, owners, renters):
    with pytest.raises(ValueError):
        preference(
            np.array([2]),
            np.array([2]),
            two_person_total=total,
            owners=owners,
            renters=renters,
        )


@pytest.mark.parametrize(
    "sizes,codes",
    [([2, 2], [2]), ([0], [2]), ([[2]], [[2]]), ([2], [3]), ([2.5], [1])],
)
def test_require_aligned_household_attributes(sizes, codes):
    with pytest.raises(ValueError, match="Align"):
        preference(
            np.array(sizes),
            np.array(codes),
            two_person_total=10,
            owners=5,
            renters=5,
        )


def test_tenure_preference_can_lose_to_exact_controls():
    scipy = pytest.importorskip("scipy.optimize")
    # Require exactly one owner, one renter, one two-person and one larger
    # household. The final variable measures absolute deviation in households.
    size = np.array([2, 2, 3, 3])
    tenure = np.array([1, 2, 1, 2])
    row, target = preference(size, tenure, two_person_total=1, owners=10, renters=0)
    controls = np.column_stack(
        [np.stack([size == 2, size == 3, tenure == 2]), np.zeros(3)]
    )
    deviation = np.stack([np.r_[row, -1], np.r_[-row.astype(float), -1]])

    def solve(required):
        result = scipy.milp(
            [0, -1, 0, 0, 4],
            options={"threads": 1},
            integrality=[1, 1, 1, 1, 0],
            constraints=[
                scipy.LinearConstraint(controls, 1, 1),
                scipy.LinearConstraint(deviation, -np.inf, [target, -target]),
                scipy.LinearConstraint([[0, 1, 0, 0, 0]], required, 1),
            ],
        )
        assert result.success
        return result.x

    np.testing.assert_allclose(solve(0), [1, 0, 0, 1, 0])
    np.testing.assert_allclose(solve(1), [0, 1, 1, 0, 1])


@pytest.mark.parametrize(
    "renters, penalties",
    [(0, [4, 1, 0]), (1, [4, 2, 1]), (np.int64(24), [4, 2, 1]), (25, [4, 4, 4])],
)
def test_penalty_schedule_uses_published_renters(renters, penalties):
    assert [weight(renters, s) for s in ("four", "mild", "skip")] == penalties


@pytest.mark.parametrize("invalid", [True, -1, 4.5, None])
def test_unreported_renter_count_is_not_a_zero(invalid):
    with pytest.raises(ValueError, match="nonnegative"):
        weight(invalid, "skip")


def test_unknown_penalty_schedule():
    with pytest.raises(ValueError, match="schedule"):
        weight(0, "missing")


@pytest.fixture
def households():
    # Two owners, five rental profiles (one per bedroom class), a larger rental.
    m = np.zeros((54, 8), dtype=int)
    m[5, :2] = 1
    m[6, 2:] = 1
    m[7, [2, 4]] = 1
    m[12:17, 2:7] = np.eye(5)
    m[34, [0, 2, 5, 7]] = 1
    m[36] = 2 - m[34]
    m[36, -1] += 1
    costs = np.array([20.0, 5000.0, 550.0, 580.0, 510.0, 520.0, 530.0, 3000.0])
    w = np.array([0.6, 1.4, 0.4, 0.9, 0.8, 1.1, 0.8, 1.0])
    base = np.array([1, 1, 0, 1, 1, 1, 1, 1])
    return m, costs, w, base


def test_bounds_match_direct_measures_over_all_small_selections(households):
    m, costs, w, base = households
    # Each column is a binary decision for one copy. Group denominators vary.
    columns = np.repeat(np.arange(8), 2)
    rows, lo, hi = bounds(m, costs, w, base, columns)
    choices = np.array(list(product(range(3), repeat=8)))
    copies = choices[:, columns] > np.tile([0, 1], 8)
    result = copies @ rows.T
    allowed = ((result >= lo - 1e-9) & (result <= hi + 1e-9)).all(1)

    def share(values, group):
        x = values[..., group]
        return x / np.maximum(x.sum(-1, keepdims=True), 1)

    ok = np.ones(len(choices), bool)
    for group in (slice(0, 2), slice(2, 7)):
        ok &= choices[:, group].sum(1) > 0
        target = share(w, group)
        initial = share(base, group)
        live = share(choices, group)
        children = m[34, group]
        ok &= (
            abs((live - target) @ children) <= abs((initial - target) @ children) + 1e-9
        )
        if group.start == 2:
            detached = m[7, group]
            ok &= (
                abs((live - target) @ detached)
                <= abs((initial - target) @ detached) + 1e-9
            )
            # One profile in each bedroom class makes these the bedroom frequencies.
            ok &= abs(live - target).sum(1) <= abs(initial - target).sum() + 1e-9
            ok &= abs((live - initial) @ costs[group]) <= 10 + 1e-9
    assert ok.any() and not ok.all()
    np.testing.assert_array_equal(allowed, ok)


def test_renter_mean_shift_includes_ten_dollar_boundary(households):
    m, costs, w, base = households
    m[:, 3] = m[:, 2]
    costs[3] = costs[2] + 10
    base[:] = 0
    base[2] = 1
    cols = np.array([3, 2, 7])

    def can_select():
        rows, lo, hi = bounds(m, costs, w, base, cols)
        return ((rows[:, 0] >= lo - 1e-9) & (rows[:, 0] <= hi + 1e-9)).all()

    assert can_select()
    costs[3] += 1
    assert not can_select()


@pytest.mark.parametrize("shift", [-11, -10, 10, 11])
def test_two_person_owner_limit_applies_to_mean_not_individual_costs(households, shift):
    m, costs, w, base = households
    m[:, 1] = m[:, 0]
    costs[:2] = [500, 500 + 2 * shift]
    base[:] = 0
    base[0] = 2
    columns = np.array([0, 0, 1])
    rows, lo, hi = bounds(
        m, costs, w, base, columns, protect_owner_cost=True, tighten_counts=True
    )
    for choice, allowed in [([1, 1, 0], True), ([1, 0, 1], abs(shift) == 10)]:
        values = rows @ choice
        assert bool(((lo - 1e-9 <= values) & (values <= hi + 1e-9)).all()) == allowed


def test_owner_cost_must_be_observed_when_protected(households):
    m, costs, w, base = households
    costs[1] = np.nan
    with pytest.raises(ValueError, match="costs"):
        bounds(m, costs, w, base, np.arange(8), protect_owner_cost=True)


@pytest.mark.parametrize("constraint", ["owner", "renter", "detached", "bedrooms"])
def test_integer_bounds_preserve_all_feasible_whole_households(constraint):
    # Two size-two profiles and a single-person profile for each tenure.
    # A 50% reference matched exactly needs an even group size.
    m = np.zeros((54, 6), dtype=int)
    m[5, :3] = 1
    m[6, 3:] = 1
    m[36] = [2, 2, 1, 2, 2, 1]
    m[12] = 1
    if constraint in {"owner", "renter"}:
        pos = 0 if constraint == "owner" else 3
        m[34, pos] = m[36, pos] = 1
    elif constraint == "detached":
        m[7, 3] = 1
    else:
        m[12:14, 3] = [0, 1]
    w = np.ones(6)
    base = np.array([2, 2, 2, 1, 1, 4])
    columns = np.repeat(np.arange(6), 6)
    costs = np.full(6, 500.0)
    rows, lo, hi = bounds(
        m, costs, w, base, columns, protect_owner_cost=True, tighten_counts=True
    )
    assert (lo[-1], hi[-1]) == (2, 4)
    # Compare the projected range against direct enumeration with just
    # the original rows. The interior odd count must still be rejected.
    admissible = set()
    for rentals in range(7):
        for owners_a, renters_a in product(range(7 - rentals), range(rentals + 1)):
            y = np.array(
                [
                    owners_a,
                    6 - rentals - owners_a,
                    rentals,
                    renters_a,
                    rentals - renters_a,
                    6 - rentals,
                ]
            )
            copies = y[columns] > np.tile(np.arange(6), 6)
            values = rows @ copies
            ok = (lo - 1e-9 <= values) & (values <= hi + 1e-9)
            assert ok.all() == ok[:-1].all()
            if ok.all():
                admissible.add(rentals)
    assert admissible == {2, 4}


def test_exact_margin_with_insufficient_binary_copies_is_rejected(households):
    m, costs, w, base = households
    with pytest.raises(ValueError, match="shortlist"):
        bounds(m, costs, w, base, np.arange(3), tighten_counts=True)


@pytest.mark.parametrize("n", range(1, 7))
def test_minimum_bedroom_distance_matches_exhaustive_allocations(n):
    allocations = np.array(
        [row for row in product(range(n + 1), repeat=5) if sum(row) == n]
    )
    for shares in ([1, 0, 0, 0, 0], [0.2] * 5, [0.0, 0.05, 0.35, 0.4, 0.2]):
        ref = np.array(shares)
        expected = np.abs(allocations - n * ref).sum(axis=1).min() / 2
        distance = study["_minimum_bedroom_distance"](np.array([n]), ref)
        assert distance[0] == pytest.approx(expected)


def test_empty_reference_has_no_invented_rate_or_cost(households):
    m, costs, w, base = households
    base[:-1] = 0
    rows, lo, hi = bounds(m, costs, w, base, np.arange(8))
    assert rows.shape == (0, 8) and not lo.size and not hi.size


@pytest.mark.parametrize("tenure", [1, 2])
@pytest.mark.parametrize("size", range(1, 8))
def test_all_sizes_keep_occupied_groups_and_cost_boundaries(size, tenure):
    m = np.zeros((54, 5), dtype=int)
    m[4 + tenure] = m[12] = 1
    m[36] = size
    costs = np.array([500, 480, 520, 479, 521])
    base = np.array([2, 0, 0, 0, 0])
    cols = np.array([0, 0, 1, 2, 3, 4])
    rows, lo, hi = all_sizes(m, costs, np.ones(5), base, cols)
    for other, passes in enumerate((False, True, True, True, False, False)):
        x = np.zeros(len(cols))
        if other:
            x[0] = x[other] = 1
        values = rows @ x
        assert bool(((lo - 1e-8 <= values) & (values <= hi + 1e-8)).all()) == passes


def test_cost_limits_use_realized_denominators_and_separate_tenures():
    # Higher owner cost and lower rental cost can cancel in a pooled mean.
    # The sixth candidate is in a previously unoccupied size.
    m = np.zeros((54, 6), dtype=int)
    m[5, :3] = m[6, 3:] = 1
    m[36] = [5, 5, 5, 5, 5, 6]
    costs = np.array([0, 60, 45, 100, 89, 1800])
    base = np.array([2, 1, 0, 1, 0, 0])
    cols = np.repeat(np.arange(6), 3)
    rows, lo, hi = all_sizes(m, costs, np.ones(6), base, cols)
    choices = np.array(list(product(range(4), repeat=6)))
    selected = choices[:, cols] > np.tile(np.arange(3), 6)
    actual = selected @ rows.T
    passed = ((actual >= lo - 1e-8) & (actual <= hi + 1e-8)).all(axis=1)
    expected = np.ones(len(choices), bool)
    for group, mean in [(slice(0, 3), 20), (slice(3, 5), 100)]:
        n = choices[:, group].sum(axis=1)
        expected &= n > 0
        expected &= abs(choices[:, group] @ costs[group] - n * mean) <= n * 10
    assert expected.any() and not expected.all()
    np.testing.assert_array_equal(passed, expected)


@pytest.mark.parametrize("bad", ["cost", "size", "tenure", "missing"])
def test_other_sizes_reject_invalid_inputs_or_missing_support(households, bad):
    m, costs, w, base = households
    cols = np.arange(8)
    if bad == "cost":
        costs[-1] = np.nan
    elif bad == "size":
        m[36, -1] = 8
    elif bad == "tenure":
        m[5, -1] = 1
    else:
        cols = cols[:-1]
    with pytest.raises(ValueError):
        all_sizes(m, costs, w, base, cols)


@pytest.mark.parametrize(
    "issue", ["weights", "baseline", "bedrooms", "child", "cost", "indices"]
)
def test_invalid_protection_inputs_rejected(households, issue):
    m, costs, w, base = households
    cols = np.arange(8)
    if issue == "weights":
        w[0] = 0
    elif issue == "baseline":
        base[0] = -1
    elif issue == "bedrooms":
        m[12:17, 3] = 0
    elif issue == "child":
        m[34, 3] = 2
        m[36, 3] = 0
    elif issue == "cost":
        costs[2] = np.nan
    elif issue == "indices":
        cols[0] = 8
    with pytest.raises(ValueError):
        bounds(m, costs, w, base, cols)
