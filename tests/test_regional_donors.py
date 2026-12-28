"""Synthetic support and exclusion cases for the large-household pilot."""

from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

pilot = run_path(str(Path(__file__).parents[1] / "scripts" / "regional_donors.py"))
applicability = pilot["child_applicability"]
pattern = pilot["adult_pattern"]
templates = pilot["supported_renter_templates"]
draw = pilot["distinct_child_profiles"]

CHILD = (0, "child")
ADULT = (2, "2")
SIX = (CHILD,) * 4 + (ADULT,) * 2
SUPPORT = {CHILD: 5, ADULT: 2}


def member(child=False, **changes):
    return {
        "PR": "13",
        "TENUR": "2",
        "HH_ID": "a",
        "AGEGRP": "88",
        "MARSTH": "1" if child else "2",
        "HDGREE": "99" if child else "88",
        "LFACT": "99" if child else "14",
        "WRKACT": "99" if child else "12",
        **changes,
    }


def test_applicability_does_not_require_or_fill_missing_ages():
    roster = [member(True) for _ in range(5)] + [member(), member()]
    assert pattern(roster) == ("2", "2")
    assert all(p["AGEGRP"] == "88" for p in roster)
    assert applicability(member(True, AGEGRP="2")) is True
    assert applicability(member(AGEGRP="3")) is False
    assert pattern([member(MARSTH="3"), member(MARSTH="4"), *roster[:5]]) == (
        "3",
        "other",
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"HDGREE": "99"},
        {"LFACT": "99"},
        {"WRKACT": "99"},
        {"AGEGRP": "2"},
        {"HDGREE": "9"},
        {"LFACT": "15"},
        {"WRKACT": "13"},
        {"AGEGRP": "14"},
    ],
)
def test_conflicting_or_out_of_range_fields_give_no_support(changes):
    row = member(**changes)
    assert applicability(row) is None
    assert pattern([row, member(), *[member(True) for _ in range(5)]]) is None


def test_refuse_incomplete_or_unlinked_patterns():
    assert applicability(member(True, AGEGRP="3")) is None
    assert pattern([member(True)] * 7) is None
    assert pattern([member(MARSTH="8"), *[member(True)] * 6]) is None
    with pytest.raises(ValueError, match="seven-record"):
        pattern([member()] * 6)
    for field in ("PR", "TENUR", "HH_ID"):
        with pytest.raises(ValueError, match="consistent"):
            pattern([member(**{field: "different"}), *[member()] * 6])


def test_only_transfer_supported_same_tenure_slots_in_nearest_size_order():
    five = (CHILD,) * 3 + ((3, "2"),) * 2
    counts = {**SUPPORT, (3, "2"): 2}
    donor = {("5", "2"): [five], ("6", "1"): [SIX]}
    assert templates([("2", "2")], donor, counts) == [(CHILD, CHILD, *five)]
    donor["6", "2"] = [SIX]
    assert templates([("2", "2")], donor, counts) == [(CHILD, *SIX)]
    assert templates([("2", "other")], donor, counts) == []
    assert templates([("2", "2")], donor, {CHILD: 5, ADULT: 1}) == []
    assert templates([("2", "2")], donor, {CHILD: 4, ADULT: 2}) == []
    assert templates([("2", "2")], donor, {}) == []


def test_reject_direct_support_or_invalid_templates():
    with pytest.raises(ValueError, match="existing"):
        templates([], {("7", "2"): [(CHILD, *SIX)]}, SUPPORT)
    with pytest.raises(ValueError, match="adult status"):
        templates([("8",)], {}, SUPPORT)
    with pytest.raises(ValueError, match="sizes"):
        templates([("2",)], {("5", "2"): [SIX]}, SUPPORT)
    with pytest.raises(ValueError, match="age bands"):
        templates([("2",)], {("6", "2"): [((0, "2"), *SIX[1:])]}, SUPPORT)


def test_sample_distinct_whole_profiles_reproducibly():
    pool = [("a", "10"), ("b", "10"), ("c", "01")]
    weights = np.array([1.0, 2.0, 3.0])
    first = draw(pool, weights, 2, np.random.default_rng(4401))
    assert len(set(first)) == 2 and set(first) <= {0, 1, 2}
    np.testing.assert_array_equal(
        first, draw(pool, weights, 2, np.random.default_rng(4401))
    )
    assert not len(draw([], np.array([]), 0, np.random.default_rng(4402)))
    for bad in ([np.nan], [0.0], [-1.0], [np.inf], [1.0, 1.0]):
        with pytest.raises(ValueError, match="support"):
            draw(pool[:1], np.array(bad), 1, np.random.default_rng(0))
    for profiles in (pool[:1], [pool[0], pool[0]]):
        with pytest.raises(ValueError, match="support"):
            draw(profiles, np.ones(len(profiles)), 2, np.random.default_rng(0))


def test_four_person_extension_requires_the_complete_adult_slot_pattern():
    four = (CHILD, (1, "other"), (2, "3"), (2, "3"))
    five = ((0, "child"), (0, "child"), (2, "other"), (2, "3"), (2, "3"))
    released = [("3", "3", "other")]
    sources = {("4", "2"): [four]}
    counts = {CHILD: 4, (1, "other"): 1, (2, "3"): 2}
    assert templates(released, sources, counts) == []
    assert templates(released, sources, counts, include_four=True) == [
        (CHILD, CHILD, CHILD, *four)
    ]
    assert not templates(released, sources, {**counts, (2, "3"): 1}, include_four=True)
    assert not templates(released, sources, {**counts, CHILD: 3}, include_four=True)
    assert not templates(released, {("4", "1"): [four]}, counts, include_four=True)
    sources["5", "2"] = [five]
    counts[2, "other"] = 1
    assert templates(released, sources, counts, include_four=True) == [
        (CHILD, CHILD, *five)
    ]


def response_group(index, code="00", size=4):
    return [
        member(child=i >= 2, HH_ID=str(index), MTNEN=code[0], MTNFR=code[1])
        for i in range(size)
    ]


def test_child_agreement_uses_ten_eligible_households_per_flag_pair():
    rates = pilot["child_agreement_rates"]
    rows = [response_group(i) for i in range(9)]
    assert rates(rows) == {}
    rows.append(response_group(9, size=7))
    rows[-1][-1]["MTNEN"] = "1"
    # The seven-person household still has one vote.
    assert rates(rows) == {"00": 0.9}
    rows.extend(response_group(i, "10") for i in range(10, 19))
    assert rates(rows) == {"00": 0.9}
    rows.append(response_group(19, "10"))
    assert rates(rows) == {"00": 0.9, "10": 1.0}


def test_ambiguous_or_incomplete_rosters_do_not_inform_agreement():
    rows = [response_group(i) for i in range(14)]
    rows[9][0]["MTNFR"] = "1"
    rows[10][2]["MTNEN"] = "8"
    rows[11][0]["LFACT"] = "99"
    rows[12] = [rows[12][0]] * 4
    rows[13] = [rows[13][2]] * 4
    assert pilot["child_agreement_rates"](rows) == {}


def test_reject_duplicate_or_mixed_sources_for_agreement():
    for other in (response_group(0), response_group(1, size=3)):
        with pytest.raises(ValueError):
            pilot["child_agreement_rates"]([response_group(0), other])
    for key, value in [("PR", "24"), ("HH_ID", "x"), ("TENUR", "1")]:
        group = response_group(1)
        group[0][key] = value
        with pytest.raises(ValueError):
            pilot["child_agreement_rates"]([response_group(0), group])
    other = [dict(p, PR="24") for p in response_group(1)]
    with pytest.raises(ValueError):
        pilot["child_agreement_rates"]([response_group(0), other])


def test_child_draw_prefers_larger_sources_and_keeps_whole_profiles():
    pool = [(str(i),) for i in range(11)]
    rng = np.random.default_rng(41)
    kwargs = {
        "profiles": pool,
        "sizes": [6, 6, 5, 5, 5, 4, 4, 4, 4, 4, 4],
        "responses": ["10"] * 4 + ["01", "10"] + ["00"] * 5,
        "weights": np.ones(len(pool)),
        "count": 5,
        "rates": {"00": 1.0, "10": 1.0, "01": 1.0},
        "rng": rng,
    }
    sample = pilot["renter_child_indices"]
    assert set(sample(**kwargs, adult_response="00")) == set(range(6, 11))
    assert set(sample(**kwargs, adult_response="10")) == {0, 1, 2, 3, 5}
    for response in ["01", "mixed", "11"]:
        selected = sample(**kwargs, adult_response=response)
        assert len(set(selected)) == 5
        assert all(i < 5 for i in selected[:4])
        assert selected[4] >= 5
    kwargs["sizes"] = [6] * len(pool)
    with pytest.raises(ValueError, match="fifth child"):
        sample(**kwargs, adult_response="mixed")
    kwargs["profiles"] = [pool[0]] * len(pool)
    with pytest.raises(ValueError, match="distinct"):
        sample(**kwargs, adult_response="10")


def test_fractional_renter_references_use_whole_household_units():
    refs = pilot["renter_reference_rows"]
    args = (
        np.array([5, 6, 6, 7, 7, 7]),
        np.array([0, 0, 4, 5, 3, 4]),
        np.array([2, 2, 2, 2, 2, 1]),
        np.array([200, 0, 800, 300, 900, 0]),
    )
    flags = np.array(
        [[5, 4, 6, 0, 3, 0], [0, 0, 0, 0, 4, 0], [0] * 6, [0, 2, 0, 7, 0, 7]]
    )
    broad = refs(*args)
    joint = refs(*args, flags)
    assert not joint[:, [0, 5]].any()
    assert len(broad) == 5
    assert len(joint) == 6
    assert all(any(np.array_equal(r, j) for j in joint) for r in broad)
    fractional = np.array([1, 3, 0.5, 2, 5, 1])
    np.testing.assert_allclose(sorted(joint @ fractional), [0.5, 1, 2, 3, 3.5, 7])
    with pytest.raises(ValueError, match="response"):
        refs(*args, flags[:3])
    with pytest.raises(ValueError, match="response"):
        refs(*args, flags + 1)
    with pytest.raises(ValueError, match="sizes"):
        refs(args[0], args[0] + 1, *args[2:])


def test_renter_references_count_locally_identical_rows_once():
    refs = pilot["renter_reference_rows"]
    args = (
        np.array([6, 6, 7, 7]),
        np.array([4, 4, 5, 0]),
        np.full(4, 2),
        np.array([0, 100, 0, 0]),
    )
    flags = np.array([[5, 6, 0, 7], [0] * 4, [0] * 4, [1, 0, 7, 0]])
    weights = np.array([1.5, 0, 2.5, 0])
    support = weights > 0
    # The only supported renters of each size both have zero cost and
    # two adults. The seven-person household also has a single flag pair.
    broad = refs(*args, support=support)
    joint = refs(*args, flags, support=support)
    assert broad.shape == (2, 4)
    assert joint.shape == (3, 4)
    assert not joint[:, ~support].any()
    np.testing.assert_allclose(sorted(broad @ weights), [1.5, 2.5])
    np.testing.assert_allclose(sorted(joint @ weights), [0.25, 1.5, 2.5])
    np.testing.assert_array_equal(support, weights > 0)
    np.testing.assert_array_equal(
        refs(*args, flags, support=np.ones(4, bool)), refs(*args, flags)
    )
    assert refs(*args, flags, support=np.zeros(4, bool)).shape == (0, 4)


@pytest.mark.parametrize(
    "support", [np.array([True]), np.array([[True, False]]), np.array([0, 1])]
)
def test_renter_references_require_an_aligned_boolean_mask(support):
    with pytest.raises(ValueError, match="boolean support"):
        pilot["renter_reference_rows"](
            np.array([6, 7]),
            np.array([3, 3]),
            np.array([2, 2]),
            np.array([500, 600]),
            support=support,
        )


def test_owner_layout_matches_full_adult_pattern_before_borrowing():
    match = pilot["supported_owner_templates"]
    roster = [member(child=i < 4, TENUR="1") for i in range(6)]
    owners = pattern(roster, size=6)
    assert owners == ("2", "2")
    assert pattern([*roster[:5], member(TENUR="1", MARSTH="8")], size=6) is None
    old = (3, "2")
    five = (CHILD,) * 3 + (old, old)
    seven = (CHILD,) * 5 + (ADULT, old)
    layouts = {("6", "2"): [SIX], ("7", "1"): [seven], ("5", "1"): [five]}
    counts = {**SUPPORT, old: 2}
    choices = match(owners, layouts, counts)
    assert choices == [(CHILD, *five), seven[1:]]
    assert match(owners, layouts, {**counts, old: 1}) == [seven[1:]]
    assert match(owners, layouts, {**counts, CHILD: 3}) == []
    assert match(("3", "3"), layouts, counts) == []
    layouts["6", "1"] = [SIX]
    assert match(owners, layouts, counts) == [SIX]
    with pytest.raises(ValueError, match="adult status"):
        match(("2",) * 7, layouts, counts)


def test_owner_agreement_uses_only_local_five_to_seven_person_homes():
    rates = pilot["child_agreement_rates"]
    rows = [
        [dict(p, TENUR="1") for p in response_group(i, size=5 + i % 3)]
        for i in range(10)
    ]
    assert rates(rows[:9], tenure="1") == {}
    assert rates(rows, tenure="1") == {"00": 1.0}
    with pytest.raises(ValueError):
        rates([*rows, rows[0][:4]], tenure="1")
    with pytest.raises(ValueError):
        rates([*rows, response_group(11, size=6)], tenure="1")


def test_owner_distribution_counts_households_once_before_choosing_layouts():
    distribution = pilot["owner_layout_distribution"]

    def home(i, children, **changes):
        return [
            member(child=j < children, TENUR="1", HH_ID=str(i), **changes)
            for j in range(6)
        ]

    other = (2, "other")
    two = (CHILD,) * 2 + (ADULT,) * 4
    layouts = {("6", "1"): [SIX, SIX, two]}
    counts = {CHILD: 5, ADULT: 4, other: 1}
    records = [home(1, 4), home(2, 2), home(3, 2, MARSTH="8"), home(4, 5)]
    options, p = distribution(records, layouts, counts)
    assert options == [[SIX, SIX], [two]]
    np.testing.assert_allclose(p, [1 / 3, 2 / 3])
    with pytest.raises(ValueError, match="No supported"):
        distribution([home(1, 5)], layouts, counts)
    for additional in [home(1, 4), home(5, 4, PR="24"), response_group(6, size=6)]:
        with pytest.raises(ValueError, match="distinct owner"):
            distribution([*records, additional], layouts, counts)
