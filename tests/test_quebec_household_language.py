"""Joint language draws keep linked profiles and hard composition controls."""

from pathlib import Path
from runpy import run_path

import numpy as np
import pandas as pd
import pytest

pilot = run_path(
    str(Path(__file__).parents[1] / "scripts" / "quebec_household_language.py")
)
rate = pilot["LanguageRate"]
assign = pilot["assign_joint_language"]
estimate = pilot["language_rates"]
HID = "synthetic_household_id"


def test_estimation_counts_each_home_once_without_partial_or_missing_rosters():
    records = []
    for i, pair in enumerate(["FE", "EE", "FE", "EE", "OO", "EE", "EE"]):
        for j, code in enumerate(pair):
            records.append(
                dict(
                    HH_ID=i,
                    n=2,
                    PR=24,
                    CMA=462 if i == 3 else 999,
                    DTYPE=8 if i == 5 else 1,
                    AGEGRP=88 if (i, j) == (6, 1) else 6,
                    MTNEN=8 if (i, j) == (2, 1) else int(code == "E"),
                    MTNFR=int(code == "F"),
                )
            )
    t = pd.DataFrame(records)
    assert estimate(t, minimum=2) == [rate(2, True, "10", 2, 1)]
    assert estimate(t) == []
    with pytest.raises(ValueError, match="complete"):
        estimate(t.iloc[1:])


def candidates(rows):
    homes = []
    persons = []
    for key, group in enumerate(rows):
        homes.append(
            dict(
                synthetic_household_id=key,
                household_size=len(group),
                DTYPE=1,
                PR=24,
                TENUR=1,
                SHELCO=600 + key,
            )
        )
        for j, code in enumerate(group):
            persons.append(
                dict(
                    synthetic_household_id=key,
                    synthetic_person_id=len(persons) + 1,
                    household_size=len(group),
                    TENUR=1,
                    PR=24,
                    AGEGRP=6 if j < 2 else 2,
                    GENDER=j % 2 + 1,
                    MARSTH=2 if j < 2 else 1,
                    HDGREE=6,
                    LFACT=1,
                    MTNEN=int(code[0]),
                    MTNFR=int(code[1]),
                    mt_flags=code,
                    citizenship_group="a",
                    immigration_status_group="b",
                    generation_status_group="c",
                    visible_minority_group="d",
                    EMPIN=10000 * key,
                    TOTINC=20000 * key,
                )
            )
    return pd.DataFrame(homes), pd.DataFrame(persons)


@pytest.mark.parametrize("response", ["10", "00", "11"])
def test_swaps_move_whole_people_and_preserve_slots(response):
    h, a = candidates([[response, "01"], ["01", response]])
    original = a.copy()
    b, log = assign(
        h, a, [rate(2, True, response, 10, 6)], rng=np.random.default_rng(7)
    )
    assert log.completed.item() == 1
    assert b.groupby(HID).mt_flags.nunique().eq(1).all()
    assert b[HID].ne(a[HID]).sum() == 2
    pd.testing.assert_frame_equal(a, original)
    pd.testing.assert_frame_equal(b.drop(columns=HID), a.drop(columns=HID))
    pd.testing.assert_series_equal(
        b.groupby(HID).GENDER.sum(), a.groupby(HID).GENDER.sum()
    )
    again, _ = assign(
        h, a, [rate(2, True, response, 10, 6)], rng=np.random.default_rng(7)
    )
    pd.testing.assert_frame_equal(b, again)


@pytest.mark.parametrize(
    "field,value",
    [
        ("AGEGRP", 7),
        ("HDGREE", 7),
        ("LFACT", 4),
        ("MARSTH", 1),
        ("GENDER", 2),
        ("immigration_status_group", "other"),
    ],
)
def test_incompatible_cells_cannot_exchange_members(field, value):
    h, a = candidates([["10", "01"], ["01", "10"]])
    a.loc[[0, 3], field] = value
    if field == "GENDER":
        a.loc[3, field] = 1
    b, audit = assign(h, a, [rate(2, True, "10", 10, 6)], rng=np.random.default_rng(0))
    pd.testing.assert_frame_equal(a, b)
    assert not audit.completed.item()


def test_unavailable_last_slot_cancels_entire_exchange():
    h, a = candidates([["10", "01", "01"], ["01", "10", "01"]])
    b, log = assign(h, a, [rate(3, True, "10", 10, 8)], rng=np.random.default_rng(3))
    pd.testing.assert_frame_equal(b, a)
    assert log.completed.item() == 0


def test_existing_profile_blocks_cosmetic_duplicate_and_restores_both_sides():
    h, a = candidates([["10", "01"], ["01", "10"], ["10", "10"]])
    b, log = assign(h, a, [rate(2, True, "10", 10, 8)], rng=np.random.default_rng(0))
    pd.testing.assert_frame_equal(b, a)
    assert log.duplicate_attempts.item() > 0


def test_exchange_for_three_requires_two_other_homes():
    h, a = candidates([["10", "01", "01"], ["01", "10", "01"], ["01", "01", "10"]])
    # Distinct dwelling rows permit two all-01 homes after the exchange.
    h["ROOM"] = [3, 4, 5]
    b, audit = assign(h, a, [rate(3, True, "10", 20, 9)], rng=np.random.default_rng(7))
    assert audit.completed.item() == 1
    assert audit.with_response.item() == audit.all_members.item() == 1
    assert b[HID].ne(a[HID]).sum() == 4
    assert b.groupby(HID).size().eq(3).all()
    assert b.groupby(HID).mt_flags.nunique().eq(1).all()
    pd.testing.assert_frame_equal(a.drop(columns=HID), b.drop(columns=HID))


def test_ambiguous_adult_slots_stay_fixed():
    h, a = candidates([["10", "01"], ["01", "10"]])
    a["GENDER"] = 1
    b, audit = assign(h, a, [rate(2, True, "10", 10, 8)], rng=np.random.default_rng(3))
    pd.testing.assert_frame_equal(b, a)
    assert audit.completed.item() == 0


def test_bad_inputs_rejected():
    h, a = candidates([["10", "01"], ["01", "10"]])
    rng = np.random.default_rng(3)
    with pytest.raises(ValueError, match="response group"):
        assign(h, a, [rate(2, True, "10", 3, 4)], rng=rng)
    with pytest.raises(ValueError, match="two-character"):
        assign(h, a.assign(mt_flags=10), [], rng=rng)
    with pytest.raises(ValueError, match="tenure"):
        assign(h, a.iloc[1:], [], rng=rng)
    with pytest.raises(ValueError, match="unique"):
        assign(h, a.assign(synthetic_person_id=0), [], rng=rng)
