"""Whole adult rows, regional conditioning and paired sampling."""

from pathlib import Path
from runpy import run_path

import numpy as np
import pandas as pd
import pytest

pilot = run_path(str(Path(__file__).parents[1] / "scripts" / "quebec_joint_adults.py"))
RegionalAdultCART = pilot["RegionalAdultCART"]


@pytest.fixture
def frames():
    def person(i, age, gender, degree):
        return dict(
            PR=24,
            TENUR=1,
            AGEGRP=age,
            GENDER=gender,
            MARSTH=2,
            HDGREE=degree,
            LFACT=1,
            WRKACT=11,
            TOTINC=i * 100,
        )

    train = []
    for i in range(24):
        region = 462 if i < 12 else 999
        for gender in [1, 2]:
            train.append(
                dict(
                    person(i, 6, gender, 7 if region == 462 else 2),
                    HH_ID=i,
                    CMA=region,
                    n=2,
                )
            )
    people = []
    for i in range(12):
        for j in range(2):
            k = 2 * i + j
            row = person(k, [4, 6, 8][i // 4], 1 + i % 2, 7 if i % 4 < 2 else 2)
            people.append(
                dict(
                    row,
                    synthetic_person_id=k,
                    synthetic_household_id=i,
                    household_size=2,
                )
            )
    return pd.DataFrame(train), pd.DataFrame(people, index=np.arange(101, 125))


@pytest.mark.parametrize(("region", "degree"), [(462, 7), (999, 2)])
def test_shared_tree_draws_whole_regional_pairs(frames, region, degree):
    train, people = frames
    model = RegionalAdultCART(train, minimum_leaf=1)
    result, stats = model.draw(people, region=region, rng=np.random.default_rng(33))
    assert stats["pair_depth_0"] == 12
    assert stats["restored"] == 0
    assert result.synthetic_person_id.equals(people.synthetic_person_id)
    assert result.synthetic_household_id.equals(people.synthetic_household_id)
    assert result.groupby("synthetic_household_id").GENDER.nunique().eq(2).all()
    assert result.HDGREE.eq(degree).all()
    assert result.AGEGRP.eq(6).all()
    fields = ["GENDER", "HDGREE", "AGEGRP", "TOTINC"]
    assert set(result[fields].itertuples(index=False, name=None)) <= set(
        people[fields].itertuples(index=False, name=None)
    )
    pd.testing.assert_frame_equal(
        result, model.draw(people, region=region, rng=np.random.default_rng(33))[0]
    )


def test_insufficient_pairs_preserve_originals(frames):
    train, people = frames
    model = RegionalAdultCART(train, minimum_leaf=1)
    result, stats = model.draw(
        people, region=999, rng=np.random.default_rng(1), minimum=13
    )
    assert stats["unsupported"] == 12
    pd.testing.assert_frame_equal(result, people)


def test_joint_draw_permits_matching_gender_and_keeps_children(frames):
    train, people = frames
    train["GENDER"] = 1
    child = people.iloc[[0]].assign(AGEGRP=1, synthetic_person_id=50, MARSTH=1)
    people = pd.concat([people, child], ignore_index=True)
    people.loc[people.synthetic_household_id.eq(0), "household_size"] = 3
    model = RegionalAdultCART(train, minimum_leaf=1)
    result, stats = model.draw(people, region=999, rng=np.random.default_rng(2))
    assert stats["unsupported"] == 1
    assert result.iloc[-1].equals(people.iloc[-1])
    assert result.iloc[2:-1].GENDER.eq(1).all()
    assert (
        not result.loc[result.AGEGRP.ge(3)]
        .duplicated(["synthetic_household_id", "TOTINC"])
        .any()
    )


def test_nonpaired_profiles_use_the_regional_tree(frames):
    train, people = frames
    train["MARSTH"] = 1
    people["MARSTH"] = 1
    people["household_size"] = 1
    people["synthetic_household_id"] = people.synthetic_person_id
    model = RegionalAdultCART(train, minimum_leaf=1)
    draws = [
        model.draw(people, region=r, rng=np.random.default_rng(3))[0]
        for r in (462, 999)
    ]
    assert draws[0].HDGREE.mean() > draws[1].HDGREE.mean()


def test_joint_draw_rejects_invalid_inputs(frames):
    train, people = frames
    with pytest.raises(ValueError, match="complete"):
        RegionalAdultCART(train.iloc[1:])
    model = RegionalAdultCART(train, minimum_leaf=1)
    with pytest.raises(ValueError, match="membership"):
        model.draw(people.iloc[1:], region=999, rng=np.random.default_rng())
    with pytest.raises(ValueError, match="repeated"):
        model.draw(people.assign(TOTINC=1), region=999, rng=np.random.default_rng())
    with pytest.raises(ValueError, match="region"):
        model.draw(people, region=123, rng=np.random.default_rng())


def test_split_preserves_complete_households(frames):
    train, _ = frames
    a, b = pilot["split_households"](train)
    assert set(a.HH_ID).isdisjoint(b.HH_ID)
    assert len(b) == 12
    assert a.groupby("HH_ID").size().eq(2).all()
    pd.testing.assert_frame_equal(
        b,
        pilot["split_households"](train.sample(frac=1, random_state=42))[
            1
        ].sort_index(),
    )


def test_conservative_bedroom_screen(frames):
    _, people = frames
    h = people.drop_duplicates("synthetic_household_id")[
        ["synthetic_household_id", "household_size"]
    ].assign(NOS=1, BEDRM=1)
    people["MARSTH"] = 1
    people.loc[people.synthetic_household_id.eq(1), "AGEGRP"] = 3
    people.loc[people.synthetic_household_id.eq(2), "MARSTH"] = 2
    h.loc[h.synthetic_household_id.eq(3), "NOS"] = 0
    h.loc[h.synthetic_household_id.eq(4), "BEDRM"] = 8
    h.loc[h.synthetic_household_id.eq(5), "BEDRM"] = 2
    flags = pilot["bedroom_shortfalls"](h, people)
    assert set(h.loc[flags, "synthetic_household_id"]) == {0, 6, 7, 8, 9, 10, 11}
    with pytest.raises(ValueError, match="linked"):
        pilot["bedroom_shortfalls"](h, people.iloc[1:])


def bedroom_tables(rosters):
    households = []
    members = []
    for key, (bedrooms, suitable, rows) in enumerate(rosters):
        households.append(
            dict(
                synthetic_household_id=key,
                household_size=len(rows),
                BEDRM=bedrooms,
                NOS=suitable,
            )
        )
        for age, gender, status in rows:
            members.append(
                dict(
                    synthetic_household_id=key, AGEGRP=age, GENDER=gender, MARSTH=status
                )
            )
    return pd.DataFrame(households), pd.DataFrame(members)


@pytest.mark.parametrize(
    ("ages", "genders", "expected"),
    [
        ((2, 2), (1, 2), True),
        ((2, 2), (2, 2), False),
        ((1, 2), (1, 2), True),
        ((1, 1), (1, 2), False),
        ((1, 3), (1, 2), True),
        ((3, 3), (1, 1), False),
        ((1, 1, 2, 2), (1, 2, 1, 1), False),
        ((2, 2, 2, 2), (1, 2, 1, 1), True),
        ((2, 2), (1, 8), False),
        ((2, 88), (1, 2), False),
    ],
)
def test_sharing_respects_grouped_ages_and_missing_values(ages, genders, expected):
    rows = [(7, 1, 2), (8, 1, 2)] + [
        (age, gender, 1) for age, gender in zip(ages, genders, strict=True)
    ]
    h, p = bedroom_tables([(len(rows) // 2, 1, rows)])
    flags = pilot["bedroom_suitability_flags"](h, p)
    assert not flags.capacity.any()
    assert bool(flags.sharing.iloc[0]) is expected
    assert not flags.reverse.any()


def test_bedroom_screen_keeps_ids_linkage_and_order():
    parent = (5, 1, 1)
    couple = [(6, 1, 2), (6, 2, 2)]
    kids = [(2, 1, 1), (2, 2, 1)]
    h, p = bedroom_tables(
        [
            (1, 1, [parent, parent]),
            (2, 1, couple + kids),
            (0, 1, [parent]),
            (2, 0, [parent, kids[0], kids[0]]),
            (1, 1, couple),
        ]
    )
    h = h.iloc[::-1]
    p = p.sample(frac=1, random_state=7)
    before = p.copy()
    screen = pilot["screen_bedroom_candidates"]
    kept, members, audit = screen(h, p)
    assert kept.synthetic_household_id.tolist() == [4, 3, 2]
    assert audit.index.equals(h.index)
    assert audit.loc[3, "reverse"] and not audit.loc[3, "excluded"]
    assert audit.loc[0, "capacity"] and audit.loc[1, "sharing"]
    pd.testing.assert_frame_equal(
        members, p.loc[p.synthetic_household_id.isin([2, 3, 4])]
    )
    kept, members, audit = screen(h, p, include_reverse=True)
    assert kept.synthetic_household_id.tolist() == [4, 2]
    assert set(members.synthetic_household_id) == {2, 4}
    assert audit.excluded.sum() == 3
    pd.testing.assert_frame_equal(before, p)


def test_ambiguous_rosters_keep_original_capacity_rule():
    h, p = bedroom_tables(
        [
            (1, 1, [(4, 1, 4), (88, 8, 8)]),
            (1, 1, [(3, 2, 2), (2, 1, 1)]),
            (5, 1, [(6, 1, 1)] * 6),
            (8, 0, [(6, 1, 1)] * 2),
            (5, 0, [(2, 1, 1)] * 6 + [(6, 1, 1)]),
            (2, 0, [(6, 1, 1), (1, 1, 1), (1, 2, 1)]),
            (5, 0, [(4, 2, 1)] * 5),
        ]
    )
    result = pilot["bedroom_suitability_flags"](h, p)
    assert result.capacity.tolist() == [True, False, False, False, False, False, False]
    assert not result.sharing.any()
    assert result.reverse.tolist() == [False] * 6 + [True]


def candidate_draw(rosters):
    h, p = bedroom_tables(rosters)
    for table in (h, p):
        table["synthetic_household_id"] += 1
        table["TENUR"] = 1
    h["SHELCO"] = 800
    p["synthetic_person_id"] = np.arange(1, len(p) + 1)
    p["TOTINC"] = 12000
    return h, p


def test_replenishment_preserves_originals_and_adds_only_novel_linked_draws():
    couple = [(5, 1, 2), (6, 2, 2)]
    child = (2, 1, 1)
    h, p = candidate_draw([(1, 1, couple)])
    hh, pp = candidate_draw(
        [
            (1, 1, couple[::-1]),
            (1, 1, couple + [child]),
            (2, 1, couple + [child]),
            (2, 1, [child, *couple]),
            (2, 1, couple + [child, (2, 2, 1)]),
            (1, 0, couple + [child]),
        ]
    )
    hh["SHELCO"] += 300
    pp["TOTINC"] += 9000
    pp = pp.sample(frac=1, random_state=71)
    original = pp.copy()
    add = pilot["replenish_bedroom_candidates"]
    homes, members, audit = add(h, p, hh, pp)
    assert audit.capacity.tolist() == [False, True, False, False, False, False]
    assert audit.sharing.tolist() == [False] * 4 + [True, False]
    assert audit.duplicate.tolist() == [True, False, False, True, False, False]
    assert audit.new_household_id.dropna().tolist() == [4, 7]
    assert homes.synthetic_household_id.tolist() == [1, 4, 7]
    assert members.synthetic_person_id.is_unique
    assert members.groupby("synthetic_household_id").size().to_dict() == {
        1: 2,
        4: 3,
        7: 3,
    }
    assert homes.NOS.tolist() == [1, 1, 0]
    pd.testing.assert_frame_equal(members.iloc[: len(p)], p)
    pd.testing.assert_frame_equal(homes.iloc[: len(h)], h)
    pd.testing.assert_frame_equal(pp, original)
    # Replaying the same input cannot manufacture any further candidates.
    again, people, repeated = add(homes, members, hh, pp)
    pd.testing.assert_frame_equal(again, homes)
    pd.testing.assert_frame_equal(people, members)
    assert repeated.excluded.all()


def test_replenishment_rejects_incompatible_pools():
    roster = [(5, 1, 2), (6, 2, 2)]
    h, p = candidate_draw([(1, 1, roster)])
    add = pilot["replenish_bedroom_candidates"]
    with pytest.raises(ValueError, match="Screen the original"):
        add(h.assign(BEDRM=0), p, h, p)
    with pytest.raises(ValueError, match="matching columns"):
        add(h, p, h.drop(columns="BEDRM"), p)
    with pytest.raises(ValueError, match="unique"):
        add(h, p, h, p.assign(synthetic_person_id=1))
    with pytest.raises(ValueError, match="tenure"):
        add(h, p, h, p.assign(TENUR=2))
    with pytest.raises(ValueError, match="range exceeded"):
        add(h, p, h.assign(synthetic_household_id=np.iinfo(np.int64).max), p)
    with pytest.raises(ValueError, match="linked"):
        add(h, p, h, p.iloc[1:])
