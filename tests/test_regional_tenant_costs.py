"""Support boundaries for the offline regional renter experiment."""

from pathlib import Path
from runpy import run_path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).parents[1] / "scripts"
cells = run_path(str(SCRIPTS / "regional_tenant_costs.py"))["tenant_cost_cells"]
draw = run_path(str(SCRIPTS / "quebec_regional_generation.py"))["_draw_bundles"]
FIELDS = ["SHELCO", "VALUE", "FCOND"]


def renters(costs, **overrides):
    frame = pd.DataFrame({"SHELCO": costs})
    return frame.assign(
        HH_ID=np.arange(len(frame)),
        TENUR=2,
        PR=13,
        BEDRM=5,
        DTYPE=1,
        PRESMORTG=9,
        CONDO=0,
        SUBSIDY=8,
        VALUE=88888888,
        FCOND=99999999,
    ).assign(**overrides)


def match(h, d):
    targets, donors, levels = cells(h, d)
    return draw(targets, donors, FIELDS, levels, np.random.default_rng(141), 10)


def test_zeros_do_not_supply_a_positive_cost_match_or_the_reverse():
    targets = renters([0, 500], FCOND=[10, 20])
    donors = renters([0] * 9 + [800] * 9)
    result, fallback = match(targets, donors)
    assert fallback == 2
    pd.testing.assert_frame_equal(result, targets[FIELDS])


@pytest.mark.parametrize("changes", [{}, {"BEDRM": 1}, {"DTYPE": 3}])
def test_zero_status_survives_each_matching_level(changes):
    targets = renters([500, 0, 400], FCOND=100)
    donors = renters([0] * 10 + [800] * 10, FCOND=[20] * 10 + [30] * 10, **changes)
    result, fallback = match(targets, donors)
    assert fallback == 0
    assert result.SHELCO.tolist() == [800, 0, 800]
    assert result.FCOND.tolist() == [30, 20, 30]
    assert set(targets) == set(donors)
    assert "_zero_cost" not in donors


@pytest.mark.parametrize("column", ["SUBSIDY", "CONDO", "PRESMORTG"])
def test_existing_tenure_characteristics_remain_mandatory(column):
    target = renters([400])
    donors = renters([800] * 10, **{column: 1})
    result, fallback = match(target, donors)
    assert fallback == 1
    pd.testing.assert_frame_equal(result, target[FIELDS])


@pytest.mark.parametrize(
    "change",
    [
        {"PR": 24},
        {"TENUR": 1},
        {"HH_ID": 1},
        {"SHELCO": -1},
        {"SHELCO": np.nan},
        {"SHELCO": np.inf},
    ],
)
def test_incompatible_or_repeated_sources_fail_before_drawing(change):
    with pytest.raises(ValueError):
        match(renters([500]), renters([0] * 10, **change))


def test_adjacent_size_rental_generation_keeps_complete_eligible_dwellings():
    sample = run_path(str(SCRIPTS / "regional_tenant_costs.py"))[
        "detached_rental_profiles"
    ]
    source = renters(
        [0, 0, *range(500, 1300, 100)],
        SUBSIDY=0,
        ROOM=8,
        REPAIR=1,
        BUILT=3,
        NOS=1,
        household_size=[6, 6, 7] + [5] * 7,
        BEDRM=[3, 5] + [4] * 8,
    ).drop(columns="HH_ID")
    extra = pd.concat(
        [
            source.iloc[:1].assign(**{field: value})
            for field, value in [
                ("PR", 24),
                ("household_size", 4),
                ("household_size", 8),
                ("TENUR", 1),
                ("SUBSIDY", 8),
                ("CONDO", 1),
                ("PRESMORTG", 0),
                ("DTYPE", 2),
            ]
        ]
    )
    result = sample(pd.concat([source, extra]), province=13)
    pd.testing.assert_frame_equal(result, source.assign(household_size=6))
    assert source.household_size.iloc[2] == 7
    with pytest.raises(ValueError, match="Insufficient"):
        sample(source.iloc[1:], province=13)
    with pytest.raises(ValueError, match="without IDs"):
        sample(source.assign(HH_ID=np.arange(len(source))), province=13)
    with pytest.raises(ValueError, match="dwelling fields"):
        sample(source.drop(columns="BEDRM"), province=13)
    with pytest.raises(ValueError, match="complete"):
        sample(source.assign(BEDRM=np.nan), province=13)
    with pytest.raises(ValueError, match="distinct"):
        sample(
            pd.concat([source, source.iloc[:1].assign(household_size=5)]), province=13
        )
    with pytest.raises(ValueError, match="costs"):
        sample(source.assign(SHELCO=-1), province=13)
