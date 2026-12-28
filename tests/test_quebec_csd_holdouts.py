"""Offline Census benchmark denominators and missing-data handling."""

from pathlib import Path
from runpy import run_path

import pandas as pd
import pytest

pilot = run_path(str(Path(__file__).parents[1] / "scripts" / "quebec_csd_holdouts.py"))


def test_measures_use_households_and_individual_recipients_separately():
    households = pd.DataFrame(
        {
            "csd": ["A", "A", "A", "B"],
            "TENUR": [1, 1, 2, 2],
            "PRESMORTG": [0, 1, 9, 9],
            "VALUE": [250000, 88888888, 99999999, 99999999],
            "SHELCO": [0, 1200, 700, 900],
        }
    )
    persons = pd.DataFrame(
        {
            "csd": ["A"] * 6 + ["B"],
            "AGEGRP": [3, 5, 6, 7, 3, 2, 4],
            "TOTINC": [40000, -2000, 0, 88888888, 99999999, 200, 0],
        }
    )
    means = pilot["synthetic_measures"](households, persons)
    assert means.loc["A"].to_dict() == {
        "income": 19000,
        "owners": 600,
        "renters": 700,
        "mortgage": 50,
        "value": 250000,
    }
    assert means.loc["B", "renters"] == 900
    assert means.loc["B"].drop("renters").isna().all()
    with pytest.raises(ValueError, match="CSD coverage"):
        pilot["synthetic_measures"](households, persons.iloc[:-1])
    with pytest.raises(ValueError, match="tenure"):
        pilot["synthetic_measures"](households.assign(TENUR=8), persons)


def test_profile_suppression_and_ambiguous_rental_universes():
    cells = {i: ("100", "") for pair in pilot["PROFILE_ROWS"].values() for i in pair}
    cells.update({1496: ("0", ""), 1483: ("0", ""), 1489: ("", "x"), 127: ("0", "")})
    measures = pilot["profile_measures"](cells)
    assert measures == {
        "income": None,
        "value": None,
        "renters": 100,
        "mortgage": 0,
        "owners": 100,
    }
    cells[1496] = ("5", "")
    assert pilot["profile_measures"](cells)["renters"] is None
    cells[1487] = ("", "?")
    with pytest.raises(ValueError, match="1487"):
        pilot["profile_measures"](cells)
