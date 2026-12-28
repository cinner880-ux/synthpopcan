"""Held-out 2021 Québec Census Profile measures for the offline CSD pilot.

Read already validated linked tables, with the pilot's numeric PUMF fields.
No observed estimate is passed to synthesis, fitting or exchange selection.
"""

from collections.abc import Mapping
from math import isfinite

import pandas as pd

# Profile IDs for the published population base and the estimate.
PROFILE_ROWS = {
    "income": (127, 128),
    "value": (1482, 1489),
    "owners": (1482, 1487),
    "renters": (1490, 1495),
    "mortgage": (1482, 1483),
}


def profile_measures(
    cells: Mapping[int, tuple[str, str]],
) -> dict[str, float | None]:
    """Read one 2021 CSD's (C1_COUNT_TOTAL, SYMBOL) cells without imputation."""

    def number(index: int) -> float | None:
        value, symbol = cells[index]
        if symbol in {"x", "...", "..", "F"}:
            return None
        if symbol or not value or not isfinite(float(value)):
            raise ValueError(f"Review Profile characteristic {index} and its symbol.")
        return float(value)

    result: dict[str, float | None] = {}
    for name, (base, index) in PROFILE_ROWS.items():
        count = number(base)
        estimate = number(index)
        # TENUR=2 combines tenants with government or band-provided dwellings.
        if name == "renters" and number(1496) != 0:
            estimate = None
        result[name] = estimate if count is not None and count > 0 else None
    return result


def synthetic_measures(households: pd.DataFrame, persons: pd.DataFrame) -> pd.DataFrame:
    """Compute means per CSD using each measure's own reporting population."""
    if set(households["csd"]) != set(persons["csd"]):
        raise ValueError("Check household and person CSD coverage.")
    owner = households["TENUR"] == 1
    tenant = households["TENUR"] == 2
    value = households["VALUE"]
    cost = households["SHELCO"]
    mortgage = households["PRESMORTG"]
    # Québec maximum in the 2021 hierarchical PUMF guide, Table 1A.
    if (
        not (owner | tenant).to_numpy().all()
        or not cost.between(0, 2859).to_numpy().all()
    ):
        raise ValueError("Review tenure and monthly shelter costs for this pilot.")
    housing = (
        pd.DataFrame(
            {
                "csd": households["csd"],
                "value": value.where(owner & ~value.isin([88888888, 99999999])),
                "owners": cost.where(owner),
                "renters": cost.where(tenant),
                "mortgage": (100 * mortgage).where(owner & mortgage.isin([0, 1])),
            }
        )
        .groupby("csd")
        .mean()
    )
    if not isinstance(housing, pd.DataFrame):
        raise ValueError("Expected one housing row per CSD.")
    income = persons["TOTINC"]
    recipients = (persons["AGEGRP"] >= 3) & ~income.isin([0, 88888888, 99999999])
    housing["income"] = persons.loc[recipients].groupby("csd")["TOTINC"].mean()
    return housing
