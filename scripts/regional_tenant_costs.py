"""Matching cells for the offline 2021 large-renter support experiment."""

import numpy as np
import pandas as pd


def tenant_cost_cells(
    households: pd.DataFrame,
    donors: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, list[list[str]]]:
    """Keep the zero-cost category distinct at every shelter matching level.

    Use one row per dwelling from a single regional source. The calling
    experiment draws whole economic bundles with at least ten donors per
    cell and retains the input bundle if even the broadest cell is sparse.
    A zero shelter cost alone cannot identify subsidy or tenancy status.
    """
    base = ["TENUR", "PRESMORTG", "CONDO", "SUBSIDY", "_zero_cost"]
    levels = [[*base, "DTYPE", "_beds"], [*base, "DTYPE"], base]
    ids = pd.Index(donors["HH_ID"])
    if ids.hasnans or not ids.is_unique:
        raise ValueError("Supply one donor row per household.")
    if households.empty:
        raise ValueError("Supply renter households from a single province.")
    province = households["PR"].iloc[0]
    for frame in (households, donors):
        if (
            frame[["PR", "TENUR", "SHELCO"]].isna().to_numpy().any()
            or not frame["PR"].eq(province).to_numpy().all()
            or not frame["TENUR"].eq(2).to_numpy().all()
            or not np.isfinite(frame["SHELCO"].to_numpy(dtype=float)).all()
            or frame["SHELCO"].lt(0).to_numpy().any()
        ):
            raise ValueError("Check province, renter tenure and monthly shelter costs.")

    def prepare(rows: pd.DataFrame) -> pd.DataFrame:
        return rows.assign(
            _beds=rows["BEDRM"].clip(upper=4),
            _zero_cost=rows["SHELCO"].eq(0),
        )

    return prepare(households), prepare(donors), levels


def detached_rental_profiles(
    candidates: pd.DataFrame, *, province: int
) -> pd.DataFrame:
    """Return equally weighted whole dwellings for the six-person pilot.

    Supply only validated, positive-weight CART outcomes that appear in
    training, with original size and one row per distinct dwelling profile.
    The pilot's eligible keys have equal weight. Keep released zeros and
    positive costs together *only* at generation, before pricing a home.
    """
    fields = ["PR", "TENUR", "DTYPE", "SUBSIDY", "CONDO", "PRESMORTG"]
    dwelling = {
        *fields,
        "household_size",
        "ROOM",
        "BEDRM",
        "VALUE",
        "SHELCO",
        "REPAIR",
        "BUILT",
        "FCOND",
        "NOS",
    }
    if set(candidates) != dwelling or not candidates.columns.is_unique:
        raise ValueError("Supply all dwelling fields without IDs or weights.")
    match = candidates[fields].eq([province, 2, 1, 0, 0, 9]).fillna(False).all(axis=1)
    eligible = candidates.loc[match & candidates["household_size"].isin([5, 6, 7])]
    cost = eligible["SHELCO"].to_numpy(dtype=float)
    if not np.isfinite(cost).all() or (cost < 0).any():
        raise ValueError("Check the reported shelter costs before sampling.")
    profiles = eligible.assign(household_size=6)
    if profiles.isna().any().any() or profiles.duplicated().any():
        raise ValueError("Supply distinct complete dwelling profiles.")
    if len(profiles) < 10:
        raise ValueError("Insufficient distinct detached rental profiles.")
    return profiles
