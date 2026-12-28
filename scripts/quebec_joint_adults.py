"""Joint adult profile selection for the offline Québec 2021 CART pilot."""

from collections import Counter, defaultdict
from collections.abc import Iterator
from typing import Any, cast

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from synthpopcan._conditional_pack_catalogue import PROFILE_FAMILIES

_ID = "synthetic_household_id"
_FEATURES = ["TENUR", "AGEGRP", "GENDER", "MARSTH", "n", "CMA"]


def split_households(
    source: pd.DataFrame, *, seed: int = 20211221
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reproduce the composition pilot's size-stratified Québec holdout.

    Source is the 2021 hierarchical file with string HH_IDs. Keep households
    with unavailable ages out of the evaluation stratum. Trees can still use
    known adult rows from them. Paired patterns require fully known ages.
    """
    data = source.loc[source.PR.eq(24)].copy()
    if data.empty or data.HH_ID.isna().any():
        raise ValueError("Expected Québec source rows with household IDs.")
    data["HH_ID"] = data.HH_ID.astype(str)
    data["n"] = data.groupby("HH_ID").PR.transform("size")
    known = data.AGEGRP.between(1, 13).groupby(data.HH_ID).all()
    sizes = data.groupby("HH_ID").size()
    rng = np.random.default_rng(seed)
    held = []
    for _, group in sizes[known].groupby(sizes):
        held.extend(rng.permutation(group.index)[: round(len(group) * 0.25)])
    mask = data.HH_ID.isin(held)
    return data.loc[~mask].copy(), data.loc[mask].copy()


def bedroom_shortfalls(households: pd.DataFrame, persons: pd.DataFrame) -> pd.Series:
    """Flag clear conflicts with reported suitability using a lower bound.

    Count a separate bedroom for each unpartnered person definitely 18+
    (20+ with these age bands). Let everyone else share in pairs. Skip
    studio exceptions for people living alone, top codes and missing counts.
    False indicates no definite conflict under this test, not suitability.
    """
    members = persons.synthetic_household_id.value_counts()
    if (
        not households.synthetic_household_id.is_unique
        or households.synthetic_household_id.isna().any()
        or persons.synthetic_household_id.isna().any()
        or len(members) != len(households)
        or not households.synthetic_household_id.map(members)
        .eq(households.household_size)
        .all()
    ):
        raise ValueError("Check household sizes and linked person IDs.")
    separate = (
        (persons.AGEGRP.between(4, 13) & persons.MARSTH.isin([1, 4]))
        .groupby(persons.synthetic_household_id)
        .sum()
    )
    solo = households.synthetic_household_id.map(separate)
    n = households.household_size
    lower = solo + (n - solo + 1) // 2
    return (
        n.gt(1)
        & households.NOS.eq(1)
        & households.BEDRM.between(0, 4)
        & households.BEDRM.lt(lower)
    ).rename("bedroom_shortfall")


def bedroom_suitability_flags(
    households: pd.DataFrame, persons: pd.DataFrame
) -> pd.DataFrame:
    """Return disjoint review flags in household order for the 2021 pilot.

    Follow the National Occupancy Standard using the released PUMF codes.
    Keep the original capacity test for ambiguous rosters. With enough
    information, also test the most permissive plausible sharing of rooms.
    Reverse cases use a separate assumption about children under 15.
    None of these tests identifies actual couples or assigns bedrooms.
    """
    original = bedroom_shortfalls(households, persons)
    age = persons.AGEGRP
    gender = persons.GENDER
    status = persons.MARSTH
    adult = age.between(4, 13)  # Definitely 18+ (20+ in this file).
    partner = status.isin([2, 3])
    child = age.isin([1, 2])
    minor = age.between(1, 3)  # Allow 15–19 year olds to be under 18.
    youngest = age.eq(1)  # May be under five.
    ambiguous = (
        ~age.isin(range(1, 14))
        | (~child & ~status.isin([1, 2, 3, 4]))
        | (minor & ~gender.isin([1, 2]))
        | (age.eq(3) & partner)
    )
    counts = cast(
        pd.DataFrame,
        pd.DataFrame(
            {
                _ID: persons.synthetic_household_id,
                "ambiguous": ambiguous,
                "single": adult & ~partner,
                "partnered": adult & partner,
                "minor1": minor & gender.eq(1),
                "minor2": minor & gender.eq(2),
                "young1": youngest & gender.eq(1),
                "young2": youngest & gender.eq(2),
                "child1": child & gender.eq(1),
                "child2": child & gender.eq(2),
            }
        )
        .groupby(_ID)
        .sum(),
    ).reindex(households.synthetic_household_id)
    counts.index = households.index

    # One cross-gender pair can save a room only if both groups are odd
    # and both have someone who could be under five.
    a, b = counts.minor1, counts.minor2
    saving = (a % 2 == 1) & (b % 2 == 1) & counts.young1.gt(0) & counts.young2.gt(0)
    minimum = (
        counts.single
        + (counts.partnered + 1) // 2
        + (a + 1) // 2
        + (b + 1) // 2
        - saving.astype(int)
    )
    size = households.household_size
    bedrooms = households.BEDRM
    sharing = (
        counts.ambiguous.eq(0)
        & size.gt(1)
        & households.NOS.eq(1)
        & bedrooms.between(0, 4)
        & bedrooms.lt(minimum)
    )
    # Sensitivity check only. Allow all other members separate rooms.
    # A top-coded roster of seven may omit members. Five bedrooms means
    # at least five, so it is safe to use five as a lower bound here.
    maximum = size - counts.child1 // 2 - counts.child2 // 2
    reverse = (
        size.lt(7)
        & households.NOS.eq(0)
        & bedrooms.between(0, 5)
        & (bedrooms.ge(maximum) | size.eq(1))
    )
    return pd.DataFrame(
        {
            "capacity": original,
            "sharing": sharing & ~original,
            "reverse": reverse,
        }
    ).fillna(False)


def screen_bedroom_candidates(
    households: pd.DataFrame, persons: pd.DataFrame, *, include_reverse: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Filter whole linked households before calibration and return the audit.

    Feed the retained tables to a fresh calibration. The audit contains one
    row per original household. Reverse exclusions are opt-in because the
    source has no explicit parent-child links.
    """
    audit = bedroom_suitability_flags(households, persons)
    reject = audit.capacity | audit.sharing
    if include_reverse:
        reject = reject | audit.reverse
    audit.insert(0, _ID, households.synthetic_household_id)
    audit["excluded"] = reject
    kept = households.loc[~reject].copy()
    members = persons.loc[
        persons.synthetic_household_id.isin(kept.synthetic_household_id)
    ].copy()
    return kept, members, audit


def _roster_keys(households: pd.DataFrame, persons: pd.DataFrame) -> pd.MultiIndex:
    """Compare dwellings and unordered member multisets before economic draws."""
    # Economic bundles can change by destination. Neither those fields nor
    # newly assigned IDs should give a duplicate candidate another copy limit.
    home = households.drop(columns=[_ID, "SHELCO", "VALUE", "FCOND"], errors="ignore")
    people = persons.drop(
        columns=[_ID, "synthetic_person_id", "TOTINC", "EMPIN"], errors="ignore"
    )
    # Factorize both draws together, so equal rows get the same code. Repeated
    # members occupy distinct slots even if their profiles are identical.
    codes = pd.MultiIndex.from_frame(people).factorize()[0]
    rows = pd.Index(households[_ID]).get_indexer(persons[_ID].to_numpy())
    order = np.lexsort((codes, rows))
    ranks = pd.Series(rows[order]).groupby(rows[order]).cumcount()
    slots = np.full((len(home), int(households.household_size.max())), -1, dtype=int)
    slots[rows[order], ranks.to_numpy()] = codes[order]
    return pd.MultiIndex.from_arrays(
        [pd.MultiIndex.from_frame(home).factorize()[0], *slots.T]
    )


def _id_offset(old: pd.DataFrame, fresh: pd.DataFrame, key: str) -> int:
    if not old.columns.equals(fresh.columns) or not old.dtypes.equals(fresh.dtypes):
        raise ValueError("Use matching columns and types for both candidate pools.")
    original = cast(pd.Series, old[key])
    incoming = cast(pd.Series, fresh[key])
    for ids in (original, incoming):
        if (
            ids.empty
            or not pd.api.types.is_integer_dtype(ids)
            or ids.isna().any()
            or not ids.is_unique
            or ids.min() < 1
        ):
            raise ValueError("Supply positive, unique household and person IDs.")
    offset = int(original.max())
    if offset + int(incoming.max()) > np.iinfo(np.int64).max:
        raise ValueError("Identifier range exceeded while merging candidate pools.")
    return offset


def replenish_bedroom_candidates(
    households: pd.DataFrame,
    persons: pd.DataFrame,
    fresh_households: pd.DataFrame,
    fresh_persons: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Append novel, screened linked draws to the 2021 pilot's screened pool.

    Pass two independent unassigned draws with positive integer identifiers and
    matching schemas. Original IDs and order are retained. The audit is keyed
    by the incoming ID. Reverse flags remain review-only in both pools.
    """
    pid = "synthetic_person_id"
    household_offset = _id_offset(households, fresh_households, _ID)
    person_offset = _id_offset(persons, fresh_persons, pid)
    for home, people in ((households, persons), (fresh_households, fresh_persons)):
        if not pd.api.types.is_integer_dtype(people[_ID]):
            raise ValueError("Use integer household IDs on the linked person rows.")
        if "TENUR" in home and not np.array_equal(
            people.synthetic_household_id.map(home.set_index(_ID).TENUR), people.TENUR
        ):
            raise ValueError("Check tenure on the linked household and person rows.")
    base = bedroom_suitability_flags(households, persons)
    if (base.capacity | base.sharing).any():
        raise ValueError("Screen the original bedroom candidates before replenishing.")
    audit = bedroom_suitability_flags(fresh_households, fresh_persons)
    h = fresh_households.copy()
    p = fresh_persons.copy()
    h[_ID] = h[_ID].astype("int64") + household_offset
    p[_ID] = p[_ID].astype("int64") + household_offset
    p[pid] = p[pid].astype("int64") + person_offset
    combined = pd.concat([households, h], ignore_index=True)
    members = pd.concat([persons, p], ignore_index=True)
    keys = _roster_keys(combined, members)
    conflict = audit.capacity | audit.sharing
    duplicate = keys.duplicated()[len(households) :]
    audit.insert(0, _ID, fresh_households[_ID])
    audit["duplicate"] = duplicate & ~conflict
    audit["excluded"] = conflict | duplicate
    audit["new_household_id"] = h[_ID].astype("Int64").where(~audit.excluded)
    keep = np.r_[
        np.ones(len(households), dtype=bool), ~audit.excluded.to_numpy(dtype=bool)
    ]
    kept = combined.loc[keep].reset_index(drop=True)
    retained = members.loc[members[_ID].isin(kept[_ID])].reset_index(drop=True)
    return kept, retained, audit


def _adult_rows(frame):
    return (
        frame.AGEGRP.between(3, 13)
        & frame.GENDER.isin([1, 2])
        & frame.MARSTH.between(1, 4)
    )


def _pairs(frame) -> Iterator[tuple[Any, Any]]:
    adults = frame[frame.AGEGRP.between(3, 13)]
    groups = adults.groupby(_ID)
    eligible = (
        (groups.MARSTH.transform("size") == 2)
        & (groups.MARSTH.transform("nunique") == 1)
        & adults.MARSTH.isin([2, 3])
    )
    rows = adults[eligible].sort_values([_ID, "AGEGRP"], kind="stable").itertuples()
    return zip(rows, rows, strict=True)


def _band(age):
    return 1 if age == 3 else 2 if age <= 8 else 3 if age <= 11 else 4


def _slot(r):
    return (r.TENUR, r.MARSTH, _band(r.AGEGRP), r.n)


def _signature(r):
    return (r.GENDER, r.HDGREE >= 7, r.LFACT <= 2)


def _pair_keys(a, b):
    key = (a.TENUR, a.MARSTH, _band(a.AGEGRP), _band(b.AGEGRP), a.n)
    return key, key[:4], key[:2], key[:1], ()


def _pair_sampler(adult, src, sig, mass, match_ages, rng):
    """Index donor profiles once and cache the closest fine-age matches."""
    donor = defaultdict(list)
    for r in cast(Iterator[Any], adult.loc[adult.MARSTH.isin([2, 3])].itertuples()):
        donor[_slot(r), _signature(r)].append(r.Index)
    pools = {}
    for key, ids in donor.items():
        pools[key] = (np.array(ids), np.cumsum(mass[ids]), len(np.unique(sig[ids])))

    age_pools = {}
    ages = src.AGEGRP.to_numpy()

    def pick(key, target, exclude=None):
        ids, cumulative, _ = pools[key]
        if match_ages:
            # Choose the nearest supported fine age within the original
            # broad band. Keep the entire row and avoid repeated profiles.
            if (key, target) not in age_pools:
                dist = np.abs(ages[ids] - target)
                near = ids[dist == dist.min()]
                age_pools[key, target] = (near, np.cumsum(mass[near]))
            ids, cumulative = age_pools[key, target]
        j = ids[np.searchsorted(cumulative, rng.random() * cumulative[-1])]
        if exclude is not None and sig[j] == exclude:
            valid = ids[sig[ids] != exclude]
            if not len(valid):
                full = pools[key][0]
                valid = full[sig[full] != exclude]
                dist = np.abs(ages[valid] - target)
                valid = valid[dist == dist.min()]
            j = rng.choice(valid, p=mass[valid] / mass[valid].sum())
        return j

    return pools, pick


class RegionalAdultCART:
    """Shared provincial trees with an explicit regional predictor.

    Supply training households only. Predict relative mass for complete
    generated profiles so the trees never edit a credential or job in place.
    """

    def __init__(self, training: pd.DataFrame, *, minimum_leaf: int = 100):
        if (
            training.empty
            or not training.PR.eq(24).all()
            or not training.CMA.isin([462, 999]).all()
            or training.HH_ID.isna().any()
            or not training.TENUR.isin([1, 2, 8]).all()
            or not training.groupby("HH_ID")
            .HH_ID.transform("size")
            .eq(training.n)
            .all()
            or (training.groupby("HH_ID").CMA.nunique() != 1).any()
            or (training.groupby("HH_ID").TENUR.nunique() != 1).any()
        ):
            raise ValueError(
                "Supply complete Québec training households with known region."
            )
        valid = training.loc[_adult_rows(training)]
        if valid.empty:
            raise ValueError(
                "No adult training rows with known age, gender and marital status."
            )
        self.encoder = OneHotEncoder(handle_unknown="ignore")
        self.encoder.fit(valid[_FEATURES])
        self.trees = []
        for family in PROFILE_FAMILIES.values():
            field = family.SOURCE_FIELDS[2021]
            labels = valid[field].astype(str).map(family.CROSSWALK)
            known = labels.notna()
            if not known.any():
                raise ValueError(f"No known adult training outcomes for {field}.")
            model = DecisionTreeClassifier(
                min_samples_leaf=minimum_leaf, random_state=42
            )
            model.fit(
                self.encoder.transform(valid.loc[known, _FEATURES]), labels[known]
            )
            self.trees.append((field, family.CROSSWALK, model))
        proportions = valid.CMA.value_counts(normalize=True)
        self.regions = proportions.to_dict()
        self.patterns = defaultdict(lambda: defaultdict(list))
        complete = training.loc[training.groupby("HH_ID").AGEGRP.transform("max") <= 13]
        for a, b in _pairs(complete.rename(columns={"HH_ID": _ID})):
            if all(
                r.GENDER in (1, 2) and 1 <= r.HDGREE <= 8 and 1 <= r.LFACT <= 14
                for r in (a, b)
            ):
                for key in _pair_keys(a, b):
                    self.patterns[a.CMA][key].append(
                        (_signature(a), _signature(b), a.AGEGRP, b.AGEGRP)
                    )

    def _mass(self, adults, region):
        if region not in self.regions:
            raise ValueError("No training support for that Québec region.")
        encoded = {
            c: self.encoder.transform(adults.assign(CMA=c)[_FEATURES])
            for c in self.regions
        }
        mass = np.ones(len(adults))
        for field, crosswalk, tree in self.trees:
            labels = adults[field].astype(str).map(crosswalk)
            if labels.isna().any():
                raise ValueError(f"Check adult {field} codes before joint generation.")
            index = pd.Index(tree.classes_).get_indexer(labels)
            probabilities = {
                c: tree.predict_proba(X)[np.arange(len(index)), index]
                for c, X in encoded.items()
            }
            pooled = sum(self.regions[c] * p for c, p in probabilities.items())
            ratio = (probabilities[region] + 0.01) / (pooled + 0.01)
            mass *= np.where(index < 0, 1, ratio)
        return np.clip(mass, 0.25, 4)

    def draw(
        self,
        persons: pd.DataFrame,
        *,
        region: int,
        rng: np.random.Generator,
        minimum: int = 10,
        match_ages: bool = True,
    ) -> tuple[pd.DataFrame, dict[str, int]]:
        """Draw whole person profiles on an unassigned provincial candidate pool.

        Ages 15+ use the Profile family crosswalks. Two-adult households
        reporting the same partnered status use observed regional patterns.
        Preserve children, IDs, household sizes, tenure and broad age slots.
        Set match_ages=False only for the broad-band comparison.
        """
        src = persons.reset_index(drop=True).rename(columns={"household_size": "n"})
        if (
            minimum < 1
            or src.empty
            or not src.PR.eq(24).all()
            or src[_ID].isna().to_numpy().any()
            or not src.TENUR.isin([1, 2]).all()
            or (src.groupby(_ID).AGEGRP.max().to_numpy() < 3).any()
            or not src.AGEGRP.between(1, 13).all()
            or not src.groupby(_ID).PR.transform("size").eq(src.n).all()
            or (src.groupby(_ID).TENUR.nunique() != 1).any()
            or not src.synthetic_person_id.is_unique
            or src.synthetic_person_id.isna().any()
        ):
            raise ValueError("Check linked Québec candidate membership and ages.")
        adult = src.loc[src.AGEGRP >= 3]
        if not _adult_rows(adult).all():
            raise ValueError("Check adult ages, gender and marital status.")
        profiles = src.columns.difference(
            [_ID, "synthetic_person_id", "n", "PR", "TENUR"]
        ).tolist()
        if adult.duplicated([_ID, *profiles]).any():
            raise ValueError("Resolve repeated adult profiles before joint generation.")
        sig = pd.MultiIndex.from_frame(src.loc[:, profiles]).factorize()[0]
        mass = np.ones(len(src))
        mass[adult.index] = self._mass(adult, region)
        chosen = np.arange(len(src))
        stats = Counter()
        # Within exact demographic cells retain the common part of the
        # uniform and regional distributions. Redraw only the excess mass.
        for idx in adult.groupby(_FEATURES[:-1]).groups.values():
            ids = idx.to_numpy()
            relative = mass[ids] / mass[ids].mean()
            change = ids[rng.random(len(ids)) > relative]
            if len(change):
                surplus = np.maximum(relative - 1, 0)
                chosen[change] = rng.choice(ids, len(change), p=surplus / surplus.sum())
        self._draw_pairs(
            adult, src, chosen, sig, mass, minimum, region, match_ages, rng, stats
        )
        collision = src.assign(signature=sig[chosen]).duplicated(
            [_ID, "signature"], keep=False
        ) & src.AGEGRP.ge(3)
        restore = src[_ID].isin(src.loc[collision, _ID]).to_numpy(dtype=bool)
        stats["restored"] = src.loc[restore, _ID].nunique()
        chosen[restore] = src.index[restore]
        out = persons.iloc[chosen].copy()
        out.index = persons.index
        for col in (_ID, "synthetic_person_id"):
            out[col] = persons[col].to_numpy()
        stats["redrawn"] = int((chosen != np.arange(len(src))).sum())
        return out, dict(stats)

    def _draw_pairs(
        self, adult, src, chosen, sig, mass, minimum, region, match_ages, rng, stats
    ):
        pools, pick = _pair_sampler(adult, src, sig, mass, match_ages, rng)
        cache = {}
        for a, b in _pairs(src):
            left, right = _slot(a), _slot(b)
            keys = _pair_keys(a, b)
            if keys[0] not in cache:
                options = []
                depth = 0
                for key in keys:
                    options = [
                        (u, v, first, second)
                        for u, v, first, second in self.patterns[region].get(key, ())
                        if (left, u) in pools
                        and (right, v) in pools
                        and ((left, u) != (right, v) or pools[left, u][2] >= 2)
                    ]
                    if len(options) >= minimum:
                        break
                    depth += 1
                cache[keys[0]] = depth, options
            depth, options = cache[keys[0]]
            if len(options) < minimum:
                chosen[a.Index], chosen[b.Index] = a.Index, b.Index
                stats["unsupported"] += 1
                continue
            u, v, first, second = options[rng.integers(len(options))]
            chosen[a.Index] = pick((left, u), first)
            chosen[b.Index] = pick((right, v), second, sig[chosen[a.Index]])
            stats[f"pair_depth_{depth}"] += 1
