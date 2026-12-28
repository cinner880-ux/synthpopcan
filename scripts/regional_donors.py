"""Aggregate-only composition evidence for the offline 2021 large-home pilot."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import TypeAlias

import numpy as np

from synthpopcan._regional_constraints import (
    renter_reference_rows as renter_reference_rows,
)

_Layout: TypeAlias = tuple[tuple[int, str], ...]

_AGES = frozenset(map(str, range(1, 14)))
_EDUCATION = frozenset([*map(str, range(1, 9)), "88"])
_LABOUR = frozenset(map(str, range(1, 15)))
_ACTIVITY = frozenset(map(str, range(1, 13)))


def child_applicability(person: Mapping[str, str]) -> bool | None:
    """Use the three 2021 age-15+ universes only when they agree.

    Code 99 means under 15 on these fields. Code 88 for unavailable
    education gives no credential information. Never infer a detailed age
    or turn this evidence into a candidate person record.
    """
    codes = tuple(person[key] for key in ("HDGREE", "LFACT", "WRKACT"))
    if codes == ("99", "99", "99"):
        child = True
    elif codes[0] in _EDUCATION and codes[1] in _LABOUR and codes[2] in _ACTIVITY:
        child = False
    else:
        return None
    age = person["AGEGRP"]
    if age != "88" and (age not in _AGES or child != (age in {"1", "2"})):
        return None
    return child


def adult_pattern(
    members: Sequence[Mapping[str, str]], *, size: int = 7
) -> tuple[str, ...] | None:
    """Summarize one complete released training roster by adult status only."""
    if (
        size not in (6, 7)
        or len(members) != size
        or len({(r["HH_ID"], r["PR"], r["TENUR"]) for r in members}) != 1
    ):
        raise ValueError(
            "Use one six- or seven-record household with consistent province and tenure."
        )
    pattern = []
    for row in members:
        child = child_applicability(row)
        if child is None:
            return None
        if not child:
            code = row["MARSTH"]
            if code not in {"1", "2", "3", "4"}:
                return None
            pattern.append(code if code in {"2", "3"} else "other")
    return tuple(sorted(pattern)) if pattern else None


def supported_renter_templates(
    patterns: Iterable[tuple[str, ...]],
    templates: Mapping[tuple[str, str], Sequence[Sequence[tuple[int, str]]]],
    support: Mapping[tuple[int, str], int],
    *,
    include_four: bool = False,
) -> list[_Layout]:
    """Extend observed renter adult configurations with observed child counts.

    Patterns, complete renter templates and eligible
    profile counts must come from the same province's training partition.
    Match the whole set of adult slots and require enough distinct adults.
    Only consider this fallback when direct seven-person templates are absent.
    The expanded pilot also tests size four when neither larger size works.
    Call once per source pattern before drawing a template, so abundant
    template choices don't inflate the frequency of that pattern.
    """
    if templates.get(("7", "2")):
        raise ValueError("Use the existing seven-person renter templates.")
    tiers = (("6",), ("5",), ("4",)) if include_four else (("6",), ("5",))
    return _matching_templates(patterns, templates, support, 7, "2", tiers)


def supported_owner_templates(
    pattern: tuple[str, ...],
    templates: Mapping[tuple[str, str], Sequence[Sequence[tuple[int, str]]]],
    support: Mapping[tuple[int, str], int],
) -> list[_Layout]:
    """Match one observed six-person owner pattern in the local training set.

    Prefer a complete layout at size six. For an unsupported layout only,
    try both adjacent sizes, keeping every adult slot and restoring the
    observed count of children. Never substitute a missing adult status.
    """
    return _matching_templates(
        [pattern], templates, support, 6, "1", (("6",), ("5", "7"))
    )


def owner_layout_distribution(
    households: Iterable[Sequence[Mapping[str, str]]],
    templates: Mapping[tuple[str, str], Sequence[Sequence[tuple[int, str]]]],
    support: Mapping[tuple[int, str], int],
) -> tuple[list[list[_Layout]], np.ndarray]:
    """Weight observed six-owner patterns without counting layout choices as votes.

    A household with clear age applicability but missing marital status
    contributes to the child-count frequency only. Drop unsupported child
    counts and renormalize. Draw a pattern first, then a layout within it.
    """
    counts: Counter[int] = Counter()
    groups: dict[int, list[list[_Layout]]] = defaultdict(list)
    seen: set[str] = set()
    provinces: set[str] = set()
    for rows in households:
        pattern = adult_pattern(rows, size=6)
        first = rows[0]
        provinces.add(first["PR"])
        if first["TENUR"] != "1" or first["HH_ID"] in seen or len(provinces) != 1:
            raise ValueError("Supply distinct owner households from one province.")
        seen.add(first["HH_ID"])
        children = [child_applicability(row) for row in rows]
        if None in children:
            continue
        n = children.count(True)
        counts[n] += 1
        if pattern:
            choices = supported_owner_templates(pattern, templates, support)
            if choices:
                groups[n].append(choices)
    if not groups:
        raise ValueError("No supported six-person owner layouts.")
    options = []
    weights = []
    for n, matches in groups.items():
        options.extend(matches)
        weights.extend([counts[n] / len(matches)] * len(matches))
    probabilities = np.asarray(weights)
    return options, probabilities / probabilities.sum()


def _supported_layout(
    template: Sequence[tuple[int, str]],
    size: str,
    pattern: tuple[str, ...],
    support: Mapping[tuple[int, str], int],
    target: int,
) -> _Layout | None:
    """Keep the donor's adult slots and fill the remaining places with children."""
    if len(template) != int(size):
        raise ValueError("Template and household sizes must agree.")
    if any(
        (band, status) != (0, "child")
        and (band not in range(1, 5) or status not in {"2", "3", "other"})
        for band, status in template
    ):
        raise ValueError("Check the template's age bands and status codes.")
    adults = tuple(slot for slot in template if slot[0] > 0)
    if sorted(status for _, status in adults) != sorted(pattern):
        return None
    if any(support.get(slot, 0) < n for slot, n in Counter(adults).items()):
        return None
    children = target - len(adults)
    if support.get((0, "child"), 0) >= children:
        return ((0, "child"),) * children + adults
    return None


def _matching_templates(
    patterns: Iterable[tuple[str, ...]],
    templates: Mapping[tuple[str, str], Sequence[Sequence[tuple[int, str]]]],
    support: Mapping[tuple[int, str], int],
    target: int,
    tenure: str,
    tiers: Sequence[Sequence[str]],
) -> list[_Layout]:
    result = []
    for pattern in patterns:
        if (
            not pattern
            or len(pattern) > target
            or not set(pattern) <= {"2", "3", "other"}
        ):
            raise ValueError("Check the released adult status pattern.")
        for sizes in tiers:
            matches = []
            for size in sizes:
                for template in templates.get((size, tenure), ()):
                    layout = _supported_layout(template, size, pattern, support, target)
                    if layout is not None:
                        matches.append(layout)
            if matches:
                result.extend(matches)
                break
    return result


def child_agreement_rates(
    households: Iterable[Sequence[Mapping[str, str]]],
    *,
    tenure: str = "2",
) -> dict[str, float]:
    """Estimate shared flag frequencies among local training households.

    Each eligible household votes once. Ignore missing flags and conflicting
    age universes. A common pair of flags need not mean a common language.
    """
    totals: Counter[str] = Counter()
    shared: Counter[str] = Counter()
    seen = set()
    provinces = set()
    for rows in households:
        if (
            tenure not in {"1", "2"}
            or not (5 if tenure == "1" else 4) <= len(rows) <= 7
        ):
            raise ValueError(
                "Supply complete four- to seven-person renter or five- to seven-person owner groups."
            )
        keys = {(r["PR"], r["HH_ID"], r["TENUR"]) for r in rows}
        provinces.add(rows[0]["PR"])
        if (
            len(keys) != 1
            or len(provinces) != 1
            or rows[0]["TENUR"] != tenure
            or rows[0]["HH_ID"] in seen
        ):
            raise ValueError(
                "Use distinct renter or owner households from one province and tenure."
            )
        seen.add(rows[0]["HH_ID"])
        children = [child_applicability(row) for row in rows]
        flags = [r["MTNEN"] + r["MTNFR"] for r in rows]
        if (
            None in children
            or not any(children)
            or set(flags) - {"00", "01", "10", "11"}
        ):
            continue
        adults = {f for f, child in zip(flags, children, strict=True) if not child}
        if len(adults) == 1:
            code = adults.pop()
            totals[code] += 1
            shared[code] += int(len(set(flags)) == 1)
    return {k: shared[k] / n for k, n in totals.items() if n >= 10}


def distinct_child_profiles(
    profiles: Sequence[tuple[str, ...]],
    weights: np.ndarray,
    count: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample whole, distinct eligible child records, retaining source weights."""
    w = np.asarray(weights, dtype=float)
    if (
        w.shape != (len(profiles),)
        or not np.isfinite(w).all()
        or (w <= 0).any()
        or len(set(profiles)) != len(profiles)
        or not 0 <= count <= len(profiles)
    ):
        raise ValueError(
            "Check distinct child profile support, weights and desired count."
        )
    if not count:
        return np.empty(0, dtype=int)
    return rng.choice(len(profiles), size=count, replace=False, p=w / w.sum())


def renter_child_indices(
    profiles: Sequence[tuple[str, ...]],
    weights: np.ndarray,
    sizes: Sequence[int],
    responses: Sequence[str],
    *,
    count: int,
    adult_response: str,
    rates: Mapping[str, float],
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw whole local training profiles after the joint adult draw.

    Use a common adult flag pair only where the training rate qualifies
    and there are enough distinct children. Prefer sizes five and six,
    retaining the original fourth-size reserve for the fifth child.
    A shared response absent from larger homes can use the reserve alone.
    The caller verifies province, tenure, eligibility and source membership.
    """
    n = len(profiles)
    w = np.asarray(weights, dtype=float)
    codes = {"00", "01", "10", "11"}
    if (
        len(sizes) != n
        or len(responses) != n
        or len(set(profiles)) != n
        or w.shape != (n,)
        or not np.isfinite(w).all()
        or (w <= 0).any()
        or set(sizes) - {4, 5, 6}
        or set(responses) - codes
        or set(rates) - codes
        or any(not 0 <= rate <= 1 for rate in rates.values())
        or adult_response not in codes | {"mixed"}
        or not 0 <= count <= min(n, 5)
    ):
        raise ValueError(
            "Check distinct renter child profiles, sizes and flag support."
        )
    if count == 0:
        return np.empty(0, dtype=int)
    pool = np.arange(n)
    if adult_response in rates and rng.random() < rates[adult_response]:
        matched = np.flatnonzero(np.asarray(responses) == adult_response)
        if len(matched) >= count:
            pool = matched
    large = np.asarray(sizes)[pool] > 4
    near = pool[large]
    reserve = pool[~large]
    take = min(count, len(near), 4)
    if count - take > len(reserve):
        raise ValueError("The fifth child requires a distinct four-person donor.")

    def sample(indices: np.ndarray, number: int) -> np.ndarray:
        selected = distinct_child_profiles(
            [profiles[i] for i in indices], w[indices], number, rng
        )
        return indices[selected]

    return np.concatenate((sample(near, take), sample(reserve, count - take)))
