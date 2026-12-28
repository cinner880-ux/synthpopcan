"""Whole-household integer selection for a prepared 2021 municipal candidate pool.

The input order defines the traversal. All candidates share a column index.
This step takes fractional weights and feasible whole starts, and returns
candidate multiplicities. It does not generate or edit household rosters.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from numbers import Integral
from typing import Any

import numpy as np

from ._household_solver import Choice, feasible
from ._municipal_fit import Municipality, Pool, build_model, check_allocation, fit
from ._regional_repair import (
    ranked_plans,
    regional_alternative,
    rental_distance,
    reservation_headroom,
)

__all__ = ["Municipality", "RegionalInput", "RegionalResult", "fit_region"]


@dataclass(frozen=True, kw_only=True)
class RegionalInput:
    """One municipality, its excluded candidates and extra shortlist inclusions."""

    site: Municipality
    veto: np.ndarray
    protected: np.ndarray


@dataclass(frozen=True)
class RegionalResult:
    """Whole counts for each municipality, plus JSON-compatible diagnostics."""

    counts: dict[str, np.ndarray]
    report: dict[str, Any]


def _numeric(name, values, shape, kinds="iuf"):
    if (
        not isinstance(values, np.ndarray)
        or values.shape != shape
        or values.dtype.kind not in kinds
        or not np.isfinite(values).all()
    ):
        raise ValueError(f"Supply finite {name} values with shape {shape}.")


def _check_input(item: RegionalInput, n: int) -> None:
    site = item.site
    _numeric("veto", item.veto, (n,), "b")
    _numeric("protected", item.protected, (n,), "iu")
    _numeric("baseline", site.baseline, (n,), "iu")
    _numeric("adult_reference", site.adult_reference, (n,), "iu")
    for name in ("shelter", "penalty", "weights"):
        _numeric(name, getattr(site, name), (n,))
    _numeric("moments", site.moments, (4, n))
    _numeric("degree", site.degree, (3, n))
    _numeric("degree_targets", site.degree_targets, (3,))
    _numeric("child_shares", site.child_shares, (7, 7))
    _numeric("targets", site.targets, (54,))
    _numeric("cells", site.cells, (54, n))
    if (
        not isinstance(site.adults, np.ndarray)
        or site.adults.ndim != 2
        or not site.adults.size
    ):
        raise ValueError("Supply adult composition rows for every candidate.")
    _numeric("adults", site.adults, (len(site.adults), n))
    if any((a < 0).any() for a in (site.adults, site.penalty, item.protected)):
        raise ValueError(
            "Adult counts, penalties and protected counts must be nonnegative."
        )
    if (site.child_shares < 0).any() or (site.child_shares > 1).any():
        raise ValueError("Supply child shares between zero and one.")
    _check_counts(site)


def _check_counts(site: Municipality) -> None:
    counts = (site.seven_owners, site.seven_renters, *site.two_person_tenure)
    if len(counts) != 4 or any(
        not isinstance(v, Integral) or isinstance(v, bool) or v < 0 for v in counts
    ):
        raise ValueError(
            "Supply nonnegative whole owner and renter counts for both sizes."
        )
    for a in (site.cells, site.adults):
        if (
            (a < 0).any()
            or (a > 7).any()
            or (a.dtype.kind == "f" and not np.array_equal(a, np.floor(a)))
        ):
            raise ValueError("Supply whole candidate counts from zero through seven.")
    sizes = site.cells[34:40].sum(axis=0)
    size_rows = np.arange(1, 6)[:, None] == np.minimum(sizes, 5)
    if (
        not np.array_equal(site.cells[:5], size_rows)
        or not (site.cells[5:7].sum(axis=0) == 1).all()
    ):
        raise ValueError("Check household size, tenure and linked age counts.")
    _check_margins(site.cells, sizes)


def _check_margins(cells, sizes):
    """Reconcile every indicator and every member count before solving."""
    for boundaries, required in (
        ((7, 10, 12, 17, 22, 24, 32, 34), 1),
        ((40, 42, 45, 48, 50, 54), sizes),
    ):
        for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
            if not (cells[start:end].sum(axis=0) == required).all():
                raise ValueError(
                    f"Check candidate counts in rows {start} to {end - 1} "
                    "against the household and person totals."
                )


def _prepare(
    inputs: Mapping[str, RegionalInput],
) -> tuple[dict[str, RegionalInput], np.ndarray]:
    if not inputs or any(not isinstance(k, str) or not k.strip() for k in inputs):
        raise ValueError("Supply at least one municipality with a nonempty name.")
    shared = next(iter(inputs.values()))
    first = shared.site
    if not isinstance(first.weights, np.ndarray) or not first.weights.size:
        raise ValueError("Supply a nonempty shared household candidate pool.")
    prepared = {}
    cells = None
    for name, item in inputs.items():
        try:
            _check_input(item, first.weights.size)
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from exc
        if not np.array_equal(item.site.cells, first.cells) or not np.array_equal(
            item.veto, shared.veto
        ):
            raise ValueError(
                f"{name}: align the shared candidate columns, vetoes and 54 rows."
            )
        if cells is None:
            cells = first.cells.astype(np.int16, copy=False)
        targets = cells @ item.site.baseline.astype(np.int64)
        if not np.array_equal(targets, item.site.targets):
            raise ValueError(f"{name}: the protected start must match all 54 targets.")
        prepared[name] = replace(
            item, site=replace(item.site, cells=cells, targets=targets)
        )
    starts = np.stack([item.site.baseline for item in inputs.values()])
    reservation_headroom(starts, starts)
    return prepared, starts.astype(np.int64, copy=False)


def _error(site: Municipality, counts: np.ndarray) -> float | None:
    total = int(site.targets[1])
    if total == 0:
        return None
    return (
        100
        * rental_distance(site, counts)
        / (total * sum(map(int, site.two_person_tenure)))
    )


def _usage(counts: np.ndarray) -> dict[str, int]:
    used = counts.sum(axis=0, dtype=np.int64)
    occupied = int(np.count_nonzero(counts))
    return {
        "cross_area_repeats": occupied - int(np.count_nonzero(used)),
        "local_copies": int(used.sum()) - occupied,
        "peak": int(used.max()),
        "sum_squared_uses": int(used @ used),
    }


def _errors(values: list[float]) -> dict[str, float | int | None]:
    return {
        "n": len(values),
        "mean": float(np.mean(values)) if values else None,
        "median": float(np.median(values)) if values else None,
        "p95": float(np.percentile(values, 95)) if values else None,
        "maximum": max(values, default=None),
    }


def _trace(choice: Choice) -> dict[str, Any]:
    last = choice.trials[-1]
    return {
        "stage": choice.stage,
        "outcome": last.outcome,
        "solver_status": last.status,
    }


def _initial(inputs, starts, seconds):
    current = np.empty_like(starts)
    pending = starts.sum(axis=0)
    used = np.zeros_like(pending)
    details = []
    score = 0.0
    for i, (name, item) in enumerate(inputs.items()):
        pending -= starts[i]
        pool = Pool(used, pending, item.veto, item.protected)
        try:
            counts, choice = fit(item.site, pool, seconds=seconds)
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from exc
        current[i] = counts
        used += counts
        score += choice.objective
        details.append({"initial": _trace(choice), "attempts": [], "repaired": False})
    return current, score, details


def _price(item, used, pending, row):
    """Reconstruct the exact model at the changed prefix, including later sites."""
    site = item.site
    pool = Pool(used, pending, item.veto, np.maximum(item.protected, row))
    copies, model = build_model(site, pool)
    take = copies.encode(row)
    if not np.array_equal(copies.decode(take, len(row)), row):
        raise ArithmeticError("Regional selection lost candidate support or capacity.")
    vector = model.reconstruct(take)
    if not feasible(vector, np.zeros_like(vector), model.upper, model.constraints):
        raise ArithmeticError("Regional selection violated a municipal safeguard.")
    check_allocation(site, row)
    cost = float(model.cost @ vector)
    if not np.array_equal(row, site.baseline):
        start = model.reconstruct(copies.encode(site.baseline))
        if cost >= float(model.cost @ start) - 1e-7:
            return None
    return cost


def _reprice(items, starts, proposed):
    pending = starts.sum(axis=0)
    used = np.zeros_like(pending)
    total = 0.0
    for item, start, row in zip(items, starts, proposed, strict=True):
        pending -= start
        cost = _price(item, used, pending, row)
        if cost is None:
            return None
        total += cost
        used += row
    return total


def _options(items, starts, current, active, details, seconds):
    total = current.sum(axis=0)
    space = reservation_headroom(current, starts)
    options = [[row] for row in current]
    for i in active:
        item = items[i]
        # Charge every other actual placement. Only reserve exposure above
        # that total which occurs while later starts are still protected.
        pool = Pool(total - current[i], 8 - space[i] - total, item.veto, item.protected)
        row, decision = regional_alternative(item.site, pool, seconds=seconds)
        details[i]["attempts"].append(_trace(decision))
        if decision.stage != "baseline":
            options[i].append(row)
    return options


def _select(items, starts, options, score):
    errors = [
        [_error(item.site, row) or 0.0 for row in rows]
        for item, rows in zip(items, options, strict=True)
    ]
    for plan in ranked_plans(starts, options, errors):
        if not plan.changed:
            return None
        proposed = np.stack(
            [rows[j] for rows, j in zip(options, plan.choices, strict=True)]
        )
        cost = _reprice(items, starts, proposed)
        if cost is not None and cost < score - 1e-7:
            return proposed, cost, plan.choices
    raise ArithmeticError("Regional search failed to retain its incumbent.")


def _repair(items, starts, current, score, details, seconds):
    """Freeze accepted changes and retry only when neighbours changed."""
    outstanding = [
        i for i, row in enumerate(details) if row["initial"]["stage"] == "baseline"
    ]
    revision = 0
    last_attempt = [-1] * len(items)
    while outstanding:
        # Limit enumeration to 256 portfolios at once. Include the *entire*
        # draw in every check, even when there are many retained starts.
        for offset in range(0, len(outstanding), 8):
            active = outstanding[offset : offset + 8]
            for i in active:
                last_attempt[i] = revision
            options = _options(items, starts, current, active, details, seconds)
            choice = _select(items, starts, options, score)
            if choice is not None:
                revision += 1
                current, score, picks = choice
                for i in active:
                    details[i]["repaired"] = bool(picks[i])
        outstanding = [
            i
            for i in outstanding
            if not details[i]["repaired"] and last_attempt[i] < revision
        ]
    return current


def fit_region(
    inputs: Mapping[str, RegionalInput], *, repair: bool = True, seconds: float = 25
) -> RegionalResult:
    """Fit a shared candidate pool in mapping order with regional repair by default.

    Supply the 54 adjusted counts and a verified feasible start for every
    municipality. The optional performance extra provides SciPy. The time
    limit applies to each integer call. A time limit can retain the original
    feasible households. Set repair=False to compare the municipal pass.
    """
    inputs, starts = _prepare(inputs)
    items = list(inputs.values())
    current, score, details = _initial(inputs, starts, seconds)
    initial = _usage(current)
    if repair and len(items) > 1:
        current = _repair(items, starts, current, score, details, seconds)
    reservation_headroom(current, starts)
    errors = []
    for item, row, detail in zip(items, current, details, strict=True):
        error = _error(item.site, row)
        detail["renter_error_pp"] = error
        if error is not None:
            errors.append(error)
    retained = int(np.count_nonzero((current == starts).all(axis=1)))
    return RegionalResult(
        counts=dict(zip(inputs, current, strict=True)),
        report={
            "policy": "regional" if repair else "municipal",
            "order": list(inputs),
            "matched_control_cells": 54 * len(items),
            "initial_usage": initial,
            "usage": _usage(current),
            "repaired": sum(d["repaired"] for d in details),
            "retained": retained,
            "renter_error_pp": _errors(errors),
            "municipalities": dict(zip(inputs, details, strict=True)),
        },
    )
