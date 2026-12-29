"""Fresh whole-household alternatives priced against a complete regional draw."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import product
from math import prod

import numpy as np
from numpy.typing import NDArray

from synthpopcan._household_solver import Choice
from synthpopcan._municipal_fit import Municipality, Pool, build_model, check_allocation
from synthpopcan._regional_scipy import optimize, sparse


def reservation_headroom(current: np.ndarray, starts: np.ndarray) -> NDArray[np.int64]:
    """Return the tightest available copies for changing one municipality.

    Rows are in processing order. At each prefix, households already chosen
    and all remaining starts must jointly fit in the draw. Replacing row i
    affects exactly the prefixes ending at i or later. Joint changes still
    require a fresh check on every prefix.
    """
    if (
        current.ndim != 2
        or current.shape != starts.shape
        or not len(current)
        or any(
            a.dtype.kind not in "iu" or (a < 0).any() or (a > 8).any()
            for a in (current, starts)
        )
    ):
        raise ValueError("Align the whole household placements and protected starts.")
    pending = starts.sum(axis=0, dtype=np.int64)
    prefixes = pending + np.cumsum(
        current.astype(np.int64) - starts.astype(np.int64), axis=0
    )
    if (pending > 8).any() or (prefixes > 8).any():
        raise ValueError("A prefix and its remaining reservations exceed eight copies.")
    return 8 - np.maximum.accumulate(prefixes[::-1], axis=0)[::-1]


def rental_distance(site: Municipality, counts: np.ndarray) -> int:
    """Absolute error in renter count times the fixed published denominator."""
    owner, renter = map(int, site.two_person_tenure)
    mask = (site.cells[1] == 1) & (site.cells[6] == 1)
    actual = int(counts[mask].sum(dtype=np.int64))
    return abs(actual * (owner + renter) - renter * int(site.targets[1]))


def regional_alternative(
    site: Municipality, pool: Pool, *, seconds: float = 25
) -> tuple[NDArray[np.intp], Choice]:
    """Reoptimize a retained start with every other municipality in place.

    Use their actual combined counts as pool.used. Reserve only additional
    prefix exposure above that total. Keep the entire local model, including
    the early acceptance certificate and verified fallback. A proposed fit
    may neither increase local repeats nor worsen the two-person tenure goal.
    """
    copies, model = build_model(site, pool)

    owner, renter = map(int, site.two_person_tenure)
    goal = renter * int(site.targets[1])
    radius = rental_distance(site, site.baseline)
    low = -((radius - goal) // (owner + renter))
    high = (goal + radius) // (owner + renter)
    ids = copies.source
    guards = np.zeros((2, len(model.cost)))
    guards[0, : len(ids)] = copies.rank > 0
    guards[1, : len(ids)] = (site.cells[1, ids] == 1) & (site.cells[6, ids] == 1)
    repeats = int(site.baseline.sum()) - int(np.count_nonzero(site.baseline))
    protect = optimize().LinearConstraint(
        sparse().csc_matrix(guards), [0, low], [repeats, high]
    )
    model = replace(model, constraints=[*model.constraints, protect])
    start = model.reconstruct(copies.encode(site.baseline))
    decision = model.select(start, seconds=seconds)
    chosen = copies.decode(decision.vector[: model.copies], len(site.weights))
    check_allocation(site, chosen)
    if (
        np.count_nonzero(chosen) < np.count_nonzero(site.baseline)
        or rental_distance(site, chosen) > radius
    ):
        raise ArithmeticError(
            "The regional option worsened a protected municipal measure."
        )
    return chosen, decision


@dataclass(frozen=True, order=True)
class RegionalPlan:
    """One option per municipality in processing order, with realized usage."""

    cross: int
    squares: int
    within: int
    peak: int
    error: float
    changed: int
    choices: tuple[int, ...]

    def protects(self, previous: "RegionalPlan") -> bool:
        return (
            self.cross <= previous.cross
            and self.squares <= previous.squares
            and self.within <= previous.within
            and self.peak <= previous.peak
            and self.error <= previous.error + 1e-9
        )


def _checked_options(
    starts: np.ndarray,
    options: Sequence[Sequence[np.ndarray]],
    errors: Sequence[Sequence[float]],
) -> None:
    """Keep the first complete allocation available throughout the search."""
    if starts.ndim != 2 or not len(starts):
        raise ValueError("Supply a matrix of protected municipal starts.")
    if len(options) != len(starts) or len(errors) != len(starts):
        raise ValueError("Align municipal starts, alternatives and rental errors.")
    for start, rows, loss in zip(starts, options, errors, strict=True):
        if (
            not rows
            or len(rows) != len(loss)
            or not np.isfinite(loss).all()
            or min(loss) < 0
            or max(loss) > loss[0]
        ):
            raise ValueError(
                "Retain the incumbent and avoid higher municipal rental errors."
            )
        for row in rows:
            if (
                row.shape != start.shape
                or row.dtype.kind not in "iu"
                or (row < 0).any()
                or (row > 8).any()
                or row.sum() != start.sum()
                or np.count_nonzero(row) < np.count_nonzero(rows[0])
            ):
                raise ValueError(
                    "Preserve municipal totals and avoid extra local copies."
                )
    reservation_headroom(np.stack([r[0] for r in options]), starts)


def _possible_conflicts(
    starts: np.ndarray, options: Sequence[Sequence[np.ndarray]]
) -> NDArray[np.bool_]:
    """Keep every column that can repeat or affect an intermediate reservation."""
    maximum = np.stack([np.maximum.reduce(rows) for rows in options])
    return np.maximum(maximum, starts).sum(axis=0, dtype=np.int64) > 1


def ranked_plans(
    starts: np.ndarray,
    options: Sequence[Sequence[np.ndarray]],
    errors: Sequence[Sequence[float]],
    *,
    max_plans: int = 65536,
) -> list[RegionalPlan]:
    """Enumerate a small repair neighbourhood without relaxing any prefix.

    The first entry in every row is the current allocation. Other entries must
    already satisfy municipal constraints. Return non-worsening combinations
    in order of fewer shared uses then lower concentration. Recheck the full
    history-dependent scores and subsequent substitutions before adoption.
    """
    _checked_options(starts, options, errors)
    if prod(map(len, options)) > max_plans:
        raise ValueError(
            "Reduce the number of options or municipalities in this search."
        )
    active = _possible_conflicts(starts, options)
    represented = starts[:, active].astype(np.int64)
    pending = represented.sum(axis=0) - np.cumsum(represented, axis=0)
    # Each ignored column is used zero or one times. Its contribution to
    # squared usage equals its count, even when a different option uses it.
    compact = [[x[active].astype(np.int64) for x in group] for group in options]
    total = int(starts.sum())
    selected: list[RegionalPlan] = []
    incumbent = None
    for picks in product(*(range(len(group)) for group in options)):
        matrix = np.stack([rows[j] for rows, j in zip(compact, picks, strict=True)])
        prefix = np.cumsum(matrix, axis=0)
        if (prefix + pending > 8).any():
            continue
        usage = prefix[-1]
        single = total - int(usage.sum())
        occupied = int(np.count_nonzero(matrix))
        plan = RegionalPlan(
            occupied - int(np.count_nonzero(usage)),
            int(usage @ usage) + single,
            total - single - occupied,
            int(usage.max(initial=int(single > 0))),
            sum(row[j] for row, j in zip(errors, picks, strict=True)),
            sum(j != 0 for j in picks),
            picks,
        )
        if incumbent is None:
            incumbent = plan
        if plan.protects(incumbent):
            selected.append(plan)
    return sorted(selected)
