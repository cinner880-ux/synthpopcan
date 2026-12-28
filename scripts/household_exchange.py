"""Guarded substitutions for the offline household pilots."""

from collections import Counter
from collections.abc import Iterable, Sequence

import numpy as np

if __package__:
    from .household_solver import run_milp
else:
    from household_solver import run_milp


def ready_for_guarded_search(before: np.ndarray, after: np.ndarray) -> bool:
    """Trigger the pilot's guarded search at 25 or more replaced local IDs."""
    if (
        before.ndim != 1
        or before.shape != after.shape
        or any(x.dtype.kind not in "iu" or (x < 0).any() for x in (before, after))
        or before.sum() != after.sum()
        or ((before != after) & ((before > 1) | (after > 1))).any()
    ):
        raise ValueError("Keep the household total and repeated local IDs unchanged.")
    return bool(np.count_nonzero(before != after) >= 50)


def _keep_first_pass(before, current, allowed, controls):
    """Validate a preliminary exchange before deciding to skip the next pass."""
    ready = ready_for_guarded_search(before, current)
    changed = before != current
    if (changed & ~allowed).any() or not np.array_equal(
        controls[:, changed] @ before[changed].astype(np.int64),
        controls[:, changed] @ current[changed].astype(np.int64),
    ):
        raise ValueError("First pass changed protected households or controls.")
    return ready


def _select_replacements(
    current, regional, controls, local, fresh, target, shared_only, seconds
):
    """Find and verify a balanced replacement from the eligible shortlist."""
    from scipy.optimize import Bounds, LinearConstraint

    indices = np.concatenate([local, fresh])
    matrix = np.vstack([np.ones(indices.size, dtype=np.int64), controls[:, indices]])
    totals = np.r_[local.size, target]
    # Minimize shared IDs first, then the number of replacements.
    cost = (regional[indices] > 1).astype(float)
    if not shared_only:
        cost[local.size :] = 0.9 / local.size
    fit = run_milp(
        cost,
        integrality=1,
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(matrix, totals, totals),
        options={"time_limit": seconds, "mip_rel_gap": 0.03},
    )
    if fit.x is None:
        return current.copy()
    selected = np.rint(fit.x).astype(np.int64)
    if not np.isin(selected, [0, 1]).all() or not np.array_equal(
        matrix @ selected, totals
    ):
        raise ValueError(
            "Exchange failed to preserve whole households or local controls."
        )
    result = current.copy()
    if ((regional[local] > 1) & (selected[: local.size] == 0)).any():
        result[indices] = selected
    return result


def diversify_small_households(
    current: np.ndarray,
    regional: np.ndarray,
    weights: np.ndarray,
    sizes: np.ndarray,
    eligible: np.ndarray,
    controls: np.ndarray,
    *,
    shared_only: bool = False,
    pool_limit: int = 2000,
    before_first_pass: np.ndarray | None = None,
    seconds: float = 2.0,
) -> np.ndarray:
    """Reduce cross-area reuse in one CSD without changing its control totals.

    Regional counts include this area. Update them after each accepted area.
    Supply nonnegative integer control rows including adult and child counts.
    Set shared_only for the first pass. The second pass can also move
    a regionally unique household to enable a group exchange. Never
    introduce a previously used ID or change a household of size five or more.

    For the optional adaptive second pass, supply the pre-exchange
    counts. Keep the first proposal when it already triggers guarded
    search. This saves a solve but can change the regional option set.
    Always screen both proposals against the original local limits.
    """
    if (
        current.ndim != 1
        or any(x.shape != current.shape for x in (regional, weights, sizes, eligible))
        or controls.ndim != 2
        or controls.shape[1] != current.size
        or eligible.dtype != bool
        or not isinstance(pool_limit, int)
        or pool_limit <= 0
        or not np.isfinite(seconds)
        or seconds <= 0
    ):
        raise ValueError(
            "Align candidate vectors and controls and use positive limits."
        )
    if (
        any(x.dtype.kind not in "iu" for x in (current, regional, sizes, controls))
        or (current < 0).any()
        or (regional < current).any()
        or (sizes < 1).any()
        or (controls < 0).any()
        or not np.isfinite(weights).all()
        or (weights < 0).any()
    ):
        raise ValueError("Check integer counts, regional usage and fractional weights.")
    allowed = eligible & (sizes <= 4) & (weights > 0)
    if before_first_pass is not None:
        if shared_only:
            raise ValueError("Supply first-pass counts only for the second pass.")
        if _keep_first_pass(before_first_pass, current, allowed, controls):
            return current.copy()
    movable = allowed & (current == 1)
    if shared_only:
        movable &= regional > 1
    local = np.flatnonzero(movable)
    fresh = np.flatnonzero(allowed & (regional == 0))
    if not fresh.size or not (regional[local] > 1).any():
        return current.copy()
    fresh = fresh[np.argsort(-weights[fresh], kind="stable")[:pool_limit]]
    target = controls[:, local].sum(axis=1, dtype=np.int64)
    fresh = fresh[~controls[target == 0][:, fresh].any(axis=0)]
    if not fresh.size:
        return current.copy()
    return _select_replacements(
        current, regional, controls, local, fresh, target, shared_only, seconds
    )


def local_exchange_changes(
    before: np.ndarray,
    after: np.ndarray,
    *,
    incomes: np.ndarray,
    reports: np.ndarray,
    adults: np.ndarray,
    values: np.ndarray,
    shelter: np.ndarray,
    mortgage: np.ndarray,
) -> dict[str, float]:
    """Compare two whole-household selections for the same 2021 Québec CSD.

    Pass sums of known personal incomes and counts of reporting members aged
    15+ per candidate. Housing distributions include missing and inapplicable
    categories. The dwelling value mean includes reported values only.
    """
    columns = (before, after, incomes, reports, adults, values, shelter, mortgage)
    if before.ndim != 1 or any(
        x.shape != before.shape or x.dtype.kind not in "iu" for x in columns
    ):
        raise ValueError("Supply aligned integer household vectors.")
    before, after, incomes, reports, adults, values, shelter, mortgage = (
        x.astype(np.int64, copy=False) for x in columns
    )
    n = int(before.sum())
    eligible = int(adults @ before)
    if (
        n <= 0
        or n != after.sum()
        or eligible <= 0
        or eligible != adults @ after
        or any((x < 0).any() for x in (before, after, reports, values, shelter))
        or (reports > adults).any()
        or ((reports == 0) & (incomes != 0)).any()
        or not np.isin(mortgage, [0, 1, 9]).all()
    ):
        raise ValueError("Check household totals, adult counts and reporting coverage.")

    delta = after - before

    def mean_gap(totals: np.ndarray, counts: np.ndarray) -> float:
        old, new = int(counts @ before), int(counts @ after)
        if not old or not new:
            return 0.0 if old == new else float("inf")
        return abs(float(totals @ after) / new - float(totals @ before) / old)

    def distance(codes: np.ndarray) -> float:
        _, groups = np.unique(codes, return_inverse=True)
        return float(50 * np.abs(np.bincount(groups, weights=delta)).sum() / n)

    known = ~np.isin(values, [88888888, 99999999])
    return {
        "income": mean_gap(incomes, reports),
        "price": mean_gap(values * known, known),
        "shelter_cost": abs(float(shelter @ delta)) / n,
        "value_tv": distance(values),
        "shelter_tv": distance(shelter),
        "mortgage_pp": 100 * abs(float((mortgage == 1) @ delta)) / n,
        "coverage_pp": 100 * abs(float(reports @ delta)) / eligible,
        "value_coverage_pp": 100 * abs(float(known @ delta)) / n,
    }


def within_local_limits(changes: dict[str, float]) -> bool:
    """Screen drift from the original CSD selection using pilot tolerances."""
    limits = {
        "income": 500.0,
        "price": 5000.0,
        "shelter_cost": 10.0,
        "value_tv": 4.0,
        "shelter_tv": 4.0,
        "mortgage_pp": 1.0,
        "coverage_pp": 0.2,
        "value_coverage_pp": 0.2,
    }
    return changes.keys() == limits.keys() and all(
        0 <= changes[name] <= limit for name, limit in limits.items()
    )


def _housing_categories(values, shelter, tenure, before, result):
    """Track histogram differences as individual exchanges are accepted."""
    categories = []
    distributions = [values, shelter]
    if tenure is not None:
        # A same-tenure move affects just one group in this joint histogram.
        distributions.append(np.unique(shelter, return_inverse=True)[1] * 2 + tenure)
    for data in distributions:
        _, codes = np.unique(data, return_inverse=True)
        histogram = np.bincount(codes, weights=result - before)
        categories.append((codes, histogram))
    return categories


def _improve_housing_pairs(
    src, dst, totals, denominator, residual, scale, categories, result
):
    """Apply the best eligible pair until no move improves the pooled score."""
    distribution_scale = 25.0 / result.sum()
    while src.size:
        changes = (totals[:, dst] - totals[:, src]) * denominator[:, None]
        gains = np.abs(residual[:, None]) - np.abs(residual[:, None] + changes)
        valid = (gains >= 0).all(axis=0)
        score = (gains[1:3] / scale[:, None]).sum(axis=0)
        for index, (codes, histogram) in enumerate(categories):
            # Moving a unit from an excess bin to a deficit bin reduces
            # total variation by one household. Other moves must be neutral.
            gain = np.where(
                codes[src] == codes[dst],
                0,
                (histogram[codes[src]] > 0).astype(int) - (histogram[codes[dst]] >= 0),
            )
            valid &= gain >= 0
            if index < 2:
                score += gain * distribution_scale
        score[~valid] = 0
        best = int(score.argmax())
        if score[best] <= 0:
            break
        i, j = src[best], dst[best]
        result[i] = 0
        result[j] = 1
        residual += changes[:, best]
        for codes, histogram in categories:
            histogram[codes[i]] -= 1
            histogram[codes[j]] += 1
        remaining = (src != i) & (dst != j)
        src, dst = src[remaining], dst[remaining]
    return result


def reduce_housing_drift(
    reference: np.ndarray,
    current: np.ndarray,
    regional: np.ndarray,
    weights: np.ndarray,
    matches: np.ndarray,
    *,
    incomes: np.ndarray,
    reports: np.ndarray,
    adults: np.ndarray,
    values: np.ndarray,
    shelter: np.ndarray,
    mortgage: np.ndarray,
    tenure: np.ndarray | None = None,
) -> np.ndarray:
    """Improve housing measures with prevalidated control-equivalent pairs.

    Each row of matches is a source and destination index. Callers supply
    eligible small households with identical control contributions and
    recheck the resulting counts. Regional usage includes this municipality.
    Only replace globally unique IDs by unused IDs. Never spend additional
    income or housing headroom to improve another measure. With tenure
    codes, also protect mean cost and cost distribution within each
    tenure, including small groups. Keep the pooled objective unchanged.
    """
    if (
        current.ndim != 1
        or matches.ndim != 2
        or matches.shape[1] != 2
        or matches.dtype.kind not in "iu"
        or (matches < 0).any()
        or (matches >= current.size).any()
        or regional.shape != current.shape
        or regional.dtype.kind not in "iu"
        or (regional < current).any()
        or (regional > 8).any()
        or weights.shape != current.shape
        or not np.isfinite(weights).all()
        or (weights < 0).any()
    ):
        raise ValueError("Check candidate pairs, weights and regional counts.")

    def measure(counts: np.ndarray) -> dict[str, float]:
        return local_exchange_changes(
            reference,
            counts,
            incomes=incomes,
            reports=reports,
            adults=adults,
            values=values,
            shelter=shelter,
            mortgage=mortgage,
        )

    original = measure(current)
    if not within_local_limits(original):
        raise ValueError("Start with a selection inside all local limits.")
    result = current.astype(np.int64)
    src, dst = matches.T
    known = ~np.isin(values, [88888888, 99999999])
    allowed = (
        (current[src] == 1)
        & (regional[src] == 1)
        & (regional[dst] == 0)
        & (weights[dst] > 0)
        & (reports[src] == reports[dst])
        & (adults[src] == adults[dst])
        & (known[src] == known[dst])
        & (mortgage[src] == mortgage[dst])
    )
    if tenure is not None:
        if (
            tenure.shape != current.shape
            or tenure.dtype.kind not in "iu"
            or not np.isin(tenure, [1, 2]).all()
            or int(current[tenure == 1].sum()) != int(reference[tenure == 1].sum())
        ):
            raise ValueError("Check tenure codes and owner and tenant counts.")
        allowed &= tenure[src] == tenure[dst]
    src, dst = src[allowed], dst[allowed]
    if not src.size:
        return result

    # Reporting denominators stay fixed. Compare integer residuals by
    # cross multiplication, including when reference coverage differs.
    totals = np.stack([incomes, values * known, shelter]).astype(np.int64)
    counts = np.stack([reports, known, np.ones_like(reports)]).astype(np.int64)
    before = reference.astype(np.int64)
    if tenure is not None:
        groups = np.stack([tenure == code for code in (1, 2)])
        totals = np.vstack([totals, groups * shelter.astype(np.int64)])
        counts = np.vstack([counts, groups])
    denominator = counts @ before
    actual = counts @ result
    residual = (totals @ result) * denominator - (totals @ before) * actual
    scale = np.maximum(1, denominator[1:3] * actual[1:3]) * np.array([5000.0, 10.0])
    categories = _housing_categories(values, shelter, tenure, before, result)
    result = _improve_housing_pairs(
        src, dst, totals, denominator, residual, scale, categories, result
    )
    final = measure(result)
    if not within_local_limits(final) or any(final[k] > v for k, v in original.items()):
        raise ValueError("Replacement increased a local drift measure.")
    return result


def choose_local_exchange(
    current: np.ndarray,
    regional: np.ndarray,
    alternatives: Iterable[tuple[str, np.ndarray, dict[str, float]]],
    *,
    copy_limit: int = 8,
) -> tuple[str, np.ndarray, int]:
    """Choose among prevalidated, control-equivalent local selections.

    Measure every alternative against the same original selection. Regional
    usage includes this area. Preserve all local repeat multiplicities, so
    each extra unique ID eliminates one use across municipal boundaries.
    Keep the first selection on a tie. Never mutate the supplied totals.
    """
    if (
        current.ndim != 1
        or current.shape != regional.shape
        or current.dtype.kind not in "iu"
        or regional.dtype.kind not in "iu"
        or (current < 0).any()
        or (regional < current).any()
        or (regional > copy_limit).any()
    ):
        raise ValueError("Check local and regional counts against the copy limit.")
    outside = regional.astype(np.int64) - current.astype(np.int64)
    best = ("base", current.copy(), 0)
    for label, option, changes in alternatives:
        if (
            option.shape != current.shape
            or option.dtype.kind not in "iu"
            or (option < 0).any()
            or option.sum() != current.sum()
            or ((option != current) & ((option > 1) | (current > 1))).any()
        ):
            raise ValueError(
                "Exchange must preserve household and local repeat counts."
            )
        if not within_local_limits(changes):
            continue
        updated = outside + option.astype(np.int64)
        gain = int(np.count_nonzero(updated) - np.count_nonzero(regional))
        if gain > best[2] and (updated <= copy_limit).all():
            best = (label, option.copy(), gain)
    return best


def _check_exchange_inputs(
    changes,
    bounds,
    housing,
    shared_count,
    household_count,
    seconds,
    strategy,
    direct_restart,
):
    if strategy not in ("standard", "signed", "direct") or (
        direct_restart and strategy != "standard"
    ):
        raise ValueError(
            "Choose standard search for restarts or a separate signed or direct search."
        )
    if (
        changes.ndim != 2
        or bounds.shape != (changes.shape[0],)
        or not np.isfinite(changes).all()
        or not np.isfinite(bounds).all()
        or (bounds < 0).any()
        or not 0 < shared_count < changes.shape[1]
        or shared_count > household_count
        or not np.isfinite(seconds)
        or seconds <= 0
    ):
        raise ValueError("Check exchange candidate columns, bounds and search budget.")
    n = changes.shape[1]
    if len(housing) != 2 or any(
        h.ndim != 2
        or h.shape[1] != n
        or not np.isin(h, [0, 1]).all()
        or not (h.sum(axis=0) == 1).all()
        for h in housing
    ):
        raise ValueError("Each candidate must have one value and shelter category.")


def _exchange_passes(strategy):
    """Allocate the original common deadline across the requested searches."""
    passes = [(True, 0.0, 0.36), (False, 0.0, 0.34), (True, 0.04, 0.30)]
    if strategy == "signed":
        passes = [(True, 0.0, 18 / 35), (False, 0.0, 17 / 35)]
    elif strategy == "direct":
        passes = [(True, 0.04, 1.0)]
    return passes


def _checked_exchange(
    values, direct, shared_count, signs, matrix, bounds, housing, household_count
):
    """Decode either search encoding and enforce all changes on the same scale."""
    flips = np.rint(values[: len(signs)]).astype(int)
    if direct:
        flips[:shared_count] = 1 - flips[:shared_count]
    delta = flips * signs
    if (
        not np.isin(flips, [0, 1]).all()
        or delta.sum()
        or (np.abs(matrix @ flips) > bounds + 1e-7).any()
        or any(np.abs(h @ delta).sum() > 2 * (household_count // 25) for h in housing)
    ):
        raise ValueError("Solver returned an invalid household exchange.")
    return delta


def search_local_exchange(
    changes: np.ndarray,
    bounds: np.ndarray,
    housing: tuple[np.ndarray, np.ndarray],
    household_count: int,
    shared_count: int,
    *,
    seconds: float = 8,
    single_thread: bool = True,
    direct_restart: bool = False,
    strategy: str = "standard",
) -> tuple[np.ndarray, list[int]]:
    """Search for a guarded group exchange in the offline Québec pilot.

    Columns are once-used local IDs shared elsewhere, then unused candidates.
    Supply per-household contributions to exact controls (zero bounds) and scaled
    monetary totals (positive bounds). The two housing matrices must each
    encode exactly one category per candidate. The caller also rechecks the
    realized household file against all local limits before selection.

    With direct_restart, spend the final 30% on a keep/drop formulation
    instead of running a separate direct search. This returns at most one
    proposal and can miss alternatives useful to the regional selector.

    For a shorter paired search, call "signed" and "direct" separately
    with their own budgets. The former keeps the two unpenalized passes.
    The latter minimizes retained shared IDs plus the housing penalty.
    Both return the same signed change vector format.
    """
    from time import monotonic

    from scipy.optimize import Bounds, LinearConstraint
    from scipy.sparse import csc_matrix, eye, hstack

    _check_exchange_inputs(
        changes,
        bounds,
        housing,
        shared_count,
        household_count,
        seconds,
        strategy,
        direct_restart,
    )
    n = changes.shape[1]
    signs = np.ones(n, dtype=int)
    signs[:shared_count] = -1
    # Qualifying exchanges preserve population size. Total increases in
    # category counts then equal half the L1 distance for each distribution.
    matrix = changes * signs
    if not ((bounds == 0) & (changes == 1).all(axis=1)).any():
        matrix = np.vstack([matrix, signs])
        bounds = np.r_[bounds, 0.0]
    categories = np.vstack(housing)
    active = categories.any(axis=1)
    m = int(active.sum())
    groups = np.repeat(np.eye(2), [len(h) for h in housing], axis=1)[:, active]
    constraints = [
        LinearConstraint(
            # SciPy accepts array bounds despite scalar annotations.
            hstack([matrix, csc_matrix((len(bounds), m))]),
            -bounds,  # pyright: ignore[reportArgumentType]
            bounds,  # pyright: ignore[reportArgumentType]
        ),
        LinearConstraint(hstack([categories[active] * signs, -eye(m)]), -np.inf, 0),
        LinearConstraint(
            hstack([csc_matrix((2, n)), groups]), -np.inf, household_count // 25
        ),
    ]
    integrality = np.r_[np.ones(n), np.zeros(m)]
    limits = Bounds(0, np.r_[np.ones(n), np.full(m, np.inf)])
    status = []
    deadline = monotonic() + seconds
    passes = _exchange_passes(strategy)
    for presolve, penalty, fraction in passes:
        direct = strategy == "direct" or (direct_restart and penalty > 0)
        model = constraints
        if direct:
            # Complement the shared binary variables. The unchanged local
            # selection is now [1, ..., 1, 0, ..., 0] instead of all zeros.
            raw = matrix * signs
            center = raw[:, :shared_count].sum(axis=1)
            cats = categories[active].astype(float)
            current = cats[:, :shared_count].sum(axis=1)
            # Equal household totals make the positive change alone
            # sufficient. Preserve the historical two-sided restart.
            directions = (1,) if strategy == "direct" else (-1, 1)
            model = [
                LinearConstraint(
                    hstack([raw, csc_matrix((len(bounds), m))]),
                    center - bounds,  # pyright: ignore[reportArgumentType]
                    center + bounds,  # pyright: ignore[reportArgumentType]
                ),
                *[
                    LinearConstraint(
                        hstack([direction * cats, -eye(m)]),
                        -np.inf,
                        direction * current,  # pyright: ignore[reportArgumentType]
                    )
                    for direction in directions
                ],
                LinearConstraint(
                    hstack([csc_matrix((2, n)), groups]),
                    -np.inf,
                    len(directions) * (household_count // 25),
                ),
            ]
        remaining = min(seconds * fraction, deadline - monotonic())
        if remaining <= 0:
            break
        # SciPy forwards the single-thread option to HiGHS for parallel pilots.
        fit = run_milp(
            np.r_[
                np.full(shared_count, 1 if direct else -1),
                np.zeros(n - shared_count),
                np.full(m, penalty / 2 if direct_restart else penalty),
            ],
            integrality=integrality,
            bounds=limits,
            constraints=model,
            single_thread=single_thread,
            options={
                "time_limit": remaining,
                "presolve": presolve,
                "mip_rel_gap": 0.05,
            },
        )
        if fit.status not in (0, 1):
            raise RuntimeError(f"Household exchange solver failed ({fit.message})")
        status.append(fit.status)
        if fit.x is not None:
            delta = _checked_exchange(
                fit.x,
                direct,
                shared_count,
                signs,
                matrix,
                bounds,
                housing,
                household_count,
            )
            if delta.any():
                return delta, status
        if fit.status == 0:
            break
    return np.zeros(n, dtype=int), status


def recovery_schedule(
    cost: int, ceiling: int, *, strategy: str = "standard"
) -> tuple[tuple[int, float, int | None], ...]:
    """Return maximum size, seconds per area and optional priority-list length.

    Stop on reaching the ceiling. Recheck proposals against the original
    population. Both experimental orders retain the full fallback schedule.
    """
    if min(cost, ceiling) < 0 or strategy not in ("standard", "screen", "two-first"):
        raise ValueError(
            "Check squared usage, concentration ceiling and recovery strategy."
        )
    if cost <= ceiling:
        return ()
    standard = ((1, 1.75, None), (2, 1.75, None), (4, 1.75, None))
    if strategy == "screen":
        return ((1, 0.35, None), (2, 0.55, None), *standard)
    if strategy == "two-first" and 100 * (cost - ceiling) > ceiling:
        return ((2, 1.75, 5), *standard)
    return standard


def refine_shared_households(
    reference: np.ndarray,
    current: np.ndarray,
    regional: np.ndarray,
    weights: np.ndarray,
    sizes: np.ndarray,
    eligible: np.ndarray,
    controls: np.ndarray,
    monetary: np.ndarray,
    limits: np.ndarray,
    housing: tuple[np.ndarray, np.ndarray],
    *,
    max_size: int = 1,
    seconds: float = 1.75,
) -> np.ndarray:
    """Propose replacements for shared small households after joint selection.

    Pass the original regional fit as reference and an already screened
    selection as current. Regional counts include current. Preserve the
    current exact controls (including reporting counts), with monetary and
    distribution limits measured from reference. Recheck all local measures
    and rerun joint selection before accepting a proposal.
    """

    from scipy.optimize import Bounds, LinearConstraint
    from scipy.sparse import csc_matrix, eye, hstack

    if (
        current.ndim != 1
        or any(
            x.shape != current.shape or x.dtype.kind not in "iu" or (x < 0).any()
            for x in (reference, current, regional, sizes)
        )
        or (regional < current).any()
        or (regional > 8).any()
        or reference.sum() != current.sum()
        or (sizes < 1).any()
        or eligible.shape != current.shape
        or eligible.dtype.kind != "b"
        or weights.shape != current.shape
        or not np.isfinite(weights).all()
        or (weights < 0).any()
        or not 1 <= max_size <= 4
        or not np.isfinite(seconds)
        or seconds <= 0
        or controls.ndim != 2
        or controls.shape[1] != current.size
        or controls.dtype.kind not in "iu"
        or (controls < 0).any()
        or monetary.shape != (3, current.size)
        or not np.isfinite(monetary).all()
        or limits.shape != (3,)
        or not np.isfinite(limits).all()
        or (limits < 0).any()
        or len(housing) != 2
        or any(
            h.ndim != 2
            or h.shape[1] != current.size
            or not np.isin(h, [0, 1]).all()
            or not (h.sum(axis=0) == 1).all()
            for h in housing
        )
    ):
        raise ValueError(
            "Check shared household counts, eligibility, controls and limits."
        )
    allowed = eligible & (sizes <= max_size)
    src = np.flatnonzero(allowed & (current == 1) & (regional > 1))
    dst = np.flatnonzero(allowed & (regional == 0) & (weights > 0))
    target = controls[:, src].sum(axis=1)
    dst = dst[np.argsort(-weights[dst], kind="stable")[:1500]]
    dst = dst[~controls[target == 0][:, dst].any(axis=0)]
    if not len(src) or not len(dst):
        return current.copy()
    idx = np.r_[src, dst]
    n = len(idx)
    fixed = current.astype(np.int64)
    fixed[src] = 0
    offset = reference.astype(np.int64) - fixed
    scale = np.array([10000, 10000, 100])
    center = monetary @ offset
    matrix = np.vstack(
        [controls[:, idx], np.ones(n), monetary[:, idx] / scale[:, None]]
    )
    lower = np.r_[target, len(src), (center - limits) / scale]
    upper = np.r_[target, len(src), (center + limits) / scale]
    categories = np.vstack([h[:, idx] for h in housing]).astype(float)
    base = np.concatenate([h @ offset for h in housing])
    active = categories.any(axis=1) | (base != 0)
    m = int(active.sum())
    groups = np.repeat(np.eye(2), [len(h) for h in housing], axis=1)[:, active]
    allowance = int(current.sum()) // 25
    constraints = [
        LinearConstraint(hstack([matrix, csc_matrix((len(lower), m))]), lower, upper),  # pyright: ignore[reportArgumentType]
        LinearConstraint(hstack([categories[active], -eye(m)]), -np.inf, base[active]),  # pyright: ignore[reportArgumentType]
        LinearConstraint(hstack([csc_matrix((2, n)), groups]), -np.inf, allowance),
    ]
    # Removing one shared use and adding one unused ID saves 2*(uses-1)
    # in squared usage. Prefer smaller housing changes on close scores.
    fit = run_milp(
        np.r_[regional[src] - 1, np.zeros(len(dst)), np.full(m, 0.001)],
        integrality=np.r_[np.ones(n), np.zeros(m)],
        bounds=Bounds(0, np.r_[np.ones(n), np.full(m, np.inf)]),
        constraints=constraints,
        options={"time_limit": seconds, "mip_rel_gap": 0.05},
    )
    if fit.status not in (0, 1):
        raise RuntimeError(f"Household refinement failed ({fit.message})")
    if fit.x is None:
        return current.copy()
    result = fixed
    result[idx] = np.rint(fit.x[:n]).astype(int)
    change = result - reference.astype(np.int64)
    if (
        not np.isin(result[idx], [0, 1]).all()
        or result.sum() != current.sum()
        or not np.array_equal(controls[:, idx] @ result[idx], target)
        or (np.abs(monetary @ change) > limits).any()
        or any(np.abs(h @ change).sum() > 2 * allowance for h in housing)
    ):
        raise ValueError("Solver returned an invalid shared household refinement.")
    return result


def _municipal_options(rows, fixed, copy_limit):
    """Deduplicate valid choices with identical local totals and repeats."""
    if not len(rows):
        raise ValueError("Each municipality needs at least one option.")
    for row in rows:
        if (
            row.ndim != 1
            or row.dtype.kind not in "iu"
            or (row < 0).any()
            or (row > copy_limit).any()
            or (fixed is not None and row.shape != fixed.shape)
            or row.shape != rows[0].shape
        ):
            raise ValueError("Align nonnegative integer candidate counts.")
    # Sort packed rows instead of constructing a structured field
    # for each of the tens of thousands of candidate IDs.
    dtype = np.dtype("u1" if copy_limit < 256 else ">i8")
    packed = sorted({row.astype(dtype, copy=False).tobytes() for row in rows})
    block = (
        np.frombuffer(b"".join(packed), dtype=dtype)
        .reshape(len(packed), rows[0].size)
        .astype(np.int64)
    )
    if (
        np.ptp(block.sum(axis=1))
        or ((block.max(axis=0) > 1) & (np.ptp(block, axis=0) > 0)).any()
    ):
        raise ValueError("Preserve local totals and repeated households.")
    return block


def _option_patterns(alternatives, copy_limit):
    """Separate fixed households from those affected by choosing an option."""
    areas = sorted(alternatives)
    options = []
    groups = []
    fixed = None
    # Collect only IDs whose presence varies. Identical incidence patterns
    # across the options can share a single set of usage variables.
    incidence: dict[int, list[int]] = {}
    for area in areas:
        rows = alternatives[area]
        block = _municipal_options(rows, fixed, copy_limit)
        common = block.min(axis=0)
        fixed = common if fixed is None else fixed + common
        start = len(options)
        groups.append(range(start, start + len(block)))
        for row in block:
            for index in np.flatnonzero(row != common):
                incidence.setdefault(int(index), []).append(len(options))
            options.append(row.astype(np.int8 if copy_limit <= 127 else np.int64))

    assert fixed is not None
    if fixed.max(initial=0) > copy_limit:
        raise ValueError("Fixed households already exceed the copy limit.")
    patterns = Counter((int(fixed[i]), tuple(cols)) for i, cols in incidence.items())
    return areas, options, groups, fixed, patterns


def _choose_options(n, groups, fixed, patterns, copy_limit, max_squared_usage):
    """Minimize overlap subject to capacity and the concentration ceiling."""
    from scipy.optimize import Bounds, LinearConstraint
    from scipy.sparse import coo_matrix

    cost = [0] * n
    squares = [0] * n
    rows_idx, cols_idx, coefficients = [], [], []

    def add(row: int, col: int, value: int) -> None:
        rows_idx.append(row)
        cols_idx.append(col)
        coefficients.append(value)

    for i, group in enumerate(groups):
        for col in group:
            add(i, col, 1)
    area_by_option = [area for area, group in enumerate(groups) for _ in group]
    for i, ((base, columns), count) in enumerate(sorted(patterns.items()), len(groups)):
        for col in columns:
            add(i, col, 1)
        # Successive uses cost 1, 3, 5, ... in squared usage. Only the
        # first use of a previously absent ID increases distinct coverage.
        # Each area picks one option and contributes at most one variable
        # copy. Multiple options in that area cannot add further uses.
        possible_uses = len({area_by_option[col] for col in columns})
        for level in range(base, min(copy_limit, base + possible_uses)):
            add(i, len(cost), -1)
            marginal = count * (2 * level + 1)
            squares.append(marginal)
            reward = count * (max_squared_usage + 1) if level == 0 else 0
            cost.append(marginal - reward)

    m = len(groups) + len(patterns)
    matrix = coo_matrix((coefficients, (rows_idx, cols_idx)), shape=(m, len(cost)))
    rhs = np.r_[np.ones(len(groups)), np.zeros(len(patterns))]
    return run_milp(
        np.asarray(cost, dtype=float),
        integrality=np.r_[np.ones(n), np.zeros(len(cost) - n)],
        bounds=Bounds(0, 1),
        constraints=[
            LinearConstraint(matrix, rhs, rhs),  # pyright: ignore[reportArgumentType]
            LinearConstraint(
                np.asarray(squares), -np.inf, max_squared_usage - int(fixed @ fixed)
            ),
        ],
        options={"mip_rel_gap": 0.0, "time_limit": 30.0},
    )


def select_regional_exchanges(
    alternatives: dict[str, Sequence[np.ndarray]],
    *,
    max_squared_usage: int,
    copy_limit: int = 8,
) -> dict[str, np.ndarray]:
    """Choose one prevalidated whole solution per area in the offline pilot.

    Inputs use the same candidate order everywhere. Local repeat counts
    must be unchanged. The caller checks local controls and drift before
    pooling options and supplies the best prior sum of squared usage.
    """
    if not alternatives or copy_limit < 1 or max_squared_usage < 1:
        raise ValueError("Supply municipal options and positive regional limits.")
    areas, options, groups, fixed, patterns = _option_patterns(alternatives, copy_limit)
    fit = _choose_options(
        len(options), groups, fixed, patterns, copy_limit, max_squared_usage
    )
    if not fit.success or fit.x is None:
        raise RuntimeError(f"Regional household selection failed ({fit.message})")
    selected = {}
    for area, group in zip(areas, groups, strict=True):
        chosen = [j for j in group if fit.x[j] > 0.5]
        if len(chosen) != 1:
            raise ValueError("Expected one selection per municipality.")
        selected[area] = options[chosen[0]].astype(np.int64)
    usage = np.sum(list(selected.values()), axis=0)
    if usage.max(initial=0) > copy_limit or usage @ usage > max_squared_usage:
        raise ValueError("Regional selection exceeded a usage limit.")
    return selected
