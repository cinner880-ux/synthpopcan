"""Capacity, composition and shelter protections for regional selection."""

from collections.abc import Iterator
from numbers import Integral
from typing import cast

import numpy as np
from numpy.typing import NDArray

from synthpopcan._regional_scipy import Constraint, optimize, sparse


def remaining_copies(
    used: np.ndarray,
    reserved: np.ndarray,
    anchor: np.ndarray,
    veto: NDArray[np.bool_],
    *,
    cap: int = 8,
) -> np.ndarray:
    """Return available copies while protecting the current feasible fallback.

    Count actual selections across the shared draw. Reserve every later
    municipality's fallback copies, including those in other cohorts. The
    current fallback is part of the available capacity. Never clamp away
    a reservation, even for a vetoed candidate.
    """
    counts = (used, reserved, anchor)
    if (
        type(cap) is not int
        or not 1 <= cap <= np.iinfo(np.int64).max // 3
        or veto.ndim != 1
        or veto.dtype != bool
        or any(
            a.shape != veto.shape
            or a.dtype.kind not in "iu"
            or (a < 0).any()
            or (a > cap).any()
            for a in counts
        )
    ):
        raise ValueError(
            "Align whole copy counts and veto flags within the pool limit."
        )
    available = (
        np.where(veto, 0, cap) - used.astype(np.int64) - reserved.astype(np.int64)
    )
    if (available < anchor.astype(np.int64)).any():
        raise ValueError(
            "The shared pool cannot retain all fallbacks. Check earlier copies, "
            "future reservations and vetoes before fitting."
        )
    return available


def tenure_cost_bounds(
    tenure: np.ndarray,
    shelter: np.ndarray,
    weights: np.ndarray,
    counts: np.ndarray,
    *,
    tolerance: float = 10.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Linear bounds on monthly shelter totals, given fixed tenure counts.

    Counts are exact owner then tenant targets. Use the full fractional
    weights before restricting the integer candidate set. Never use observed
    benchmark costs as constraints.
    """
    if (
        tenure.ndim != 1
        or weights.shape != tenure.shape
        or shelter.shape != tenure.shape
        or counts.shape != (2,)
        or counts.dtype.kind not in "iu"
        or (counts < 0).any()
        or not np.isin(tenure, [1, 2]).all()
        or not np.isfinite(weights).all()
        or (weights < 0).any()
        or not np.isfinite(shelter).all()
        or (shelter < 0).any()
        or not np.isfinite(tolerance)
        or tolerance < 0
    ):
        raise ValueError("Check tenure targets, costs, weights and monthly tolerance.")
    groups = np.stack([tenure == 1, tenure == 2])
    totals = groups @ weights
    if (
        not np.allclose(totals, counts, atol=0.01, rtol=0)
        or ((counts > 0) & (totals == 0)).any()
    ):
        raise ValueError("Fractional weights must match the owner and tenant targets.")
    matrix = groups * shelter.astype(float)
    means = np.divide(matrix @ weights, totals, out=np.zeros(2), where=totals > 0)
    return (
        matrix,
        np.maximum(means - tolerance, 0) * counts,
        (means + tolerance) * counts,
    )


def bounded_tenure_constraint(
    tenure: np.ndarray,
    shelter: np.ndarray,
    weights: np.ndarray,
    counts: np.ndarray,
    candidate_indices: np.ndarray,
    auxiliary_columns: int,
    *,
    tolerance: float = 10.0,
) -> Constraint:
    """Attach both cost bounds to a shortlisted, copy-expanded SciPy MILP.

    One index per binary copy column, then zero or more auxiliary columns.
    The model must separately enforce the exact tenure counts.
    """
    solver = optimize()
    matrices = sparse()

    if (
        candidate_indices.ndim != 1
        or candidate_indices.dtype.kind not in "iu"
        or (candidate_indices < 0).any()
        or (candidate_indices >= tenure.size).any()
        or auxiliary_columns < 0
    ):
        raise ValueError("Check candidate indices and auxiliary column count.")
    costs, lower, upper = tenure_cost_bounds(
        tenure, shelter, weights, counts, tolerance=tolerance
    )
    # Express dollar totals in thousands, as in the pilot's cost rows.
    matrix = matrices.hstack(
        [
            costs[:, candidate_indices] / 1000,
            matrices.csc_matrix((2, auxiliary_columns)),
        ],
        format="csc",
    )
    return solver.LinearConstraint(matrix, lower / 1000, upper / 1000)


def renter_reference_rows(
    size: np.ndarray,
    under_15: np.ndarray,
    tenure: np.ndarray,
    shelter_cost: np.ndarray,
    flag_counts: np.ndarray | None = None,
    *,
    support: NDArray[np.bool_] | None = None,
) -> np.ndarray:
    """Keep sparse renter characteristics visible during integer selection.

    In every region pass the positive fractional weight mask as support.
    Compare rows on those candidates before shortlisting, so locally
    indistinguishable characteristics incur one penalty. Omitting the mask
    compares the whole draw for historical replays. Columns retain candidate
    order. Multiply by fractional weights for soft totals, preserving all
    hard constraints and selection checks. Omit flags for broad-only fits.
    """
    if (
        size.ndim != 1
        or any(x.shape != size.shape for x in (under_15, tenure, shelter_cost))
        or not np.isin(size, np.arange(1, 8)).all()
        or not np.isin(tenure, [1, 2]).all()
        or not np.isfinite(shelter_cost).all()
        or (shelter_cost < 0).any()
        or not np.isin(under_15, np.arange(8)).all()
        or (under_15 > size).any()
    ):
        raise ValueError(
            "Check linked household sizes, child counts, tenure and costs."
        )
    if flag_counts is not None and (
        flag_counts.shape != (4, size.size)
        or not np.isin(flag_counts, np.arange(8)).all()
        or not np.array_equal(flag_counts.sum(axis=0), size)
    ):
        raise ValueError("Count each member in one of the four response categories.")
    renters = tenure == 2
    if support is not None:
        if support.shape != size.shape or support.dtype.kind != "b":
            raise ValueError("Supply one boolean support flag per household.")
        renters &= support
    rows: list[np.ndarray] = []
    for n in (6, 7):
        homes = (size == n) & renters
        rows.extend(
            [
                homes,
                homes & (under_15 == 0),
                homes & (shelter_cost == 0),
                homes & (under_15 == n - 2),
            ]
        )
        if flag_counts is not None:
            # Order is English, French, both, neither. Scale residents to
            # household units so larger families don't carry extra weight.
            rows.extend(
                [
                    homes & (flag_counts[3] == n),
                    homes * flag_counts[3] / n,
                    homes & ((flag_counts > 0).sum(axis=0) == 1),
                ]
            )
    # Identical rows would inadvertently double the penalty in thin cells.
    matrix = np.stack(rows).astype(float)
    matrix = matrix[matrix.any(axis=1)]
    if not len(matrix):
        return matrix
    # Comparing only relevant columns preserves row equality and ordering.
    _, indices = np.unique(matrix[:, matrix.any(axis=0)], axis=0, return_index=True)
    return matrix[indices]


def renter_preference(
    size: np.ndarray,
    tenure: np.ndarray,
    *,
    two_person_total: int,
    owners: int,
    renters: int,
) -> tuple[NDArray[np.bool_], float]:
    """Return one absolute-deviation row in households and its unrounded goal.

    The caller supplies unsuppressed long-form counts after combining tenants
    with band or government dwellings. The exact two-person margin comes from
    the fitted Profile, so the denominator for the share is the sum of the
    two published leaves. A published zero is a preference, never a veto.
    """
    for count in (two_person_total, owners, renters):
        if isinstance(count, bool) or not isinstance(count, Integral) or count < 0:
            raise ValueError("Use nonnegative integer counts from available cells.")
    denominator = int(owners) + int(renters)
    if not denominator:
        raise ValueError(
            "Omit the preference when neither tenure has a positive count."
        )
    if (
        size.ndim != 1
        or size.shape != tenure.shape
        or size.dtype.kind not in "iu"
        or (size < 1).any()
        or not np.isin(tenure, [1, 2]).all()
    ):
        raise ValueError("Align household sizes and owner (1) or renter (2) codes.")
    return (size == 2) & (tenure == 2), int(two_person_total) * int(
        renters
    ) / denominator


def _rate_bounds(
    count: np.ndarray, picks: np.ndarray, centre: float, radius: float
) -> Iterator[tuple[np.ndarray, float, float]]:
    """Linearize a rate interval, omitting bounds already implied by [0, 1]."""
    low, high = centre - radius, centre + radius
    if low > 1e-12:
        yield count - low * picks, 0, np.inf
    if high < 1 - 1e-12:
        yield count - high * picks, -np.inf, 0


def _bedroom_bounds(
    bedrooms: np.ndarray,
    group: NDArray[np.bool_],
    columns: np.ndarray,
    expected: np.ndarray,
    observed: np.ndarray,
    picks: np.ndarray,
) -> Iterator[tuple[np.ndarray, float, float]]:
    # Total variation is the largest absolute probability difference
    # over subsets. Each complementary pair needs just one subset.
    ref = bedrooms[:, group] @ expected
    radius = np.abs(bedrooms[:, group] @ observed - ref).sum() / 2
    cells = bedrooms[:, columns] * picks
    for subset in range(1, 16):
        use = (subset >> np.arange(4)) & 1
        centre = cast(float, use @ ref[:4])
        count = use @ cells[:4]
        yield from _rate_bounds(count, picks, centre, radius)


def two_person_bounds(
    matrix: np.ndarray,
    shelter: np.ndarray,
    weights: np.ndarray,
    baseline: np.ndarray,
    columns: np.ndarray,
    *,
    protect_owner_cost: bool = False,
    tighten_counts: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bound two-person outcomes using only the fractional fit and baseline.

    The first 40 rows follow the 2021 broad matrix. Columns are the source
    indices of the binary household copies. A rate bound becomes a linear
    constraint after multiplying by the realized group size. Preserve a
    positive denominator wherever the baseline supplies one. The optional
    count bounds require the model to fix size-two and both tenure totals
    at their baseline values. They supplement the original rows, including
    when solving a relaxation or a restricted shortlist. Both options
    default off to reproduce the earlier research fits.
    """
    if (
        matrix.ndim != 2
        or matrix.shape[0] < 40
        or weights.ndim != 1
        or matrix.shape[1] != weights.size
        or any(v.shape != weights.shape for v in (baseline, shelter))
        or columns.ndim != 1
        or columns.dtype.kind not in "iu"
        or (columns < 0).any()
        or (columns >= weights.size).any()
        or baseline.dtype.kind not in "iu"
        or (baseline < 0).any()
        or not np.isfinite(weights).all()
        or (weights < 0).any()
        or (weights[baseline > 0] <= 0).any()
    ):
        raise ValueError("Check candidate columns, weights and whole household counts.")
    two = matrix[34:40].sum(0) == 2
    child = matrix[34:36].sum(0)
    renter = two & (matrix[6] == 1)
    owner = two & (matrix[5] == 1)
    bedrooms = matrix[12:17]
    priced = two if protect_owner_cost else renter
    if (
        not np.array_equal(owner ^ renter, two)
        or not np.isin(child[two], [0, 1]).all()
        or not np.isin(matrix[7, renter], [0, 1]).all()
        or not np.isin(bedrooms[:, renter], [0, 1]).all()
        or not (bedrooms[:, renter].sum(0) == 1).all()
        or not np.isfinite(shelter[priced]).all()
        or (shelter[priced] < 0).any()
    ):
        raise ValueError("Check two-person tenure, children, housing and costs.")
    bounds: list[tuple[np.ndarray, float, float]] = []
    for group, features in ((owner, (child,)), (renter, (child, matrix[7]))):
        n = baseline[group].sum()
        if n == 0:
            continue
        observed = baseline[group] / float(n)
        expected = weights[group] / weights[group].sum()
        picks = group[columns].astype(float)
        bounds.append((picks, 1, np.inf))

        for feature in features:
            ref = feature[group] @ expected
            gap = abs(feature[group] @ observed - ref)
            bounds.extend(_rate_bounds(feature[columns] * picks, picks, ref, gap))

        if group is renter or protect_owner_cost:
            mean = shelter[group] @ observed
            cost = np.where(picks, shelter[columns], 0.0)
            bounds.append(((cost - (mean - 10) * picks) / 100, 0, np.inf))
            bounds.append(((cost - (mean + 10) * picks) / 100, -np.inf, 0))
        if group is renter:
            bounds.extend(
                _bedroom_bounds(bedrooms, group, columns, expected, observed, picks)
            )
    if tighten_counts:
        lo, hi = _implied_renter_range(
            matrix, weights, baseline, columns, owner, renter, child
        )
        bounds.append((renter[columns].astype(float), lo, hi))
    return (
        np.asarray([row for row, _, _ in bounds], dtype=float).reshape(
            len(bounds), len(columns)
        ),
        np.array([low for _, low, _ in bounds]),
        np.array([high for _, _, high in bounds]),
    )


def _possible_rates(n: np.ndarray, ref: float, observed: float) -> NDArray[np.bool_]:
    """The nearest integer numerator minimizes error at a fixed denominator."""
    expected = n * ref
    return abs(expected - np.rint(expected)) <= abs(ref - observed) * n + 1e-7


def _minimum_bedroom_distance(n: np.ndarray, shares: np.ndarray) -> np.ndarray:
    """Smallest total variation times group size, for whole bedroom counts."""
    # Rounding up the largest remainders minimizes L1 at fixed total.
    expected = n[:, None] * shares
    counts = np.floor(expected)
    order = np.argsort(np.argsort(counts - expected, axis=1), axis=1)
    counts += order < (n - counts.sum(axis=1))[:, None]
    return abs(counts - expected).sum(axis=1) / 2


def _implied_renter_range(
    matrix: np.ndarray,
    weights: np.ndarray,
    baseline: np.ndarray,
    columns: np.ndarray,
    owner: NDArray[np.bool_],
    renter: NDArray[np.bool_],
    child: np.ndarray,
) -> tuple[int, int]:
    """Intersect integer support for both tenures at a fixed size-two total."""
    total = int(baseline[owner | renter].sum())
    rentals = np.arange(total + 1)
    valid = np.ones(total + 1, dtype=bool)
    for group, tenure, n in ((owner, 5, total - rentals), (renter, 6, rentals)):
        valid &= n <= int(baseline[matrix[tenure] == 1].sum())
        valid &= n <= np.count_nonzero(group[columns])
        homes = int(baseline[group].sum())
        if not homes:
            continue
        valid &= n > 0
        expected = weights[group] / weights[group].sum()
        previous = baseline[group] / float(homes)
        for feature in (child,) if group is owner else (child, matrix[7]):
            # Both dot products are scalar rates over one-dimensional groups.
            expected_rate = cast(float, feature[group] @ expected)
            observed = cast(float, feature[group] @ previous)
            valid &= _possible_rates(n, expected_rate, observed)
        if group is renter:
            bedrooms = matrix[12:17, group]
            ref = bedrooms @ expected
            radius = abs(bedrooms @ previous - ref).sum() / 2
            valid &= _minimum_bedroom_distance(n, ref) <= n * radius + 1e-7
    possible = rentals[valid]
    if not possible.size:
        raise ValueError(
            "No two-person tenure count fits this shortlist and the protections."
        )
    return int(possible[0]), int(possible[-1])


def household_size_bounds(
    matrix: np.ndarray,
    shelter: np.ndarray,
    weights: np.ndarray,
    baseline: np.ndarray,
    columns: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Protect every occupied household size by tenure in an initial fit.

    The model must keep the baseline size and tenure margins exact. Retain
    the two-person composition and implied count rows and extend the same
    $10 mean monthly limit to owners and renters of all remaining sizes.
    A group can change size but may not disappear. An empty group has no
    reference mean. Keep the separate municipality-wide cost limits too.
    """
    rows, low, high = two_person_bounds(
        matrix,
        shelter,
        weights,
        baseline,
        columns,
        protect_owner_cost=True,
        tighten_counts=True,
    )
    sizes = matrix[34:40].sum(axis=0)
    if (
        not np.isin(sizes, np.arange(1, 8)).all()
        or not np.isin(matrix[5:7], [0, 1]).all()
        or not (matrix[5:7].sum(axis=0) == 1).all()
        or not np.isfinite(shelter).all()
        or (shelter < 0).any()
    ):
        raise ValueError(
            "Check sizes 1–7, tenure indicators and monthly shelter costs."
        )
    # Use only the active copies and baseline households. The candidate
    # population can be much larger than the integer shortlist.
    groups = 2 * sizes.astype(int) + matrix[6].astype(int)
    used = np.flatnonzero(baseline)
    extra: list[np.ndarray] = []
    for group in np.unique(groups[used]):
        if group // 2 == 2:
            continue
        members = used[groups[used] == group]
        copies = groups[columns] == group
        if not copies.any():
            raise ValueError(
                "Include baseline size and tenure groups in the shortlist."
            )
        mean = np.average(shelter[members].astype(float), weights=baseline[members])
        # Multiply by the realized group count. Scaling by $100 keeps
        # coefficients comparable to the original two-person cost rows.
        difference = np.where(copies, shelter[columns] - mean, 0.0)
        extra.extend(
            [copies, (difference + 10 * copies) / 100, (difference - 10 * copies) / 100]
        )
    if not extra:
        return rows, low, high
    count = len(extra) // 3
    # Keep the implied rental range last for the study's attempt log.
    return (
        np.vstack([extra, rows]),
        np.r_[np.tile([1, 0, -np.inf], count), low],
        np.r_[np.tile([np.inf, np.inf, 0], count), high],
    )
