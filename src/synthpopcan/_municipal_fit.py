"""Municipal allocation using the 2021 regional 54-cell matrix.

Inputs use the shared regional candidate order. A cell matrix contains
household counts in rows 0–33, resident ages in 34–39 and the four language
counts in 50–53. The protected baseline and the original adult reference
are separate integer allocations. No observations enter the hard constraints.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from synthpopcan._household_solver import Choice, CopyModel
from synthpopcan._regional_constraints import (
    bounded_tenure_constraint,
    household_size_bounds,
    remaining_copies,
    renter_preference,
    renter_reference_rows,
    tenure_cost_bounds,
)
from synthpopcan._regional_scipy import Constraint, optimize, sparse


@dataclass(frozen=True, kw_only=True)
class Municipality:
    cells: np.ndarray
    targets: np.ndarray
    weights: np.ndarray
    baseline: np.ndarray
    adult_reference: np.ndarray
    adults: np.ndarray
    shelter: np.ndarray
    seven_owners: int
    seven_renters: int
    moments: np.ndarray
    degree: np.ndarray
    degree_targets: np.ndarray
    child_shares: np.ndarray
    penalty: np.ndarray
    two_person_tenure: tuple[int, int]


@dataclass(frozen=True)
class Pool:
    used: np.ndarray
    reserved: np.ndarray
    veto: NDArray[np.bool_]
    protected: np.ndarray


@dataclass(frozen=True)
class Copies:
    """One decision per available household copy, with its zero-based rank."""

    source: NDArray[np.intp]
    rank: NDArray[np.intp]
    prices: np.ndarray

    def encode(self, counts: np.ndarray) -> NDArray[np.float64]:
        return (counts[self.source] > self.rank).astype(float)

    def decode(self, take: np.ndarray, size: int) -> NDArray[np.intp]:
        return np.bincount(self.source[take.astype(bool)], minlength=size)


def shortlist(site: Municipality, pool: Pool, width: int) -> Copies:
    cells, w, ref = site.cells, site.weights, site.adult_reference
    if ref.shape != w.shape or ref.dtype.kind not in "iu" or (ref < 0).any():
        raise ValueError(
            "Supply one nonnegative whole adult reference count per candidate."
        )
    ref = ref.astype(np.int64, copy=False)
    limit = remaining_copies(pool.used, pool.reserved, site.baseline, pool.veto)
    adult = cells[36:40].sum(axis=0)
    sparse_profile = (
        (adult == 1) & (cells[34:40].sum(axis=0) >= 5) & (site.moments[3] == 0)
    )
    eligible = (w > 0) & (limit > 0) & (adult > 0)
    if not eligible[site.baseline > 0].all():
        raise ValueError(
            "Every baseline household needs positive support and an adult."
        )
    score = w / (1 + pool.used * 20.0 + 4 * sparse_profile + site.penalty)
    valid = np.flatnonzero(eligible)
    valid = valid[np.argsort(-score[valid])]
    # Guarantee the fallback, earlier reference and coverage of rare controls.
    extras = (ref > 0) | (site.baseline > 0) | (pool.protected > 0)
    quotas = [
        valid[cells[i, valid] > 0][: width // 20] for i in np.flatnonzero(site.targets)
    ]
    idx = np.unique(
        np.concatenate([valid[:width], np.flatnonzero(eligible & extras), *quotas])
    )
    if cells[site.targets == 0][:, idx].any():
        raise ValueError("A supported candidate conflicts with an exact zero cell.")
    cap = np.minimum(
        limit[idx], np.maximum(np.ceil(w[idx] * 2).astype(int) + 1, ref[idx] + 1)
    )
    cap[(w[idx] <= 0.15) & (ref[idx] == 0)] = 1
    if (cap < site.baseline[idx]).any():
        raise ValueError("The shortlist cannot accommodate the verified fallback.")
    loc, rank = np.nonzero(np.arange(8)[None, :] < cap[:, None])
    ids = idx[loc]
    used = pool.used[ids]
    prices = (
        2 * rank
        + 1
        + 10 * (rank > 0)
        + 2 * used
        + 10 * (used > 0)
        + site.penalty[ids]
        + 8 * sparse_profile[ids]
    )
    return Copies(ids, rank, prices)


def _guards(
    site: Municipality, ids: NDArray[np.intp], tenure: np.ndarray, aux: int
) -> list[Constraint]:
    """Only hard constraints. All hold before, during and after the search."""
    opt, sp = optimize(), sparse()

    a, b = site.cells, site.targets
    adults = a[36:40].sum(axis=0)
    reference = site.adult_reference.astype(np.int64, copy=False)
    n = adults @ reference
    if n <= 0 or b[36:40].sum() <= 0:
        raise ValueError("Supply an adult reference and a positive adult target.")
    shares = site.adults @ reference / n
    total = b[36:40].sum()
    lo = np.ceil((shares - 0.01) * total - 1e-10)
    hi = np.floor((shares + 0.01) * total + 1e-10)
    seven = a[34:40, ids].sum(axis=0) == 7
    owners = seven & (tenure[ids] == 1)
    renters = seven & (tenure[ids] == 2)
    limits = household_size_bounds(a, site.shelter, site.weights, site.baseline, ids)

    def pad(
        matrix: np.ndarray, lower: int | np.ndarray, upper: int | np.ndarray
    ) -> Constraint:
        return opt.LinearConstraint(
            sp.hstack([matrix, sp.csc_matrix((len(matrix), aux))]), lower, upper
        )

    return [
        pad(a[:, ids], b, b),
        pad(site.adults[:, ids], lo, hi),
        pad(owners[None, :].astype(float), site.seven_owners, site.seven_owners),
        bounded_tenure_constraint(tenure, site.shelter, site.weights, b[5:7], ids, aux),
        pad(renters[None, :].astype(float), site.seven_renters, site.seven_renters),
        pad(*limits),
    ]


def _preferences(
    site: Municipality, used: np.ndarray, ids: NDArray[np.intp], tenure: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Absolute deviations from soft goals, with the same rules in every region."""
    a, w = site.cells, site.weights
    sizes = a[34:40].sum(axis=0)
    young = a[34:36].sum(axis=0)
    kids = np.array(
        [
            (sizes[ids] == m)
            * ((young[ids] == c).astype(float) - site.child_shares[m - 1, c])
            for m in range(2, 8)
            for c in range(m)
        ]
    )
    carry = np.clip(site.moments[:2] @ used / 3, -1.0, 1.0)
    local = np.vstack((site.moments[:3, ids], site.degree[:, ids]))
    support = renter_reference_rows(
        sizes, young, tenure, site.shelter, a[50:], support=w > 0
    )
    owners, renters = site.two_person_tenure
    rent, goal = renter_preference(
        sizes,
        tenure,
        two_person_total=int(site.targets[1]),
        owners=owners,
        renters=renters,
    )
    rows = np.vstack([kids, local, support[:, ids], rent[ids]])
    target = np.r_[
        np.zeros(len(kids)),
        -carry,
        site.seven_owners,
        site.degree_targets,
        support @ w,
        goal,
    ]
    strength = np.r_[
        np.full(len(kids), 4.0),
        [5.0, 3.0, 12.0, 5.0, 5.0, 5.0],
        np.full(len(support) + 1, 4.0),
    ]
    return rows, target, strength


def _valid_width(width: object) -> bool:
    return isinstance(width, int) and width >= 1


def build_model(
    site: Municipality, pool: Pool, *, width: int = 4000
) -> tuple[Copies, CopyModel]:
    """Expose the exact shortlist, limits and objective without running a search."""
    try:
        opt, sp = optimize(), sparse()
    except ImportError as exc:
        raise ValueError(
            "Regional household fitting requires SciPy. Install "
            "synthpopcan[performance] and retry."
        ) from exc

    a, w = site.cells, site.weights
    if (
        a.shape != (54, len(w))
        or site.targets.shape != (54,)
        or not np.isfinite(w).all()
        or (w < 0).any()
        or site.baseline.shape != w.shape
        or site.baseline.dtype.kind not in "iu"
        or not np.array_equal(
            a @ site.baseline.astype(np.int64, copy=False), site.targets
        )
        or not _valid_width(width)
    ):
        raise ValueError(
            "Check candidate weights, 54 targets, shortlist and starting allocation."
        )
    copies = shortlist(site, pool, width)
    ids = copies.source
    n = len(ids)
    tenure = a[6].astype(int) + 1
    delta, target, strength = _preferences(site, pool.used, ids, tenure)
    # Reward each distinct control profile once, even with multiple copies.
    _, group = np.unique(a[:, ids].T, axis=0, return_inverse=True)
    groups = int(group.max()) + 1
    active = sp.csc_matrix((np.ones(n), (group, np.arange(n))), shape=(groups, n))
    dev = len(target)
    hard = _guards(site, ids, tenure, groups + dev)
    diversity = opt.LinearConstraint(
        sp.hstack([active, -sp.eye(groups), sp.csc_matrix((groups, dev))]), 0, np.inf
    )
    penalties = [
        opt.LinearConstraint(
            sp.hstack([sign * delta, sp.csc_matrix((dev, groups)), -sp.eye(dev)]),
            -np.inf,
            sign * target,
        )
        for sign in (-1, 1)
    ]
    rows = [hard[0], diversity, hard[1], *penalties, *hard[2:]]
    cost = np.r_[copies.prices, np.full(groups, -6.0), strength]
    upper = np.r_[np.ones(n + groups), np.full(dev, np.inf)]

    def canonical(take: np.ndarray) -> np.ndarray:
        counts = copies.decode(take, len(w))
        picks = copies.encode(counts)
        return np.r_[
            picks, (active @ picks > 0).astype(float), np.abs(delta @ picks - target)
        ]

    return copies, CopyModel(cost, n, upper, rows, canonical)


def check_allocation(site: Municipality, counts: np.ndarray) -> None:
    """Recount source cells and check shelter costs in dollars after decoding."""
    if (
        counts.shape != site.weights.shape
        or counts.dtype.kind not in "iu"
        or (counts < 0).any()
        or (counts > 8).any()
    ):
        raise ArithmeticError("Supply zero to eight whole copies per household.")
    # Archived inputs can use small integers for both arrays. Widen before
    # multiplication so a large municipality's control totals cannot wrap.
    counts = counts.astype(np.int64, copy=False)
    if not np.array_equal(site.cells @ counts, site.targets):
        raise ArithmeticError("Whole copies do not match the original controls.")
    # The solver scales tenure rows by 1,000. Its residual tolerance in
    # those units would permit a larger deviation than the dollar check.
    costs, low, high = tenure_cost_bounds(
        site.cells[6] + 1, site.shelter, site.weights, site.targets[5:7]
    )
    totals = costs @ counts
    if not ((totals >= low - 1e-5) & (totals <= high + 1e-5)).all():
        raise ArithmeticError("Verify owner and renter shelter totals in dollars.")


def fit(
    site: Municipality, pool: Pool, *, width: int = 4000, seconds: float = 25
) -> tuple[NDArray[np.intp], Choice]:
    """Fit a single municipality. Return whole placements and the search trace."""
    copies, model = build_model(site, pool, width=width)
    start = model.reconstruct(copies.encode(site.baseline))
    decision = model.select(start, seconds=seconds)
    counts = copies.decode(decision.vector[: len(copies.source)], len(site.weights))
    check_allocation(site, counts)
    return counts, decision
