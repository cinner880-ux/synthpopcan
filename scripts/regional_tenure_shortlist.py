"""Two-person candidate stratification for the offline 2021 regional study."""

import numpy as np


def _split(total: int, mass: np.ndarray, lower: np.ndarray, upper: np.ndarray):
    """Nearest attainable binary split, with an exact tie going to the first cell."""
    if not total:
        return np.zeros(2, dtype=int)
    ideal = total * (mass[0] / mass.sum())
    first = max(lower[0], total - upper[1])
    last = min(upper[0], total - lower[1])
    count = int(np.clip(np.floor(ideal + 0.5), first, last))
    return np.array([count, total - count])


def tenure_shortlist(
    ranked: np.ndarray,
    w: np.ndarray,
    x: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    size: np.ndarray,
    tenure: np.ndarray,
    width: int = 4000,
) -> np.ndarray:
    """Redistribute discretionary two-person slots using eligible fractional mass.

    Supply eligible, positively weighted column indices in priority order
    after applying vetoes and copy limits. Rows 34 and 35 of the 2021 broad
    matrix count under-15s. Tenure codes are 1 for owners and 2 for renters.

    Reserve all eligible swap IDs and the first width // 20 candidates for
    each active control. Preserve all other household sizes, the total number
    of two-person slots, and coverage of previously offered combinations.
    Split slots by tenure, then by presence of an under-15 within tenure.
    Fill each stratum in the original priority order. Return sorted indices
    for the bounded solver. All subsequent fit checks still apply.
    """
    if (
        not isinstance(width, (int, np.integer))
        or width < 1
        or w.ndim != 1
        or any(v.shape != w.shape for v in (x, size, tenure))
        or a.ndim != 2
        or a.shape[1] != w.size
        or b.ndim != 1
        or not 36 <= b.size <= a.shape[0]
    ):
        raise ValueError("Check shortlist width and 2021 control dimensions.")
    if (
        ranked.ndim != 1
        or ranked.dtype.kind not in "iu"
        or (ranked < 0).any()
        or (ranked >= w.size).any()
        or not np.isfinite(w[ranked]).all()
        or (w[ranked] <= 0).any()
    ):
        raise ValueError("Supply ranked eligible indices with positive weights.")
    fixed = np.zeros(len(w), dtype=bool)
    fixed[ranked] = True
    if fixed.sum() != ranked.size:
        raise ValueError("Supply each eligible candidate index once.")
    fixed &= x > 0
    for row in np.flatnonzero(b > 0):
        fixed[ranked[a[row, ranked] > 0][: width // 20]] = True
    keep = fixed.copy()
    keep[ranked[:width]] = True

    ids = ranked[size[ranked] == 2]
    slots = int(keep[ids].sum())
    if not slots:
        return np.flatnonzero(keep)
    kids = a[34, ids].astype(float) + a[35, ids]
    ten = tenure[ids]
    if not (np.isin(kids, [0, 1]).all() and np.isin(ten, [1, 2]).all()):
        raise ValueError("Check two-person tenure and under-15 counts.")
    key = 2 * (ten.astype(int) - 1) + kids.astype(int)

    def counts(weights=None):
        return np.bincount(key, weights=weights, minlength=4).reshape(2, 2)

    lower = np.maximum(counts(fixed[ids]).astype(int), counts(keep[ids]) > 0)
    upper = counts()
    mass = counts(w[ids])
    by_tenure = _split(slots, mass.sum(1), lower.sum(1), upper.sum(1))
    keep[ids] = fixed[ids]
    for i, total in enumerate(by_tenure):
        target = _split(int(total), mass[i], lower[i], upper[i])
        for child, count in enumerate(target):
            group = ids[key == 2 * i + child]
            free = group[~fixed[group]]
            extra = int(count) - int(fixed[group].sum())
            keep[free[:extra]] = True
    assert keep[ids].sum() == slots
    return np.flatnonzero(keep)
