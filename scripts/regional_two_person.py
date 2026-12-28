"""Choose among certified municipal plans for the two-person tenure study."""

import numpy as np


def choose_plans(
    problem_type,
    baselines,
    training,
    shifts,
    sites,
    profiles,
    child_gain,
    *,
    seconds,
    single_thread=False,
):
    """Protect both previous stages and choose at most one plan per site.

    A plan replaces whole households. Supply signed histogram deltas, one
    array of globally fresh profile IDs per plan and the nonnegative gain
    in two-person child allocation at the two stages combined. The regional
    training sample is separate from the observed Census validation table.
    """
    from scipy.sparse import csr_matrix

    n = len(sites)
    if (
        sites.shape != (n,)
        or sites.dtype.kind not in "iu"
        or (sites < 0).any()
        or shifts.shape != (2, 7, 7, n)
        or child_gain.shape != (n,)
        or len(profiles) != n
        or len(baselines) != 2
        or not np.isfinite(child_gain).all()
        or (child_gain < 0).any()
        or any(
            p.ndim != 1
            or not len(p)
            or p.dtype.kind not in "iu"
            or (p < 0).any()
            or len(np.unique(p)) != len(p)
            for p in profiles
        )
    ):
        raise ValueError("Supply aligned plans, two stages and unique new profile IDs.")
    if not n:
        return np.zeros(0, bool), "empty"
    if shifts[:, 0].any() or shifts[1, 5:].any():
        raise ValueError("Do not change singletons or large renter households.")
    size_shift = shifts.sum(2)
    if (np.abs(size_shift[0]).sum(0) != 2 * np.abs(size_shift[0, 1])).any():
        raise ValueError("Every size transfer must involve a two-person home.")
    fit = problem_type(n)
    for base in baselines:
        fit.regional(base, training, shifts)
    _, group = np.unique(sites, return_inverse=True)
    fit.bound(np.arange(group.max() + 1)[:, None] == group, 0, 1)
    ids, inv, counts = np.unique(
        np.concatenate(profiles), return_inverse=True, return_counts=True
    )
    edits = np.array([len(p) for p in profiles])
    rows = csr_matrix(
        (np.ones(len(inv)), (inv, np.repeat(np.arange(n), edits))), shape=(len(ids), n)
    )
    fit.bound(rows[counts > 1], 0, 1)
    # A single two-person tenure correction outranks all secondary gains
    # and edit penalties combined. Compensating plans must justify their cost.
    benefit = child_gain - 0.001 * edits
    scale = 1 + abs(benefit).sum()
    cost = -np.abs(size_shift[0, 1]).astype(float) - benefit / scale
    return fit.solve(cost, seconds=seconds, single_thread=single_thread)
