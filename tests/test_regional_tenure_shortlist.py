"""Independent checks for the 2021 offline two-person candidate shortlist."""

from itertools import combinations
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

shortlist = run_path(
    str(Path(__file__).parents[1] / "scripts/regional_tenure_shortlist.py")
)["tenure_shortlist"]


def case(n):
    return {
        "ranked": np.arange(n),
        "w": np.ones(n),
        "x": np.zeros(n, int),
        "a": np.zeros((54, n), int),
        "b": np.zeros(50, int),
        "size": np.full(n, 2),
        "tenure": np.ones(n, int),
    }


def test_uses_fractional_mass_then_priority_within_each_stratum():
    args = case(16)
    args["ranked"] = np.arange(15, -1, -1)
    args["tenure"][8:] = 2
    args["a"][34, 4:8] = 1
    args["a"][35, 12:] = 1
    args["w"][:8] = 3
    args["w"][8:12] = 1.5
    args["w"][12:] = 0.5
    # Of eight slots, six go to owners, split equally by child status.
    # Two renter slots keep both previously represented combinations.
    np.testing.assert_array_equal(
        shortlist(**args, width=8), [1, 2, 3, 5, 6, 7, 11, 15]
    )


def test_preserves_active_control_rescues_swaps_and_other_sizes():
    args = case(60)
    args["size"][[0, 1, 37]] = 3
    args["tenure"][:30] = 2
    args["x"][[8, 33, 37]] = 1
    args["x"][59] = 1
    args["ranked"] = args["ranked"][:-1]
    args["a"][2, 26:29] = 1
    args["a"][7, 24] = 1
    args["b"][2] = 5
    args["w"][30:] = 100
    original = {k: v.copy() for k, v in args.items()}
    result = shortlist(**args, width=20)
    assert len(result) == 23
    assert set(result) == {0, 1, 8, 26, *range(30, 49)}
    for name, value in args.items():
        np.testing.assert_array_equal(value, original[name])


def test_handles_missing_tenure_and_exhausted_supplies():
    args = case(6)
    args["tenure"][4:] = 2
    args["w"][4:] = 1000
    np.testing.assert_array_equal(shortlist(**args, width=4), [0, 1, 4, 5])
    args["tenure"][:] = 1
    args["a"][34, 5] = 1
    np.testing.assert_array_equal(shortlist(**args, width=2), [0, 5])
    args["size"][:] = 3
    np.testing.assert_array_equal(shortlist(**args, width=2), [0, 1])
    args["ranked"] = np.array([], int)
    assert shortlist(**args, width=2).size == 0


def _quota_error(ids, keys, mass):
    counts = np.bincount(keys[list(ids)], minlength=4).reshape(2, 2)
    totals = counts.sum(1)
    owners = len(ids) * mass[0].sum() / mass.sum()
    conditional = sum(
        abs(row[1] - n * m[1] / m.sum())
        for row, n, m in zip(counts, totals, mass, strict=True)
        if n
    )
    return abs(totals[0] - owners), conditional


def test_quota_error_matches_exhaustive_feasible_subsets():
    rng = np.random.default_rng(321)
    for _ in range(40):
        args = case(8)
        args["ranked"] = rng.permutation(8)
        args["x"][rng.integers(8)] = 1
        args["tenure"] = rng.integers(1, 3, size=8)
        args["a"][34] = rng.integers(2, size=8)
        args["w"] = rng.uniform(0.01, 1, 8)
        keys = (args["tenure"] - 1) * 2 + args["a"][34]
        reserved = set(np.flatnonzero(args["x"]))
        original = reserved | set(args["ranked"][:4])
        strata = set(keys[list(original)])
        mass = np.bincount(keys, args["w"], minlength=4).reshape(2, 2)

        best = min(
            _quota_error(ids, keys, mass)
            for ids in combinations(range(8), len(original))
            if reserved.issubset(ids) and strata.issubset(keys[list(ids)])
        )
        chosen = shortlist(**args, width=4)
        assert len(chosen) == len(original) and reserved.issubset(chosen)
        assert strata.issubset(keys[chosen])
        assert _quota_error(chosen, keys, mass) == pytest.approx(best)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("width", 0),
        ("b", np.zeros(30)),
        ("size", np.ones(2)),
        ("ranked", np.array([1, 1])),
        ("ranked", np.array([-1])),
        ("ranked", np.array([4])),
        ("ranked", np.array([1.5])),
        ("tenure", np.array([1, 2, 3, 1])),
        ("w", np.array([1, 0, 1, 1])),
        ("w", np.array([1, np.nan, 1, 1])),
        ("a", np.ones((50, 4))),
    ],
)
def test_rejects_inconsistent_support(field, value):
    with pytest.raises(ValueError):
        shortlist(**(case(4) | {field: value}))
