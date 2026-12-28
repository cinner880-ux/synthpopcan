"""Compare the compact regional search to full candidate-by-candidate counts."""

from itertools import product

import numpy as np
import pytest

from synthpopcan._regional_repair import (
    RegionalPlan,
    ranked_plans,
    reservation_headroom,
)


def test_only_joint_change_eliminates_the_repeat():
    a, b, c = np.eye(3, dtype=int)
    plans = ranked_plans(
        np.stack([a, b, a]), [[a, b], [b, c], [a]], [[0, 0], [0, 0], [0]]
    )
    assert plans[0] == RegionalPlan(0, 3, 0, 1, 0, 2, (1, 1, 0))
    assert plans[1].choices == (0, 0, 0)


def test_final_totals_alone_cannot_protect_an_intermediate_reservation():
    a, b, c = np.eye(3, dtype=np.uint8)
    starts = np.stack([a, 8 * b])
    current = np.stack([a, 8 * c])
    # Replacing a with b fits the final totals but consumes a reserved copy.
    room = reservation_headroom(current, starts)
    np.testing.assert_array_equal(room, [[7, 0, 0], [7, 8, 0]])
    plans = ranked_plans(starts, [[a, b], [8 * c]], [[1, 0], [0]])
    assert [p.choices for p in plans] == [(0, 0)]
    with pytest.raises(ValueError, match="reservations"):
        reservation_headroom(np.stack([b, 8 * c]), starts)


def test_compact_search_matches_full_recount_with_sparse_and_shared_candidates():
    rng = np.random.default_rng(4401)
    for _ in range(20):
        rows = rng.integers(0, 2, (4, 3, 7), dtype=np.int8)
        # Give every option its own unused columns and equalize the totals.
        padded = np.zeros((4, 3, 7 + 12 * 7), dtype=np.int8)
        padded[:, :, :7] = rows
        for i, group in enumerate(rows):
            for j, row in enumerate(group):
                k = 7 * (1 + i * 3 + j)
                padded[i, j, k : k + 7 - int(row.sum())] = 1
        options = [list(group) for group in padded]
        expected = []
        for picks in product(range(3), repeat=4):
            chosen = padded[np.arange(4), picks].astype(int)
            uses = chosen.sum(axis=0)
            plan = RegionalPlan(
                int(np.maximum(uses - 1, 0).sum()),
                int((uses**2).sum()),
                0,
                int(uses.max()),
                0,
                sum(x != 0 for x in picks),
                picks,
            )
            if not expected or plan.protects(expected[0]):
                expected.append(plan)
        assert ranked_plans(padded[:, 0], options, [[0] * 3] * 4) == sorted(expected)


def test_concentration_and_peak_can_veto_lower_overlap():
    # One fewer shared use, but the peak grows from 3 to 4 and squares
    # grow from 17 to 19. A repeated local copy is also inadmissible.
    x = np.array([1, 1, 3, 0])
    y = np.array([1, 1, 0, 0])
    z = np.array([0, 0, 2, 0])
    with pytest.raises(ValueError, match="local copies"):
        ranked_plans(np.stack([x, y]), [[x], [y, z]], [[0], [0, 0]])
    w = np.array([0, 0, 1, 1])
    plans = ranked_plans(np.stack([x, y]), [[x], [y, w]], [[0], [1, 0]])
    assert len(plans) == 1


def test_fail_closed_on_invalid_inputs_and_oversized_search():
    a, b = np.eye(2, dtype=int)
    with pytest.raises(ValueError, match="matrix"):
        ranked_plans(a, [], [])
    with pytest.raises(ValueError, match="whole"):
        reservation_headroom(np.stack([a]).astype(float), np.stack([b]))
    with pytest.raises(ValueError, match="rental"):
        ranked_plans(a[None], [[a, b]], [[0, 1]])
    with pytest.raises(ValueError, match="options"):
        ranked_plans(a[None], [[a, b]], [[0, 0]], max_plans=1)
