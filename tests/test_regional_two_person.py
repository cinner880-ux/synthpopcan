"""Exact, small examples for the offline two-person regional plan choice."""

from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

# Use the same thread count as the other household fits. HiGHS shares a
# scheduler across solves, including when pytest runs these modules first.
pytestmark = pytest.mark.filterwarnings(
    "ignore:Unrecognized options detected.*threads:RuntimeWarning"
)

pytest.importorskip("scipy.optimize")
scripts = Path(__file__).parents[1] / "scripts"
choose = run_path(str(scripts / "regional_two_person.py"))["choose_plans"]
problem = run_path(str(scripts / "regional_composition_fit.py"))["CompositionFit"]


def transfer():
    # One childless two-person rental and a three-person owner household
    # with a child switch tenures, without changing the regional age total.
    shift = np.zeros((2, 7, 7), dtype=int)
    shift[:, 1, 0] = [1, -1]
    shift[:, 2, 1] = [-1, 1]
    return shift


def change_children():
    # Move one child from a two-person renter to a three-person owner.
    shift = np.zeros_like(transfer())
    shift[1, 1, :2] = [1, -1]
    shift[0, 2, :2] = [-1, 1]
    return shift


def select(changes, sites, ids, benefit, training=None, base=None):
    empty = np.zeros((2, 7, 7))
    return choose(
        problem,
        [empty, empty] if base is None else base,
        empty if training is None else training,
        np.stack(changes, axis=-1),
        np.array(sites),
        [np.array(p) for p in ids],
        np.asarray(benefit),
        seconds=5,
        single_thread=True,
    )


def test_tenure_priority_over_child_improvement_and_shared_profile():
    t = transfer()
    c = change_children()
    # A competing plan in site two reuses profile 1. The site one choice
    # must take priority despite a much larger secondary gain elsewhere.
    chosen, status = select(
        [t, c, c, c], [1, 1, 2, 3], [[1, 2], [3, 4], [1, 5], [6, 7]], [0, 21, 50, 2]
    )
    assert status == "optimal"
    np.testing.assert_array_equal(chosen, [True, False, False, True])


def test_two_sites_can_balance_training_rates_together():
    t = transfer()
    counts = np.zeros((2, 7, 7), int)
    counts[:, 1, :2] = [9, 1]
    counts[:, 2, :2] = [6, 4]
    # Exact training agreement at baseline prevents either change alone.
    args = dict(training=counts, base=[counts, counts])
    assert not select([t], [1], [[1, 2]], [0], **args)[0].any()
    paired, _ = select([t, -t], [1, 2], [[1, 2], [3, 4]], [0, 0], **args)
    assert paired.all()


def test_training_protects_bounded_and_final_separately():
    t = transfer()
    counts = np.zeros((2, 7, 7), int)
    counts[:, 1, :2] = [9, 1]
    counts[:, 2, :2] = [6, 4]
    for base in ([counts - t, counts], [counts, counts - t]):
        chosen, _ = select([t], [3], [[1, 2]], [0], training=counts, base=base)
        assert not chosen.any()


def test_keep_incumbent_when_choices_do_not_improve_target():
    assert not select([change_children()], [45], [[1, 2]], [0])[0].any()
    z = np.zeros((2, 7, 7))
    selected, status = choose(
        problem,
        [z, z],
        z,
        np.zeros((2, 7, 7, 0)),
        np.array([], int),
        [],
        np.array([]),
        seconds=1,
    )
    assert not selected.size and status == "empty"


@pytest.mark.parametrize(
    "ids,gain", [([5, 5], 1), ([-1, 7], 1), ([1, 2], -1), ([1, 2], np.nan)]
)
def test_reject_broken_plans(ids, gain):
    with pytest.raises(ValueError, match="aligned plans"):
        select([transfer()], [1], [ids], [gain])


def test_protect_other_household_sizes_and_tenures():
    for target in [0, 5, 6]:
        t = transfer()
        t[:, [1, target]] = t[:, [target, 1]]
        with pytest.raises(ValueError, match="singletons"):
            select([t], [1], [[1, 2]], [0])
    t = transfer()
    t[:, [1, 3]] = t[:, [3, 1]]
    with pytest.raises(ValueError, match="two-person"):
        select([t], [1], [[1, 2]], [0])
