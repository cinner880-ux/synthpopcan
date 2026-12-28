"""Small whole-household oracles for the offline regional integer problem."""

from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import numpy as np
import pytest

# Use the same thread count as the other household fits. HiGHS shares a
# scheduler across solves, including when pytest runs these modules first.
pytestmark = pytest.mark.filterwarnings(
    "ignore:Unrecognized options detected.*threads:RuntimeWarning"
)

opt = pytest.importorskip("scipy.optimize")
fit = run_path(
    str(Path(__file__).parents[1] / "scripts" / "regional_composition_fit.py")
)["CompositionFit"]


def fixture_counts():
    # Two childless owner couples and two rentals with one child each.
    homes = np.zeros((2, 7, 7))
    homes[0, 1, 0] = homes[1, 2, 1] = 2
    change = np.zeros_like(homes)
    change[0, 1, 0] = change[1, 2, 1] = -1
    change[1, 1, 0] = change[0, 2, 1] = 1
    template = np.eye(7)
    template[1:3] = np.eye(7)[:2]
    return homes, change, template


@pytest.mark.parametrize("screen", [False, True])
def test_joint_size_tenure_and_children_reach_integer_target(screen):
    homes, change, template = fixture_counts()
    candidates = np.stack([change, change], axis=-1)
    problem = fit(2)
    problem.local(homes, homes + change, candidates, template)
    # Two distinct pairs achieve the same gain. Only one can be chosen.
    selected, status = problem.solve(
        np.array([0.01, 0.05]), seconds=5, single_thread=True, screen=screen
    )
    assert status == "optimal"
    np.testing.assert_array_equal(selected, [True, False])
    result = homes + candidates @ selected
    np.testing.assert_array_equal(result.sum(0), homes.sum(0))
    np.testing.assert_array_equal(result.sum((1, 2)), homes.sum((1, 2)))
    np.testing.assert_array_equal(
        result @ np.arange(7), (homes + change) @ np.arange(7)
    )


def test_fixed_tie_and_cross_site_profile_limit():
    homes, change, template = fixture_counts()
    tie = fit(1)
    tie.local(homes, homes + 0.5 * change, change[..., None], template)
    assert not tie.solve(np.array([-2.0]), seconds=5, single_thread=True)[0].any()
    problem = fit(2)
    for i in range(2):
        columns = np.zeros((*homes.shape, 2))
        columns[..., i] = change
        problem.local(homes, homes + change, columns, template)
    problem.bound([[1, 1]], 0, 1)
    assert problem.solve(np.zeros(2), seconds=5, single_thread=True)[0].sum() == 1


def test_new_denominator_can_block_a_raw_count_improvement():
    homes, change, template = fixture_counts()
    homes[0, 1, 0] = 3
    homes[0, 1, 1] = 1
    fractional = homes + change
    fractional[0, 1, :2] = [2.25, 0.75]
    # The old rate is exactly 1/4. Dropping a childless home would leave 1/3.
    problem = fit(1)
    problem.local(homes, fractional, change[..., None], template)
    assert not problem.solve(np.array([-10.0]), seconds=5, single_thread=True)[0].any()


@pytest.mark.parametrize("count,expected", [(9, True), (10, False)])
def test_rate_protection_when_the_number_of_homes_shrinks(count, expected):
    homes, change, _ = fixture_counts()
    homes[0, 1, 1] = 1
    training = np.zeros_like(homes)
    training[0, 1, 0] = count
    # Child discrepancy stays at one, but rises from 1/3 to 1/2 per home.
    problem = fit(1)
    problem.regional(homes, training, change[..., None])
    problem.bound([[1]], 0, 1)
    assert (
        problem.solve(np.array([-1.0]), seconds=5, single_thread=True)[0].item()
        is expected
    )


def test_local_guard_rejects_child_transfers_against_fractional_distribution():
    homes, _, template = fixture_counts()
    swap = np.zeros_like(homes)
    swap[0, 1, :2] = [-1, 1]
    swap[1, 2, :2] = [1, -1]
    problem = fit(1)
    problem.local(homes, homes, swap[..., None], template)
    assert not problem.solve(np.array([-100.0]), seconds=5, single_thread=True)[0].any()


def test_safeguards_must_retain_the_certified_solution():
    problem = fit(1)
    homes, change, template = fixture_counts()
    with pytest.raises(ValueError, match="feasible"):
        problem.bound([[1]], 1, 1)
    with pytest.raises(ValueError, match="coefficients"):
        problem.bound([[np.inf]], 0, 1)
    with pytest.raises(ValueError, match="template"):
        problem.local(homes, homes, change[..., None], template[::-1])
    for bad in (np.nan, 0.5, 1):
        invalid = change.copy()
        invalid[1, 1, 1] = bad
        with pytest.raises(ValueError, match="balanced"):
            problem.local(homes, homes, invalid[..., None], template)
    with pytest.raises(ValueError, match="time limit"):
        problem.solve(np.zeros(1), seconds=0)


def test_no_columns_and_timeout_keep_existing_homes(monkeypatch):
    homes, change, template = fixture_counts()
    empty = fit(0)
    empty.local(homes, homes, change[..., None][..., :0], template)
    selected, status = empty.solve(np.zeros(0), seconds=1)
    assert not selected.size and status == "empty"
    problem = fit(1)
    problem.bound([[1]], 0, 1)
    monkeypatch.setattr(
        opt, "milp", lambda *args, **kwargs: SimpleNamespace(status=1, x=None)
    )
    selected, status = problem.solve(np.zeros(1), seconds=1)
    assert not selected.any() and status == "timeout"


@pytest.mark.parametrize("bad", [0.3, 2.0, np.nan, 1.0])
def test_recheck_incumbent_against_constraints_and_binary_bounds(monkeypatch, bad):
    problem = fit(1)
    problem.bound([[1]], 0, 0)
    monkeypatch.setattr(
        opt,
        "milp",
        lambda *args, **kwargs: SimpleNamespace(status=1, x=np.array([bad])),
    )
    with pytest.raises(RuntimeError, match="invalid"):
        problem.solve(np.zeros(1), seconds=1)
