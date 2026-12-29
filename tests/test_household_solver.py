"""The same search and acceptance rules must apply to every municipal fit."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from synthpopcan._household_solver import CopyModel

START = np.array([1.0, 0.0, 0.0, 0.0])
BEST = np.array([0.0, 0.0, 1.0, 0.0])


@pytest.fixture
def model():
    opt = pytest.importorskip("scipy.optimize")
    return CopyModel(
        cost=np.array([8.0, 4.0, 2.0, 1.0]),
        copies=3,
        upper=np.ones(4),
        constraints=[opt.LinearConstraint([[1, 1, 1, 0]], 1, 1)],
        reconstruct=lambda x: np.r_[x, 0.0],
    )


def answer(x=None, fun=None, status=1):
    return SimpleNamespace(x=x, fun=fun, status=status, success=status == 0)


def fake_solver(monkeypatch, *results):
    calls = []
    queue = iter(results)

    def solve(cost, **kwargs):
        calls.append(kwargs)
        return next(queue)

    monkeypatch.setattr("scipy.optimize.milp", solve)
    return calls


def test_real_integer_fit_retains_lp_agreement_and_strictly_improves(model):
    choice = model.select(START)
    assert choice.stage == "agreement"
    assert choice.initial == 8 and choice.objective == 2
    assert [t.free for t in choice.trials] == [3, 2]
    np.testing.assert_array_equal(choice.vector, BEST)


@pytest.mark.parametrize(("second_cost", "first_fixed"), [(5, False), (6, True)])
def test_start_at_gap_can_replace_shared_picks_but_still_rejects_ties(
    monkeypatch, second_cost, first_fixed
):
    opt = pytest.importorskip("scipy.optimize")
    model = CopyModel(
        cost=np.array([95.0, second_cost, 1.0, 99.0]),
        copies=4,
        upper=np.ones(4),
        constraints=[opt.LinearConstraint([[1, 1, 1, 1]], 2, 2)],
        reconstruct=np.copy,
    )
    start = np.array([1.0, 1, 0, 0])
    best = np.array([1.0, 0, 1, 0])
    # At 100 the start is exactly 4% above the bound under the fit rule.
    # At 101 it is outside. Both searches must still improve on the start.
    calls = fake_solver(
        monkeypatch,
        answer(best, 96, 0),
        answer(start, 95 + second_cost),
        answer(best, 96),
    )
    choice = model.select(start)
    assert choice.stage == "full"
    np.testing.assert_array_equal(calls[1]["bounds"].lb, [first_fixed, 0, 0, 0])
    np.testing.assert_array_equal(calls[1]["bounds"].ub, [1, 1, 1, 0])
    np.testing.assert_array_equal(calls[2]["bounds"].ub, np.ones(4))
    assert choice.trials[1].outcome == (
        "uncertified" if first_fixed else "no improvement"
    )


@pytest.mark.parametrize(
    ("failed", "reason"),
    [
        (answer(), "no incumbent"),
        (answer(BEST, np.nan), "no incumbent"),
        (answer(BEST, 2, 2), "no incumbent"),
        (answer(np.zeros(4), 2), "infeasible"),
        (answer(np.array([0.0, 1.0, 0.0, 0.0]), 4), "infeasible"),
        (answer(BEST, 2.1), "uncertified"),
        (answer(START, 2), "uncertified"),
    ],
)
def test_rejected_proposal_gets_one_unrestricted_attempt(
    model, monkeypatch, failed, reason
):
    calls = fake_solver(monkeypatch, answer(BEST, 2, 0), failed, answer(BEST, 2))
    choice = model.select(START, seconds=1)
    assert [t.stage for t in choice.trials] == ["lp", "agreement", "full"]
    assert choice.trials[1].outcome == reason
    assert choice.stage == "full"
    assert len(calls) == 3
    assert all(c["constraints"] is model.constraints for c in calls)
    assert all(c["options"]["threads"] == 1 for c in calls)
    for c in calls[1:]:
        np.testing.assert_array_equal(c["integrality"], [1, 1, 1, 0])
        assert c["options"]["time_limit"] == 1
    np.testing.assert_array_equal(calls[1]["bounds"].ub, [1, 0, 1, 1])
    np.testing.assert_array_equal(calls[2]["bounds"].ub, np.ones(4))
    np.testing.assert_array_equal(choice.vector, BEST)


def test_reconstructed_score_must_also_meet_gap(model, monkeypatch):
    model = replace(model, reconstruct=lambda x: np.r_[x, x[2]])
    fake_solver(monkeypatch, answer(BEST, 2, 0), answer(BEST, 2), answer())
    choice = model.select(START)
    assert choice.stage == "baseline"
    reduced = choice.trials[1]
    assert reduced.rounded == 2 and reduced.realized == 3
    assert reduced.outcome == "uncertified"


@pytest.mark.parametrize("result", [answer(), answer(START, 8), answer(np.ones(4), 0)])
def test_inconclusive_lp_then_no_improvement_retains_verified_start(
    model, monkeypatch, result
):
    fake_solver(monkeypatch, answer(), result)
    choice = model.select(START)
    assert choice.stage == "baseline"
    assert choice.initial == choice.objective
    np.testing.assert_array_equal(choice.vector, START)
    assert not np.shares_memory(choice.vector, START)
    assert [t.stage for t in choice.trials] == ["lp", "full"]


@pytest.mark.parametrize("bad", [[1, 1, 0, 0], [0.5, 0.5, 0, 0], [1, 0, 0, 1]])
def test_start_must_be_feasible_binary_and_canonical(model, monkeypatch, bad):
    calls = fake_solver(monkeypatch)
    with pytest.raises(ValueError, match="feasible start"):
        model.select(np.array(bad))
    assert not calls
