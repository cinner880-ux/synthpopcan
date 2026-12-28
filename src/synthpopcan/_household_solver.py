"""Whole-household search policy for regional selection.

The solver handles binary copies and continuous auxiliary variables. The
caller supplies the safeguards, preferences and a verified starting vector.
No knowledge of geography, household size or tenure belongs here.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from time import monotonic
from typing import TYPE_CHECKING
from warnings import catch_warnings, filterwarnings

import numpy as np

if TYPE_CHECKING:
    from scipy.optimize import LinearConstraint


MAX_GAP = 0.04


def run_milp(cost, *, options=None, single_thread=True, **kwargs):
    """Use one scheduler setting for all household fits sharing a process."""
    from scipy.optimize import milp

    config = {"threads": 1} if single_thread else {}
    with catch_warnings():
        filterwarnings(
            "ignore",
            message="Unrecognized options detected.*threads",
            category=RuntimeWarning,
        )
        return milp(cost, options={**config, **(options or {})}, **kwargs)


def meets_integer_fit_gap(lower: float, candidate: float, tolerance: float) -> bool:
    """Check a feasible minimization objective against the full LP bound."""
    return bool(
        np.isfinite([lower, candidate, tolerance]).all()
        and 0 <= tolerance < 1
        and 0 <= candidate - lower <= tolerance * abs(candidate)
    )


def feasible(
    values: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    constraints: Sequence["LinearConstraint"],
) -> bool:
    """Check the unmodified model after rounding or reconstructing the copies."""
    return bool(
        values.shape == low.shape
        and np.isfinite(values).all()
        and (values >= low - 1e-7).all()
        and (values <= high + 1e-7).all()
        and all((r >= -1e-6).all() for row in constraints for r in row.residual(values))
    )


@dataclass(frozen=True)
class Trial:
    stage: str
    status: int
    free: int
    seconds: float
    objective: float | None
    rounded: float | None = None
    realized: float | None = None
    outcome: str = ""


@dataclass(frozen=True)
class Choice:
    vector: np.ndarray
    stage: str
    trials: tuple[Trial, ...]
    initial: float
    objective: float


@dataclass(frozen=True)
class CopyModel:
    """Binary copy columns followed by continuous auxiliary columns."""

    cost: np.ndarray
    copies: int
    upper: np.ndarray
    constraints: Sequence["LinearConstraint"]
    reconstruct: Callable[[np.ndarray], np.ndarray]

    def _check_proposal(
        self, trial: Trial, values, bounds, initial: float, lower: float | None
    ) -> tuple[Trial, np.ndarray | None]:
        """Apply the same decision rules to every returned incumbent."""
        if (
            trial.status not in (0, 1)
            or values is None
            or values.shape != self.cost.shape
            or trial.objective is None
            or not np.isfinite(trial.objective)
            or not np.isfinite(values).all()
        ):
            return replace(trial, outcome="no incumbent"), None
        x = values.copy()
        x[: self.copies] = np.rint(x[: self.copies])
        if not feasible(x, bounds.lb, bounds.ub, self.constraints):
            return replace(trial, outcome="infeasible"), None
        # Equivalent copies can be reassigned to their cheapest positions.
        # Check the actual placement against the original model after repricing.
        y = self.reconstruct(x[: self.copies])
        if not np.isin(y[: self.copies], (0, 1)).all() or not feasible(
            y, np.zeros_like(self.cost), self.upper, self.constraints
        ):
            return replace(trial, outcome="infeasible"), None
        rounded, realized = float(self.cost @ x), float(self.cost @ y)
        scores = replace(trial, rounded=rounded, realized=realized)
        if lower is not None and not all(
            meets_integer_fit_gap(lower, v, MAX_GAP)
            for v in (trial.objective, rounded, realized)
        ):
            return replace(scores, outcome="uncertified"), None
        if max(rounded, realized) >= initial - 1e-7:
            return replace(scores, outcome="no improvement"), None
        return replace(scores, outcome="selected"), y

    def select(self, start: np.ndarray, *, seconds: float = 25) -> Choice:
        """Try one deterministic reduction and at most one full integer solve.

        Reconstruct canonical auxiliary values from actual selected copies before
        comparison. A reduced problem needs the original 4% LP certificate. A full
        solve may return a feasible, improving incumbent at its deadline. Keep the
        verified start on ties. The time budget applies to each integer attempt.
        """
        from scipy.optimize import Bounds

        if (
            self.cost.ndim != 1
            or self.cost.shape != self.upper.shape
            or start.shape != self.cost.shape
            or type(self.copies) is not int
            or not 0 < self.copies <= len(self.cost)
            or not np.isfinite(self.cost).all()
            or not np.isfinite(seconds)
            or seconds <= 0
            or not (self.upper[: self.copies] == 1).all()
        ):
            raise ValueError(
                "Check the cost vector, copy columns, bounds and time limit."
            )
        low = np.zeros_like(self.cost, dtype=float)
        if (
            not np.isin(start[: self.copies], (0, 1)).all()
            or not feasible(start, low, self.upper, self.constraints)
            or not np.array_equal(start, self.reconstruct(start[: self.copies]))
        ):
            raise ValueError(
                "Supply a feasible start with whole copies and recomputed "
                "auxiliary values."
            )
        initial = float(self.cost @ start)
        binary = np.arange(len(self.cost)) < self.copies
        trials = []
        begin = monotonic()
        lp = run_milp(
            self.cost,
            bounds=Bounds(low, self.upper),  # pyright: ignore[reportArgumentType]
            constraints=self.constraints,
        )
        trials.append(
            Trial("lp", int(lp.status), self.copies, monotonic() - begin, lp.fun)
        )
        fixed = np.zeros_like(binary)
        if (
            lp.success
            and lp.fun is not None
            and np.isfinite(lp.fun)
            and lp.x is not None
            and np.isfinite(lp.x).all()
        ):
            fixed = binary & (np.abs(lp.x - start) <= 1e-7)
        for stage in ("agreement", "full"):
            reduced = stage == "agreement"
            if reduced and not fixed.any():
                continue
            lo, hi = low.copy(), self.upper.copy()
            if reduced:
                lo[fixed] = hi[fixed] = start[fixed]
            free = int(np.count_nonzero(binary & (hi != lo)))
            bounds = Bounds(lo, hi)  # pyright: ignore[reportArgumentType]
            begin = monotonic()
            result = run_milp(
                self.cost,
                integrality=binary.astype(int),
                bounds=bounds,
                constraints=self.constraints,
                options={"time_limit": seconds, "mip_rel_gap": MAX_GAP},
            )
            trial = Trial(
                stage, int(result.status), free, monotonic() - begin, result.fun
            )
            trial, candidate = self._check_proposal(
                trial, result.x, bounds, initial, lp.fun if reduced else None
            )
            trials.append(trial)
            if candidate is not None and trial.realized is not None:
                return Choice(candidate, stage, tuple(trials), initial, trial.realized)
        return Choice(start.copy(), "baseline", tuple(trials), initial, initial)
