"""Historical search schedules for reproducing archived municipal experiments.

For new fits use scripts.municipal_fit. Archive drivers import helpers as
standalone modules with the scripts directory on the Python path.
"""

from collections.abc import Iterator, Sequence
from typing import NamedTuple, TypeAlias

import numpy as np

from synthpopcan._household_solver import feasible, meets_integer_fit_gap, run_milp
from synthpopcan._regional_scipy import Constraint, SolverResult, optimize


def _integer(value: object) -> bool:
    return isinstance(value, int)


def _relaxation(result: SolverResult) -> tuple[np.ndarray, float] | None:
    """Only a solved relaxation with a finite objective can certify a retry."""
    if (
        not result.success
        or result.x is None
        or not np.isfinite(result.x).all()
        or result.fun is None
        or not np.isfinite(result.fun)
    ):
        return None
    return result.x, result.fun


def _competitive_relaxation(
    result: SolverResult, lower: float, tolerance: float
) -> np.ndarray | None:
    """Skip local bounds too expensive to certify against the unrestricted LP."""
    solution = _relaxation(result)
    if solution is None:
        return None
    values, cost = solution
    if cost - lower > tolerance * abs(cost) + 1e-7:
        return None
    return values


def integer_fit_fixings(
    relaxed: np.ndarray,
    binary: np.ndarray,
    *,
    width: int = 180,
    seed: int = 4307,
    incumbent: np.ndarray | None = None,
) -> np.ndarray:
    """Mark binary columns to fix in a preliminary whole-household fit.

    Keep fractional choices and a reproducible sample from each endpoint
    free. Never fix continuous auxiliaries. To retain a verified feasible
    incumbent, free every sampled or fixed endpoint where its decision
    differs from the relaxation. Check full feasibility with recovery_bounds
    before using this option. Only accept a restricted fit after checking
    its objective against the unrestricted relaxation and validating the
    resulting households.
    """
    if (
        relaxed.ndim != 1
        or binary.shape != relaxed.shape
        or binary.dtype.kind != "b"
        or not np.isfinite(relaxed).all()
        or not _integer(width)
        or width < 0
        or (relaxed[binary] < -1e-7).any()
        or (relaxed[binary] > 1 + 1e-7).any()
    ):
        raise ValueError(
            "Supply aligned relaxed values, binary flags and a nonnegative width."
        )
    fixed = binary & ((relaxed <= 1e-7) | (relaxed >= 1 - 1e-7))
    rng = np.random.default_rng(seed)
    for side in (True, False):
        indices = np.flatnonzero(fixed & ((relaxed > 0.5) == side))
        free = rng.choice(indices, min(len(indices), width), replace=False)
        fixed[free] = False
    if incumbent is not None:
        if (
            incumbent.shape != binary.shape
            or not np.isin(incumbent[binary], (0, 1)).all()
        ):
            raise ValueError("Supply an aligned incumbent with whole binary copies.")
        fixed &= np.rint(relaxed) == incumbent
    return fixed


def regional_copy_cost(used: np.ndarray, reserved: np.ndarray) -> np.ndarray:
    """Price each copy against prior usage and later baseline reservations.

    Anticipate one other municipal use if a later site needs the candidate.
    Do not charge twice when the candidate has already appeared. Capacity
    still needs to subtract *all* reserved copies independently of cost.
    """
    if (
        used.ndim != 1
        or reserved.shape != used.shape
        or any(v.dtype.kind not in "iu" or (v < 0).any() for v in (used, reserved))
    ):
        raise ValueError("Supply aligned nonnegative integer copy counts.")
    exposure = np.maximum(used.astype(float), reserved > 0)
    return 2 * exposure + 10 * (exposure > 0)


def recovery_bounds(
    binary: np.ndarray,
    upper: np.ndarray,
    constraints: Sequence[Constraint],
    incumbent: np.ndarray,
    sizes: np.ndarray,
    *,
    through_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep larger whole households from a verified feasible selection.

    Include all continuous auxiliaries in the incumbent. Leave them free
    along with *every* copy of the smaller sizes. The incumbent must pass
    the original constraints before adding a temporary rental target.
    """
    if (
        binary.ndim != 1
        or binary.dtype.kind != "b"
        or upper.shape != binary.shape
        or incumbent.shape != binary.shape
        or sizes.shape != (int(binary.sum()),)
        or not np.isin(sizes, np.arange(1, 8)).all()
        or not _integer(through_size)
        or isinstance(through_size, bool)
        or not 1 <= through_size <= 7
        or not (upper[binary] == 1).all()
    ):
        raise ValueError("Align binary copies, sizes, bounds and recovery size.")
    if (
        not np.isfinite(incumbent).all()
        or not np.isin(incumbent[binary], [0, 1]).all()
        or not (incumbent >= 0).all()
        or not (incumbent <= upper).all()
        or any(
            not (residual >= -1e-6).all()
            for row in constraints
            for residual in row.residual(incumbent)
        )
    ):
        raise ValueError("Verify the starting selection against all original limits.")
    pinned = binary.copy()
    pinned[binary] = sizes > through_size
    low = np.zeros_like(upper, dtype=float)
    high = upper.copy()
    low[pinned] = high[pinned] = incumbent[pinned]
    return low, high


class RecoveryTrial(NamedTuple):
    stage: str
    free: int
    status: int
    objective: float | None
    seconds: float
    nodes: int | None = None
    rounded: float | None = None


def try_endpoint_recovery(
    cost: np.ndarray,
    binary: np.ndarray,
    upper: np.ndarray,
    constraints: Sequence[Constraint],
    incumbent: np.ndarray,
    sizes: np.ndarray,
    *,
    seconds: float = 25.0,
) -> tuple[np.ndarray | None, list[RecoveryTrial]]:
    """Search around an intact feasible allocation across all household sizes.

    First fix only binary endpoints shared with the full relaxation. If that
    fails, reopen a repeatable sample on each side. Both searches preserve
    the original feasible point. Certify against the unrestricted lower
    bound, even when a restricted solver reports success. The caller must
    rescore the reconstructed households against that same bound, recheck
    the local guards and retain the original retry path on failure.
    """
    from time import monotonic

    opt = optimize()

    if (
        cost.shape != binary.shape
        or not np.isfinite(cost).all()
        or not np.isfinite(seconds)
        or seconds <= 0
    ):
        raise ValueError("Supply finite per-column costs and a positive time limit.")
    low, high = recovery_bounds(
        binary, upper, constraints, incumbent, sizes, through_size=7
    )
    baseline = float(cost @ incumbent)
    start = monotonic()
    lp = run_milp(
        cost,
        bounds=opt.Bounds(low, high),
        constraints=constraints,
    )
    trials = [
        RecoveryTrial(
            "lp", int(binary.sum()), int(lp.status), lp.fun, monotonic() - start
        )
    ]
    relaxation = _relaxation(lp)
    if relaxation is None:
        return None, trials
    values, lower = relaxation
    for width in (0, 180):
        fixed = integer_fit_fixings(values, binary, width=width, incumbent=incumbent)
        lo, hi = low.copy(), high.copy()
        lo[fixed] = hi[fixed] = incumbent[fixed]
        start = monotonic()
        result = run_milp(
            cost,
            integrality=binary.astype(int),
            bounds=opt.Bounds(lo, hi),
            constraints=constraints,
            options={"time_limit": seconds, "mip_rel_gap": 0.04},
        )
        trial = RecoveryTrial(
            f"endpoint{width}",
            int((binary & ~fixed).sum()),
            int(result.status),
            result.fun,
            monotonic() - start,
            getattr(result, "mip_node_count", None),
        )
        trials.append(trial)
        if result.status not in (0, 1) or result.x is None or result.fun is None:
            continue
        x = result.x.copy()
        x[binary] = np.rint(x[binary])
        value = float(cost @ x)
        trials[-1] = trial._replace(rounded=value)
        if (
            meets_integer_fit_gap(lower, result.fun, 0.04)
            and meets_integer_fit_gap(lower, value, 0.04)
            and value < baseline - 1e-7
            and feasible(x, lo, hi, constraints)
        ):
            return x, trials
    return None, trials


class SizeFitReference(NamedTuple):
    """One entry per binary household copy, excluding continuous auxiliaries."""

    sizes: np.ndarray
    tenure: np.ndarray
    selected: np.ndarray

    def validate(self, copies: int) -> None:
        if (
            any(a.shape != (copies,) for a in self)
            or not np.isin(self.sizes, np.arange(1, 8)).all()
            or not np.isin(self.tenure, [1, 2]).all()
            or not np.isin(self.selected, [0, 1]).all()
        ):
            raise ValueError("Align size, tenure and baseline selection for each copy.")


_Search: TypeAlias = tuple[int, int | None, int, int]


def _size_searches(nearest: int, original: int) -> Iterator[_Search]:
    """Yield maximum free size, temporary rental target, width and draw seed."""
    if nearest != original:
        yield 4, nearest, 80, 4307
        yield 3, nearest, 80, 4307
        if abs(original - nearest) > 1:
            yield 4, nearest + (1 if original > nearest else -1), 350, 4419
    yield 3, None, 180, 4307
    yield 4, None, 180, 4307


def _restricted_plans(
    relaxed: np.ndarray, binary: np.ndarray, size_reference: SizeFitReference | None
) -> tuple[np.ndarray, list[_Search]]:
    """Reproduce the rental objective and size order from the archived fit."""
    plans: list[_Search] = [(0, None, 180, 4307)]
    rental = np.zeros_like(relaxed, dtype=float)
    if size_reference is not None:
        sizes, tenure, selected = size_reference
        rental[binary] = (sizes == 2) & (tenure == 2)
        nearest = round(float(rental @ relaxed))
        original = int(rental[binary] @ selected)
        plans.extend(_size_searches(nearest, original))
    return rental, plans


def try_restricted_integer_fit(
    cost: np.ndarray,
    binary: np.ndarray,
    upper: np.ndarray,
    constraints: Sequence[Constraint],
    *,
    tolerance: float = 0.04,
    size_reference: SizeFitReference | None = None,
) -> np.ndarray | None:
    """Try a smaller nonnegative household MILP before the regular solve.

    Binary columns represent individual copies. Remaining variables are
    continuous. Return None to run the original model with its full budget.
    When supplied, the baseline lets retries keep larger households in
    place while the smaller ones change. A rental count is pinned only
    inside a preliminary search. Every retry keeps the full constraints
    and must pass the original relaxation bound. The caller still
    validates realized counts and composition.
    """

    opt = optimize()

    if (
        cost.ndim != 1
        or not np.isfinite(cost).all()
        or binary.shape != cost.shape
        or binary.dtype.kind != "b"
        or upper.shape != cost.shape
        or not (upper >= 0).all()
        or not (upper[binary] == 1).all()
        or not 0 <= tolerance < 1
    ):
        raise ValueError(
            "Check integer fit costs, binary columns, bounds and tolerance."
        )
    if size_reference is not None:
        size_reference.validate(int(binary.sum()))
    relaxed = run_milp(
        cost,
        bounds=opt.Bounds(0, upper),
        constraints=constraints,
        options={"time_limit": 4.0},
    )
    relaxation = _relaxation(relaxed)
    if relaxation is None:
        return None
    values, lower = relaxation
    rental, plans = _restricted_plans(values, binary, size_reference)
    for last, target, width, seed in plans:
        rows = list(constraints)
        low = np.zeros_like(cost, dtype=float)
        high = upper.copy()
        free = binary.copy()
        local_values = values
        if last and size_reference is not None:
            free[binary] = size_reference.sizes <= last
            low[binary] = high[binary] = size_reference.selected
            low[free], high[free] = 0, 1
            if target is not None:
                rows.append(opt.LinearConstraint(rental[None, :], target, target))
            local = run_milp(
                cost,
                bounds=opt.Bounds(low, high),
                constraints=rows,
                options={"time_limit": 3.0},
            )
            local_values = _competitive_relaxation(local, lower, tolerance)
            if local_values is None:
                continue
        fixed = integer_fit_fixings(local_values, free, width=width, seed=seed)
        low[fixed] = high[fixed] = np.rint(local_values[fixed])
        fit = run_milp(
            cost,
            integrality=binary.astype(int),
            bounds=opt.Bounds(low, high),
            constraints=rows,
            options={"time_limit": 3.0, "mip_rel_gap": tolerance},
        )
        if (
            fit.status not in (0, 1)
            or fit.x is None
            or fit.fun is None
            or not meets_integer_fit_gap(lower, fit.fun, tolerance)
        ):
            continue
        candidate = fit.x.copy()
        candidate[binary] = np.rint(candidate[binary])
        if meets_integer_fit_gap(
            lower, float(cost @ candidate), tolerance
        ) and feasible(candidate, low, high, rows):
            return candidate
    return None
