"""Restricted whole-household integerization for the regional research runs.

Each binary column is a balanced pair of household assignments. The caller
checks eligibility, exact control totals and the other local safeguards.
Deltas have shape (2 tenures, 7 sizes, 7 child counts, number of columns).
Keep the all-zero solution available as the certified fallback.
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class CompositionFit:
    """Accumulate constraints for one or more municipalities in a region."""

    columns: int
    _rows: list = field(default_factory=list, init=False)
    _norms: list = field(default_factory=list, init=False)

    def bound(self, matrix, low, high):
        """Limit a change from the incumbent. Never exclude zero."""
        from scipy.sparse import csr_matrix

        a = csr_matrix(matrix, dtype=float)
        if (
            a.shape is None
            or a.shape[1] != self.columns
            or not np.isfinite(a.data).all()
        ):
            raise ValueError("Supply finite coefficients for all decision columns.")
        lo, hi = [np.broadcast_to(x, (a.shape[0],)) for x in (low, high)]
        if not (np.all(lo <= 1e-7) and np.all(hi >= -1e-7)):
            raise ValueError("Bounds must retain the original feasible selection.")
        self._rows.append((a, lo, hi))

    def _distance(self, error, changes, weight=0.0, scale=None):
        """Bound an L1 error, optionally also per realized household."""
        from scipy.sparse import csr_matrix

        err = np.ravel(error)
        change = np.reshape(changes, (len(err), self.columns))
        active = np.any(change != 0, axis=1)
        # Inactive rows cancel in absolute counts. When the denominator
        # changes, include their contribution in the scaling term.
        if active.any() or scale is not None:
            self._norms.append((csr_matrix(change[active]), err[active], weight, scale))

    def local(self, actual, fractional, change, template, *, weight=1.0):
        """Fit local size by tenure and under-15 totals together.

        The conditional reference follows the number of households selected
        by the solver. Recompute its residual slopes even for currently
        empty groups. A cell with no fractional support cannot gain a home.
        """
        _check_histograms(actual, fractional, change, self.columns)
        if (
            template.shape != (7, 7)
            or (template < 0).any()
            or np.triu(template, 1).any()
            or not np.allclose(template.sum(1), 1)
            or not np.isfinite(weight)
            or weight < 0
        ):
            raise ValueError("Check the size template and objective weight.")
        n = actual.sum(2)
        f = fractional.sum(2)
        dn = change.sum(2)
        rates = np.divide(
            fractional,
            f[..., None],
            out=np.zeros_like(fractional, dtype=float),
            where=f[..., None] > 0,
        )
        diff = actual - fractional
        cond = actual - rates * n[..., None]
        dc = change - rates[..., None] * dn[:, :, None, :]
        kids = np.arange(7)

        def protect(error, delta, price, integer):
            # Count changes stop at a nearest integer, with no move on a tie.
            limit = np.ceil(abs(error) - 0.5) if integer else 2 * abs(error)
            move = -np.sign(error) * limit
            self.bound(
                delta.reshape(error.size, self.columns),
                np.minimum(move, 0).ravel(),
                np.maximum(move, 0).ravel(),
            )
            self._distance(error, delta, price * weight)

        dk = np.einsum("tskn,k->tsn", change, kids)
        protect(n - f, dn, 1.0, True)
        protect(diff @ kids, dk, 1.0, True)
        protect(cond @ kids, np.einsum("tskn,k->tsn", dc, kids), 1.0, False)
        protect((diff @ kids)[1].sum(), dk[1].sum(0), 0.0, True)
        self._distance(cond, dc)
        self._distance(actual.sum(0) - n.sum(0)[:, None] * template, change.sum(0))
        self.bound(dn[f == 0], 0, 0)

    def regional(self, actual, training, change):
        """Keep training agreement in both counts and rates at n >= 10."""
        _check_histograms(actual, training, change, self.columns)
        for t, s in np.argwhere(training.sum(2) >= 10):
            expected = training[t, s] / training[t, s].sum()
            n = actual[t, s].sum()
            dn = change[t, s].sum(0)
            if n == 0:
                self.bound(dn, 0, 0)
                continue
            self.bound(dn, 1 - n, np.inf)
            error = actual[t, s] - n * expected
            de = change[t, s] - expected[:, None] * dn
            for projection in (np.eye(7), np.arange(7)[None, :]):
                base = projection @ error
                self._distance(base, projection @ de, scale=dn * (abs(base).sum() / n))

    def _model(self, cost):
        """Append absolute-error variables and their ceilings in constraint order."""
        from scipy.optimize import LinearConstraint
        from scipy.sparse import block_diag, csr_matrix, eye, hstack, vstack

        # Epigraphs for absolute residuals. A second ceiling can also bound
        # the rate when adding or removing households from a tenure group.
        n = self.columns
        k = sum(len(e) for _, e, _, _ in self._norms)
        parts = []

        def add(a, b, lo, hi):
            parts.append(
                (
                    hstack([a, b]),
                    np.broadcast_to(lo, (a.shape[0],)),
                    np.broadcast_to(hi, (a.shape[0],)),
                )
            )

        for a, lo, hi in self._rows:
            add(a, csr_matrix((a.shape[0], k)), lo, hi)
        if not self._rows and not self._norms:
            raise ValueError("Specify constraints before selecting households.")
        if self._norms:
            a = vstack([c for c, _, _, _ in self._norms])
            residual = np.concatenate([e for _, e, _, _ in self._norms])
            cost = np.r_[
                cost, np.concatenate([np.full(len(e), w) for _, e, w, _ in self._norms])
            ]
            for sign in (1, -1):
                add(a * sign, -eye(k), -np.inf, -sign * residual)
            ceiling = np.array([abs(e).sum() for _, e, _, _ in self._norms])
            totals = block_diag(
                [csr_matrix(np.ones((1, len(e)))) for _, e, _, _ in self._norms],
                format="csr",
            )
            add(csr_matrix((len(ceiling), n)), totals, -np.inf, ceiling)
            ix = [i for i, norm in enumerate(self._norms) if norm[-1] is not None]
            if ix:
                add(
                    csr_matrix(-np.stack([self._norms[i][-1] for i in ix])),
                    totals[ix],
                    -np.inf,
                    ceiling[ix],
                )
        a, lo, hi = zip(*parts, strict=True)
        constraint = LinearConstraint(vstack(a), np.concatenate(lo), np.concatenate(hi))  # pyright: ignore[reportArgumentType]
        return cost, constraint, k

    def solve(self, cost, *, seconds, screen=False, single_thread=False):
        """Minimize drift while keeping every previous error ceiling."""
        from scipy.optimize import Bounds, milp

        if (
            cost.shape != (self.columns,)
            or not np.isfinite(cost).all()
            or not np.isfinite(seconds)
            or seconds <= 0
        ):
            raise ValueError("Supply one cost per column and a positive time limit.")
        if not self.columns:
            return np.zeros(0, bool), "empty"
        n = self.columns
        cost, constraint, k = self._model(cost)
        upper = np.r_[np.ones(n), np.full(k, np.inf)]
        options = {"time_limit": seconds}
        if single_thread:
            options["threads"] = 1
        if screen:
            # Restrict the binary search to columns used by the continuous
            # relaxation. The original (all-zero) decision remains feasible.
            relaxed = milp(
                cost,
                bounds=Bounds(0, upper),
                constraints=constraint,
                options=options,
            )
            if relaxed.success:
                upper[:n] = relaxed.x[:n] > 1e-8
        result = milp(
            cost,
            integrality=np.r_[np.ones(n), np.zeros(k)],
            bounds=Bounds(0, upper),
            constraints=constraint,
            options={**options, "mip_rel_gap": 0.001},
        )
        if result.x is None:
            if result.status != 1:
                raise RuntimeError(f"Unexpected integer fit failure: {result.message}")
            return np.zeros(n, bool), "timeout"
        if (
            result.status not in (0, 1)
            or not np.isfinite(result.x).all()
            or result.x.shape != (n + k,)
        ):
            raise RuntimeError("The integer solver returned an invalid assignment.")
        decision = np.rint(result.x[:n])
        solution = np.r_[decision, result.x[n:]]
        if (
            (solution < -1e-5).any()
            or (solution > upper + 1e-5).any()
            or (np.abs(result.x[:n] - decision) > 1e-5).any()
            or any((v < -1e-5).any() for v in constraint.residual(solution))
        ):
            raise RuntimeError("The integer solver returned an invalid assignment.")
        return decision.astype(bool), "optimal" if result.success else "incumbent"


def _check_histograms(actual, reference, change, columns):
    if (
        actual.shape != (2, 7, 7)
        or reference.shape != actual.shape
        or change.shape != (*actual.shape, columns)
        or not np.isfinite(actual).all()
        or not np.isfinite(reference).all()
        or not np.isfinite(change).all()
        or (actual < 0).any()
        or (reference < 0).any()
        or np.triu(actual, 1).any()
        or np.triu(reference, 1).any()
        or np.triu(change.transpose(3, 0, 1, 2), 1).any()
        or (change != np.rint(change)).any()
        or (actual != np.rint(actual)).any()
        or change.sum((0, 2)).any()
        or change.sum((1, 2)).any()
        or (np.arange(7) @ change.sum((0, 1))).any()
    ):
        raise ValueError(
            "Check supported counts and balanced size, tenure and child changes."
        )
