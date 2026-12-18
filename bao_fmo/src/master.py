"""Relaxed master problem — implements (3.4.2), spec §2.3, §5.7 (Version A, iterative).

    min η   s.t.  Σ_i b_i ≤ n   (= n under exact_cardinality, §2.5.4),  b ∈ {0,1}^N,  η ≥ 0
                  η + gᵀb ≥ constant          for every optimality cut  (η ≥ constant − gᵀb)
                  gᵀb ≥ constant              for every feasibility / no-good cut (constant − gᵀb ≤ 0)

Columns are [b_1 … b_N, η]. η ≥ 0 is valid because c ≥ 0 and w ≥ 0, so Φ(b) ≥ 0.
The master is solved to proven optimality (gap 0) so that LB = its optimal value
is a valid lower bound on min_b Φ(b) and is non-decreasing (trap 12).
"""

from __future__ import annotations

import logging

import numpy as np
import scipy.sparse as sp

from .cuts import Cut
from .lp_backend import INFEASIBLE, MIP, OPTIMAL

log = logging.getLogger(__name__)


class MasterInfeasible(RuntimeError):
    """No b ∈ B satisfies the cuts: no feasible beam set of size ≤ n exists (Algorithm 1 outcome)."""


class Master:
    """(3.4.2) with an append-only cut pool (feasibility and no-good cuts are never purged, §5.8)."""

    def __init__(self, N: int, n: int, cfg: dict, exact_cardinality: bool = False) -> None:
        self.N, self.n = N, n
        self.mip = MIP(cfg, "master", np.zeros(N + 1), np.r_[np.ones(N), np.inf],
                       np.r_[np.ones(N, bool), False], "master")
        card = sp.csr_matrix(np.r_[np.ones(N), 0.0][None, :])
        self.mip.add_rows(card, "<=", [n])
        if exact_cardinality:
            self.mip.add_rows(card, ">=", [n])
        self.mip.set_objective(np.r_[np.zeros(N), 1.0])
        self.cuts: list[Cut] = []

    def add_cut(self, cut: Cut) -> None:
        """Append one cut as a master row (§2.4 form: constant and g only)."""
        if cut.is_optimality:
            row, rhs = np.r_[cut.g, 1.0], cut.constant          # η + gᵀb ≥ constant
        else:
            row, rhs = np.r_[cut.g, 0.0], cut.constant          # gᵀb ≥ constant
        self.mip.add_rows(sp.csr_matrix(row[None, :]), ">=", [rhs])
        self.cuts.append(cut)

    def solve(self, time_limit: float | None = None) -> tuple[np.ndarray, float, float]:
        """Solve to optimality. Returns (b̄ rounded to {0,1}, η̄, LB = proven bound)."""
        self.mip.set_time_limit(time_limit)
        r = self.mip.solve()
        if r["status"] == INFEASIBLE:
            raise MasterInfeasible("master infeasible: every b with Σb ≤ n is excluded by valid cuts")
        if r["status"] != OPTIMAL:
            raise RuntimeError(f"master not solved to optimality: {r['status']}")
        x = r["x"]
        b = np.round(x[: self.N])
        if np.max(np.abs(x[: self.N] - b)) > 1e-5:
            raise RuntimeError(f"master returned a non-integral b: {x[: self.N]}")
        # LB: the master's optimal value is a valid bound only if the ROUNDED b satisfies all cuts;
        # use the proven bound, and take η at the rounded b as the max over optimality cuts.
        eta = max([0.0] + [c.value(b) for c in self.cuts if c.is_optimality])
        return b, eta, min(r["obj"], r["bound"]) if np.isfinite(r["bound"]) else r["obj"]

    def pool(self, k: int) -> list[np.ndarray]:
        """Other solutions of the last master solve (Gurobi solution pool; V7, I-3). Every one
        satisfies all cuts; they are candidates, not bounds."""
        if not hasattr(self.mip, "pool"):
            return []
        return [np.round(x[: self.N]) for x in self.mip.pool(k)[1:]]

    def dispose(self) -> None:
        self.mip.dispose()
