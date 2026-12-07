"""IIS / MIS extraction for strengthened feasibility cuts — spec §2.5.3, §5.6, Prop. 4.4.

Path A (default): deletion filter restricted to the support of the classical
Farkas ray. Rows are removed in groups (halving on failure) under a time
budget; any intermediate subsystem is still infeasible, so a timeout yields a
valid, merely less sharp, certificate.
Path B: the solver IIS (Gurobi computeIIS / CPLEX conflict refiner) on the full subproblem, with a time limit
(for an LP the refined conflict is an IIS).

Both paths finish the same way: re-solve only the subsystem to get its Farkas
ray, then LIFT it to the full system with zero multipliers on non-member rows.
Validity is NOT assumed from IIS membership: the caller must run (F1)–(F3) on
the full system (validity.check_farkas) before using the ray.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np

from .compact import Compact
from .lp_backend import INFEASIBLE, OPTIMAL, make_lp
from .subproblem import Subproblem, linking_matrix

log = logging.getLogger(__name__)


@dataclass
class IISResult:
    """A lifted Farkas ray from an infeasible subsystem, plus extraction statistics."""
    ok: bool
    alpha: np.ndarray | None = None
    beta: np.ndarray | None = None
    gamma: np.ndarray | None = None
    rows_before: int = 0
    rows_after: int = 0
    time: float = 0.0
    completed: bool = False           # True if the subsystem is irreducible
    path: str = ""
    info: dict = field(default_factory=dict)


class _SubSystem:
    """LP containing only selected rows of A, G and the linking rows (x ≥ 0 kept).
    Rows can be switched off (RHS → ±∞) without rebuilding."""

    def __init__(self, cp: Compact, b: np.ndarray, rA, rG, rL, cfg: dict) -> None:
        self.cp, self.rA, self.rG, self.rL = cp, rA, rG, rL
        lp = make_lp(cfg, "subproblem", cp.n_var, 0.0, np.inf, "iis_subsystem")
        E = linking_matrix(cp)
        self.hA, self.qG, self.qL = cp.h[rA], cp.q[rG], cp.link_rhs(b)[rL]
        lp.add_block("A", cp.A[rA], ">=", self.hA)
        lp.add_block("G", cp.G[rG], "<=", self.qG)
        lp.add_block("L", E[rL], "<=", self.qL)
        lp.set_objective(np.zeros(cp.n_var))
        self.lp = lp
        self.onA = np.ones(len(rA), bool)
        self.onG = np.ones(len(rG), bool)
        self.onL = np.ones(len(rL), bool)

    @property
    def n_on(self) -> int:
        return int(self.onA.sum() + self.onG.sum() + self.onL.sum())

    def _push(self) -> None:
        self.lp.set_rhs("A", np.where(self.onA, self.hA, -np.inf))
        self.lp.set_rhs("G", np.where(self.onG, self.qG, np.inf))
        self.lp.set_rhs("L", np.where(self.onL, self.qL, np.inf))

    def infeasible(self) -> bool:
        self._push()
        st = self.lp.solve()
        if st not in (OPTIMAL, INFEASIBLE):
            raise RuntimeError(f"IIS subsystem LP returned status {st}")
        return st == INFEASIBLE

    def lifted_ray(self):
        """Farkas ray of the current subsystem, lifted to the full system (zeros elsewhere)."""
        from . import farkas
        self._push()
        if self.lp.solve() != INFEASIBLE:
            return None
        yA = np.zeros(self.cp.A.shape[0])
        yG = np.zeros(self.cp.G.shape[0])
        yA[self.rA[self.onA]] = self.lp.farkas("A")[self.onA]
        yG[self.rG[self.onG]] = self.lp.farkas("G")[self.onG]
        # γ̂ is completed from (α̂, β̂) (smallest value satisfying (F1)), see subproblem.py
        return farkas.farkas_to_thesis({"yA": yA, "yG": yG}, self.cp)

    def dispose(self) -> None:
        self.lp.dispose()


def _support(v: np.ndarray, tol: float) -> np.ndarray:
    s = float(np.max(np.abs(v), initial=0.0))
    return np.flatnonzero(np.abs(v) > tol * max(s, 1e-300)) if s > 0 else np.zeros(0, int)


def path_a(cp: Compact, b: np.ndarray, alpha, beta, gamma, cfg: dict) -> IISResult:
    """§5.6 Path A: group deletion filter on the support of the classical ray (α̂, β̂, γ̂)."""
    t0 = time.perf_counter()
    budget = cfg["benders"]["iis_time_limit"]
    ztol = cfg["validation"]["ray_zero_tol"]
    rA, rG, rL = _support(alpha, ztol), _support(beta, ztol), _support(gamma, ztol)
    ss = _SubSystem(cp, b, rA, rG, rL, cfg)
    before = ss.n_on
    try:
        if not ss.infeasible():
            return IISResult(False, rows_before=before, time=time.perf_counter() - t0, path="A",
                             info={"reason": "Farkas support subsystem is feasible"})
        # candidate list: (block, local index), smallest multipliers first
        mags = np.concatenate([np.abs(alpha[rA]), np.abs(beta[rG]), np.abs(gamma[rL])])
        tags = np.concatenate([np.zeros(len(rA), int), np.ones(len(rG), int), np.full(len(rL), 2)])
        locs = np.concatenate([np.arange(len(rA)), np.arange(len(rG)), np.arange(len(rL))])
        order = np.argsort(mags, kind="stable")
        on = (ss.onA, ss.onG, ss.onL)
        stack = [order]
        completed = True
        while stack:
            if time.perf_counter() - t0 > budget:
                completed = False
                break
            grp = stack.pop()
            for t in (0, 1, 2):
                on[t][locs[grp[tags[grp] == t]]] = False
            if ss.infeasible():
                continue                                   # whole group removed for good
            for t in (0, 1, 2):
                on[t][locs[grp[tags[grp] == t]]] = True
            if grp.size > 1:
                half = grp.size // 2
                stack.extend([grp[half:], grp[:half]])     # process first half next
        ray = ss.lifted_ray()
        dt = time.perf_counter() - t0
        if ray is None:
            return IISResult(False, rows_before=before, time=dt, path="A", info={"reason": "no ray"})
        return IISResult(True, *ray, rows_before=before, rows_after=ss.n_on, time=dt,
                         completed=completed, path="A")
    finally:
        ss.dispose()


def path_b(sub: Subproblem, b: np.ndarray, cfg: dict) -> IISResult:
    """§5.6 Path B: the solver IIS (Gurobi computeIIS / CPLEX conflict refiner) on the full subproblem, with a time limit,
    then a Farkas ray of the IIS subsystem lifted to the full system."""
    t0 = time.perf_counter()
    cp = sub.cp
    sub.set_b(b)
    member, minimal = sub.lp.compute_iis(cfg["benders"]["iis_time_limit"])
    # IIS membership is over the LP's rows; map A/G rows to full-system indices
    rA = sub.lp_rows("A")[member["A"]]
    rG = sub.lp_rows("G")[member["G"]]
    # LP link rows → gated index; plus the rows x_v ≤ 0 of unselected beams, which the
    # reduced LP enforces implicitly by leaving those columns out (subproblem.py)
    sel = np.searchsorted(cp.gated, sub.sel_gated)
    unsel = np.setdiff1d(np.arange(cp.n_gated), sel)
    rL = np.union1d(sel[member["L"]], unsel)
    ss = _SubSystem(cp, b, rA, rG, rL, cfg)
    total = cp.A.shape[0] + cp.G.shape[0] + cp.n_gated
    try:
        ray = ss.lifted_ray()
        dt = time.perf_counter() - t0
        if ray is None:
            return IISResult(False, rows_before=total, time=dt, path="B",
                             info={"reason": "IIS subsystem not infeasible"})
        return IISResult(True, *ray, rows_before=total, rows_after=ss.n_on, time=dt, completed=minimal, path="B")
    finally:
        ss.dispose()
