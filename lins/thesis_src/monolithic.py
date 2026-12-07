"""Monolithic MILP (V0) — implements (3.3.1) in the compact form of (3.5.1):

    min cᵀx  s.t.  A x ≥ h,  G x ≤ q,  x_v − u_v b_{gate(v)} ≤ 0 (gated v),  Σ_i b_i ≤ n,
                   x ≥ 0,  b ∈ {0,1}^N

Exact row generation (same argument as the subproblem, now for a MILP): a MILP over
a subset of the A/G rows is a relaxation, so (i) its proven bound is a valid lower
bound for (3.3.1), and (ii) an optimal solution violating no full row is optimal for
(3.3.1). An incumbent is reported as an upper bound ONLY if it satisfies every full
row; otherwise no UB is claimed (non-negotiable 1.7).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from .compact import Compact
from .lp_backend import INFEASIBLE, MIP, OPTIMAL

log = logging.getLogger(__name__)


@dataclass
class MonoResult:
    status: str                  # optimal | time_limit | infeasible | max_rounds
    obj: float                   # UB (only from a fully feasible incumbent), inf if none
    bound: float                 # proven lower bound
    gap: float
    b: np.ndarray | None
    x: np.ndarray | None
    rounds: int
    active_rows: int
    time: float


def _initial(M: sp.csr_matrix, blocks, k: int, ge: bool) -> np.ndarray:
    rs = np.asarray(M.sum(axis=1)).ravel()
    sel = [a + (np.argsort(rs[a:z]) if ge else np.argsort(rs[a:z])[::-1])[:k] for _, a, z in blocks]
    return np.concatenate(sel) if sel else np.zeros(0, int)


def solve_monolithic(cp: Compact, cfg: dict, n: int, time_limit: float | None = None) -> MonoResult:
    """V0: solve (3.3.1) with exact row generation (config `monolithic`)."""
    mc = cfg["monolithic"]
    time_limit = mc["time_limit"] if time_limit is None else time_limit
    t0 = time.perf_counter()
    nv, N = cp.n_var, cp.N
    integer = np.r_[np.zeros(nv, bool), np.ones(N, bool)]
    mip = MIP(cfg, "monolithic", np.zeros(nv + N), np.r_[np.full(nv, np.inf), np.ones(N)], integer, "monolithic")
    zA = lambda k: sp.csr_matrix((k, N))  # noqa: E731
    try:
        link = sp.hstack([sp.csr_matrix((np.ones(cp.n_gated), (np.arange(cp.n_gated), cp.gated)),
                                        shape=(cp.n_gated, nv)),
                          sp.csr_matrix((-cp.u, (np.arange(cp.n_gated), cp.gate_of_gated)), shape=(cp.n_gated, N))],
                         format="csr")
        mip.add_rows(link, "<=", np.zeros(cp.n_gated))
        mip.add_rows(sp.csr_matrix(np.r_[np.zeros(nv), np.ones(N)][None, :]), "<=", [n])
        if cfg["model"]["exact_cardinality"]:
            mip.add_rows(sp.csr_matrix(np.r_[np.zeros(nv), np.ones(N)][None, :]), ">=", [n])
        mip.set_objective(np.r_[cp.c, np.zeros(N)])
        if mc["rowgen"]:
            actA = np.zeros(cp.A.shape[0], bool)
            actG = np.zeros(cp.G.shape[0], bool)
            actA[_initial(cp.A, cp.A_blocks, mc["rowgen_initial_top"], True)] = True
            actG[_initial(cp.G, cp.G_blocks, mc["rowgen_initial_top"], False)] = True
        else:
            actA = np.ones(cp.A.shape[0], bool)
            actG = np.ones(cp.G.shape[0], bool)
        rA, rG = np.flatnonzero(actA), np.flatnonzero(actG)
        mip.add_rows(sp.hstack([cp.A[rA], zA(rA.size)], format="csr"), ">=", cp.h[rA])
        mip.add_rows(sp.hstack([cp.G[rG], zA(rG.size)], format="csr"), "<=", cp.q[rG])
        rounds, bound = 0, 0.0
        while True:
            rounds += 1
            left = time_limit - (time.perf_counter() - t0)
            mip.set_time_limit(left)
            r = mip.solve()
            if r["status"] == INFEASIBLE:
                return MonoResult("infeasible", np.inf, np.inf, 0.0, None, None, rounds,
                                  int(actA.sum() + actG.sum()), time.perf_counter() - t0)
            bound = max(bound, r["bound"]) if np.isfinite(r["bound"]) else bound
            x = r["x"]
            if x is None:
                return MonoResult("time_limit", np.inf, bound, np.inf, None, None, rounds,
                                  int(actA.sum() + actG.sum()), time.perf_counter() - t0)
            xs = x[:nv]
            tol = mc["rowgen_viol_tol"]
            vA = (cp.h - cp.A @ xs) / np.maximum(1.0, np.abs(cp.h))
            vG = (cp.G @ xs - cp.q) / np.maximum(1.0, np.abs(cp.q))
            newA = np.flatnonzero((vA > tol) & ~actA)
            newG = np.flatnonzero((vG > tol) & ~actG)
            log.info("monolithic round %d: %s obj %.6g bound %.6g, active rows %d, violated %d+%d, %.0f s",
                     rounds, r["status"], r["obj"], r["bound"], int(actA.sum() + actG.sum()), newA.size, newG.size,
                     time.perf_counter() - t0)
            fully_feasible = newA.size == 0 and newG.size == 0 and float(max(vA.max(initial=0), vG.max(initial=0))) <= tol
            if fully_feasible:
                b = np.round(x[nv:])
                obj = float(cp.c @ xs)
                gap = (obj - bound) / max(1.0, abs(obj))
                st = "optimal" if r["status"] == OPTIMAL else "time_limit"
                return MonoResult(st, obj, bound, gap, b, xs, rounds, int(actA.sum() + actG.sum()),
                                  time.perf_counter() - t0)
            if r["status"] != OPTIMAL or time.perf_counter() - t0 > time_limit:
                return MonoResult("time_limit", np.inf, bound, np.inf, None, None, rounds,
                                  int(actA.sum() + actG.sum()), time.perf_counter() - t0)
            if rounds >= mc["rowgen_max_rounds"]:
                return MonoResult("max_rounds", np.inf, bound, np.inf, None, None, rounds,
                                  int(actA.sum() + actG.sum()), time.perf_counter() - t0)
            k = mc["rowgen_max_add"]
            newA = newA[np.argsort(vA[newA])[::-1][:k]]
            newG = newG[np.argsort(vG[newG])[::-1][:k]]
            actA[newA] = True
            actG[newG] = True
            if newA.size:
                mip.add_rows(sp.hstack([cp.A[newA], zA(newA.size)], format="csr"), ">=", cp.h[newA])
            if newG.size:
                mip.add_rows(sp.hstack([cp.G[newG], zA(newG.size)], format="csr"), "<=", cp.q[newG])
    finally:
        mip.dispose()
