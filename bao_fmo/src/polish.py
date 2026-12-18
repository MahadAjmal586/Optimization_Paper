"""G-3 — plan "polish" for a FIXED beam set (a lexicographic second stage after (3.4.1)).

Benders returns the beams b* and an optimal fluence of Φ(b*). Many fluences have almost
the same Φ, so this LP picks, among the plans for the SAME beams with

    cᵀx ≤ (1 + rel_tol) · Φ(b*)          (Φ kept within rel_tol, default 1 %)

and every constraint of (3.4.1) (A x ≥ h, G x ≤ q, x ≤ u b*), the one that minimises

    Σ_k (1/M_k) Σ_{v∈V_k} max(0, D_v − T_k)      (mean dose above T_k in rectum / bladder)
  + even_weight · (max_j D_j − min_j D_j)         (PTV dose range, j over all target voxels)

on the FULL (unreduced) rectum, bladder and PTV matrices. The beam choice, Φ(b*) and the
Benders bounds are unchanged; only the reported fluence changes, by design within 1 % of Φ.
Constraint rows of (3.4.1) are handled by exact row generation (same argument as the
subproblem: a restricted LP is a relaxation; once no full row is violated, it is exact).
Gurobi only.
"""

from __future__ import annotations

import logging
import time

import numpy as np
import scipy.sparse as sp

from .compact import Compact
from .instance import RawDose
from .lp_backend import _gurobi_model

log = logging.getLogger(__name__)


def polish(cp: Compact, raw: RawDose, b: np.ndarray, x_opt: np.ndarray, phi: float, cfg: dict,
           active: dict | None = None) -> dict:
    """Returns {"ok", "x" (full compact vector), "phi", "secondary", "rounds", "time", "status"}."""
    pc = cfg["polish"]
    t0 = time.perf_counter()
    b = np.asarray(b, float)
    g_sel = cp.gated[b[cp.gate_of_gated] > 0.5]
    ungated = np.flatnonzero(cp.gate < 0)
    cols = np.concatenate([g_sel, ungated])
    w_pos = np.flatnonzero(cols < cp.n_w)               # LP positions of fluence columns
    w_cols = cols[w_pos]                                # physical beamlet indices (< n_w)
    m, gp = _gurobi_model(cfg, "subproblem", "polish")
    m.Params.TimeLimit = pc["time_limit"]
    m.Params.Method = 2                                  # barrier: one large LP, no warm start to reuse
    m.Params.Crossover = 0
    nx = cols.size
    ub = np.full(nx, np.inf)
    ub[: g_sel.size] = cp.u[np.searchsorted(cp.gated, g_sel)]
    x = m.addMVar(nx, lb=0.0, ub=ub)
    rowsets = {"A": np.zeros(cp.A.shape[0], bool), "G": np.zeros(cp.G.shape[0], bool)}
    if active is not None:
        rowsets["A"] |= active["A"]
        rowsets["G"] |= active["G"]

    def add_rows(name: str, rows: np.ndarray) -> None:
        M, rhs = (cp.A, cp.h) if name == "A" else (cp.G, cp.q)
        sense = gp.GRB.GREATER_EQUAL if name == "A" else gp.GRB.LESS_EQUAL
        m.addMConstr(M[rows][:, cols], x, sense, rhs[rows])

    for name in ("A", "G"):
        r = np.flatnonzero(rowsets[name])
        if r.size:
            add_rows(name, r)
    m.addConstr(cp.c[cols] @ x <= (1.0 + pc["rel_tol"]) * phi)     # Φ kept within rel_tol
    scale = cp.scale
    obj = 0
    for k, T in pc["threshold_Gy"].items():                # mean excess above T on the FULL matrix
        A = raw.oars[k][0][:, w_cols] * scale
        keep = A.sum(axis=1) * (cp.u.max() if cp.u.size else 1.0) > T   # voxels that can exceed T
        if not keep.any():
            continue
        e = m.addMVar(int(keep.sum()), lb=0.0)
        Ak = sp.csr_matrix(A[keep])
        m.addConstr(_embed(Ak, w_pos, nx) @ x - e <= T)
        obj = obj + (1.0 / raw.oars[k][0].shape[0]) * e.sum()
    if pc["even_weight"] > 0:
        D = sp.csr_matrix(raw.targets[next(iter(raw.targets))][0][:, w_cols] * scale)
        tmax, tmin = m.addVar(lb=0.0), m.addVar(lb=0.0)
        DE = _embed(D, w_pos, nx)
        m.addConstr(DE @ x <= tmax)
        m.addConstr(DE @ x >= tmin)
        obj = obj + pc["even_weight"] * (tmax - tmin)
    m.setObjective(obj, gp.GRB.MINIMIZE)
    status, rounds, xs = "", 0, None
    try:
        for rounds in range(1, pc["max_rounds"] + 1):
            m.optimize()
            if m.Status != gp.GRB.OPTIMAL and not (m.Status == gp.GRB.SUBOPTIMAL and m.SolCount):
                status = f"gurobi_{m.Status}"
                break
            xs = np.asarray(x.X, float)
            full = np.zeros(cp.n_var)
            full[cols] = xs
            added = 0
            for name, rel in (("A", (cp.h - cp.A @ full) / np.maximum(1.0, np.abs(cp.h))),
                              ("G", (cp.G @ full - cp.q) / np.maximum(1.0, np.abs(cp.q)))):
                new = np.flatnonzero((rel > pc["viol_tol"]) & ~rowsets[name])
                if new.size:
                    new = new[np.argsort(rel[new])[::-1][: pc["max_add"]]]
                    rowsets[name][new] = True
                    add_rows(name, new)
                    added += new.size
            if added == 0:
                status = "optimal"
                break
        else:
            status = "max_rounds"
        if status != "optimal":
            return {"ok": False, "status": status, "rounds": rounds, "time": time.perf_counter() - t0}
        full = np.zeros(cp.n_var)
        full[cols] = xs
        return {"ok": True, "status": status, "x": full, "phi": float(cp.c @ full), "secondary": float(m.ObjVal),
                "rounds": rounds, "time": time.perf_counter() - t0}
    finally:
        m.dispose()


def _embed(M: sp.csr_matrix, pos: np.ndarray, n: int) -> sp.csr_matrix:
    """Columns of M placed at LP positions `pos` of an n-column matrix."""
    M = sp.csr_matrix(M)
    P = sp.csr_matrix((np.ones(pos.size), (np.arange(pos.size), pos)), shape=(pos.size, n))
    return (M @ P).tocsr()
