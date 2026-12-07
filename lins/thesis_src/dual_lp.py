"""Magnanti–Wong auxiliary dual LP — implements (3.7.1), spec §2.5.6, Prop. 4.7.

    max  hᵀα − qᵀβ − (H b⁰)ᵀγ
    s.t. Aᵀα − Gᵀβ − γ ≤ c                                  (dual feasibility, (3.5.2))
         hᵀα − qᵀβ − (H b̄)ᵀγ ≥ Φ(b̄) − δ,  δ = mw_delta_rel·max(1,|Φ|)   (optimal face, trap 13)
         α, β, γ ≥ 0

Row restriction (exact for VALIDITY, documented as "restricted MW"): α and β are
taken only on the rows ACTIVE in the subproblem's row generation (all other
multipliers fixed at 0). Every point of the restricted LP is dual feasible for
the full system, so the cut is valid (Prop. 4.7 needs only dual feasibility), and
the subproblem's own optimal duals are feasible for it, so the optimal-face row
is satisfiable. The cut is Pareto-optimal among duals supported on those rows.
γ is then replaced by its smallest dual-feasible value (completion), which keeps
dual feasibility and can only strengthen the cut.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from .compact import Compact
from .farkas import complete_gamma
from .lp_backend import OPTIMAL, make_lp

log = logging.getLogger(__name__)


@dataclass
class MWResult:
    ok: bool
    alpha: np.ndarray | None = None
    beta: np.ndarray | None = None
    gamma: np.ndarray | None = None
    value_core: float = float("nan")          # objective at b⁰
    value_bbar: float = float("nan")          # cut value at b̄ (≥ Φ − δ)
    time: float = 0.0
    status: str = ""
    n_rows: int = 0


def mw_auxiliary(cp: Compact, rA: np.ndarray, rG: np.ndarray, bbar: np.ndarray, b0: np.ndarray,
                 phi: float, cfg: dict) -> MWResult:
    """Solve (3.7.1) restricted to A rows rA and G rows rG (see module docstring)."""
    t0 = time.perf_counter()
    bc = cfg["benders"]
    nA, nG, ng = rA.size, rG.size, cp.n_gated
    E = sp.csr_matrix((np.ones(ng), (cp.gated, np.arange(ng))), shape=(cp.n_var, ng))
    M = sp.hstack([cp.A[rA].T, -cp.G[rG].T, -E], format="csr")       # n_var × (nA + nG + ng)
    hA, qG = cp.h[rA], cp.q[rG]
    obj_core = np.r_[hA, -qG, -cp.link_rhs(b0)]
    obj_bbar = np.r_[hA, -qG, -cp.link_rhs(bbar)]
    delta = bc["mw_delta_rel"] * max(1.0, abs(phi))
    lp = make_lp(cfg, "subproblem", nA + nG + ng, 0.0, np.inf, "mw_aux")
    try:
        lp.set_time_limit(bc["mw_lp_time_limit"])
        lp.add_block("dualfeas", M, "<=", cp.c)
        lp.add_block("face", sp.csr_matrix(obj_bbar[None, :]), ">=", [phi - delta])
        lp.set_objective(obj_core, maximize=True)
        st = lp.solve()
        if st != OPTIMAL:
            return MWResult(False, time=time.perf_counter() - t0, status=st, n_rows=nA + nG)
        y = lp.x()
    finally:
        lp.dispose()
    alpha, beta = np.zeros(cp.A.shape[0]), np.zeros(cp.G.shape[0])
    alpha[rA] = np.maximum(y[:nA], 0.0)
    beta[rG] = np.maximum(y[nA:nA + nG], 0.0)
    gamma = complete_gamma(cp, alpha, beta, True)
    vb = float(cp.h @ alpha - cp.q @ beta - cp.link_rhs(bbar) @ gamma)
    vc = float(cp.h @ alpha - cp.q @ beta - cp.link_rhs(b0) @ gamma)
    return MWResult(True, alpha, beta, gamma, vc, vb, time.perf_counter() - t0, st, nA + nG)
