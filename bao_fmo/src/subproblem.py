"""FMO subproblem — implements (3.4.1) / Algorithm 2 and its dual (3.5.2), spec §4, §5.3.

Three exact reductions keep each LP small (solver: see lp_backend.py):

1. Columns: for b̄ fixed, x_v = 0 for every beamlet of an unselected beam
   (its linking row has RHS 0), so only beamlets of selected beams (and
   ungated variables) enter the LP, with explicit linking rows x_v ≤ u_v b̄.
2. Rows: the LP holds an ACTIVE subset of A and G rows; after each solve the
   FULL rows are checked and the most violated added until none is violated
   (exact row generation). The active set persists across b̄.
3. γ completion: given (α, β) from the LP (zero on inactive rows), every γ_v is
   set to its smallest dual-feasible value
       γ_v = max(0, (Aᵀα − Gᵀβ − c)_v)    (optimality, (3.5.2))
       γ̂_v = max(0, (Aᵀα̂ − Gᵀβ̂)_v)        (Farkas ray, (F1))
   so dual feasibility / (F1) hold exactly on gated columns, and the cut is the
   strongest one available for that (α, β).

Why this is exact: the reduced LP is a relaxation of (3.4.1) at b̄ in the
variables that can be nonzero; an optimum violating no full row is optimal for
the full LP, and (α, β, completed γ) is dual feasible with value Φ(b̄). If the
reduced LP is infeasible, so is the full one, and the completed ray satisfies
(F1)–(F3) on the full system. All of this is re-verified numerically before a
cut is used (validity.py); a certificate that fails is never returned as one.

If the LP solver ends neither optimal nor infeasible (e.g. a time limit), a dual
ray, if any, is completed and checked against (F1)–(F3) on the full system; by
Farkas' lemma a ray that passes PROVES infeasibility. Otherwise → ERROR.

Raw solver multipliers are mapped to thesis signs by the CALIBRATED convention
in farkas.py — never by a hard-coded guess (§6.1).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from .compact import Compact
from .lp_backend import INFEASIBLE as LP_INFEASIBLE
from .lp_backend import OPTIMAL as LP_OPTIMAL
from .lp_backend import make_lp
from .validity import check_farkas

log = logging.getLogger(__name__)

FEASIBLE, INFEASIBLE, ERROR = "FEASIBLE", "INFEASIBLE", "ERROR"


class TimeUp(RuntimeError):
    """The run's wall-clock deadline passed during a subproblem (I-5). The caller stops the
    run with status time_limit; the undecided b̄ is never turned into a cut."""


@dataclass
class SubResult:
    """Algorithm 2 output: status; (x, Φ, α, β, γ) if feasible; ray (α̂, β̂, γ̂) if infeasible."""
    status: str
    b: np.ndarray
    phi: float = float("inf")
    x: np.ndarray | None = None
    alpha: np.ndarray | None = None
    beta: np.ndarray | None = None
    gamma: np.ndarray | None = None
    time: float = 0.0
    solver_status: str = ""
    raw: dict = field(default_factory=dict)       # raw multipliers (yA, yG lifted to full rows) + backend + info


def linking_matrix(cp: Compact) -> sp.csr_matrix:
    """E with E[r, gated[r]] = 1: the explicit linking rows E x ≤ H b̄ (§5.1, trap 5)."""
    n = cp.n_gated
    return sp.csr_matrix((np.ones(n), (np.arange(n), cp.gated)), shape=(n, cp.n_var))


class Subproblem:
    """Persistent subproblem (3.4.1) with exact column restriction, row generation
    and γ completion (see module docstring). The LP is rebuilt only when the set
    of selected beams changes; added rows are kept for later b̄."""

    def __init__(self, cp: Compact, cfg: dict) -> None:
        self.cp = cp
        self.cfg = cfg
        rg = cfg["subproblem_rowgen"]
        self.rowgen = bool(rg["enabled"])
        self.rg = rg
        self.active = {"A": np.zeros(cp.A.shape[0], bool), "G": np.zeros(cp.G.shape[0], bool)}
        initA, initG = self._initial_rows()
        self.active["A"][initA] = True
        self.active["G"][initG] = True
        self.ungated = np.flatnonzero(cp.gate < 0)
        self.lp = None
        self.cols = None                 # LP columns (full variable indices)
        self.key = None                  # selected beams of the current LP
        self.order: dict[str, list[np.ndarray]] = {}
        self.n_solves = 0
        self.n_builds = 0
        self.deadline: float | None = None     # time.perf_counter() value; None = no run deadline (I-5)

    # ------------------------------------------------------------ deadline (I-5)
    def _cap(self, lp) -> None:
        """Give the next LP solve at most the time left before the run deadline."""
        if self.deadline is None:
            lp.set_time_limit(None)
            return
        rem = self.deadline - time.perf_counter()
        if rem <= 0:
            raise TimeUp("run deadline reached before a subproblem solve")
        lp.set_time_limit(min(getattr(lp, "time_limit", float("inf")), rem))

    def _expired(self) -> bool:
        return self.deadline is not None and time.perf_counter() >= self.deadline

    # ------------------------------------------------------------ rows
    def _initial_rows(self) -> tuple[np.ndarray, np.ndarray]:
        """All rows without row generation; else per constraint block the
        `initial_top` most dangerous rows (largest row sums for ≤, smallest for ≥)."""
        cp = self.cp
        if not self.rowgen:
            return np.arange(cp.A.shape[0]), np.arange(cp.G.shape[0])
        k = self.rg["initial_top"]
        out = []
        for M, blocks, ge in ((cp.A, cp.A_blocks, True), (cp.G, cp.G_blocks, False)):
            rs = np.asarray(M.sum(axis=1)).ravel()
            sel = [a + (np.argsort(rs[a:z]) if ge else np.argsort(rs[a:z])[::-1])[:k] for _, a, z in blocks]
            out.append(np.concatenate(sel) if sel else np.zeros(0, int))
        return out[0], out[1]

    def _lp_add(self, name: str, rows: np.ndarray) -> None:
        M, rhs, sense = (self.cp.A, self.cp.h, ">=") if name == "A" else (self.cp.G, self.cp.q, "<=")
        self.lp.add_block(name, M[rows][:, self.cols], sense, rhs[rows])
        self.order[name].append(rows)

    def lp_rows(self, name: str) -> np.ndarray:
        """Full-system row index of every LP row of block A or G, in LP order."""
        return np.concatenate(self.order[name])

    def _lift(self, name: str, y: np.ndarray) -> np.ndarray:
        full = np.zeros(self.active[name].size)
        full[self.lp_rows(name)] = y
        return full

    def _add_violated(self, x: np.ndarray) -> tuple[int, float]:
        """Add the most violated FULL rows (relative violation > viol_tol) to the LP."""
        cp, tol, kmax = self.cp, self.rg["viol_tol"], self.rg["max_add"]
        added, worst = 0, 0.0
        for name, rel in (("A", (cp.h - cp.A @ x) / np.maximum(1.0, np.abs(cp.h))),
                          ("G", (cp.G @ x - cp.q) / np.maximum(1.0, np.abs(cp.q)))):
            if rel.size:
                worst = max(worst, float(rel.max()))
            new = np.flatnonzero((rel > tol) & ~self.active[name])
            if new.size:
                new = new[np.argsort(rel[new])[::-1][:kmax]]
                self.active[name][new] = True
                self._lp_add(name, new)
                added += new.size
        return added, worst

    @property
    def n_active_rows(self) -> int:
        return int(self.active["A"].sum() + self.active["G"].sum())

    # ------------------------------------------------------------ columns / LP
    def set_b(self, b: np.ndarray, role: str = "subproblem") -> None:
        """Make the LP match b̄: rebuild it if the selected beams changed, else
        only update the linking RHS u_v b̄_{gate(v)} (§5.3, warm start)."""
        cp = self.cp
        b = np.asarray(b, dtype=float)
        key = tuple(np.flatnonzero(b > 0))
        g_sel = cp.gated[b[cp.gate_of_gated] > 0]          # gated variables of selected beams
        if key != self.key:
            if self.lp is not None:
                self.lp.dispose()
            self.cols = np.concatenate([g_sel, self.ungated])
            self.sel_gated = g_sel
            self.lp = make_lp(self.cfg, role, self.cols.size, 0.0, np.inf, "subproblem")
            self.order = {"A": [], "G": []}
            self._lp_add("A", np.flatnonzero(self.active["A"]))
            self._lp_add("G", np.flatnonzero(self.active["G"]))
            E = sp.csr_matrix((np.ones(g_sel.size), (np.arange(g_sel.size), np.arange(g_sel.size))),
                              shape=(g_sel.size, self.cols.size))
            self.lp.add_block("L", E, "<=", self._link_rhs(b))
            self.lp.set_objective(cp.c[self.cols])
            self.key = key
            self.n_builds += 1
        else:
            self.lp.set_rhs("L", self._link_rhs(b))

    def _link_rhs(self, b: np.ndarray) -> np.ndarray:
        cp = self.cp
        pos = np.searchsorted(cp.gated, self.sel_gated)
        return cp.u[pos] * b[cp.gate[self.sel_gated]]

    def _full_x(self, xs: np.ndarray) -> np.ndarray:
        x = np.zeros(self.cp.n_var)
        x[self.cols] = xs
        return x

    # ------------------------------------------------------------ solve
    def _rebuild(self, b: np.ndarray, role: str) -> None:
        """Rebuild the LP for b̄ with the parameter set `role` (same columns and active rows)."""
        self.key = None
        self.set_b(b, role)

    def _phase1(self, b: np.ndarray):
        """Elastic (phase-1) LP over the active rows:
              min 1ᵀs + 1ᵀt   s.t.  A x + s ≥ h,  G x − t ≤ q,  x ≤ u b̄,  x, s, t ≥ 0.
        It is always feasible and bounded. Its dual is the Farkas system (F1), (F2) with
        α, β ≤ 1 and objective hᵀα − qᵀβ − (Hb̄)ᵀγ, so an optimum > 0 PROVES infeasibility
        and its duals are a Farkas ray (thesis signs via the calibrated row-dual mapping).
        Returns (value, raw yA, raw yG) or None if even this LP fails."""
        cp, cols = self.cp, self.cols
        rA, rG = np.flatnonzero(self.active["A"]), np.flatnonzero(self.active["G"])
        nA, nG, nx = rA.size, rG.size, cols.size
        lp = make_lp(self.cfg, "fallback", nx + nA + nG, 0.0, np.inf, "phase1")
        try:
            lp.add_block("A", sp.hstack([cp.A[rA][:, cols], sp.identity(nA), sp.csr_matrix((nA, nG))],
                                        format="csr"), ">=", cp.h[rA])
            lp.add_block("G", sp.hstack([cp.G[rG][:, cols], sp.csr_matrix((nG, nA)), -sp.identity(nG)],
                                        format="csr"), "<=", cp.q[rG])
            g_sel = self.sel_gated
            E = sp.csr_matrix((np.ones(g_sel.size), (np.arange(g_sel.size), np.arange(g_sel.size))),
                              shape=(g_sel.size, nx + nA + nG))
            lp.add_block("L", E, "<=", self._link_rhs(b))
            lp.set_objective(np.r_[np.zeros(nx), np.ones(nA + nG)])
            self._cap(lp)
            if lp.solve() != LP_OPTIMAL:
                if self._expired():
                    raise TimeUp("run deadline reached in the phase-1 LP")
                return None
            yA, yG = np.zeros(cp.A.shape[0]), np.zeros(cp.G.shape[0])
            yA[rA], yG[rG] = lp.duals("A"), lp.duals("G")
            return lp.objective(), yA, yG
        finally:
            lp.dispose()

    def solve_raw(self, b: np.ndarray) -> SubResult:
        """Solve at b̄ (exact row generation) and return the RAW row multipliers of
        A and G, lifted to the full row set (signs not yet mapped).
        Robustness ladder when the primary LP ends neither OPTIMAL nor INFEASIBLE:
          1. its dual ray, if any (verified later against (F1)–(F3));
          2. re-solve with the `fallback` parameter set (interior point + crossover);
          3. the phase-1 LP (_phase1), whose duals are a Farkas ray when its value > 0.
        Nothing on this ladder is trusted without the full-system check in solve()."""
        b = np.asarray(b, dtype=float)
        t0 = time.perf_counter()
        self.set_b(b)
        rounds, added_total, ladder = 0, 0, []
        while True:
            self._cap(self.lp)
            st = self.lp.solve()
            rounds += 1
            if st not in (LP_OPTIMAL, LP_INFEASIBLE) and self._expired():
                if "fallback" in ladder:
                    self.key = None             # a fallback build: rebuild with the primary parameters
                raise TimeUp(f"run deadline reached in the subproblem LP ({st})")
            if st not in (LP_OPTIMAL, LP_INFEASIBLE) and not self.lp.has_ray() and "fallback" not in ladder:
                log.info("subproblem status %s at b=%s: re-solving with the fallback parameters", st,
                         np.flatnonzero(b))
                ladder.append("fallback")
                self._rebuild(b, "fallback")
                continue
            if st != LP_OPTIMAL or not self.rowgen:
                break
            added, worst = self._add_violated(self._full_x(self.lp.x()))
            added_total += added
            if added == 0:
                break
            if rounds >= self.rg["max_rounds"]:
                raise RuntimeError(f"subproblem row generation hit max_rounds={rounds} (worst rel viol {worst:.2e})")
        info = {"rounds": rounds, "rows_added": added_total, "active_rows": self.n_active_rows,
                "lp_cols": int(self.cols.size), "ladder": ladder}
        base = {"backend": self.lp.backend, "info": info}
        res = None
        if st == LP_OPTIMAL:
            raw = {"yA": self._lift("A", self.lp.duals("A")), "yG": self._lift("G", self.lp.duals("G")), **base}
            res = SubResult(FEASIBLE, b, self.lp.objective(), self._full_x(self.lp.x()), solver_status=st, raw=raw)
        elif self.lp.has_ray():
            raw = {"yA": self._lift("A", self.lp.farkas("A")), "yG": self._lift("G", self.lp.farkas("G")),
                   **base, "mode": "farkas"}
            res = SubResult(INFEASIBLE, b, solver_status=st, raw=raw)
        else:
            ladder.append("phase1")
            p1 = self._phase1(b)
            tol = self.rg["phase1_tol"] * max(1.0, float(np.max(np.abs(self.cp.h), initial=0.0)))
            if p1 is not None and p1[0] > tol:
                info["phase1_value"] = p1[0]
                raw = {"yA": p1[1], "yG": p1[2], **base, "mode": "phase1"}
                res = SubResult(INFEASIBLE, b, solver_status=f"{st}+PHASE1", raw=raw)
        if "fallback" in ladder:
            self.key = None                     # next b̄ rebuilds with the primary parameters
        self.n_solves += 1
        if res is None:
            log.warning("subproblem returned solver status %s at b=%s (counted as ERROR, ladder %s)",
                        st, np.flatnonzero(b), ladder)
            res = SubResult(ERROR, b, solver_status=st, raw=base)
        res.time = time.perf_counter() - t0
        return res

    def solve(self, b: np.ndarray) -> SubResult:
        """Algorithm 2: solve (3.4.1) at b̄; map multipliers to thesis (α, β) ≥ 0 and
        complete γ. A ray obtained without an INFEASIBLE status must pass (F1)–(F3)
        on the full system, else the result is ERROR."""
        from . import farkas
        if not np.any(np.asarray(b) > 0) and self.ungated.size == 0:
            return self._solve_empty(np.asarray(b, dtype=float))
        r = self.solve_raw(b)
        if r.status == FEASIBLE:
            r.alpha, r.beta, r.gamma = farkas.duals_to_thesis(r.raw, self.cp)
        elif r.status == INFEASIBLE:
            if r.raw.get("mode") == "phase1":
                r.alpha, r.beta, r.gamma = farkas.phase1_to_thesis(r.raw, self.cp)
            else:
                r.alpha, r.beta, r.gamma = farkas.farkas_to_thesis(r.raw, self.cp)
            if r.solver_status != LP_INFEASIBLE:
                v = self.cfg["validation"]
                ok, d = check_farkas(self.cp, r.b, r.alpha, r.beta, r.gamma, v["feas_tol"], v["farkas_margin"])
                r.raw["info"]["certified_by_farkas_check"] = ok
                if not ok:
                    log.warning("solver status %s with a ray that fails (F1)-(F3) %s: ERROR", r.solver_status, d)
                    r.status, r.alpha, r.beta, r.gamma = ERROR, None, None, None
                else:
                    log.info("solver status %s, but its ray passes (F1)-(F3): infeasibility proven", r.solver_status)
        return r

    def _solve_empty(self, b: np.ndarray) -> SubResult:
        """b̄ = 0 (no beam): every variable is fixed at 0, so the LP has no columns.
        Solved exactly without a solver: feasible iff h ≤ 0 ≤ q (Φ = 0, zero duals);
        otherwise the ray picks the most violated row (F3 = its violation > 0)."""
        cp = self.cp
        alpha, beta = np.zeros(cp.A.shape[0]), np.zeros(cp.G.shape[0])
        info = {"rounds": 0, "rows_added": 0, "active_rows": self.n_active_rows, "lp_cols": 0}
        viol_A = float(cp.h.max(initial=-np.inf))
        viol_G = float(-cp.q.min(initial=np.inf))
        if max(viol_A, viol_G) <= 0:
            return SubResult(FEASIBLE, b, 0.0, np.zeros(cp.n_var), alpha, beta, np.zeros(cp.n_gated),
                             solver_status="EMPTY_FEASIBLE", raw={"info": info})
        if viol_A >= viol_G:
            alpha[int(np.argmax(cp.h))] = 1.0
        else:
            beta[int(np.argmin(cp.q))] = 1.0
        from .farkas import complete_gamma
        return SubResult(INFEASIBLE, b, alpha=alpha, beta=beta, gamma=complete_gamma(cp, alpha, beta, False),
                         solver_status="EMPTY_INFEASIBLE", raw={"info": info})

    def kappa_exact(self) -> float | None:
        """Exact condition number of the current optimal basis (§6.5); None if CPLEX cannot report it."""
        return self.lp.kappa() if self.lp is not None else None

    def dispose(self) -> None:
        if self.lp is not None:
            self.lp.dispose()
