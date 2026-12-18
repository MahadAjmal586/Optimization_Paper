"""Benders cut families — spec §2.5, Algorithm 3.

Every cut is linear in b and stored only as (constant, g) (§2.4):
  optimality kinds:   η ≥ constant − gᵀb
  feasibility kinds:  constant − gᵀb ≤ 0
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from .compact import Compact
from .validity import normalise_ray

OPTIMALITY_KINDS = ("opt_classical", "opt_mw", "opt_papadakos", "opt_integer", "opt_pareto")


class CardinalityCutRefused(RuntimeError):
    """Prop. 4.5 / §2.5.4: cardinality cuts are only emitted under exact cardinality."""


@dataclass
class Cut:
    kind: str
    constant: float
    g: np.ndarray
    support_size: int
    bbar: np.ndarray
    provenance: dict = field(default_factory=dict)

    @property
    def is_optimality(self) -> bool:
        return self.kind in OPTIMALITY_KINDS

    def value(self, b: np.ndarray) -> float:
        """constant − gᵀb: the bound on η (optimality) or the LHS of '≤ 0' (feasibility)."""
        return float(self.constant - self.g @ np.asarray(b, float))


def support_size(g: np.ndarray, tol: float) -> int:
    """|{i : g_i ≠ 0}| with a relative zero tolerance (§2.5.3 headline metric)."""
    s = float(np.max(np.abs(g), initial=0.0))
    return int(np.count_nonzero(np.abs(g) > tol * max(1.0, s))) if s > 0 else 0


def optimality_cut(cp: Compact, alpha, beta, gamma, bbar, kind: str, support_tol: float,
                   provenance: dict | None = None) -> Cut:
    """(3.5.4) / (3.7.1) cut: η ≥ hᵀα − qᵀβ − Σ_i (Σ_{p∈P_i} u_ip γ_ip) b_i (Props. 4.2, 4.7)."""
    if kind not in OPTIMALITY_KINDS:
        raise ValueError(kind)
    g = cp.beam_coef(gamma)
    const = float(cp.h @ alpha - cp.q @ beta)
    return Cut(kind, const, g, support_size(g, support_tol), np.asarray(bbar, float).copy(), provenance or {})


def feasibility_cut(cp: Compact, alpha, beta, gamma, bbar, kind: str, support_tol: float,
                    provenance: dict | None = None) -> Cut:
    """(3.5.7) / §3.6.1 cut: hᵀα̂ − qᵀβ̂ − Σ_i (Σ_{p∈P_i} u_ip γ̂_ip) b_i ≤ 0 (Props. 4.3, 4.4).
    The ray is normalised to unit ∞-norm (the cut is scale-free)."""
    if kind not in ("feas_classical", "feas_iis"):
        raise ValueError(kind)
    a, b_, g_, _ = normalise_ray(np.asarray(alpha, float), np.asarray(beta, float), np.asarray(gamma, float))
    g = cp.beam_coef(g_)
    const = float(cp.h @ a - cp.q @ b_)
    return Cut(kind, const, g, support_size(g, support_tol), np.asarray(bbar, float).copy(), provenance or {})


def no_good_cut(bbar: np.ndarray, provenance: dict | None = None) -> Cut:
    """Prop. 4.6: Σ_{i:b̄_i=1}(1 − b_i) + Σ_{i:b̄_i=0} b_i ≥ 1, written as
    (1 − |S₁|) − gᵀb ≤ 0 with g_i = −1 on S₁ and +1 on S₀."""
    bbar = np.round(np.asarray(bbar, float))
    g = np.where(bbar > 0.5, -1.0, 1.0)
    const = 1.0 - float(bbar.sum())
    return Cut("no_good", const, g, int(bbar.size), bbar.copy(), provenance or {})


def integer_optimality_cut(bbar: np.ndarray, phi: float, provenance: dict | None = None) -> Cut:
    """Integer optimality cut (Laporte & Louveaux 1993) — a combinatorial companion of (3.5.4):

        η ≥ Φ(b̄) · (1 − Σ_{i:b̄_i=1}(1 − b_i) − Σ_{i:b̄_i=0} b_i)

    Valid because Φ ≥ 0 (c ≥ 0, w ≥ 0): it equals Φ(b̄) at b̄ and is ≤ 0 at every other b.
    Used only as a safeguard when the master returns an evaluated feasible b̄ whose stored
    cuts are not violated numerically (so b̄ would otherwise be accepted with η < Φ(b̄))."""
    bbar = np.round(np.asarray(bbar, float))
    if phi < 0:
        raise ValueError("integer optimality cut needs Φ(b̄) ≥ 0")
    g = np.where(bbar > 0.5, -phi, phi)                      # value(b) = const − gᵀb
    const = phi * (1.0 - float(bbar.sum()))
    return Cut("opt_integer", const, g, int(bbar.size), bbar.copy(), provenance or {})


def cardinality_cut(bbar: np.ndarray, n: int, exact_cardinality: bool, provenance: dict | None = None) -> Cut:
    """§2.5.4: Σ_{i:b̄_i=1} b_i ≤ n − 1, ONLY when the master enforces Σ b = n and
    |supp(b̄)| = n. Otherwise refuses (Prop. 4.5, §4.8 counterexample)."""
    bbar = np.round(np.asarray(bbar, float))
    if not exact_cardinality:
        raise CardinalityCutRefused("exact_cardinality is false: cardinality cuts are invalid in general (Prop. 4.5)")
    if int(bbar.sum()) != n:
        raise CardinalityCutRefused(f"|supp(b̄)| = {int(bbar.sum())} ≠ n = {n}")
    g = -bbar.copy()                        # Σ_S b_i − (n − 1) ≤ 0  ⇔  (1 − n) − gᵀb ≤ 0 with g = −1_S
    return Cut("cardinality", 1.0 - n, g, int(bbar.sum()), bbar.copy(), provenance or {})


def cover_cut(T: np.ndarray, kind: str, bbar: np.ndarray, provenance: dict | None = None) -> Cut:
    """Beam-level covering cut (V7, I-1 / I-2):  Σ_{i∉T} b_i ≥ 1, i.e. no b with supp(b) ⊆ T.

    kind "feas_cover": T is an INFEASIBLE beam set. Valid because opening beams only
      enlarges the FMO feasible set (every linking row x_v ≤ u_v b_i is relaxed), so every
      subset of an infeasible set is infeasible. This is the opposite direction of the
      §4.8 counterexample, which shows that SUPERSETS of an infeasible set may be feasible
      (and that Σ_{i∈S} b_i ≤ |S| − 1 is invalid in general).
    kind "prune": Φ(b) ≥ θ for every b ⊆ T, with θ = UB − ε at creation (incumbent pruning,
      Codato & Fischetti 2006 style). It removes only beam sets that cannot improve the
      incumbent by more than ε, so the method stays exact up to the eps_gap tolerance.
    Stored as constant − gᵀb ≤ 0 with constant = 1 and g = 1 on the complement of T."""
    if kind not in ("feas_cover", "prune"):
        raise ValueError(kind)
    inT = np.zeros(np.asarray(bbar).size, bool)
    inT[np.asarray(T, int)] = True
    g = (~inT).astype(float)
    return Cut(kind, 1.0, g, int(g.sum()), np.asarray(bbar, float).copy(),
               {"T": np.flatnonzero(inT).tolist(), **(provenance or {})})


def coverage_cuts(cp: Compact, n: int, max_rows: int, support_tol: float) -> tuple[list[Cut], dict]:
    """V8 (#2): target coverage cuts, added to the master before the first iteration.

    For a target lower-bound row j (A_j x ≥ h_j, A ≥ 0) the linking rows x_v ≤ u_v b_i give
        h_j ≤ A_j x ≤ Σ_i K_ji b_i,   K_ji = Σ_{v∈P_i} A_jv u_v,
    so every feasible beam set satisfies h_j − K_j b ≤ 0. This is the feasibility cut (3.5.7) of
    the multipliers α = e_j, β = 0, γ = A_j (on the gated columns): Aᵀα − Gᵀβ − γ = 0 ≤ 0, so it
    is a valid inequality for every b (Prop. 4.3), independent of any evaluated b̄.
    Rows that no n-beam set can violate are redundant and skipped; of the rest, the `max_rows`
    hardest rows (smallest best-case coverage with n beams) are kept. Stored normalised:
    constant 1, g = K_j / h_j. Returns (cuts, stats)."""
    rows = np.concatenate([np.arange(s, e) for nm, s, e in cp.A_blocks if nm.startswith("target_lower")]
                          or [np.zeros(0, int)])
    A = cp.A[rows]
    ungated = np.setdiff1d(np.arange(cp.n_var), cp.gated)
    if ungated.size:                                   # rows touching t / s columns are not pure dose rows
        clean = np.asarray(abs(A[:, ungated]).sum(axis=1)).ravel() == 0
        rows, A = rows[clean], A[clean]
    h = cp.h[rows]
    E = sp.csr_matrix((cp.u, (np.arange(cp.n_gated), cp.gate_of_gated)), shape=(cp.n_gated, cp.N))
    K = np.asarray((A[:, cp.gated] @ E).todense())     # rows × N, K_ji
    Ks = np.sort(K, axis=1)
    worst = Ks[:, :n].sum(axis=1)                      # the weakest n-beam set
    best = Ks[:, -n:].sum(axis=1)                      # the strongest n-beam set
    useful = np.flatnonzero((worst < h * (1 - 1e-9)) & (h > 0))
    keep = useful[np.argsort(best[useful] / h[useful])][:max_rows]
    cuts = []
    for j in keep:
        g = K[j] / h[j]
        cuts.append(Cut("feas_coverage", 1.0, g, support_size(g, support_tol), np.zeros(cp.N),
                        {"row": int(rows[j])}))
    stats = {"coverage_rows": int(rows.size), "coverage_useful": int(useful.size), "coverage_added": len(cuts),
             "coverage_min_margin": float(best[keep[0]] / h[keep[0]]) if keep.size else None}
    return cuts, stats
