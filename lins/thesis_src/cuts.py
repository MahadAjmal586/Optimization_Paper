"""Benders cut families — spec §2.5, Algorithm 3.

Every cut is linear in b and stored only as (constant, g) (§2.4):
  optimality kinds:   η ≥ constant − gᵀb
  feasibility kinds:  constant − gᵀb ≤ 0
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .compact import Compact
from .validity import normalise_ray

OPTIMALITY_KINDS = ("opt_classical", "opt_mw", "opt_papadakos", "opt_integer")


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
