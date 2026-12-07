"""Compact form of the subproblem — implements (3.5.1) and the H-expansion of §2.4.

    Φ(b̄) = min cᵀx  s.t.  A x ≥ h,  G x ≤ q,  x_gated ≤ u ⊙ b̄[gate],  x ≥ 0

`gate[v]` is the beam owning variable v (−1 for ungated variables such as the
∞-norm deviation t, §2.6). `u[v]` is the H coefficient: WL unscaled, 1 after
the §5.2 scaling w' = w/WL. Every cut is linear in b with per-beam coefficient
g_i = Σ_{v: gate[v]=i} u_v γ_v (§2.4).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from .instance import Instance


@dataclass
class Compact:
    """(3.5.1) data: A, h, G, q, H (as gate/u), c."""
    A: sp.csr_matrix
    h: np.ndarray
    G: sp.csr_matrix
    q: np.ndarray
    c: np.ndarray
    gate: np.ndarray                 # beam of each variable, −1 if ungated
    u: np.ndarray                    # H coefficient of each gated variable (len n_gated)
    N: int
    scale: float = 1.0               # physical w = scale * x[:n_w]
    n_w: int | None = None
    A_blocks: list[tuple[str, int, int]] = field(default_factory=list)
    G_blocks: list[tuple[str, int, int]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.gated = np.flatnonzero(self.gate >= 0)
        self.gate_of_gated = self.gate[self.gated]
        if self.n_w is None:
            self.n_w = int(self.gated.size)
        if self.u.shape != self.gated.shape:
            raise ValueError("u must have one entry per gated variable")
        self.AT = self.A.T.tocsr()
        self.GT = self.G.T.tocsr()

    @property
    def n_var(self) -> int:
        return int(self.c.size)

    @property
    def n_gated(self) -> int:
        return int(self.gated.size)

    def link_rhs(self, b: np.ndarray) -> np.ndarray:
        """RHS of the linking rows: (H b)_v = u_v · b_{gate(v)}."""
        return self.u * np.asarray(b, dtype=float)[self.gate_of_gated]

    def beam_coef(self, gamma: np.ndarray) -> np.ndarray:
        """g_i = Σ_{v∈P_i} u_v γ_v — the γ-term of every cut, (Hb)ᵀγ = Σ_i g_i b_i (§2.4)."""
        return np.bincount(self.gate_of_gated, weights=self.u * gamma, minlength=self.N)

    def reduced_lhs(self, alpha: np.ndarray, beta: np.ndarray, gamma: np.ndarray) -> np.ndarray:
        """Aᵀα − Gᵀβ − Eᵀγ, the left-hand side of the dual constraint (3.5.2)."""
        r = self.AT @ alpha - self.GT @ beta
        r[self.gated] -= gamma
        return r

    def physical_w(self, x: np.ndarray) -> np.ndarray:
        return self.scale * np.asarray(x)[: self.n_w]

    @classmethod
    def from_arrays(cls, A, h, G, q, c, beam_of_col, WL: float = 1.0, scaled: bool = False) -> "Compact":
        """Build a pure-w compact form from dense/sparse arrays (toy tests).
        With scaled=True the §5.2 substitution w' = w/WL is applied."""
        s = WL if scaled else 1.0
        A = sp.csr_matrix(A, dtype=float) * s
        G = sp.csr_matrix(G, dtype=float) * s
        c = np.asarray(c, dtype=float) * s
        boc = np.asarray(beam_of_col, dtype=int)
        u = np.full(boc.size, 1.0 if scaled else WL)
        return cls(A, np.asarray(h, float), G, np.asarray(q, float), c, boc, u, int(boc.max()) + 1, s,
                   A_blocks=[("A", 0, A.shape[0])], G_blocks=[("G", 0, G.shape[0])])


def build_compact(inst: Instance, cfg: dict) -> Compact:
    """Assemble (3.5.1) from an Instance with scipy.sparse.vstack, applying the
    §5.2 scaling (d' = d·WL, c' = c·WL, u = 1) and, in objective mode inf_norm,
    the §2.6 extension (variable t, ungated, objective μ t + (1−μ) cᵀw)."""
    scaled = cfg["scaling"]["enabled"]
    s = inst.WL if scaled else 1.0
    mode = cfg["model"]["objective"]
    A_parts, h_parts, A_blocks = [], [], []
    G_parts, q_parts, G_blocks = [], [], []
    for b in inst.blocks:
        M = b.A * s
        if b.kind == "target_lower":
            A_blocks.append((f"{b.kind}:{b.name}", sum(x.shape[0] for x in A_parts), 0))
            A_parts.append(M)
            h_parts.append(np.full(M.shape[0], b.rhs))
        else:
            G_blocks.append((f"{b.kind}:{b.name}", sum(x.shape[0] for x in G_parts), 0))
            G_parts.append(M)
            q_parts.append(np.full(M.shape[0], b.rhs))
    A_blocks = _close(A_blocks, A_parts)
    G_blocks = _close(G_blocks, G_parts)
    A = sp.vstack(A_parts, format="csr")
    G = sp.vstack(G_parts, format="csr")
    h, q = np.concatenate(h_parts), np.concatenate(q_parts)
    c = inst.c * s
    gate = inst.beam_of_col.astype(int)

    if mode == "inf_norm":
        mu = cfg["model"]["mu"]
        D = sp.csr_matrix(inst.blocks[0].A) * s           # primary target rows (all kept)
        ones = sp.csr_matrix(np.ones((D.shape[0], 1)))
        zA = sp.csr_matrix((A.shape[0], 1))
        zG = sp.csr_matrix((G.shape[0], 1))
        # D_j + t ≥ PD  (i.e. PD − D_j ≤ t)  and  D_j − t ≤ PD
        A = sp.vstack([sp.hstack([A, zA]), sp.hstack([D, ones])], format="csr")
        G = sp.vstack([sp.hstack([G, zG]), sp.hstack([D, -ones])], format="csr")
        A_blocks.append(("inf_norm:lower", A.shape[0] - D.shape[0], A.shape[0]))
        G_blocks.append(("inf_norm:upper", G.shape[0] - D.shape[0], G.shape[0]))
        h = np.concatenate([h, np.full(D.shape[0], inst.PD)])
        q = np.concatenate([q, np.full(D.shape[0], inst.PD)])
        c = np.concatenate([(1.0 - mu) * c, [mu]])
        gate = np.concatenate([gate, [-1]])
    elif mode != "mean":
        raise ValueError(f"unknown objective mode {mode}")

    u = np.full(int((gate >= 0).sum()), 1.0 if scaled else inst.WL)
    return Compact(A, h, G, q, c, gate, u, inst.N, s, inst.n_w, A_blocks, G_blocks)


def _close(blocks: list[tuple[str, int, int]], parts: list) -> list[tuple[str, int, int]]:
    return [(n, s, s + p.shape[0]) for (n, s, _), p in zip(blocks, parts)]
