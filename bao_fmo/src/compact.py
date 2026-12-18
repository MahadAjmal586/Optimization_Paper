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
    hd_rows, hd_w = [], []                       # G-2: (G row offset, n rows, objective weight per s_v)
    hd = cfg["model"].get("high_dose") or {}
    for b in inst.blocks:
        if b.kind == "hd":
            hd_rows.append((sum(x.shape[0] for x in G_parts), b.A.shape[0]))
            hd_w.append(hd["weight"] * inst.PF[b.name] / inst.M[b.name])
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
    # V8 (#1): per-beamlet bounds from the pure dose rows (all G blocks except the G-2 excess rows)
    wbound = (beamlet_bounds([M for (nm, _, _), M in zip(G_blocks, G_parts) if not nm.startswith("hd:")],
                             [q for (nm, _, _), q in zip(G_blocks, q_parts) if not nm.startswith("hd:")])
              if cfg["model"].get("beamlet_bounds") else None)
    A = sp.vstack(A_parts, format="csr")
    G = sp.vstack(G_parts, format="csr")
    h, q = np.concatenate(h_parts), np.concatenate(q_parts)
    c = inst.c * s
    gate = inst.beam_of_col.astype(int)

    if hd_rows:
        # G-2: excess variables s_v ≥ 0 (ungated, Gy): rows D_v·w − s_v ≤ T_k, objective
        # + weight·PF_k/M_k Σ_v s_v = weight·PF_k·(mean dose excess over T_k, full voxel count)
        n_s = sum(r for _, r in hd_rows)
        rows = np.concatenate([np.arange(o, o + r) for o, r in hd_rows])
        S = sp.csr_matrix((-np.ones(n_s), (rows, np.arange(n_s))), shape=(G.shape[0], n_s))
        A = sp.hstack([A, sp.csr_matrix((A.shape[0], n_s))], format="csr")
        G = sp.hstack([G, S], format="csr")
        c = np.concatenate([c, np.concatenate([np.full(r, w) for (_, r), w in zip(hd_rows, hd_w)])])
        gate = np.concatenate([gate, -np.ones(n_s, int)])

    if mode == "inf_norm":
        mu = cfg["model"]["mu"]
        D = sp.csr_matrix(inst.blocks[0].A) * s           # primary target rows (all kept)
        if D.shape[1] < A.shape[1]:                        # G-2 excess columns present
            D = sp.hstack([D, sp.csr_matrix((D.shape[0], A.shape[1] - D.shape[1]))], format="csr")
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
    if wbound is not None:                       # gated columns are the n_w beamlet columns, in order
        u = np.minimum(u, wbound[np.flatnonzero(gate >= 0)])
    return Compact(A, h, G, q, c, gate, u, inst.N, s, inst.n_w, A_blocks, G_blocks)


def beamlet_bounds(G_parts: list, q_parts: list) -> np.ndarray:
    """V8 (#1): a valid upper bound on every beamlet variable, implied by the ≤ dose rows.

    Every row r of G is Σ_v G_rv x_v ≤ q_r with G ≥ 0 and x ≥ 0, so one beamlet alone gives
    G_rv x_v ≤ q_r, i.e. x_v ≤ q_r / G_rv. Hence x_v ≤ min_r q_r / G_rv for every feasible x:
    the linking row x_v ≤ u_v b_i may use u_v = min(WL-bound, this) without removing any
    feasible plan (same feasible set, same Φ(b) for every b, same optimum). Rows dropped by
    the exact reduction (§5.4) satisfy WL·rowsum ≤ q, so they never give a bound below WL.
    Returns the bound per column of the parts (inf where no row limits the column)."""
    G = sp.vstack(G_parts, format="csr")
    q = np.concatenate(q_parts)
    if G.nnz and G.data.min() < 0:
        raise ValueError("beamlet_bounds needs nonnegative dose rows")
    pos = q > 0                                  # q ≤ 0 rows would only tighten further; skip them
    R = sp.diags(1.0 / q[pos]) @ G[pos]
    colmax = np.asarray(R.max(axis=0).todense()).ravel()
    return np.where(colmax > 0, 1.0 / np.where(colmax > 0, colmax, 1.0), np.inf)


def _close(blocks: list[tuple[str, int, int]], parts: list) -> list[tuple[str, int, int]]:
    return [(n, s, s + p.shape[0]) for (n, s, _), p in zip(blocks, parts)]
