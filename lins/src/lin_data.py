"""Data of Lin et al. (2016) model (2): relative doses, beamlets scaled by M_ab.

x_ab = w_ab / M_ab, so the linking constraint (2h) becomes x_ab <= psi_a. M_ab is the
largest intensity that keeps every PTV voxel under U_v (the refinement the paper defers
to Lim et al. 2007): M_ab = min over v in T with d_vb > 0 of U_v / d_vb.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp


@dataclass
class LinData:
    T: sp.csr_matrix          # PTV rows, relative dose, scaled columns
    O: sp.csr_matrix          # OAR rows that can exceed phi (reduction 3 of Section 3)
    oar_w: np.ndarray         # 1/|S_i| for each row of O (|S_i| = full organ size)
    beam_of_col: np.ndarray   # kept column -> beam
    N: int
    M: np.ndarray             # physical M_ab of each kept column
    kept: np.ndarray          # kept column -> original column (reduction 1 of Section 3)
    n_full: int
    p: dict
    H: sp.csr_matrix | None = None    # hard max-dose rows shared with the thesis model
    hq: np.ndarray | None = None      # their right-hand sides, relative to the prescription

    def __post_init__(self):
        if self.H is None:
            self.H, self.hq = sp.csr_matrix((0, self.T.shape[1])), np.zeros(0)
        self.Tc = self.T.tocsc()
        self.Oc = self.O.tocsc()
        self.Hc = self.H.tocsc()
        self.Tt, self.Ot, self.Ht = self.Tc.T, self.Oc.T, self.Hc.T    # CSR views, no extra copy

    @property
    def nw(self) -> int:
        return self.T.shape[1]

    def physical(self, x: np.ndarray) -> np.ndarray:
        """Physical fluence over the original columns."""
        w = np.zeros(self.n_full)
        w[self.kept] = x * self.M
        return w


def from_arrays(T_abs, oars, pd, beam_of_col, N, p, hard=None, WL=None, target2=None) -> LinData:
    """T_abs: PTV dose matrix; oars: list of OAR dose matrices; pd: prescription (Gy).
    hard: optional list of (dose matrix, max dose in Gy), imposed as hard rows D <= limit.
    WL: optional physical cap on every beamlet, so M_ab = min(U_v / max d, WL).
    target2: optional second target (dose matrix, lower Gy, upper Gy) of the two-target
      patients (2xx), imposed as hard rows lower <= D <= upper, exactly as in the thesis model
      (its own band [L_2 PD_2, U_2 PD_2]); Lin's objective still uses the primary PTV only.
      Its lower rows are stored as -D <= -lower in H."""
    T = np.asarray(T_abs, float) / pd
    reach = T.max(axis=0)
    with np.errstate(divide="ignore"):
        Mall = np.where(reach > 0, p["Uv"] / np.where(reach > 0, reach, 1.0), np.inf)
        if target2 is not None:
            A2 = np.asarray(target2[0], float)
            r2 = A2.max(axis=0)
            Mall = np.minimum(Mall, np.where(r2 > 0, target2[2] / np.where(r2 > 0, r2, 1.0), np.inf))
            reach = np.maximum(reach, r2)
    kept = np.flatnonzero(reach > 0)                         # Section 3, first reduction (any target)
    M = Mall[kept]
    if WL is not None:
        M = np.minimum(M, WL)
    if not np.all(np.isfinite(M)):
        raise ValueError("a kept beamlet has no finite cap (give WL)")
    Ts = sp.csr_matrix(T[:, kept] * M)
    blocks, weights = [], []
    for A in oars:
        B = np.asarray(A, float)[:, kept] / pd * M
        keep = B.sum(axis=1) > p["phi"]                      # Section 3, third reduction
        blocks.append(sp.csr_matrix(B[keep]))
        weights.append(np.full(int(keep.sum()), 1.0 / A.shape[0]))
    H, hq = None, None
    hard = list(hard or [])
    if target2 is not None:
        hard.append((target2[0], target2[2]))                # second-target upper band
    if hard:
        hb, hr = [], []
        for A, limit in hard:
            B = np.asarray(A, float)[:, kept] / pd * M
            keep = B.sum(axis=1) > limit / pd                # cannot exceed the limit otherwise (x <= 1)
            hb.append(sp.csr_matrix(B[keep]))
            hr.append(np.full(int(keep.sum()), limit / pd))
        if target2 is not None:                              # second-target lower band: -D <= -lower
            B = np.asarray(target2[0], float)[:, kept] / pd * M
            hb.append(sp.csr_matrix(-B))
            hr.append(np.full(B.shape[0], -target2[1] / pd))
        H, hq = sp.vstack(hb, format="csr"), np.concatenate(hr)
    return LinData(Ts, sp.vstack(blocks, format="csr"), np.concatenate(weights),
                   np.asarray(beam_of_col)[kept], N, M, kept, T.shape[1], p, H, hq)
