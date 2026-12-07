"""Tiny synthetic BAO-FMO instance (spec §5.8): 6 beams × 5 beamlets, 40 voxels.

Beams 0–2 deliver a lot of dose to OAR "O1", beams 3–5 little, so small beam
sets are infeasible (target floor) and some 3-beam sets are infeasible because
of the O1 limit — exercising every cut family. OAR "O2" is far from all beams,
so its rows are provably redundant (exact reduction removes them, §5.4).
"""

from __future__ import annotations

import numpy as np

from src.instance import RawDose

N, PER_BEAM, N_T, N_O1, N_O2 = 6, 5, 15, 15, 10
L_SYN, WL_SYN = 0.9, 1.0


def synthetic_raw(seed: int = 7, dose_scale: float = 1.0) -> RawDose:
    """Random nonnegative dose matrices with a fixed seed; `dose_scale` multiplies all
    dose coefficients (used to mimic badly scaled TROTS units)."""
    rng = np.random.default_rng(seed)
    n_w = N * PER_BEAM
    boc = np.repeat(np.arange(N), PER_BEAM)
    T = rng.uniform(0.2, 1.0, (N_T, n_w)) * 0.2
    near = np.where(boc < 3, 0.06, 0.004)
    O1 = rng.uniform(0.0, 1.0, (N_O1, n_w)) * near
    O2 = rng.uniform(0.0, 1.0, (N_O2, n_w)) * 0.001
    s = dose_scale
    return RawDose(
        pid=0, N=N, beam_of_col=boc, cols_of_beam=[np.flatnonzero(boc == i) for i in range(N)],
        angles=np.linspace(0, 360, N, endpoint=False),
        targets={"PTV": (T * s, 1.0)}, ptv_max=1.07,
        oars={"O1": (O1 * s, 0.15), "O2": (O2 * s, 0.5)}, extra_max={},
        trots_weights={}, solutions={"solutionX": np.ones(n_w)})
