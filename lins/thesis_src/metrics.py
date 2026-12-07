"""Dosimetric evaluation on the FULL, un-reduced matrices — spec §6.2 / §6.5.

Every number here is computed from the full RawDose matrices, never from the
reduced or sampled instance, so a plan is judged on every voxel.
"""

from __future__ import annotations

import numpy as np

from .instance import RawDose, objective_vector, priority_weights


def equispaced_beams(N: int, n: int) -> np.ndarray:
    """b with n beams spread evenly over the N candidates (M4 test set, §5.7 warm start)."""
    b = np.zeros(N)
    b[np.unique(np.floor(np.arange(n) * N / n).astype(int))] = 1.0
    return b


def plan_metrics(raw: RawDose, w: np.ndarray, cfg: dict, prefix: str = "") -> dict:
    """§6.2 dose metrics of fluence w (physical units) on the full matrices:
    target min/max/mean, V95, homogeneity index (D2 − D98)/D50; OAR mean/max and the
    number of voxels over their limit; extra max-dose structures; objective cᵀw (3.3.1)."""
    tol = cfg["validation"]["plan_viol_rel"]
    out: dict = {}
    for t, (A, pd_t) in raw.targets.items():
        d = A @ w
        d2, d50, d98 = np.percentile(d, [98, 50, 2])          # D2 = dose to the hottest 2 %
        out.update({f"{t}_min_Gy": d.min(), f"{t}_max_Gy": d.max(), f"{t}_mean_Gy": d.mean(),
                    f"{t}_V95_pct": 100.0 * np.mean(d >= 0.95 * pd_t * (1 - tol)),
                    f"{t}_HI": (d2 - d98) / d50 if d50 > 0 else np.nan})
    n_viol = 0
    for k, (A, lim) in {**raw.oars, **raw.extra_max}.items():
        d = A @ w
        v = int(np.count_nonzero(d > lim * (1 + tol)))
        n_viol += v
        if k in raw.oars:
            out[f"{k}_mean_Gy"] = d.mean()
        out.update({f"{k}_max_Gy": d.max(), f"{k}_limit_Gy": lim, f"{k}_voxels_over": v})
    out["voxels_over_limits"] = n_viol
    out["objective_full"] = float(objective_vector(raw.oars, priority_weights(raw, cfg)) @ w)
    return {prefix + k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in out.items()}
