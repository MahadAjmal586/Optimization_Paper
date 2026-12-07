"""Clinical plan screening — the dosimetric acceptability check of a final plan (spec §6.7).

A plan from the optimiser satisfies the model's hard constraints by construction
((3.3.1): L·PD ≤ D_j ≤ U·PD on the target, D_j ≤ DL_k on every OAR voxel). This module
checks it against criteria clinicians use, which the linear model does not contain:

  * hard TROTS max-dose limits, re-checked on the FULL, unreduced matrices;
  * target near-minimum / near-maximum dose (ICRU Report 83: D98, D2) and V95;
  * dose-volume limits of the rectum and bladder (QUANTEC) and femoral heads (RTOG 0415).

All thresholds live in config `clinical`. The result is a screening against published
criteria, NOT a clinical approval: a radiation oncologist and a medical physicist must
review any plan before it could be called clinically acceptable.
"""

from __future__ import annotations

import numpy as np

from .instance import RawDose


def vx_pct(d: np.ndarray, dose: float) -> float:
    """V_x: percentage of the structure's voxels receiving at least `dose` Gy."""
    return 100.0 * float(np.mean(d >= dose))


def dx_gy(d: np.ndarray, pct: float) -> float:
    """D_x: the minimum dose received by the hottest `pct` % of the voxels."""
    return float(np.percentile(d, 100.0 - pct))


def clinical_check(raw: RawDose, w: np.ndarray, cfg: dict, prefix: str = "") -> dict:
    """Evaluate fluence w (physical units) against config `clinical` and the TROTS hard limits.

    Returns one flat dict: every measured value, a pass flag per criterion, the number of
    failed criteria (`clin_n_fail`), their names (`clin_failed`), and `clin_pass`."""
    cc = cfg["clinical"]
    tol = cfg["validation"]["plan_viol_rel"]
    out: dict = {}
    failed: list[str] = []

    def crit(name: str, value: float, ok: bool) -> None:
        out[f"clin_{name}"] = value
        out[f"clin_{name}_ok"] = bool(ok)
        if not ok:
            failed.append(name)

    tc = cc["target"]
    for t, (A, pd_t) in raw.targets.items():
        d = A @ w
        crit(f"{t}_D98_Gy", dx_gy(d, 98.0), dx_gy(d, 98.0) >= tc["D98_min_frac"] * pd_t * (1 - tol))
        crit(f"{t}_D2_Gy", dx_gy(d, 2.0), dx_gy(d, 2.0) <= tc["D2_max_frac"] * pd_t * (1 + tol))
        v95 = vx_pct(d, 0.95 * pd_t * (1 - tol))       # tol: voxels sitting exactly on a 0.95·PD floor
        crit(f"{t}_V95_pct", v95, v95 >= tc["V95_min_pct"])
    for k, (A, lim) in {**raw.oars, **raw.extra_max}.items():
        dmax = float((A @ w).max())
        crit(f"{k}_Dmax_Gy", dmax, dmax <= lim * (1 + tol))
    for k, limits in cc["oar_vx"].items():
        if k not in raw.oars:
            continue
        d = raw.oars[k][0] @ w
        for dose, max_pct in limits.items():
            v = vx_pct(d, float(dose))
            crit(f"{k}_V{int(float(dose))}_pct", v, v <= float(max_pct))
    out["clin_n_fail"] = len(failed)
    out["clin_failed"] = "; ".join(failed)
    out["clin_pass"] = not failed
    return {prefix + k: v for k, v in out.items()}
