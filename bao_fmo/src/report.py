"""Result records and provenance capture — spec §8 (append-only CSV, one row per run)."""

from __future__ import annotations

import csv
import json
import os
import platform
from pathlib import Path

import numpy as np
import scipy

from .config import resolve
from .lp_backend import solver_version

CALIBRATION = "experiments/results/calibration.csv"


def provenance(cfg: dict) -> dict:
    """Spec §8: software versions, machine and solver seed of a run."""
    try:
        mem = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (ValueError, OSError, AttributeError):
        mem = None
    return {"solver": solver_version(cfg), "python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy.__version__, "platform": platform.platform(), "cpu": platform.processor(),
            "cores": os.cpu_count(), "ram_GiB": mem, "seed": cfg["solver"]["seed"]}


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def calibration_row(pid: int) -> dict | None:
    """The stored M4 calibration (WL, L_max, L, L_2) of one patient, or None."""
    rows = [r for r in read_csv(resolve(CALIBRATION)) if r["pid"] == str(pid)]
    return rows[-1] if rows else None


def model_L(cal: dict, cfg: dict, key: str = "") -> tuple[float | None, str]:
    """The target floor used in experiments for target `key` ("" = PTV, "_2" = second target).

    Calibration gives L = floor(0.97·L_max). With config model.L_clinical_min set, the floor
    is raised to that value whenever the all-beams optimum allows it (L_max ≥ the value),
    so every plan meets the ICRU-83 near-minimum D98 ≥ 95 % PD by construction. Returns
    (L, source) with source "calibrated" or "clinical_min"; (None, "") if no such target."""
    if cal.get("L" + key) in (None, ""):
        return None, ""
    L, L_max = float(cal["L" + key]), float(cal["L_max" + key])
    lc = cfg["model"]["L_clinical_min"]
    if lc is not None and L < lc <= L_max:
        return float(lc), "clinical_min"
    return L, "calibrated"


def _cell(v):
    if isinstance(v, dict):
        return json.dumps(v)
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    return v


def append_csv(path: Path, rec: dict) -> None:
    """Append one row; the header is widened (file rewritten) when the row brings new columns."""
    rows = read_csv(path)
    rows.append({k: _cell(v) for k, v in rec.items()})
    keys = list(dict.fromkeys(k for r in rows for k in r))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
