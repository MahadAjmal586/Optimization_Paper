"""M4 — calibration on real data (spec §10 M4, §3.5, §5.2). STOP AND REPORT afterwards.

For each patient: measure WL, L_max, L (and L_2 for 2xx), build and cache the
exactly-reduced instance (M2 on real data), and check the all-beams subproblem
of the reduced, scaled compact model is feasible with the persistent subproblem LP.
Patients are processed one at a time; each result row is merged into
calibration.csv. The interactive menu (experiments/menu.py) calls calibrate_one.
Usage:  python experiments/run_calibration.py --patients 101
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import platform
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.calibrate import calibrate_patient  # noqa: E402
from src.compact import build_compact  # noqa: E402
from src.config import load_config, resolve, setup_logging  # noqa: E402
from src.instance import get_instance, load_raw_dose  # noqa: E402
from src.lp_backend import check_backend, solver_version  # noqa: E402
from src.subproblem import FEASIBLE, Subproblem  # noqa: E402
from src.trots_loader import open_patient  # noqa: E402


RESULTS = "experiments/results/calibration.csv"


def provenance(cfg: dict) -> dict:
    return {"solver": solver_version(cfg), "python": platform.python_version(),
            "numpy": np.__version__, "platform": platform.platform(), "seed": cfg["solver"]["seed"]}


def merge_csv(path: Path, rec: dict, key: tuple[str, ...]) -> None:
    """Insert or replace the row of `rec` (matched on `key`) in a CSV, keeping every other row."""
    rows = []
    if path.exists():
        with open(path, newline="") as fh:
            rows = [r for r in csv.DictReader(fh) if tuple(str(r.get(k)) for k in key) != tuple(str(rec[k]) for k in key)]
    rows.append({k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in rec.items()})
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in key, k))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def calibrate_one(pid: int, cfg: dict, log) -> dict:
    """M4 for ONE patient: WL, L_max, L (L_2), cached reduced instance, reduced all-beams check.
    The row is merged into calibration.csv (other patients are kept)."""
    t0 = time.perf_counter()
    rec: dict = {"pid": pid, "status": "ok"}
    try:
        tp = open_patient(pid, cfg)
        raw = load_raw_dose(tp, cfg)
        rec.update(calibrate_patient(raw, cfg))
        inst = get_instance(tp, cfg, rec["L"], rec["WL"], rec.get("L_2"), raw=raw)
        rec["reduction"] = inst.reduction_log
        rec["rows_full"] = sum(v["full"] for v in inst.reduction_log.values())
        rec["rows_kept"] = sum(v["kept"] for v in inst.reduction_log.values())
        del raw
        gc.collect()
        cp = build_compact(inst, cfg)
        sub = Subproblem(cp, cfg)
        r = sub.solve(np.ones(cp.N))
        rec.update(reduced_all_beams_status=r.status, reduced_all_beams_phi=r.phi,
                   reduced_all_beams_time=r.time,
                   reduced_all_beams_kappa=sub.kappa_exact() if r.status == FEASIBLE else None)
        sub.dispose()
        if r.status != FEASIBLE:
            rec["status"] = "reduced all-beams subproblem not feasible"
        elif abs(r.phi - rec["fmo_all_beams_obj"]) > cfg["validation"]["equivalence_rel"] * max(1.0, abs(r.phi)):
            rec["status"] = "reduced model optimum differs from full-data optimum"
    except Exception as e:  # recorded per patient, never hidden
        rec["status"] = f"FAILED: {type(e).__name__}: {e}"
        log.error("patient %d failed:\n%s", pid, traceback.format_exc())
    rec["t_total"] = time.perf_counter() - t0
    rec.update(provenance(cfg))
    log.info("patient %d: %s", pid, {k: rec.get(k) for k in
             ("status", "WL", "L_max", "L", "L_max_2", "L_2", "ref_min_over_PD[PTV]", "rows_kept", "t_total")})
    merge_csv(resolve(RESULTS), rec, ("pid",))
    gc.collect()
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--patients", type=int, nargs="+", required=True,
                    help="patient ids, run one after another (e.g. --patients 101)")
    args = ap.parse_args()
    cfg = load_config()
    check_backend(cfg)
    log = setup_logging(cfg, "m4_calibration")
    log.info("provenance: %s", provenance(cfg))
    for pid in args.patients:
        calibrate_one(pid, cfg, log)
    log.info("results in %s", resolve(RESULTS))


if __name__ == "__main__":
    main()
