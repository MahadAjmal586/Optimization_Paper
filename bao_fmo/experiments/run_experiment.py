"""M5–M9 — one experiment run on real data: (patient, variant, n) → one CSV row (spec §7.3).

Variants: V0 = monolithic MILP (3.3.1); V1–V4, V6 = Benders (Algorithm 1, spec §7.1).
The instance is the cached, exactly-reduced one built in M4 (L, WL, L_2 from
calibration.csv). The final plan is evaluated on the FULL matrices (non-negotiable 1.4),
next to the TROTS reference plan solutionX (all 23 beams, different objective; trap 15).

Usage:  python experiments/run_experiment.py --patient 107 --variant V1 --n 5 [--time-limit 3600] [--repeat 1]
Output: experiments/results/runs.csv (append-only, one row per run),
        experiments/results/history/<run_id>.csv (per-iteration LB/UB for Benders),
        logs/run_<run_id>.log
"""

from __future__ import annotations

import argparse
import copy
import csv
import datetime as dt
import gc
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.benders import VARIANTS, make_benders  # noqa: E402
from src.clinical import clinical_check  # noqa: E402
from src.compact import build_compact  # noqa: E402
from src.config import load_config, resolve, setup_logging  # noqa: E402
from src.instance import get_instance, load_raw_dose  # noqa: E402
from src.lp_backend import check_backend  # noqa: E402
from src.metrics import plan_metrics  # noqa: E402
from src.monolithic import solve_monolithic  # noqa: E402
from src.polish import polish  # noqa: E402
from src.instance import objective_vector  # noqa: E402
from src.report import append_csv, calibration_row, model_L, provenance  # noqa: E402
from src.trots_loader import open_patient  # noqa: E402

RUNS = "experiments/results/runs.csv"
HISTORY_DIR = "experiments/results/history"
PLAN_DIR = "experiments/results/plans"
ALL_VARIANTS = ["V0", *VARIANTS]


def instance_record(inst, cp) -> dict:
    """Spec §7.3 instance columns."""
    red = inst.reduction_log
    return {"N": inst.N, "n_beamlets": inst.n_w, "L": inst.L, "U": inst.U, "WL": inst.WL, "L_2": inst.L_2,
            "rows_full": sum(v["full"] for v in red.values()), "rows_kept": sum(v["kept"] for v in red.values()),
            "rows_A": cp.A.shape[0], "rows_G": cp.G.shape[0], "sampled": inst.sampled}


def deep_merge(base: dict, over: dict) -> dict:
    """Recursive dict update (V7c config overrides)."""
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_merge(base[k], v)
        else:
            base[k] = v
    return base


def variant_config(cfg: dict, variant: str) -> dict:
    """The config a variant runs with: V7c deep-merges config `v7c` (G-1 + G-2 objective),
    V8 deep-merges config `v8` (per-beamlet bounds)."""
    if variant in VARIANTS and VARIANTS[variant].get("clinical_objective"):
        return deep_merge(copy.deepcopy(cfg), cfg["v7c"])
    if variant in VARIANTS and VARIANTS[variant].get("overlay"):
        return deep_merge(copy.deepcopy(cfg), cfg[VARIANTS[variant]["overlay"]].get("overlay", {}))
    return cfg


def run_one(pid: int, variant: str, n: int, cfg: dict, time_limit: float, repeat: int, log,
            runs_csv: str = RUNS) -> dict:
    """Solve one (patient, variant, n) and return the §7.3 record (also appended to runs.csv)."""
    cfg = variant_config(cfg, variant)
    card = "eq" if cfg["model"]["exact_cardinality"] else "le"
    run_id = f"{pid}_{variant}_n{n}{card}_r{repeat}_{dt.datetime.now():%Y%m%d%H%M%S}"
    rec: dict = {"run_id": run_id, "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
                 "dataset": "Prostate_VMAT", "pid": pid, "variant": variant, "n": n, "repeat": repeat,
                 "time_limit": time_limit, "objective_mode": cfg["model"]["objective"],
                 "pf_source": cfg["model"]["pf_source"],
                 "high_dose": bool((cfg["model"].get("high_dose") or {}).get("enabled")),
                 "cardinality": "eq" if cfg["model"]["exact_cardinality"] else "le"}
    t0 = time.perf_counter()
    try:
        cal = calibration_row(pid)
        if cal is None or cal.get("status") != "ok":
            raise RuntimeError(f"patient {pid} is not calibrated (run experiments/run_calibration.py first)")
        rec["L_max"] = float(cal["L_max"])
        L, rec["L_source"] = model_L(cal, cfg)
        L_2, rec["L_2_source"] = model_L(cal, cfg, "_2")
        rec["L_calibrated"] = float(cal["L"])
        tp = open_patient(pid, cfg)
        inst = get_instance(tp, cfg, L, float(cal["WL"]), L_2)
        cp = build_compact(inst, cfg)
        rec.update(instance_record(inst, cp))
        rec["t_load"] = time.perf_counter() - t0
        x = b = None
        if variant == "V0":
            r = solve_monolithic(cp, cfg, n, time_limit)
            rec.update(status=r.status, UB=r.obj, LB=r.bound, gap=r.gap, iterations=r.rounds,
                       active_rows=r.active_rows, t_total=r.time)
            x, b = r.x, r.b
        else:
            bd = make_benders(cp, cfg, n, variant)
            r = bd.run(time_limit=time_limit)
            rec.update(status=r.status, UB=r.UB, LB=r.LB, gap=r.gap, iterations=r.iterations,
                       n_evaluated=r.n_evaluated, n_cuts=len(bd.master.cuts))
            rec.update({f"t_{k}": v for k, v in r.times.items()})
            rec.update({f"cnt_{k}": v for k, v in r.counts.items()})
            sup = np.asarray(r.feas_support, float)
            rec.update(feas_support_mean=float(sup.mean()) if sup.size else None,
                       feas_support_median=float(np.median(sup)) if sup.size else None)
            hist_dir = resolve(HISTORY_DIR)
            hist_dir.mkdir(parents=True, exist_ok=True)
            if r.history:
                with open(hist_dir / f"{run_id}.csv", "w", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=sorted({k for h in r.history for k in h}))
                    w.writeheader()
                    w.writerows(r.history)
            x, b = r.x, r.b
            if variant in cfg["polish"]["variants"] and x is not None:     # G-3, after the timed run
                subs = [bd.sub] + list(getattr(bd, "workers", []))
                active = {k: np.logical_or.reduce([s_.active[k] for s_ in subs]) for k in ("A", "G")}
                pol_raw = load_raw_dose(tp, cfg)
                pr = polish(cp, pol_raw, b, x, r.UB, cfg, active)
                del pol_raw
                rec.update(pol_status=pr["status"], pol_time=pr["time"], pol_rounds=pr["rounds"],
                           pol_phi=pr.get("phi"), pol_secondary=pr.get("secondary"))
                x_pol = pr["x"] if pr["ok"] else None
            else:
                x_pol = None
        if b is not None:
            sel = np.flatnonzero(b > 0.5)
            rec["beams"] = " ".join(str(i + 1) for i in sel)
            rec["angles"] = " ".join(f"{a:g}" for a in inst.angles[sel])
        del cp, inst
        gc.collect()
        if x is not None:                          # §6.7 dosimetry on the FULL matrices
            raw = load_raw_dose(tp, cfg)
            w = x[: raw.n_w] * (float(cal["WL"]) if cfg["scaling"]["enabled"] else 1.0)
            rec.update(plan_metrics(raw, w, cfg))
            rec.update(clinical_check(raw, w, cfg))
            plan_dir = resolve(PLAN_DIR)
            plan_dir.mkdir(parents=True, exist_ok=True)
            np.save(plan_dir / f"{run_id}.npy", w)          # fluence for the DVH figure (§7.4 fig. 6)
            uni = {k: 1.0 for k in raw.oars}
            rec["phi_thesis_full"] = float(objective_vector(raw.oars, uni) @ w)   # thesis Φ (uniform PF)
            if variant != "V0" and x_pol is not None:                          # G-3 polished plan
                wp = x_pol[: raw.n_w] * (float(cal["WL"]) if cfg["scaling"]["enabled"] else 1.0)
                rec.update(plan_metrics(raw, wp, cfg, prefix="pol_"))
                rec.update(clinical_check(raw, wp, cfg, prefix="pol_"))
                rec["pol_phi_thesis_full"] = float(objective_vector(raw.oars, uni) @ wp)
                np.save(plan_dir / f"{run_id}_polished.npy", wp)
            ref = raw.solutions.get("solutionX")
            if ref is not None:
                rec.update(plan_metrics(raw, ref, cfg, prefix="ref_"))
                rec.update(clinical_check(raw, ref, cfg, prefix="ref_"))
            del raw
            gc.collect()
    except Exception as e:  # recorded per run, never hidden (non-negotiable 1.5)
        rec["status"] = f"FAILED: {type(e).__name__}: {e}"
        log.error("run %s failed:\n%s", run_id, traceback.format_exc())
    rec["t_wall"] = time.perf_counter() - t0
    rec.update(provenance(cfg))
    append_csv(resolve(runs_csv), rec)
    log.info("run %s: %s", run_id, json.dumps({k: rec.get(k) for k in
             ("status", "UB", "LB", "gap", "iterations", "beams", "t_wall")}, default=str))
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patient", type=int, required=True)
    ap.add_argument("--variant", choices=ALL_VARIANTS, nargs="+", required=True)
    ap.add_argument("--n", type=int, nargs="+", required=True)
    ap.add_argument("--time-limit", type=float, default=None, help="seconds (default: benders.time_limit)")
    ap.add_argument("--repeat", type=int, default=1, help="number of repeated runs per configuration")
    ap.add_argument("--runs-csv", default=RUNS, help="output CSV (e.g. a separate file for test batches)")
    args = ap.parse_args()
    cfg = load_config()
    check_backend(cfg)
    log = setup_logging(cfg, f"run_{args.patient}")
    tl = cfg["benders"]["time_limit"] if args.time_limit is None else args.time_limit
    for n in args.n:
        for v in args.variant:
            for rep in range(1, args.repeat + 1):
                run_one(args.patient, v, n, cfg, tl, rep, log, args.runs_csv)


if __name__ == "__main__":
    main()
