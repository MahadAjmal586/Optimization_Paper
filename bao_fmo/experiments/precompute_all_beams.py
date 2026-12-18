"""C-1 (2026-12-12): solve the all-beams subproblem (3.4.1) at b̄ = 1 ONCE per patient,
outside the timed runs, and cache it (src/allbeams_cache.py). Every Benders run of that
patient then builds its bound cut from the cache instead of re-solving the LP inside its
1 h budget. Variants whose compact data differ (V7c: custom objective) get their own cache.

Usage:  python experiments/precompute_all_beams.py --patient 301 [--variants V1 V7c]
Output: data/processed/allbeams_<key>.npz, one line per distinct instance in
        experiments/results/allbeams_precompute.csv
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.run_experiment import variant_config  # noqa: E402
from src.allbeams_cache import all_beams, cache_path  # noqa: E402
from src.compact import build_compact  # noqa: E402
from src.config import load_config, resolve, setup_logging  # noqa: E402
from src.instance import get_instance  # noqa: E402
from src.lp_backend import check_backend  # noqa: E402
from src.report import append_csv, calibration_row, model_L  # noqa: E402
from src.subproblem import Subproblem  # noqa: E402
from src.trots_loader import open_patient  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patient", type=int, required=True)
    ap.add_argument("--variants", nargs="+", default=["V1", "V7c"],
                    help="one variant per distinct instance (V1–V7 share one; V7c differs)")
    args = ap.parse_args()
    base = load_config()
    check_backend(base)
    log = setup_logging(base, f"precompute_{args.patient}")
    cal = calibration_row(args.patient)
    if cal is None or cal.get("status") != "ok":
        raise SystemExit(f"patient {args.patient} is not calibrated")
    done = set()
    for v in args.variants:
        cfg = variant_config(base, v)
        L, _ = model_L(cal, cfg)
        L_2, _ = model_L(cal, cfg, "_2")
        inst = get_instance(open_patient(args.patient, cfg), cfg, L, float(cal["WL"]), L_2)
        cp = build_compact(inst, cfg)
        path = cache_path(cp, cfg)
        if path in done:
            log.info("%s: same instance as an earlier variant (%s)", v, path.name)
            continue
        done.add(path)
        existed = path.exists()
        sub = Subproblem(cp, cfg)                 # no run deadline: the LP runs to completion
        t = time.perf_counter()
        r = all_beams(sub, cp, cfg)
        rec = {"timestamp": dt.datetime.now().isoformat(timespec="seconds"), "pid": args.patient,
               "variant": v, "cache": path.name, "already_cached": existed, "status": r.status,
               "phi": r.phi, "solver_status": r.solver_status, "t_solve": time.perf_counter() - t,
               "lp_info": str(r.raw.get("info"))}
        append_csv(resolve("experiments/results/allbeams_precompute.csv"), rec)
        log.info("patient %d %s: %s", args.patient, v, rec)
        if r.status != "FEASIBLE":
            raise SystemExit(f"all-beams subproblem {r.status} for {v}: no bound cut possible")


if __name__ == "__main__":
    main()
