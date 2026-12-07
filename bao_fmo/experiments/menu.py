"""Interactive runner: pick ONE patient and ONE task at a time (M1 inspect, M4 calibrate,
FMO solve for a chosen beam set). Every job prints its start time and duration, and
results are merged into experiments/results/*.csv (other patients' rows are kept).

Interactive:      python experiments/menu.py
Non-interactive:  python experiments/menu.py --patient 101 --task calibrate
                  python experiments/menu.py --patient 101 --task solve --beams all
                  python experiments/menu.py --patient 101 --task solve --beams equi5
                  python experiments/menu.py --patient 101 --task solve --beams 1,6,11,16,21
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import gc
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_calibration import RESULTS, calibrate_one, merge_csv, provenance  # noqa: E402
from src.compact import build_compact  # noqa: E402
from src.config import load_config, resolve, setup_logging  # noqa: E402
from src.instance import get_instance, load_raw_dose  # noqa: E402
from src.lp_backend import BackendUnavailable, check_backend, solver_version  # noqa: E402
from src.metrics import equispaced_beams, plan_metrics  # noqa: E402
from src.subproblem import FEASIBLE, Subproblem  # noqa: E402
from src.trots_loader import open_patient, patient_path  # noqa: E402

FMO_RESULTS = "experiments/results/fmo_runs.csv"
HERE = Path(__file__).resolve().parent


# ---------------------------------------------------------------- helpers
def all_patients(cfg: dict) -> list[int]:
    return sorted(cfg["data"]["patients_single_target"] + cfg["data"]["patients_two_target"])


def read_csv(rel: str) -> list[dict]:
    p = resolve(rel)
    if not p.exists():
        return []
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def calibration_row(pid: int) -> dict | None:
    rows = [r for r in read_csv(RESULTS) if r["pid"] == str(pid)]
    return rows[-1] if rows else None


def fnum(x, fmt=".3f", empty="-") -> str:
    try:
        return format(float(x), fmt)
    except (TypeError, ValueError):
        return empty


def minutes(sec: float) -> str:
    return f"{sec:.0f} s" if sec < 90 else f"{sec / 60:.1f} min"


def ask(prompt: str, default: str | None = None) -> str:
    s = input(f"{prompt}{f' [{default}]' if default is not None else ''}: ").strip()
    return s if s else (default or "")


class Timer:
    """Prints start time and duration of a job."""

    def __init__(self, what: str):
        self.what = what

    def __enter__(self):
        self.t0 = time.perf_counter()
        print(f"\n>>> {self.what} — started {dt.datetime.now():%H:%M:%S}")
        return self

    def __exit__(self, *exc):
        print(f">>> {self.what} — finished in {minutes(time.perf_counter() - self.t0)}\n")
        return False


# ---------------------------------------------------------------- tasks
def task_inspect(pid: int, cfg: dict) -> None:
    """M1 report for one patient (runs inspect_m1.py, output also in logs/)."""
    with Timer(f"M1 inspection of patient {pid}"):
        subprocess.run([sys.executable, str(HERE / "inspect_m1.py"), "--patient", str(pid)], check=False)


def task_calibrate(pid: int, cfg: dict) -> dict:
    """M4 calibration (WL, L_max, L, L_2) for one patient."""
    log = setup_logging(cfg, f"m4_calibration_{pid}")
    check_backend(cfg)
    with Timer(f"M4 calibration of patient {pid} with {solver_version(cfg)}"):
        rec = calibrate_one(pid, cfg, log)
    print_calibration(rec)
    return rec


def print_calibration(r: dict) -> None:
    print(f"  patient {r['pid']}: status = {r.get('status')}")
    if str(r.get("status")) != "ok":
        return
    print(f"    WL       = {fnum(r.get('WL'), 'g')}        (upper bound on each beamlet intensity)")
    print(f"    L_max    = {fnum(r.get('L_max'), '.4f')}     (best achievable PTV min dose / PD, all beams)")
    print(f"    L        = {fnum(r.get('L'))}      (= floor(0.97 * L_max), used by the model)")
    if r.get("L_2") not in (None, ""):
        print(f"    L_max_2  = {fnum(r.get('L_max_2'), '.4f')},  L_2 = {fnum(r.get('L_2'))}   (PTV Vesicles)")
    print(f"    TROTS reference plan: PTV min / PD = {fnum(r.get('ref_min_over_PD[PTV]'), '.4f')}")
    print(f"    rows kept after exact reduction: {r.get('rows_kept')} of {r.get('rows_full')}")
    print(f"    all-beams objective (mean OAR dose) = {fnum(r.get('fmo_all_beams_obj'), '.4f')}")
    if str(r.get("flag_L_max_below")) == "True":
        print("    !! FLAG: L_max below the configured threshold — discuss with supervisor")


def parse_beams(spec: str, N: int, angles: np.ndarray) -> np.ndarray:
    """'all' | 'equiK' | comma-separated beam numbers 1..N."""
    spec = spec.strip().lower()
    if spec == "all":
        return np.ones(N)
    if spec.startswith("equi"):
        return equispaced_beams(N, int(spec[4:]))
    idx = [int(t) - 1 for t in spec.replace(" ", "").split(",") if t]
    if not idx or min(idx) < 0 or max(idx) >= N:
        raise ValueError(f"beam numbers must be between 1 and {N}")
    b = np.zeros(N)
    b[idx] = 1.0
    return b


def task_solve(pid: int, cfg: dict, beams: str, L: float | None = None, WL: float | None = None) -> dict:
    """M4: FMO subproblem (3.4.1) for a fixed beam set on the reduced instance, then
    dose metrics on the FULL matrices, next to the TROTS reference plan."""
    check_backend(cfg)
    cal = calibration_row(pid)
    if cal is None or cal.get("status") != "ok":
        raise RuntimeError(f"patient {pid} has no successful calibration yet — run 'calibrate' first")
    L = float(cal["L"]) if L is None else L
    WL = float(cal["WL"]) if WL is None else WL
    L_2 = float(cal["L_2"]) if cal.get("L_2") not in (None, "") else None
    setup_logging(cfg, f"m4_solve_{pid}")
    rec: dict = {"pid": pid, "solver": solver_version(cfg), "L": L, "WL": WL, "L_2": L_2}
    with Timer(f"FMO solve, patient {pid}, beams '{beams}'"):
        t0 = time.perf_counter()
        tp = open_patient(pid, cfg)
        b = parse_beams(beams, tp.mapping.N, tp.mapping.gantry)
        sel = np.flatnonzero(b)
        rec.update(beams=" ".join(str(i + 1) for i in sel), n_beams=int(sel.size),
                   angles=" ".join(f"{a:g}" for a in tp.mapping.gantry[sel]))
        print(f"  beams {rec['beams']}  (gantry angles {rec['angles']})")
        raw = load_raw_dose(tp, cfg)
        inst = get_instance(tp, cfg, L, WL, L_2, raw=raw)
        cp = build_compact(inst, cfg)
        sub = Subproblem(cp, cfg)
        r = sub.solve(b)
        sub.dispose()
        rec.update(status=r.status, phi=r.phi, solve_time=r.time)
        if r.status == FEASIBLE:
            w = cp.physical_w(r.x)
            rec.update(plan_metrics(raw, w, cfg))
            rec["max_w_over_WL"] = float(w.max() / WL)
        ref = raw.solutions.get("solutionX")
        if ref is not None:
            rec.update(plan_metrics(raw, ref, cfg, prefix="ref_"))
        rec["t_total"] = time.perf_counter() - t0
        del raw
        gc.collect()
    merge_csv(resolve(FMO_RESULTS), {**rec, **provenance(cfg)}, ("pid", "beams", "L", "WL", "solver"))
    print_solve(rec)
    return rec


def print_solve(r: dict) -> None:
    print(f"  status: {r['status']}   (LP solve {fnum(r.get('solve_time'), '.2f')} s)")
    if r["status"] != FEASIBLE:
        print("  -> no plan with these beams meets the PTV floor L*PD and every OAR limit.")
        return
    print(f"  objective Φ (weighted mean OAR dose) = {fnum(r['phi'], '.4f')}")
    print(f"  {'':<16}{'this plan':>12}{'TROTS ref':>12}")
    keys = [k for k in r if k.endswith(("_min_Gy", "_max_Gy", "_mean_Gy", "_V95_pct", "_HI", "_voxels_over"))
            and not k.startswith("ref_")]
    for k in keys:
        print(f"  {k:<28}{fnum(r.get(k), '.3f'):>12}{fnum(r.get('ref_' + k), '.3f'):>12}")
    print(f"  voxels over any limit: {r.get('voxels_over_limits')}  (TROTS ref: {r.get('ref_voxels_over_limits')})")
    print("  (TROTS reference uses all 23 beams and a different objective; compare with care)")


# ---------------------------------------------------------------- interactive menu
def show_patients(cfg: dict) -> None:
    cal = {r["pid"]: r for r in read_csv(RESULTS)}
    two = set(cfg["data"]["patients_two_target"])
    print(f"\n  {'id':<5}{'targets':<10}{'file':>8}  {'calibrated?':<16}{'L':>7}{'WL':>9}{'took':>9}")
    for pid in all_patients(cfg):
        size = patient_path(pid, cfg).stat().st_size / 2**20
        r = cal.get(str(pid))
        state = "-" if r is None else ("yes" if r["status"] == "ok" else "FAILED")
        print(f"  {pid:<5}{'2 (PTV+SV)' if pid in two else '1 (PTV)':<10}{size:>6.0f}MB  {state:<16}"
              f"{fnum(r and r.get('L')):>7}{fnum(r and r.get('WL'), 'g'):>9}"
              f"{(minutes(float(r['t_total'])) if r and r.get('t_total') else '-'):>9}")


def choose_patient(cfg: dict, current: int | None) -> int | None:
    show_patients(cfg)
    s = ask("\nPatient id (e.g. 101)", str(current) if current else None)
    if not s:
        return current
    pid = int(s)
    if pid not in all_patients(cfg):
        print(f"  {pid} is not a Prostate_VMAT patient.")
        return current
    return pid


def settings(cfg: dict) -> None:
    while True:
        print("\n  Settings (this session only; defaults live in config/default.yaml)")
        print(f"   1) OAR weights PF        : {cfg['model']['pf_source']}")
        print(f"   2) extra max structures  : {cfg['data']['extra_max_structures']}")
        print("   0) back")
        c = ask("  choice", "0")
        if c == "1":
            new = ask("  PF source (uniform / trots)", cfg["model"]["pf_source"])
            if new in ("uniform", "trots"):
                cfg["model"]["pf_source"] = new
        elif c == "2":
            cfg["data"]["extra_max_structures"] = not cfg["data"]["extra_max_structures"]
        else:
            return


def interactive(cfg: dict) -> None:
    pid = None
    while True:
        cal = calibration_row(pid) if pid else None
        print("\n" + "=" * 64)
        print(f" BAO–FMO runner   solver: {cfg['solver']['backend']}   patient: {pid or '(none chosen)'}")
        if pid:
            sz = patient_path(pid, cfg).stat().st_size / 2**20
            last = f", last calibration took {minutes(float(cal['t_total']))}" if cal and cal.get("t_total") else ""
            print(f" file {sz:.0f} MB{last}")
        print("=" * 64)
        print("  1) choose patient (shows the list of all 30)")
        print("  2) inspect patient data            (M1, ~1 min)")
        print("  3) calibrate WL and L              (M4, several LPs on the full data)")
        print("  4) solve the dose problem for a set of beams (needs 3)")
        print("  5) show calibration results")
        print("  6) settings")
        print("  0) quit")
        c = ask("choice")
        try:
            if c == "1":
                pid = choose_patient(cfg, pid)
            elif c in ("2", "3", "4") and pid is None:
                print("  choose a patient first (option 1)")
            elif c == "2":
                task_inspect(pid, cfg)
            elif c == "3":
                if cal and cal.get("status") == "ok" and ask("  already calibrated — run again? (y/n)", "n") != "y":
                    print_calibration(cal)
                    continue
                task_calibrate(pid, cfg)
            elif c == "4":
                if not (cal and cal.get("status") == "ok"):
                    print(f"  patient {pid} is not calibrated yet: option 4 needs the WL and L from option 3.")
                    if ask("  calibrate it now? (y/n)", "n") != "y":
                        continue
                    if task_calibrate(pid, cfg).get("status") != "ok":
                        continue
                print("  beams: 'all', 'equi5' (5 evenly spaced; any number), or numbers like 1,6,11,16,21")
                beams = ask("  beams", "equi5")
                L = ask("  L (blank = calibrated value)", "")
                WL = ask("  WL (blank = calibrated value)", "")
                task_solve(pid, cfg, beams, float(L) if L else None, float(WL) if WL else None)
            elif c == "5":
                show_patients(cfg)
                if pid and cal:
                    print()
                    print_calibration(cal)
            elif c == "6":
                settings(cfg)
            elif c == "0":
                return
        except KeyboardInterrupt:
            print("\n  interrupted — back to the menu")
        except BackendUnavailable as e:
            print(f"  solver problem: {e}")
        except Exception as e:
            traceback.print_exc()
            print(f"  ERROR: {type(e).__name__}: {e}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patient", type=int)
    ap.add_argument("--task", choices=["inspect", "calibrate", "solve", "list"])
    ap.add_argument("--beams", default="equi5")
    ap.add_argument("--L", type=float)
    ap.add_argument("--WL", type=float)
    args = ap.parse_args()
    cfg = load_config()
    if args.task is None:
        try:
            interactive(cfg)
        except (EOFError, KeyboardInterrupt):
            print()
        return
    if args.task == "list":
        show_patients(cfg)
        return
    if args.patient is None:
        ap.error("--patient is required for this task")
    {"inspect": lambda: task_inspect(args.patient, cfg),
     "calibrate": lambda: task_calibrate(args.patient, cfg),
     "solve": lambda: task_solve(args.patient, cfg, args.beams, args.L, args.WL)}[args.task]()


if __name__ == "__main__":
    main()
