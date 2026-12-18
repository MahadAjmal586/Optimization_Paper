"""Run Lin et al. (2016) on one TROTS patient, with the thesis campaign's budget.

Every plan is scored three ways: Lin's objective (2a), the thesis objective Phi at the same
beams, and the same dosimetric/clinical screen on the full matrices.

  python experiments/run_lin.py                     full grid, skipping finished runs
  python experiments/run_lin.py --compare           only (re)build COMPARISON.md
"""
from __future__ import annotations

import argparse
import datetime as dt
import gc
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.lin_algos import run                                    # noqa: E402
from src.lin_data import from_arrays                             # noqa: E402
from src.lin_models import Active, Res, Subproblem               # noqa: E402
from thesis_src.clinical import clinical_check                   # noqa: E402
from thesis_src.compact import build_compact                     # noqa: E402
from thesis_src.config import load_config, setup_logging         # noqa: E402
from thesis_src.instance import get_instance, load_raw_dose      # noqa: E402
from thesis_src.metrics import plan_metrics                      # noqa: E402
from thesis_src.report import append_csv, calibration_row, model_L, provenance  # noqa: E402
from thesis_src.subproblem import Subproblem as ThesisSub        # noqa: E402
from thesis_src.trots_loader import open_patient                 # noqa: E402

RESULTS = ROOT / "experiments" / "results"
THESIS_RUNS = ROOT.parent / "bao_fmo" / "experiments" / "results" / "runs.csv"


def lin_data(raw, cl, tcfg):
    """Lin's model on the thesis instance: with match_thesis, same target band, hard max-dose
    limits, beamlet cap WL and Σb = n; Lin's objective and algorithms are unchanged.
    Two-target patients (2xx): the second target gets the thesis band as hard rows."""
    tnames = list(raw.targets)
    A, pd_t = raw.targets[tnames[0]]
    p, hard, WL, t2 = dict(cl["model"]), None, None, None
    if cl["experiment"]["match_thesis"]:
        cal = calibration_row(cl["experiment"]["pid"])
        if len(tnames) > 1:
            L_2, _ = model_L(cal, tcfg, "_2")
            A2, pd2 = raw.targets[tnames[1]]
            U_2 = tcfg["model"]["U_2"] if tcfg["model"]["U_2"] is not None else raw.ptv_max / pd2
            t2 = (A2, L_2 * pd2, U_2 * pd2)
        L, _ = model_L(cal, tcfg)
        U = raw.ptv_max / pd_t
        p.update(Lv=L, Uv=U, theta_u=min(p["theta_u"], U), theta_l=max(p["theta_l"], L),
                 exact_cardinality=bool(tcfg["model"]["exact_cardinality"]))
        hard, WL = list(raw.oars.values()) + list(raw.extra_max.values()), float(cal["WL"])
    if len(tnames) > 1 and t2 is None:
        raise ValueError("two-target patient needs match_thesis (second-target band)")
    return from_arrays(A, [B for B, _ in raw.oars.values()], pd_t, raw.beam_of_col, raw.N, p, hard, WL, t2)


def thesis_sub(tp, tcfg, pid):
    cal = calibration_row(pid)
    L, _ = model_L(cal, tcfg)
    inst = get_instance(tp, tcfg, L, float(cal["WL"]), model_L(cal, tcfg, "_2")[0])
    return ThesisSub(build_compact(inst, tcfg), tcfg), inst


def score_thesis(sub, b):
    r = sub.solve(b)
    return (r.phi if r.status == "FEASIBLE" else float("inf")), r.status


def one(variant, n, d, raw, tp, cl, tcfg, res, tl, out_csv, log):
    pid = cl["experiment"]["pid"]
    rid = f"{pid}_{variant}_n{n}_{dt.datetime.now():%Y%m%d%H%M%S}"
    rec = {"run_id": rid, "timestamp": dt.datetime.now().isoformat(timespec="seconds"), "pid": pid,
           "variant": variant, "n": n, "time_limit": tl, "threads": res.threads, "n_beamlets": d.nw,
           "rows_T": d.T.shape[0], "rows_O": d.O.shape[0], "rows_H": d.H.shape[0], "nnz": d.T.nnz + d.O.nnz + d.H.nnz,
           "Lv": d.p["Lv"], "Uv": d.p["Uv"], "theta_l": d.p["theta_l"], "theta_u": d.p["theta_u"]}
    t0 = time.perf_counter()
    try:
        o = run(variant, d, n, cl, res, tl)
        rec.update(status=o.status, lin_UB=o.UB, lin_LB=o.LB, W_LP=o.W_LP, iterations=o.iterations,
                   opt_cuts=o.opt_cuts, feas_cuts=o.feas_cuts, info=json.dumps(o.info, default=float))
        rec["t_solve"] = time.perf_counter() - t0
        if np.isfinite(o.UB) and np.isfinite(o.LB):
            rec["gap_thesis_def"] = (o.UB - o.LB) / max(1.0, abs(o.UB))
            rec["gap_lin_def_pct"] = 100.0 * (o.UB - o.LB) / max(abs(o.LB), 1e-12)
        if o.psi is not None:
            sel = np.flatnonzero(o.psi > 0.5)
            rec.update(beams=" ".join(str(i + 1) for i in sel), angles=" ".join(f"{a:g}" for a in raw.angles[sel]),
                       n_used=int(sel.size))
            w = d.physical(o.x)
            (RESULTS / "plans").mkdir(parents=True, exist_ok=True)
            np.save(RESULTS / "plans" / f"{rid}.npy", w)
            rec.update(plan_metrics(raw, w, tcfg))
            rec.update(clinical_check(raw, w, tcfg))
            sub, _ = thesis_sub(tp, tcfg, pid)
            rec["thesis_phi_at_beams"], rec["thesis_status_at_beams"] = score_thesis(sub, np.round(o.psi))
            sub.dispose()
    except Exception as e:
        rec["status"] = f"FAILED: {type(e).__name__}: {e}"
        log.error("run %s failed:\n%s", rid, traceback.format_exc())
    rec["t_wall"] = time.perf_counter() - t0
    rec["mem_limit_hits"] = res.mem_hits
    res.mem_hits = 0
    rec.update(provenance(tcfg))
    append_csv(out_csv, rec)
    log.info("run %s: %s", rid, json.dumps({k: rec.get(k) for k in ("status", "lin_UB", "lin_LB", "thesis_phi_at_beams", "clin_pass", "beams", "t_wall")}, default=str))
    gc.collect()


def compare(cl, tcfg, res, log):
    runs = pd.read_csv(RESULTS / "runs.csv")
    runs = runs[~runs.status.astype(str).str.startswith("FAILED")]
    for c in ("thesis_phi_at_beams", "thesis_status_at_beams", "clin_pass", "voxels_over_limits", "beams"):
        if c not in runs:                        # no run found a plan, so these were never written (patient 301)
            runs[c] = float("nan")
    th = pd.read_csv(THESIS_RUNS)
    th = th[(th.pid == cl["experiment"]["pid"]) & (th.cardinality == "eq")]
    tp = open_patient(cl["experiment"]["pid"], tcfg)
    raw = load_raw_dose(tp, tcfg)
    d = lin_data(raw, cl, tcfg)
    sub = Subproblem(d, Active(d, cl["rowgen"]), res)
    cache = {}

    def lin_at(beams):
        if not isinstance(beams, str):
            return float("nan")
        if beams not in cache:
            psi = np.zeros(d.N)
            psi[[int(s) - 1 for s in beams.split()]] = 1
            r = sub.solve(psi, time.perf_counter() + 1800)
            cache[beams] = r.h if r.feasible else float("inf")
        return cache[beams]

    rows = []
    for r in runs.itertuples():
        rows.append(dict(n=r.n, method=r.variant, source="Lin", status=r.status, thesis_objective=r.thesis_phi_at_beams,
                         thesis_status=r.thesis_status_at_beams, lin_objective=r.lin_UB, clin_pass=r.clin_pass,
                         over_limits=r.voxels_over_limits, time_s=r.t_wall, beams=r.beams))
    for r in th.itertuples():
        rows.append(dict(n=r.n, method=r.variant, source="Thesis", status=r.status, thesis_objective=r.UB, thesis_status="",
                         lin_objective=lin_at(r.beams), clin_pass=r.clin_pass, over_limits=r.voxels_over_limits,
                         time_s=r.t_wall, beams=r.beams))
    df = pd.DataFrame(rows).sort_values(["n", "source", "method"])
    df.to_csv(RESULTS / "comparison.csv", index=False)
    lines = [f"# Lin et al. (2016) vs thesis methods, patient {cl['experiment']['pid']}", "",
             "Same patient, machine, threads and 1-hour budget. Lower objective is better.", "",
             "`thesis_objective` is Φ at the chosen beams under the thesis's hard limits; `inf` means those beams "
             "are infeasible for the thesis model. `lin_objective` is Lin's (2a) at the chosen beams.", ""]
    cols = ["n", "source", "method", "status", "thesis_objective", "lin_objective", "clin_pass", "over_limits", "time_s", "beams"]
    lines += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df[cols].itertuples(index=False):
        lines.append("| " + " | ".join(f"{v:.5g}" if isinstance(v, float) else str(v) for v in r) + " |")
    (RESULTS / "COMPARISON.md").write_text("\n".join(lines) + "\n")
    log.info("comparison written: %s", RESULTS / "COMPARISON.md")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--n", type=int, nargs="+")
    ap.add_argument("--variants", nargs="+")
    ap.add_argument("--time-limit", type=float)
    ap.add_argument("--threads", type=int, help="testing only; the campaign uses the thesis thread count")
    ap.add_argument("--out", help="testing only; alternative CSV")
    ap.add_argument("--patient", type=int, help="patient id (default: config experiment.pid); results of "
                    "any patient other than 107 go to experiments/results/patient_<pid>/")
    a = ap.parse_args()
    cl = yaml.safe_load(open(ROOT / "config" / "lin.yaml"))
    if a.patient is not None:
        cl["experiment"]["pid"] = a.patient
    global RESULTS
    if int(cl["experiment"]["pid"]) != 107:          # 107 keeps its original location
        RESULTS = ROOT / "experiments" / "results" / f"patient_{cl['experiment']['pid']}"
        RESULTS.mkdir(parents=True, exist_ok=True)
    tcfg = load_config()
    res = Res(cl["experiment"], a.threads)
    log = setup_logging(tcfg, "run_lin")
    if a.compare:
        compare(cl, tcfg, res, log)
        return
    ex = cl["experiment"]
    tl = a.time_limit or ex["time_limit"]
    out = Path(a.out) if a.out else RESULTS / "runs.csv"
    done = set()
    if out.exists():
        p = pd.read_csv(out)
        done = {(int(r.n), r.variant) for r in p.itertuples() if not str(r.status).startswith("FAILED")}
    tp = open_patient(ex["pid"], tcfg)
    raw = load_raw_dose(tp, tcfg)
    d = lin_data(raw, cl, tcfg)
    log.info("Lin data: %d beamlets, %d PTV rows, %d OAR rows, %d hard rows, %d nonzeros, %d threads, band [%g, %g]", d.nw, d.T.shape[0], d.O.shape[0], d.H.shape[0], d.T.nnz + d.O.nnz + d.H.nnz, res.threads, d.p["Lv"], d.p["Uv"])
    for n in a.n or ex["n_values"]:
        for v in a.variants or ex["variants"]:
            if (n, v) in done:
                log.info("skip %s n=%d (done)", v, n)
                continue
            one(v, n, d, raw, tp, cl, tcfg, res, tl, out, log)


if __name__ == "__main__":
    main()
