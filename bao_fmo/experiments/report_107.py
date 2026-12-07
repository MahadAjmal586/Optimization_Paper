"""Full computational report for one patient: every recorded reading, recalculation and thesis check.

    python -m experiments.report_107 [--pid 107] [--no-raw] [--no-tests]

Reads experiments/results/runs.csv, history/ and plans/, and writes experiments/results/report_<pid>/:
PATIENT_<pid>_REPORT.md, figures/, all_readings.csv (every column of every run), iterations.csv.
Dose figures and the structure table need the raw patient file (skipped with --no-raw).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import plotting                                      # noqa: E402
from src.config import load_config                            # noqa: E402
from src.instance import load_raw_dose                        # noqa: E402
from src.trots_loader import open_patient                     # noqa: E402

RES = ROOT / "experiments" / "results"
ORDER = ["V0", "V1", "V2", "V3", "V4", "V5", "V6"]
NAMES = {"V0": "Monolithic MILP (3.3.1)", "V1": "Classical Benders", "V2": "Benders + IIS/MIS feasibility cuts",
         "V3": "Benders + Magnanti-Wong cuts", "V4": "Full hybrid (thesis method)",
         "V5": "V4 in one search tree (lazy constraints)", "V6": "V4 with the Papadakos core-point variant"}
OARS = ["Rectum", "Bladder", "Anus", "Hip (L)", "Hip (R)"]


def f(v, d=2):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    if isinstance(v, (float, np.floating)):
        return "∞" if np.isinf(v) else f"{v:.{d}f}"
    return str(v)


def md(rows, cols):
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def cnt(r, *names):
    return int(sum(0 if pd.isna(r.get(k)) else r[k] for k in names))


def run_tests():
    p = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"], cwd=ROOT,
                       capture_output=True, text=True, timeout=1500)
    return p.returncode, p.stdout.strip().splitlines()[-1] if p.stdout.strip() else p.stderr[-300:]


def best_table(eq):
    rows = []
    for n, g in eq.groupby("n"):
        g2 = g[np.isfinite(g.UB)]
        if g2.empty:
            rows.append([n, "none", "–", "–", "–"])
            continue
        best = g2.UB.min()
        w = g2[np.isclose(g2.UB, best, rtol=1e-6)]
        rows.append([n, f(best), f(100 * w.gap.iloc[0], 1) + " %", ", ".join(sorted(w.variant)), w.angles.iloc[0]])
    return rows


def build(a):
    cfg = load_config()
    all_runs = pd.read_csv(RES / "runs.csv")
    df = all_runs[all_runs.pid == a.pid].copy()
    # FAILED rows (e.g. lost licence connection) are retried later; keep only real results
    df = df[~df.status.astype(str).str.startswith("FAILED")]
    eq = df[df.cardinality == "eq"].copy()
    eq = eq.assign(o=eq.variant.map(ORDER.index)).sort_values(["n", "o"]).drop(columns="o")
    le = df[df.cardinality == "le"]
    grid = sorted(eq.n.unique())
    out = RES / f"report_{a.pid}"
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "all_readings.csv", index=False)

    # recalculations
    eq["gap_recomputed"] = (eq.UB - eq.LB) / np.maximum(1.0, np.abs(eq.UB))
    finite = eq[np.isfinite(eq.UB)]
    gap_err = float((finite.gap_recomputed - finite.gap).abs().max())
    sum_means = sum(finite[f"{k}_mean_Gy"] for k in OARS)
    phi_err = float((sum_means - finite.UB).abs().max())
    phi_full_err = float((finite.objective_full - finite.UB).abs().max())

    # iteration history
    hist = []
    for r in eq.itertuples():
        p = RES / "history" / f"{r.run_id}.csv"
        if p.exists():
            h = pd.read_csv(p)
            h.insert(0, "n", r.n)
            h.insert(0, "variant", r.variant)
            hist.append(h)
    hist = pd.concat(hist, ignore_index=True) if hist else pd.DataFrame()
    hist.to_csv(out / "iterations.csv", index=False)

    figs = {}
    pf = eq.copy()
    pf.to_csv(out / "_tmp.csv", index=False)
    pf = plotting.load_runs(out / "_tmp.csv")
    (out / "_tmp.csv").unlink()
    for n in grid:
        figs[f"conv{n}"] = plotting.fig_convergence(pf, RES / "history", fig_dir, a.pid, n)
    figs["cuts"] = plotting.fig_feasibility_cuts(pf, RES / "history", fig_dir)
    figs["profile"] = plotting.fig_performance_profile(pf, fig_dir)
    figs["polar"] = plotting.fig_beam_polar(pf, fig_dir)
    figs["time"] = plotting.fig_time_breakdown(pf, fig_dir)

    raw = None
    if not a.no_raw:
        raw = load_raw_dose(open_patient(a.pid, cfg), cfg)
        for n in grid:
            g = finite[finite.n == n]
            if g.empty:
                continue
            r = g.loc[g.UB.idxmin()]
            p = RES / "plans" / f"{r.run_id}.npy"
            if p.exists():
                figs[f"dvh{n}"] = plotting.fig_dvh(raw, np.load(p), fig_dir,
                                                   f"Patient {a.pid}, {r.variant}, n = {n}", f"dvh_{a.pid}_n{n}")
    tests = run_tests() if not a.no_tests else None
    r0 = eq.iloc[0]
    cal = pd.read_csv(RES / "calibration.csv")
    cal = cal[cal.pid == a.pid].iloc[-1]

    T = [f"# Patient {a.pid}: full BAO-FMO computational report", ""]
    T += [f"Generated from `runs.csv`: {len(eq)} runs with exact cardinality Σb = n, plus {len(le)} earlier runs with Σb ≤ n. "
          f"Solver {r0.solver}, {int(r0.cores)} cores, {r0.ram_GiB:.0f} GiB RAM, solver seed {int(r0['seed'])}. "
          "Every column of every run is in `all_readings.csv`, and every Benders iteration is in `iterations.csv`.", ""]

    n_runs = len(grid) * 7
    optimal = int((eq.status == "optimal").sum())
    missing = [(n, v) for n in grid for v in ORDER if eq[(eq.n == n) & (eq.variant == v)].empty]
    v0 = eq[eq.variant == "V0"]
    T += ["## 1. Summary", "",
          f"- **Runs completed:** {len(eq)} of {n_runs} planned. "
          + ("Missing: " + ", ".join(f"{v} at n={n}" for n, v in missing) + " (the process was killed repeatedly at n=9, most likely out of memory, though the kill reason could not be read from the system log)." if missing else "None missing."),
          f"- **Proven optimal:** {optimal} of {len(eq)}. Every run stopped at the 3600 s time limit, so every objective below is the best plan found, not a proven optimum.",
          f"- **Feasible plans:** {int(np.isfinite(eq.UB).sum())} of {len(eq)} runs returned one. V0 returned none in {int((~np.isfinite(v0.UB)).sum())} of {len(v0)} runs.",
          f"- **Clinical screen:** {int((finite.clin_pass == True).sum())} of {len(finite)} returned plans pass every published criterion tested (§10). This is a screen, not a clinical approval.",
          "- **Hard limits on full matrices:** " + f"{int(finite.voxels_over_limits.sum())} voxels over a limit across all returned plans.",
          f"- **Lower bound:** in every Benders run it stayed at {eq[eq.variant != 'V0'].LB.min():.4f}, the value with all 23 beams open. The cuts never raised it.", ""]
    T += ["Best plan per number of beams:", "",
          md(best_table(eq), ["n", "best Φ", "gap", "variant(s)", "angles (°)"]), ""]

    T += ["## 2. Patient and instance", "", md([
        ["Dataset", r0.dataset], ["Patient", a.pid], ["Candidate beams N", int(r0.N)], ["Beamlets", int(r0.n_beamlets)],
        ["Prescription PD", f"{cal.PD:g} Gy"], ["L used (hard floor, × PD)", f"{r0.L:g} (source: {r0.L_source})"],
        ["L calibrated", f"{cal.L:g}"], ["L_max (largest achievable floor)", f"{cal.L_max:.5f}"],
        ["U (ceiling, × PD)", f"{r0.U:g} (= {r0.U * cal.PD:g} Gy, from TROTS)"],
        ["WL (beamlet cap)", f"{r0.WL:g}"], ["max w* of all-beams solution", f"{cal.w_star_max:.2f}"],
        ["WL / max w*", f"{r0.WL / cal.w_star_max:.3f} (rule: 1.5 × w*, rounded up to 2 significant digits)"],
        ["Rows in full model", int(r0.rows_full)], ["Rows after exact reduction", int(r0.rows_kept)],
        ["PTV lower-bound rows (A)", int(r0.rows_A)], ["Upper-bound rows (G)", int(r0.rows_G)],
        ["Voxel sampling used", "no" if not r0.sampled else "yes"],
        ["Φ with all 23 beams, calibration floor", f"{cal.fmo_all_beams_obj:.4f}"],
        ["Time limit per run", f"{r0.time_limit:g} s"], ["Threads", "12 of 16 (solver.cpu_fraction 0.8)"],
    ], ["Item", "Value"]), ""]
    if raw is not None:
        rows = [[k, A.shape[0], "PD " + f(pd_, 2), "–", "–"] for k, (A, pd_) in raw.targets.items()]
        rows += [[k, A.shape[0], f(l, 2) + " Gy", "OAR, in objective", f"{raw.trots_weights.get(k, float('nan')):.3g}"] for k, (A, l) in raw.oars.items()]
        rows += [[k, A.shape[0], f(l, 2) + " Gy", "hard limit only", "–"] for k, (A, l) in raw.extra_max.items()]
        T += ["Structures (full matrices):", "", md(rows, ["Structure", "Voxels", "Limit", "Role", "TROTS weight (not used, PF = 1)"]), ""]
        use = {i: 0 for i in range(raw.N)}
        for bs in finite.beams:
            for b in str(bs).split():
                use[int(b) - 1] += 1
        T += ["Beams, beamlet counts, and how many of the returned plans selected each beam:", "",
              md([[i + 1, f(float(raw.angles[i]), 1), raw.cols_of_beam[i].size, use[i]] for i in range(raw.N)],
                 ["Beam", "Angle (°)", "Beamlets", "Plans using it"]), ""]

    T += ["## 3. Model that was solved", "",
          "The thesis model (3.3.1), with the single change that cardinality is exact (Σb = n):", "", "```",
          "min  Σ_k (PF_k / M_k) Σ_{j∈V_k} d^k_j · w        PF_k = 1 for all five OARs",
          "s.t. L·PD ≤ d^T_j · w ≤ U·PD                     every PTV voxel",
          "     d^k_j · w ≤ DL_k                            every voxel of each OAR, PTV shell and patient",
          "     0 ≤ w_ip ≤ WL · b_i,   Σ b_i = n,   b ∈ {0,1}", "```", "",
          "Since PF_k = 1, the objective Φ is the **sum of the five OAR mean doses in Gy**. It is an optimisation score: lower is better, and it has no direct clinical meaning.", "",
          "Other changes from the original specification are listed in `README.md`.", ""]

    T += ["## 4. How the numbers are calculated", "",
          "**Objective Φ.** Worked example with the best n = 9 plan:", ""]
    g9 = finite[finite.n == max(grid)]
    if not g9.empty:
        r = g9.loc[g9.UB.idxmin()]
        T += [md([[k, f(r[f"{k}_mean_Gy"], 4)] for k in OARS] + [["**Sum**", f"**{sum(r[f'{k}_mean_Gy'] for k in OARS):.4f}**"], ["Φ reported (UB)", f"{r.UB:.4f}"]],
                 ["OAR", "Mean dose (Gy)"]), "",
              f"**Gap.** gap = (UB − LB) / max(1, |UB|) = ({r.UB:.4f} − {r.LB:.4f}) / {r.UB:.4f} = **{100 * r.gap:.2f} %**.", ""]
    T += ["**Recalculation checks across all runs that returned a plan:**", "",
          md([["Largest |gap reported − gap recomputed|", f"{gap_err:.2e}"],
              ["Largest |Φ − sum of the 5 mean doses on full matrices|", f"{phi_err:.2e}"],
              ["Largest |Φ − objective re-evaluated on full matrices|", f"{phi_full_err:.2e}"]], ["Check", "Result"]), ""]

    T += ["## 5. Algorithm results by number of beams", "",
          "Variants: " + "; ".join(f"**{k}** {v}" for k, v in NAMES.items()) + ".", "",
          "LB and UB are the lower and upper bounds. Blank UB (∞) means no feasible plan was found in the time limit.", ""]
    for n in grid:
        g = eq[eq.n == n]
        rows = [[r.variant, r.status, f(r.UB, 4), f(r.LB, 4), f(100 * r.gap, 2) if np.isfinite(r.UB) else "–", int(r.iterations),
                 cnt(r, "cnt_opt_classical", "cnt_opt_mw"), cnt(r, "cnt_feas_classical"), cnt(r, "cnt_feas_iis"), cnt(r, "cnt_no_good_repeat"), f(r.t_wall, 0), r.beams if isinstance(r.beams, str) else "–"]
                for _, r in g.iterrows()]
        T += [f"### n = {n}", "", md(rows, ["Var", "Status", "UB (Φ)", "LB", "Gap %", "Iter", "Opt cuts", "Farkas cuts", "IIS cuts", "No-good", "Wall s", "Beams"]), ""]
        if f"conv{n}" in figs and figs[f"conv{n}"] is not None:
            T += [f"![Convergence n={n}](figures/{figs[f'conv{n}'].name})", ""]

    rows = [[r.variant, r.n, f(r.t_wall, 0), f(r.t_sub, 0), f(r.t_master, 2), f(r.t_iis, 0), f(r.t_mw, 0), f(r.t_verify, 0)] for _, r in eq.iterrows()]
    T += ["## 6. Where the time went", "", md(rows, ["Var", "n", "Wall s", "Subproblem s", "Master s", "IIS s", "MW / Papadakos s", "Verification s"]), ""]
    if figs.get("time"):
        T += [f"![Time breakdown](figures/{figs['time'].name})", ""]
    t5 = eq[eq.t_wall > 1.1 * eq.time_limit]
    T += [f"Runs more than 10 % over the 3600 s limit: {', '.join(f'{r.variant} n={r.n} ({r.t_wall:.0f} s)' for r in t5.itertuples()) or 'none'}. "
          "The limit is checked between solver calls, so a long-running call can overrun it.", ""]

    fc = eq[eq.feas_support_mean.notna()]
    rows = [[r.variant, r.n, cnt(r, "cnt_feas_classical"), cnt(r, "cnt_feas_iis"), cnt(r, "cnt_iis_incomplete"), f(r.feas_support_mean, 1), f(r.feas_support_median, 1)] for _, r in fc.iterrows()]
    iis_tot, iis_inc = int(eq.cnt_feas_iis.sum()), int(eq.cnt_iis_incomplete.sum())
    T += ["## 7. Feasibility cuts and the IIS/MIS strengthening", "",
          "Support is how many of the 23 beams appear in a cut. A focused cut has few.", "",
          md(rows, ["Var", "n", "Farkas cuts", "IIS cuts", "IIS incomplete", "Mean support", "Median support"]), "",
          f"**{iis_inc} of {iis_tot} IIS computations hit the {cfg['benders']['iis_time_limit']:g} s limit.** The cut was then built from the reduced but non-minimal system and verified against the full system, so it is valid, but the row set is not a true minimal subsystem. This 60 s value is an implementation choice that no source specifies. Conclusions about IIS cuts here hold only under that limit.", "",
          "Variants without IIS or feasibility cuts at n = 7 and 9: all beam sets tried were feasible, so V2 ran as V1 and V4 as V3, apart from solver path differences. Ties at those n say nothing about IIS.", ""]
    if figs.get("cuts"):
        T += [f"![Feasibility cuts](figures/{figs['cuts'].name})", ""]

    def pair(a_v, b_v, label):
        rows = []
        for n in grid:
            x, y = eq[(eq.n == n) & (eq.variant == a_v)], eq[(eq.n == n) & (eq.variant == b_v)]
            if x.empty or y.empty:
                continue
            ux, uy = float(x.UB.iloc[0]), float(y.UB.iloc[0])
            if not np.isfinite(ux) and not np.isfinite(uy):
                res = "neither found a plan"
            elif not np.isfinite(uy):
                res = f"{a_v} better ({b_v} found none)"
            elif not np.isfinite(ux):
                res = f"{b_v} better ({a_v} found none)"
            elif abs(ux - uy) < 1e-6 * max(1, abs(ux)):
                res = "tie"
            else:
                res = f"{a_v if ux < uy else b_v} better by {abs(ux - uy):.2f}"
            rows.append([n, f(ux), f(uy), res])
        return [f"**{label}**", "", md(rows, ["n", a_v, b_v, "Result"]), ""]
    T += ["## 8. Does each thesis component help? (best Φ after 1 h, patient " + str(a.pid) + " only)", ""]
    T += pair("V1", "V2", "Effect of IIS feasibility cuts (V1 vs V2)")
    T += pair("V1", "V3", "Effect of Magnanti-Wong cuts (V1 vs V3)")
    T += pair("V1", "V4", "Full hybrid vs classical Benders (V1 vs V4)")
    T += pair("V4", "V5", "Single-tree implementation (V4 vs V5)")
    T += pair("V4", "V6", "Papadakos variant (V4 vs V6)")
    T += pair("V0", "V4", "Hybrid vs monolithic MILP (V0 vs V4)")
    wins = {v: 0 for v in ORDER}
    for n in grid:
        g = finite[finite.n == n]
        if g.empty:
            continue
        for v in g[np.isclose(g.UB, g.UB.min(), rtol=1e-6)].variant:
            wins[v] += 1
    T += [f"Number of beam counts (out of {len(grid)}) at which each variant found the best plan, ties counted for each: " + ", ".join(f"{v} {c}" for v, c in wins.items()) + ".", ""]
    if figs.get("profile"):
        T += [f"![Performance profile](figures/{figs['profile'].name})", ""]

    T += ["## 9. Dose quality on the full, unreduced matrices", ""]
    cols = ["PTV_min_Gy", "PTV_max_Gy", "PTV_mean_Gy", "PTV_V95_pct", "PTV_HI"] + [f"{k}_{m}_Gy" for k in OARS for m in ("mean", "max")] + ["voxels_over_limits"]
    rows = [[r.variant, r.n, f(r.UB, 2)] + [f(r[c], 2 if c != "PTV_HI" else 4) for c in cols] for _, r in finite.iterrows()]
    ref = finite.iloc[0]
    rows.append(["TROTS ref", "23", f(ref.ref_objective_full, 2)] + [f(ref.get("ref_" + c), 2 if c != "PTV_HI" else 4) for c in cols])
    T += [md(rows, ["Var", "n", "Φ"] + [c.replace("_Gy", "").replace("_pct", " %") for c in cols]), "",
          "TROTS reference: 23 beams and a different objective, so it is a dose-quality reference and not a competing method.", "",
          f"**Target dose versus the reference.** Every returned plan has PTV D98 at the hard floor, L × PD = {r0.L * cal.PD:.1f} Gy, while the reference reaches {ref['ref_clin_PTV_D98_Gy']:.2f} Gy. The objective only rewards lowering OAR dose, so the optimiser pushes the target down to the lowest allowed dose. The organ-sparing gains relative to the reference are partly bought by this lower target dose, and part of them comes from the different objective, so they should not be read as a like-for-like improvement.", ""]
    for n in grid:
        if f"dvh{n}" in figs:
            T += [f"![DVH n={n}](figures/{figs[f'dvh{n}'].name})", ""]
    if figs.get("polar"):
        T += [f"![Beam angles](figures/{figs['polar'].name})", ""]

    T += ["## 10. Clinical screen, best plan per number of beams", ""]
    crit = [c[:-3] for c in eq.columns if c.startswith("clin_") and c.endswith("_ok")]
    best = [finite[finite.n == n].loc[finite[finite.n == n].UB.idxmin()] for n in grid if not finite[finite.n == n].empty]
    rows = [[c.replace("clin_", "")] + [f"{f(r[c], 2)} {'✓' if r[c + '_ok'] else '✗'}" for r in best]
            + [f"{f(ref.get('ref_' + c), 2)} {'✓' if ref.get('ref_' + c + '_ok') else '✗'}"] for c in crit]
    T += [md(rows, ["Criterion"] + [f"n={int(r.n)} ({r.variant})" for r in best] + ["TROTS ref"]), "",
          "Criteria: ICRU 83 for the target, QUANTEC for rectum and bladder, RTOG 0415 for the femoral heads, TROTS for maximum doses. Units are Gy or percent of volume. "
          "**A pass here is not clinical approval**: an oncologist and physicist must review any plan, and the model has no delivery (MLC) or robustness constraints.", ""]

    if not le.empty:
        rows = [[r.variant, r.n, r.status, f(r.UB, 2), f(r.LB, 2), f(100 * r.gap, 1) if np.isfinite(r.UB) else "–", r.beams if isinstance(r.beams, str) else "–"] for _, r in le.sort_values("variant").iterrows()]
        T += ["## 11. Earlier runs with Σb ≤ n (not part of the main comparison)", "", md(rows, ["Var", "n", "Status", "UB", "LB", "Gap %", "Beams"]), ""]

    tres = f"{tests[1]} (exit code {tests[0]})" if tests else "not re-run for this report"
    D, P, N, X = "Done", "Partly", "Not done", "Not supported"
    matrix = [
        ("Prop 4.1 equivalence of the reformulation", P, "Benders equals the monolithic MILP on synthetic instances (`test_equivalence`). Not shown on the patient, since no run finished."),
        ("Prop 4.2 optimality cuts valid", D, "Strict verification of every cut; no Σb = n run raised a violation. `test_cut_validity`."),
        ("Prop 4.3 Farkas feasibility cuts valid", D, "Three Farkas conditions checked numerically on the full system for every cut."),
        ("Prop 4.4 IIS-strengthened cuts valid", D, f"Verified on the full system before use. But {iis_inc}/{iis_tot} IIS runs were cut off at 60 s, so minimality was not reached on this patient."),
        ("Prop 4.5 cardinality cuts only conditionally valid", D, "`cuts.cardinality_cut` refuses inexact cardinality. `test_exact_cardinality`."),
        ("§4.8 counterexample", D, "`test_counterexample` (8 tests)."),
        ("Prop 4.6 no-good cuts valid", D, "Used as a safeguard; fired in some V4 and V5 runs."),
        ("Prop 4.7 Magnanti-Wong cuts valid", D, "Implemented with the optimality-face constraint and verified."),
        ("Algorithm 1 main loop", D, "`src/benders.py`, as V1-V4 and single-tree V5."),
        ("§4.13 compare four variants", P, "Done for V1-V4 plus V0, V5, V6, on one patient only."),
        ("§4.13 mathematical criteria", D, "Iterations, cuts, master and subproblem time, runtime, gap: §5, §6."),
        ("§4.13 clinical criteria", D, "Coverage, target deviation, mean and max OAR dose: §9, §10."),
        ("§4.12 cost of IIS and MW measured", D, "§6. IIS took most of the budget at n = 3 and 4; MW about 77 % at n = 7 and 9 (V4)."),
        ("Abstract: demonstrated on prostate cases", P, "One prostate patient so far."),
        ("Abstract: improves solution efficiency vs conventional MILP", P, "Benders variants returned plans where V0 returned none, but no method reached a proven optimum."),
        ("Abstract: accelerates convergence", X, "No run converged and the Benders lower bound never moved."),
        ("§4.13 question: does strengthening give a practical benefit over classical Benders?", X, "Mixed on this patient (§8): V4 better than V1 at n = 5, tied at n = 7, worse at n = 3, 4 and 9."),
        ("Abstract: ∞-norm / 1-norm objective", N, "`objective: inf_norm` exists in the code, but all runs use the weighted-mean objective."),
        ("Abstract: clinically meaningful plans", P, "All returned plans pass the published-criteria screen; no clinical review."),
        ("Abstract: stronger formulations tighten the relaxation", N, "The all-beams bound was never improved. No measurement supports it."),
        ("M1-M2 data inspection, instance builder", D, "`src/trots_loader.py`, `src/instance.py`."),
        ("M3 unit tests", D, f"Result at report time: {tres}."),
        ("M4 FMO calibration", P, "Patients 101, 102, 107, 203, 301, 304 calibrated; rest not."),
        ("M5 monolithic V0", P, "Run at all five n: no feasible plan in any of them within 1 h, so V0 gives only lower bounds."),
        ("M6-M7 Benders V1-V4, cut validation", D, "§5."),
        ("M8 lazy callback V5", D, "§5."),
        ("M9 full experiment, all patients", P, "Patient 107 only."),
        ("M10 results summary", D, "This report."),
        ("§2.1 5-8 prostate and 3-5 head-and-neck patients", N, "1 prostate, 0 head-and-neck."),
        ("Spec §7 repeats for timing variance", N, "1 repeat per run (config: repeats 1)."),
        ("§6.3 figures 1-7", D if raw is not None else P, "Tables, convergence, cuts, performance profile, DVH, polar plot. Means ± sd are not meaningful with one patient."),
        ("§8 thesis corrections (10 items)", N, "Still present in `paper/Thesis_hafsa_new.pdf` when last checked, 2026-11-07."),
    ]
    counts = {s: sum(m[1] == s for m in matrix) for s in (D, P, N, X)}
    T += ["## 12. What is fulfilled from the thesis and the project specification", "",
          f"**Score: {counts[D]} done, {counts[P]} partly, {counts[N]} not done, {counts[X]} contradicted, out of {len(matrix)} items.** This is a count of the checklist below, each item with equal weight, and not an academic grade.", "",
          md([[a_, s, e] for a_, s, e in matrix], ["Item", "Status", "Evidence"]), "",
          "**The main reading:** the theoretical validity results (Chapter 4) hold up under implementation. The performance claims in the abstract are at best partly supported by this patient's results, and the convergence claim is not supported at all.", ""]

    T += ["## 13. Limits of these results", "",
          "- One patient, one repeat per run, so differences between variants may reflect chance as much as method.",
          "- All timings come from one 15 GB machine shared with desktop applications. A crash on 2026-11-09 restarted V3 at n=9, and V0 at n=9 was killed several times before one attempt completed.",
          "- All objective values are upper bounds. The true optimum at each n lies between LB and UB.",
          "- The 60 s IIS limit and the 300 s Magnanti-Wong limit are implementation choices and affect V2, V4, V5, V6.",
          "- The model has no MLC, delivery or robustness constraints. The data adaptations are listed in `README.md`.", ""]
    T += ["## 14. Files", "", "- `all_readings.csv`: every column of every run.", "- `iterations.csv`: per-iteration LB, UB, cut type, support and times.",
          "- `figures/`: PNG and PDF of each figure.", "- `../runs.csv`, `../history/`, `../plans/`: the source data and fluence vectors.", ""]
    path = out / f"PATIENT_{a.pid}_REPORT.md"
    path.write_text("\n".join(T), encoding="utf-8")
    print(path, f"{len(T)} blocks, {len([x for x in figs.values() if x])} figures, tests: {tres}")
    print("score", counts, "gap_err", gap_err, "phi_err", phi_err, phi_full_err)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", type=int, default=107)
    ap.add_argument("--no-raw", action="store_true")
    ap.add_argument("--no-tests", action="store_true")
    build(ap.parse_args())
