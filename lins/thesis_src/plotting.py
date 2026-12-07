"""Tables and figures of spec §7.4, built from experiments/results/runs.csv.

    table_instances        1. instance characteristics
    table_performance      2. runtime / iterations / cuts / gap, mean ± sd by variant and n
    fig_convergence        3. LB and UB against iteration, V1 vs V4, one patient
    fig_feasibility_cuts   4. feasibility-cut count and support size, V1 vs V2
    fig_performance_profile 5. Dolan–Moré performance profile over all instances
    fig_dvh                6. DVH of the V4 plan vs the TROTS reference plan
    fig_beam_polar         7. selected gantry angles by n
    fig_time_breakdown     8. master / subproblem / IIS / MW time, stacked bars
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

log = logging.getLogger(__name__)

# Fixed, colour-blind-safe variant colours (Okabe–Ito), so every figure uses the same mapping.
VARIANT_COLOURS = {"V0": "#000000", "V1": "#0072B2", "V2": "#E69F00", "V3": "#009E73",
                   "V4": "#D55E00", "V5": "#CC79A7", "V6": "#56B4E9"}
SOLVED = "optimal"


def load_runs(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "cardinality" not in df:
        df["cardinality"] = "le"
    df["cardinality"] = df["cardinality"].fillna("le")
    return df[~df["status"].astype(str).str.startswith("FAILED")].copy()


def _save(fig, out: Path, name: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{name}.png"
    fig.tight_layout()
    fig.savefig(p, dpi=200)
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)
    return p


def _mean_sd(s: pd.Series) -> str:
    s = pd.to_numeric(s, errors="coerce").dropna()
    if s.empty:
        return "–"
    return f"{s.mean():.1f}" if len(s) == 1 else f"{s.mean():.1f} ± {s.std():.1f}"


# ----------------------------------------------------------------------------- tables
def table_instances(df: pd.DataFrame) -> pd.DataFrame:
    """Table 1: one row per patient."""
    cols = ["pid", "N", "n_beamlets", "rows_full", "rows_kept", "L_max", "L", "U", "WL", "L_2"]
    cols = [c for c in cols if c in df]
    return df[cols].drop_duplicates("pid").sort_values("pid").reset_index(drop=True)


def table_performance(df: pd.DataFrame) -> pd.DataFrame:
    """Table 2: mean ± sd over patients and repeats, by variant and n."""
    df = df.copy()
    cnt = [c for c in df if c.startswith("cnt_feas_") or c in ("cnt_no_good_fallback",)]
    df["feas_cuts"] = df[cnt].fillna(0).sum(axis=1) if cnt else np.nan
    df["opt_cuts"] = df[[c for c in df if c.startswith("cnt_opt_")]].fillna(0).sum(axis=1)
    rows = []
    df["cardinality"] = df.get("cardinality", pd.Series("le", index=df.index)).fillna("le")
    for (card, n, v), g in df.groupby(["cardinality", "n", "variant"]):
        rows.append({"formulation": "Σb = n" if card == "eq" else "Σb ≤ n", "n": n, "variant": v, "runs": len(g), "solved": int((g["status"] == SOLVED).sum()),
                     "time_s": _mean_sd(g["t_wall"]), "iterations": _mean_sd(g["iterations"]),
                     "opt_cuts": _mean_sd(g["opt_cuts"]), "feas_cuts": _mean_sd(g["feas_cuts"]),
                     "gap_pct": _mean_sd(100 * pd.to_numeric(g["gap"], errors="coerce").replace(np.inf, np.nan))})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- figures
def fig_convergence(df: pd.DataFrame, history_dir: Path, out: Path, pid: int, n: int) -> Path | None:
    """Figure 3: LB and UB against iteration for V1 and V4 on one (patient, n)."""
    fig, ax = plt.subplots(figsize=(6.5, 4))
    drawn = False
    for v in ("V1", "V4"):
        g = df[(df.pid == pid) & (df.n == n) & (df.variant == v)]
        if g.empty or not (history_dir / f"{g.iloc[-1].run_id}.csv").exists():
            continue
        h = pd.read_csv(history_dir / f"{g.iloc[-1].run_id}.csv")
        h = h[np.isfinite(h["UB"])]
        ax.step(h["iter"], h["UB"], where="post", color=VARIANT_COLOURS[v], label=f"{v} UB")
        ax.step(h["iter"], h["LB"], where="post", color=VARIANT_COLOURS[v], ls="--", label=f"{v} LB")
        drawn = True
    if not drawn:
        plt.close(fig)
        return None
    ax.set(xlabel="iteration", ylabel="weighted mean OAR dose (Gy)", title=f"Patient {pid}, n = {n}")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    return _save(fig, out, f"fig3_convergence_{pid}_n{n}")


def fig_feasibility_cuts(df: pd.DataFrame, history_dir: Path, out: Path) -> Path | None:
    """Figure 4: number of feasibility cuts per run and their support sizes, V1 vs V2."""
    sub = df[df.variant.isin(["V1", "V2"])]
    if sub.empty:
        return None
    supports = {}
    for v in ("V1", "V2"):
        vals = []
        for rid in sub[sub.variant == v].run_id:
            p = history_dir / f"{rid}.csv"
            if p.exists():
                s = pd.read_csv(p)["support"].astype(str)
                vals += [int(x) for t in s if t not in ("-", "nan") for x in t.split("+")]
        supports[v] = vals
    cnt = [c for c in sub if c.startswith("cnt_feas_") or c == "cnt_no_good_fallback"]
    sub = sub.assign(feas_cuts=sub[cnt].fillna(0).sum(axis=1) if cnt else 0)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.8))
    for i, v in enumerate(("V1", "V2")):
        y = sub[sub.variant == v].feas_cuts
        a1.boxplot(y, positions=[i], widths=0.5, patch_artist=True,
                   boxprops={"facecolor": VARIANT_COLOURS[v], "alpha": 0.6})
    a1.set_xticks([0, 1], ["V1 classical", "V2 IIS/MIS"])
    a1.set(ylabel="feasibility cuts per run")
    bins = np.arange(0.5, 24.5, 1)
    for v in ("V1", "V2"):
        if supports[v]:
            a2.hist(supports[v], bins=bins, alpha=0.6, color=VARIANT_COLOURS[v], label=v)
    a2.set(xlabel="cut support (beams with nonzero coefficient)", ylabel="cuts")
    a2.legend(frameon=False)
    return _save(fig, out, "fig4_feasibility_cuts")


def fig_performance_profile(df: pd.DataFrame, out: Path) -> Path | None:
    """Figure 5: Dolan–Moré profile of wall time; unsolved runs count as ratio ∞."""
    d = df.copy()
    d["t"] = np.where(d.status == SOLVED, pd.to_numeric(d.t_wall, errors="coerce"), np.inf)
    d = d.groupby(["pid", "n", "variant"], as_index=False)["t"].mean()
    piv = d.pivot_table(index=["pid", "n"], columns="variant", values="t")
    if piv.empty or piv.shape[1] < 2:
        return None
    best = piv.min(axis=1)
    ratio = piv.div(best, axis=0).replace(np.nan, np.inf)
    taus = np.logspace(0, np.log10(max(10.0, np.nanmax(ratio[np.isfinite(ratio)].to_numpy(), initial=10))), 200)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for v in ratio.columns:
        r = ratio[v].to_numpy()
        ax.step(taus, [(r <= t).mean() for t in taus], where="post", color=VARIANT_COLOURS.get(v), label=v)
    ax.set_xscale("log")
    ax.set(xlabel="τ (time / best time)", ylabel="fraction of instances", ylim=(0, 1.02))
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    return _save(fig, out, "fig5_performance_profile")


def dvh_curve(d: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Cumulative DVH: % of voxels receiving at least each dose of `grid`."""
    s = np.sort(d)
    return 100.0 * (1.0 - np.searchsorted(s, grid, side="left") / s.size)


def fig_dvh(raw, w: np.ndarray, out: Path, title: str, name: str) -> Path:
    """Figure 6: DVH of plan w (solid) vs TROTS solutionX (dashed), targets and OARs, full matrices."""
    ref = raw.solutions.get("solutionX")
    structs = {**{k: A for k, (A, _) in raw.targets.items()}, **{k: A for k, (A, _) in raw.oars.items()}}
    grid = np.linspace(0, 1.1 * raw.ptv_max, 400)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    colours = plt.cm.tab10(np.arange(len(structs)))
    for c, (k, A) in zip(colours, structs.items()):
        ax.plot(grid, dvh_curve(A @ w, grid), color=c, label=k)
        if ref is not None:
            ax.plot(grid, dvh_curve(A @ ref, grid), color=c, ls="--", lw=1)
    ax.set(xlabel="dose (Gy)", ylabel="volume (%)", title=title + "  (dashed: TROTS reference, 23 beams)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.3)
    return _save(fig, out, name)


def fig_beam_polar(df: pd.DataFrame, out: Path, variant: str = "V4") -> Path | None:
    """Figure 7: selected gantry angles of `variant` per n (one ring per n), over all patients."""
    d = df[(df.variant == variant) & df.angles.notna()]
    if d.empty:
        return None
    fig = plt.figure(figsize=(5, 5))
    ax = fig.add_subplot(projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ns = sorted(d.n.unique())
    for r, n in enumerate(ns, start=1):
        ang = np.concatenate([np.fromstring(a, sep=" ") for a in d[d.n == n].angles.astype(str)])
        ax.scatter(np.deg2rad(ang), np.full(ang.size, r), s=25, alpha=0.6, label=f"n = {n}")
    ax.set_rticks(range(1, len(ns) + 1), [str(n) for n in ns])
    ax.set_title(f"Selected gantry angles ({variant})")
    return _save(fig, out, f"fig7_beam_angles_{variant}")


def fig_time_breakdown(df: pd.DataFrame, out: Path) -> Path | None:
    """Figure 8: mean time spent in master / subproblem / IIS / MW auxiliary, per variant."""
    parts = [c for c in ("t_master", "t_sub", "t_iis", "t_mw", "t_verify") if c in df]
    d = df[df.variant != "V0"]
    if d.empty or not parts:
        return None
    m = d.groupby("variant")[parts].mean().fillna(0)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    bottom = np.zeros(len(m))
    for p, c in zip(parts, plt.cm.Set2(np.arange(len(parts)))):
        ax.bar(m.index, m[p], bottom=bottom, label=p[2:], color=c)
        bottom += m[p].to_numpy()
    ax.set(ylabel="mean time per run (s)")
    ax.legend(frameon=False)
    return _save(fig, out, "fig8_time_breakdown")
