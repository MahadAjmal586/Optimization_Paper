"""Calibration of WL (§5.2) and L, L_2 (§3.5) on the FULL dose data.

All calibration LPs have every beam open and are solved by exact row
generation on EVERY row block — target floors / max-min rows, target maxima,
OAR and extra max-dose limits (the §5.5 cutting-plane loop). The LP over a row
subset is a relaxation of the full LP; we add the most violated rows of the
FULL matrices and re-solve (dual simplex, warm-started) until no row is violated.
At that point the relaxation optimum is feasible for the full LP, hence optimal.

When w is "unbounded" (steps 1, 2) a temporary box w ≤ box·max(solutionX) keeps
the relaxations bounded; if the final optimum touches the box, the box is
enlarged and the loop continues, so the box never changes the reported optimum.

Procedure (per patient):
  1. τ∞  = max-min LP (§3.5) with w unbounded           → L0 = floor(0.97 τ∞/PD)
     (2xx: τ2∞ with PTV ≥ L0·PD                         → L0_2)
  2. FMO (3.4.1) with all beams, floors L0 (, L0_2), w unbounded → w*;
     WL = round_up(1.5 · max w*)                          (§5.2)
  3. τ   = max-min LP with 0 ≤ w ≤ WL → L_max = τ/PD, L = floor(0.97 L_max, 3)
     (2xx: τ2 with PTV ≥ L·PD                            → L_2)
  4. assert the all-beams FMO at (L, L_2) is feasible with w ≤ WL; else raise WL.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from .instance import RawDose, objective_vector, priority_weights
from .lp_backend import OPTIMAL, make_lp

log = logging.getLogger(__name__)


@dataclass
class LPResult:
    status: str                  # "OPTIMAL" | "INFEASIBLE" | "ERROR:<code>"
    obj: float = float("nan")
    w: np.ndarray | None = None
    tau: float = float("nan")
    rounds: int = 0
    active_rows: dict = field(default_factory=dict)
    time: float = 0.0
    max_viol_rel: float = float("nan")


def floor_dec(x: float, d: int, tol: float = 0.0) -> float:
    """round_down(x, d) of §3.5. `tol` (in units of the last kept decimal) absorbs LP noise:
    barrier gives L_max = 0.99999999999, which must still round down to 0.970, not 0.969."""
    return math.floor(x * 10 ** d + tol) / 10 ** d


def round_up_sig(x: float, digits: int) -> float:
    """Round x > 0 up to `digits` significant digits (§5.2 'rounded up to a round number')."""
    e = math.floor(math.log10(x)) - digits + 1
    return math.ceil(x / 10 ** e) * 10 ** e


def solve_rowgen(raw: RawDose, cfg: dict, mode: str, floors: dict[str, float], wl: float | None,
                 tau_target: str | None = None) -> LPResult:
    """All-beams LP on the full data, by exact row generation on all blocks.
    mode = "fmo": min cᵀw (3.4.1) with target floors `floors` (Gy);
    mode = "maxmin": max τ s.t. D_j ≥ τ on `tau_target` (§3.5), other floors from `floors`.
    Variables: v = w / vscale (and τ last, in maxmin mode)."""
    cc = cfg["calibration"]
    t0 = time.perf_counter()
    tnames = list(raw.targets)
    U_2 = None
    if len(tnames) > 1:
        U_2 = cfg["model"]["U_2"] if cfg["model"]["U_2"] is not None else raw.ptv_max / raw.targets[tnames[1]][1]
    vscale = float(max(np.max(x) for x in raw.solutions.values()))   # data-derived variable scale (exact)
    has_tau = mode == "maxmin"
    nv = raw.n_w + int(has_tau)
    boxed = wl is None
    box = cc["unbounded_box"] if boxed else wl / vscale

    def ub_vec(b: float) -> np.ndarray:
        return np.r_[np.full(raw.n_w, b), [np.inf] * int(has_tau)]

    def rows(A: np.ndarray, tau_coef: float = 0.0) -> sp.csr_matrix:
        M = sp.csr_matrix(A * vscale)
        if has_tau:
            M = sp.hstack([M, sp.csr_matrix(np.full((A.shape[0], 1), tau_coef))], format="csr")
        return M

    # blocks: name -> (A, sense, rhs, tau_coef); a "tau" block is  A w − τ ≥ 0
    blocks: dict[str, tuple[np.ndarray, str, float, float]] = {}
    for k, t in enumerate(tnames):
        A, pd_t = raw.targets[t]
        blocks[f"{t}:max"] = (A, "<=", raw.ptv_max if k == 0 else U_2 * pd_t, 0.0)
        if has_tau and t == tau_target:
            blocks[f"{t}:tau"] = (A, ">=", 0.0, -1.0)
        elif t in floors:
            blocks[f"{t}:min"] = (A, ">=", floors[t], 0.0)
    for k, (A, lim) in {**raw.oars, **raw.extra_max}.items():
        blocks[k] = (A, "<=", lim, 0.0)

    lp = make_lp(cfg, "calibration", nv, 0.0, ub_vec(box), "calibration")
    active = {}
    for k, (A, sense, rhs, tc) in blocks.items():
        rs = A.sum(axis=1)
        order = np.argsort(rs)[::-1] if sense == "<=" else np.argsort(rs)   # most dangerous first
        top = order[: cc["rowgen_initial_top"]]
        active[k] = np.zeros(A.shape[0], bool)
        active[k][top] = True
        lp.add_block(k, rows(A[top], tc), sense, np.full(top.size, rhs))

    if mode == "fmo":
        PF = priority_weights(raw, cfg)
        lp.set_objective(np.r_[objective_vector(raw.oars, PF) * vscale, [0.0] * int(has_tau)])
    else:
        lp.set_objective(np.r_[np.zeros(raw.n_w), 1.0], maximize=True)

    rounds = 0
    try:
        while True:
            st = lp.solve()
            rounds += 1
            if st != OPTIMAL:
                return LPResult(st, rounds=rounds, time=time.perf_counter() - t0)
            xs, obj = lp.x(), lp.objective()   # read now: adding rows below discards the solution
            w = vscale * xs[: raw.n_w]
            tau = float(xs[-1]) if has_tau else 0.0
            n_added, worst = 0, 0.0
            for k, (A, sense, rhs, tc) in blocks.items():
                d = A @ w
                if sense == "<=":
                    rel = (d - rhs) / max(1.0, abs(rhs))
                else:
                    bound = tau if tc else rhs
                    rel = (bound - d) / max(1.0, abs(bound))
                worst = max(worst, float(rel.max()))
                new = np.flatnonzero((rel > cc["rowgen_viol_tol"]) & ~active[k])
                if new.size:
                    new = new[np.argsort(rel[new])[::-1][: cc["rowgen_max_add"]]]
                    active[k][new] = True
                    lp.add_block(k, rows(A[new], tc), sense, np.full(new.size, rhs))
                    n_added += new.size
            if n_added == 0 and boxed and xs[: raw.n_w].max() >= box * (1 - cc["box_touch_rel"]):
                box *= cc["box_growth"]
                lp.set_ub(ub_vec(box))
                log.info("  optimum touches the temporary box; enlarging it to %g", box)
                continue
            log.info("  round %d: %d rows in LP, added %d (worst rel viol %.2e), %.1f s",
                     rounds, sum(int(a.sum()) for a in active.values()), n_added, worst,
                     time.perf_counter() - t0)
            if n_added == 0 or rounds >= cc["rowgen_max_rounds"]:
                break
        return LPResult(OPTIMAL if n_added == 0 else "ROWGEN_LIMIT", obj, w,
                        float(xs[-1]) if has_tau else float("nan"), rounds,
                        {k: int(a.sum()) for k, a in active.items()}, time.perf_counter() - t0, worst)
    finally:
        lp.dispose()


def reference_plan_stats(raw: RawDose) -> dict:
    """Sanity data from the TROTS reference plan solutionX (all 23 beams, §3.7)."""
    x = raw.solutions.get("solutionX")
    if x is None:
        return {}
    out = {"ref_max_w": float(x.max())}
    for k, (t, (A, pd_t)) in enumerate(raw.targets.items()):
        d = A @ x
        out[f"ref_min_over_PD[{t}]"] = float(d.min() / pd_t)
        out[f"ref_max_Gy[{t}]"] = float(d.max())
    viol = {k: float((A @ x - lim).max()) for k, (A, lim) in {**raw.oars, **raw.extra_max}.items()}
    out["ref_worst_limit_excess_Gy"] = max(viol.values())
    return out


def _require(r: LPResult, what: str) -> LPResult:
    if r.status != "OPTIMAL":
        raise RuntimeError(f"calibration step '{what}' ended with status {r.status}")
    return r


def calibrate_patient(raw: RawDose, cfg: dict) -> dict:
    """Run steps 1–4 of the module docstring and return every measured quantity."""
    cc, sc = cfg["calibration"], cfg["scaling"]
    tnames = list(raw.targets)
    t1, PD = tnames[0], raw.targets[tnames[0]][1]
    t2 = tnames[1] if len(tnames) > 1 else None
    rec: dict = {"pid": raw.pid, "N": raw.N, "n_w": raw.n_w, "PD": PD, "U": raw.ptv_max / PD}
    L_of = lambda tau, pd: floor_dec(cc["l_safety"] * tau / pd, cc["l_decimals"], cc["l_round_tol"])  # noqa: E731

    log.info("patient %d step 1/4: max-min LP, w unbounded (L0)", raw.pid)
    r = _require(solve_rowgen(raw, cfg, "maxmin", {}, None, t1), "tau_inf")
    rec.update(tau_inf=r.tau, L0=L_of(r.tau, PD), t_tau_inf=r.time)
    log.info("patient %d step 1 result: tau_inf=%.10g L0=%g (%.0f s)", raw.pid, r.tau, rec["L0"], r.time)
    floors0 = {t1: rec["L0"] * PD}
    if t2:
        PD2 = raw.targets[t2][1]
        r = _require(solve_rowgen(raw, cfg, "maxmin", floors0, None, t2), "tau2_inf")
        rec.update(PD_2=PD2, tau2_inf=r.tau, L0_2=L_of(r.tau, PD2))
        log.info("patient %d step 1 result (%s): tau2_inf=%.10g L0_2=%g", raw.pid, t2, r.tau, rec["L0_2"])
        floors0[t2] = rec["L0_2"] * PD2

    log.info("patient %d step 2/4: all-beams FMO, w unbounded (-> WL)", raw.pid)
    r = _require(solve_rowgen(raw, cfg, "fmo", floors0, None, None), "fmo_unbounded")
    rec.update(fmo_unbounded_obj=r.obj, w_star_max=float(r.w.max()), t_fmo_unbounded=r.time)
    WL = round_up_sig(sc["wl_factor"] * rec["w_star_max"], sc["wl_round_sig_digits"])
    log.info("patient %d step 2 result: obj=%.10g max w*=%.10g -> WL=%g (%.0f s)", raw.pid, r.obj,
             rec["w_star_max"], WL, r.time)

    for attempt in range(5):
        log.info("patient %d step 3/4: max-min LP with w <= WL = %g (-> L_max, L)", raw.pid, WL)
        r = _require(solve_rowgen(raw, cfg, "maxmin", {}, WL, t1), "tau_WL")
        L_max = r.tau / PD
        L = L_of(r.tau, PD)
        rec.update(WL=WL, tau=r.tau, L_max=L_max, L=L, t_tau=r.time, tau_rowgen_rounds=r.rounds,
                   tau_active_rows=r.active_rows)
        log.info("patient %d step 3 result: tau=%.10g L_max=%.10g L=%g (%.0f s)", raw.pid, r.tau, L_max, L, r.time)
        floors = {t1: L * PD}
        if t2:
            r2 = _require(solve_rowgen(raw, cfg, "maxmin", floors, WL, t2), "tau2_WL")
            rec.update(tau2=r2.tau, L_max_2=r2.tau / rec["PD_2"], L_2=L_of(r2.tau, rec["PD_2"]))
            floors[t2] = rec["L_2"] * rec["PD_2"]
            log.info("patient %d step 3 result (%s): L_max_2=%.10g L_2=%g", raw.pid, t2, rec["L_max_2"], rec["L_2"])
        log.info("patient %d step 4/4: all-beams FMO at L = %g with w <= WL (feasibility check)", raw.pid, L)
        chk = solve_rowgen(raw, cfg, "fmo", floors, WL, None)
        if chk.status == "OPTIMAL":
            rec.update(fmo_all_beams_obj=chk.obj, fmo_all_beams_max_w=float(chk.w.max()),
                       fmo_all_beams_max_viol_rel=chk.max_viol_rel, t_fmo_all_beams=chk.time,
                       wl_attempts=attempt + 1)
            log.info("patient %d step 4 result: feasible, obj=%.10g max w=%.10g (%.0f s)", raw.pid, chk.obj,
                     rec["fmo_all_beams_max_w"], chk.time)
            break
        log.warning("patient %d: all-beams FMO %s with WL=%g; raising WL", raw.pid, chk.status, WL)
        WL = round_up_sig(sc["wl_factor"] * WL, sc["wl_round_sig_digits"])
    else:
        raise RuntimeError(f"patient {raw.pid}: no feasible WL found")

    rec["flag_L_max_below"] = bool(rec["L_max"] < cc["l_max_flag"]) or bool(t2 and rec["L_max_2"] < cc["l_max_flag"])
    rec.update(reference_plan_stats(raw))
    return rec
