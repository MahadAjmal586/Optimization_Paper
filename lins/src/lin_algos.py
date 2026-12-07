"""The algorithms of Lin, Lim & Bard (2016).

L0  model (2) given directly to the MIP solver (the paper's CPLEX column)
L1  traditional Benders, two-phase (Fig. 1)
L2  modern Benders, two-phase, lazy constraints in one search tree (Fig. 2)
L3  LP-rounding heuristic (Fig. 3)
L4  two-stage heuristic: L3 followed by local branching (Fig. 4)
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from .lin_data import LinData
from .lin_models import Active, FullMIP, Master, OutOfTime, RelaxLP, Res, Subproblem

log = logging.getLogger(__name__)


@dataclass
class Out:
    status: str
    UB: float = np.inf
    LB: float = float("nan")
    psi: np.ndarray | None = None
    x: np.ndarray | None = None
    iterations: int = 0
    opt_cuts: int = 0
    feas_cuts: int = 0
    W_LP: float = float("nan")
    info: dict = field(default_factory=dict)


def _top_n(psi, n, eliminated):
    s = np.where(eliminated, -1.0, psi)
    out = np.zeros(len(psi))
    out[np.argsort(-s, kind="stable")[:n]] = 1.0
    return out


def solve_direct(d: LinData, n: int, cfg: dict, res: Res, tl: float) -> Out:
    """L0: model (2)."""
    t0 = time.perf_counter()
    mip = FullMIP(d, res, n, Active(d, cfg["rowgen"]))
    solved, empty, obj, psi, x, bound = mip.solve(tl - (time.perf_counter() - t0))
    mip.dispose()
    if empty:
        return Out("infeasible")
    return Out("optimal" if solved else "time_limit", obj, bound, psi, x, info={"t_build": 0})


def _phase1(d, n, cfg, res, deadline, cap, t0, W1, master, sub) -> dict:
    """Fig. 1, Step 2: cuts from the LP master until W >= 0.95 W_LP."""
    target = cfg["benders"]["phase1_target"] * W1
    last, it, why = None, 0, "cap"
    p1dl = min(deadline, t0 + cap)
    try:
        while True:
            r = master.solve(p1dl)
            W, psi = r
            if W >= target:
                why = "target"
                break
            if last is not None and np.allclose(psi, last, atol=1e-9):
                why = "stalled"
                break
            last = psi
            s = sub.solve(psi, p1dl)
            it += 1
            if not s.feasible:                # paper has no rule for a fractional psi; see README
                why = "fractional_infeasible"
                break
            master.add_opt(s.b, s.c)
            log.info("phase1 %d W %.6g target %.6g h %.6g", it, W, target, s.h)
    except OutOfTime:
        why = "cap"
    return {"phase1_iter": it, "phase1_stop": why, "phase1_time": time.perf_counter() - t0}


def _prepare(d, n, cfg, res, tl):
    t0 = time.perf_counter()
    deadline = t0 + tl
    act = Active(d, cfg["rowgen"])
    relax = RelaxLP(d, act, res, n)
    r = relax.solve(np.zeros(d.N, bool), deadline)
    if r is None:
        return None
    W1 = r[0]
    log.info("W_LP = %.6g (%.0f s)", W1, time.perf_counter() - t0)
    return t0, deadline, act, W1


def traditional_benders(d: LinData, n: int, cfg: dict, res: Res, tl: float) -> Out:
    """L1: Fig. 1."""
    try:
        pre = _prepare(d, n, cfg, res, tl)
    except OutOfTime:
        return Out("time_limit")
    if pre is None:
        return Out("infeasible")
    t0, deadline, act, W1 = pre
    master, sub = Master(d, res, n), Subproblem(d, act, res)
    info = _phase1(d, n, cfg, res, deadline, cfg["benders"]["phase1_time_share"] * tl, t0, W1, master, sub)
    master.set_integer(W1)
    out = Out("time_limit", LB=W1, W_LP=W1, info=info)
    eps, seen = cfg["benders"]["eps_gap"], set()
    try:
        while True:
            r = master.solve(deadline)
            if r is None:
                out.status = "infeasible" if out.psi is None else "optimal"
                break
            W, psi = r
            out.LB = max(out.LB, W)
            psi = np.round(psi)
            s = sub.solve(psi, deadline)
            out.iterations += 1
            key = psi.tobytes()
            if not s.feasible:
                master.add_nogood(psi)
                out.feas_cuts += 1
            else:
                if s.h < out.UB:
                    out.UB, out.psi, out.x = s.h, psi, s.x
                if s.h <= W + 1e-7 * max(1.0, abs(W)) or (out.UB - out.LB) <= eps * max(1.0, abs(out.UB)):
                    out.status = "optimal"
                    break
                if key in seen:
                    out.status = "stalled"
                    break
                master.add_opt(s.b, s.c)
                out.opt_cuts += 1
            seen.add(key)
            log.info("L1 %d LB %.6g UB %.6g h %s", out.iterations, out.LB, out.UB, f"{s.h:.6g}" if s.feasible else "inf")
    except OutOfTime:
        pass
    out.info["subproblems"] = sub.n_solves
    return out


def modern_benders(d: LinData, n: int, cfg: dict, res: Res, tl: float) -> Out:
    """L2: lazy constraints in one tree after the same first phase (Fig. 2)."""
    try:
        pre = _prepare(d, n, cfg, res, tl)
    except OutOfTime:
        return Out("time_limit")
    if pre is None:
        return Out("infeasible")
    t0, deadline, act, W1 = pre
    master, sub = Master(d, res, n), Subproblem(d, act, res)
    info = _phase1(d, n, cfg, res, deadline, cfg["benders"]["phase1_time_share"] * tl, t0, W1, master, sub)
    master.set_integer(W1)
    out = Out("time_limit", LB=W1, W_LP=W1, info=info)
    m, psi_v, W_v = master.m, master.psi, master.W
    m.Params.LazyConstraints = 1
    left = deadline - time.perf_counter()
    if left <= 0:
        return out
    m.Params.TimeLimit = left
    stop = {"time": False}

    def cb(model, where):
        if where != GRB.Callback.MIPSOL:
            return
        psi = np.round(model.cbGetSolution(psi_v))
        W = model.cbGetSolution(W_v)
        try:
            s = sub.solve(psi, deadline)
        except OutOfTime:
            stop["time"] = True
            model.terminate()
            return
        out.iterations += 1
        if not s.feasible:
            co, r = master.nogood(psi)
            model.cbLazy(gp.LinExpr(co.tolist(), psi_v.tolist()) >= r)
            out.feas_cuts += 1
            return
        if s.h < out.UB:
            out.UB, out.psi, out.x = s.h, psi, s.x
        if s.h > W + 1e-7 * max(1.0, abs(W)):
            b, c = master.cut_terms(s.b, s.c)
            model.cbLazy(W_v + gp.LinExpr(c.tolist(), psi_v.tolist()) >= b)
            out.opt_cuts += 1

    m.optimize(cb)
    if m.Status == GRB.OPTIMAL and not stop["time"]:
        out.status = "optimal"
        out.LB = max(out.LB, m.ObjBound)
    elif m.Status == GRB.INFEASIBLE:
        out.status = "infeasible" if out.psi is None else "optimal"
    else:
        if np.isfinite(m.ObjBound):
            out.LB = max(out.LB, m.ObjBound)
    out.info["subproblems"] = sub.n_solves
    return out


def lp_rounding(d: LinData, n: int, cfg: dict, res: Res, tl: float, t0=None) -> tuple[Out, FullMIP | None]:
    """L3: Fig. 3. Returns the result and the still-open full model, for L4."""
    t0 = time.perf_counter() if t0 is None else t0
    deadline = t0 + tl
    hc = cfg["heuristic"]
    U = max(d.N - hc["keep_angles"], 0)
    act = Active(d, cfg["rowgen"])
    relax = RelaxLP(d, act, res, n)
    sub = Subproblem(d, act, res)
    elim = np.zeros(d.N, bool)
    lp_dl = t0 + hc["lp_time_share"] * tl
    psi_last, W_LP, removed = None, float("nan"), 0
    try:
        while removed < U:
            r = relax.solve(elim, lp_dl)
            if r is None:
                break
            obj, psi, _ = r
            if removed == 0:
                W_LP = obj
            psi_last = psi
            cand = np.flatnonzero(~elim)
            a = cand[np.argmin(psi[cand])]
            elim[a] = True
            removed += 1
            log.info("LP rounding: removed %d/%d angle %d, LP %.6g, %.0f s", removed, U, a, obj, time.perf_counter() - t0)
    except OutOfTime:
        log.warning("LP phase reached its share of the time limit after %d removals", removed)
    out = Out("heuristic", W_LP=W_LP, iterations=removed, info={"angles_removed": removed, "t_lp": time.perf_counter() - t0})
    start = None
    if psi_last is not None:
        guess = _top_n(psi_last, n, elim)
        try:
            s = sub.solve(guess, deadline)
            if s.feasible:
                out.UB, out.psi, out.x = s.h, guess, s.x
                start = (s.x, guess)
                out.info["start_value"] = s.h
        except OutOfTime:
            pass
    mip = FullMIP(d, res, n, act)
    mip.set_eliminated(elim)
    if start is not None:
        mip.set_start(*start)
    left = deadline - time.perf_counter()
    if left > 1:
        solved, empty, obj, psi, x, bound = mip.solve(left)
        out.info["reduced_ip_solved"] = bool(solved)
        if psi is not None and obj < out.UB:
            out.UB, out.psi, out.x = obj, psi, x
    mip.set_eliminated(np.zeros(d.N, bool))
    return out, mip


def two_stage(d: LinData, n: int, cfg: dict, res: Res, tl: float) -> Out:
    """L4: Fig. 3 then Fig. 4. Stage 1 and stage 2 share one time limit."""
    t0 = time.perf_counter()
    deadline = t0 + tl
    out, mip = lp_rounding(d, n, cfg, res, tl, t0)
    t_stage1 = time.perf_counter() - t0
    out.info["t_stage1"], out.info["stage1_UB"] = t_stage1, out.UB
    hc = cfg["heuristic"]
    if out.psi is None:
        mip.dispose()
        return out
    tau, kmin, kmax = hc["tau_share"] * tl, hc["kmin"], hc["kmax"]
    k, m, stop = kmin, 1, "kmax"
    while True:
        left = deadline - time.perf_counter()
        if left <= 1:
            stop = "time"
            break
        ref = out.psi.copy()
        mip.set_local(ref, k)
        mip.set_start(out.x, ref)
        solved, empty, obj, psi, x, _ = mip.solve(min(tau, left))
        out.iterations += 1
        if solved:
            mip.add_right(ref, k)
        log.info("local branching m=%d k=%d solved %s obj %.6g best %.6g", m, k, solved, obj, out.UB)
        if psi is not None and obj < out.UB * (1 - 1e-7):
            out.UB, out.psi, out.x = obj, psi, x
            m += 1
            k = kmin
        elif solved:
            k += 1
            if k > kmax:                        # paper's text runs k = 3; its Fig. 4 reads "k < kmax"
                break
        else:
            stop = "subproblem_not_solved"
            break
    mip.dispose()
    out.info.update(lb_iterations=m, lb_stop=stop)
    return out


def run(variant: str, d: LinData, n: int, cfg: dict, res: Res, tl: float) -> Out:
    if variant == "L0":
        return solve_direct(d, n, cfg, res, tl)
    if variant == "L1":
        return traditional_benders(d, n, cfg, res, tl)
    if variant == "L2":
        return modern_benders(d, n, cfg, res, tl)
    if variant == "L3":
        out, mip = lp_rounding(d, n, cfg, res, tl)
        if mip is not None:
            mip.dispose()
        return out
    if variant == "L4":
        return two_stage(d, n, cfg, res, tl)
    raise ValueError(variant)
