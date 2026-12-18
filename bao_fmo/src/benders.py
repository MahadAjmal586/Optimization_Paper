"""Benders decomposition for BAO–FMO — implements Algorithm 1 (§3.8), with Algorithm 3
cut generation, spec §2.7, §5.7 Version A (iterative master), §5.9 warm start.

Variants (spec §7.1):
    V1  classical:  Farkas feasibility cuts,          classical optimality cuts
    V2  + MIS:      IIS-strengthened feasibility cuts, classical optimality cuts
    V3  + MW:       Farkas feasibility cuts,          Magnanti–Wong optimality cuts (3.7.1)
    V4  hybrid:     IIS-strengthened,                 Magnanti–Wong
    V5  V4 as a single branch-and-bound tree with lazy constraints (§5.7 Version B)
    V6  V4 with the Papadakos core-point variant

Correctness guards (non-negotiables 1.2, 1.5): every cut is verified (validity.verify)
against the full system and against every evaluated feasible b before it enters the
master; every fallback is counted; a subproblem ERROR stops the run (a no-good cut
on an UNKNOWN b̄ could remove a feasible point); LB must never decrease (trap 12).
"""

from __future__ import annotations

import copy
import logging
import time
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from . import iis
from .allbeams_cache import all_beams
from .compact import Compact
from .cuts import Cut, feasibility_cut, integer_optimality_cut, no_good_cut, optimality_cut
from .dual_lp import mw_auxiliary
from .master import Master, MasterInfeasible
from .metrics import equispaced_beams
from .subproblem import ERROR, FEASIBLE, INFEASIBLE, Subproblem, TimeUp
from .validity import CutRegistry, CutValidityError, verify

log = logging.getLogger(__name__)

VARIANTS: dict[str, dict] = {
    "V1": {"mis": False, "mw": False, "mw_variant": None},
    "V2": {"mis": True, "mw": False, "mw_variant": None},
    "V3": {"mis": False, "mw": True, "mw_variant": "magnanti_wong"},
    "V4": {"mis": True, "mw": True, "mw_variant": "magnanti_wong"},
    "V5": {"mis": True, "mw": True, "mw_variant": "magnanti_wong", "lazy": True},
    "V6": {"mis": True, "mw": True, "mw_variant": "papadakos"},
    # V7: improved search (src/benders_v7.py): covering + pruning cuts, parallel evaluation,
    # local search, cheap Pareto cuts. V7c: V7 on the clinically weighted objective (config v7c).
    "V7": {"mis": False, "mw": False, "mw_variant": None, "improved": True},
    "V7c": {"mis": False, "mw": False, "mw_variant": None, "improved": True, "clinical_objective": True},
    # V8: V7 + per-beamlet bounds u_v (#1, config v8.model.beamlet_bounds) + target coverage
    # cuts in the master (#2). Same model (3.3.1), same feasible set, same optimum (CHANGES_LOG.md Part C).
    "V8": {"mis": False, "mw": False, "mw_variant": None, "improved": True, "overlay": "v8", "coverage": True},
}


@dataclass
class BendersResult:
    status: str                                  # optimal | time_limit | iter_limit | infeasible_instance | stalled | subproblem_error
    variant: str
    n: int
    LB: float
    UB: float
    gap: float
    b: np.ndarray | None
    x: np.ndarray | None
    iterations: int
    history: list[dict] = field(default_factory=list)
    counts: Counter = field(default_factory=Counter)
    times: Counter = field(default_factory=Counter)
    feas_support: list[int] = field(default_factory=list)
    n_evaluated: int = 0


def _key(b: np.ndarray) -> tuple:
    return tuple(int(i) for i in np.flatnonzero(np.asarray(b) > 0.5))


class Benders:
    """Algorithm 1 state for one (instance, n, variant)."""

    def __init__(self, cp: Compact, cfg: dict, n: int, variant: str) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant}")
        self.cp, self.cfg, self.n, self.variant = cp, cfg, n, variant
        self.v = VARIANTS[variant]
        self.bc, self.vc = cfg["benders"], cfg["validation"]
        self.exact = bool(cfg["model"]["exact_cardinality"])
        N = cp.N
        self.master = Master(N, n, cfg, self.exact)
        self.sub = Subproblem(cp, cfg)
        self.core_sub: Subproblem | None = None
        self.b0 = np.full(N, n / N if self.exact else n / (2.0 * N))       # §3.7.1 core point
        self.registry = CutRegistry(N)
        self.seen: dict[tuple, tuple[str, float]] = {}
        self.UB, self.LB = np.inf, 0.0
        self.best_b = self.best_x = None
        self.counts: Counter = Counter()
        self.times: Counter = Counter()
        self.feas_support: list[int] = []
        self.history: list[dict] = []
        self.t0 = time.perf_counter()
        self.deadline: float | None = None       # I-5: every LP / IIS / MW step is capped by it

    # ------------------------------------------------------------------ deadline (I-5)
    def _start_clock(self, time_limit: float) -> None:
        self.t0 = time.perf_counter()
        self.deadline = self.t0 + float(time_limit)
        for s in (self.sub, self.core_sub):
            if s is not None:
                s.deadline = self.deadline

    def _remaining(self) -> float:
        return float("inf") if self.deadline is None else self.deadline - time.perf_counter()

    def _capped_cfg(self, key: str) -> dict:
        """cfg with benders[key] (an inner time limit) cut to the time left in the run."""
        rem = self._remaining()
        if rem <= 0:
            raise TimeUp(f"run deadline reached before {key}")
        if rem >= self.bc[key]:
            return self.cfg
        cfg = copy.copy(self.cfg)
        cfg["benders"] = {**self.bc, key: rem}
        return cfg

    # ------------------------------------------------------------------ verification
    def _verify(self, cut: Cut, ctx: dict) -> bool:
        """§6.2: verify every cut; failures are counted, never silently accepted."""
        if not self.bc["validate_every_cut"] and cut.is_optimality:
            return True
        t = time.perf_counter()
        ok, d = verify(cut, {"cp": self.cp, "bbar": cut.bbar, "registry": self.registry,
                             "raise_on_fail": False, **ctx}, self.vc)
        self.times["verify"] += time.perf_counter() - t
        if not ok:
            self.counts[f"verify_fail_{cut.kind}"] += 1
            log.warning("cut %s failed verification: %s", cut.kind, d)
        return ok

    # ------------------------------------------------------------------ Algorithm 3
    def _optimality_cuts(self, r) -> list[Cut]:
        st = self.vc["support_tol"]
        cuts: list[Cut] = []
        classical = optimality_cut(self.cp, r.alpha, r.beta, r.gamma, r.b, "opt_classical", st)
        ok_cl = self._verify(classical, {"alpha": r.alpha, "beta": r.beta, "gamma": r.gamma,
                                         "phi": r.phi, "dual_optimal": True})
        if self.v["mw"] and self.v["mw_variant"] == "magnanti_wong":
            res = mw_auxiliary(self.cp, np.flatnonzero(self.sub.active["A"]), np.flatnonzero(self.sub.active["G"]),
                               r.b, self.b0, r.phi, self._capped_cfg("mw_lp_time_limit"))
            self.times["mw"] += res.time
            if res.ok:
                mw = optimality_cut(self.cp, res.alpha, res.beta, res.gamma, r.b, "opt_mw", st,
                                    {"value_core": res.value_core})
                delta = self.bc["mw_delta_rel"] * max(1.0, abs(r.phi))
                tight = mw.value(r.b) >= r.phi - 2 * delta - self.vc["tightness_rel"] * max(1.0, abs(r.phi))
                if tight and self._verify(mw, {"alpha": res.alpha, "beta": res.beta, "gamma": res.gamma,
                                               "phi": r.phi, "dual_optimal": False}):
                    self.counts["opt_mw"] += 1
                    return [mw]
                self.counts["mw_fallback_invalid"] += 1
            else:
                self.counts["mw_fallback_lp_" + res.status] += 1
                log.info("MW auxiliary LP status %s: classical optimality cut used (counted)", res.status)
        if self.v["mw"] and self.v["mw_variant"] == "papadakos":
            if self.core_sub is None:
                self.core_sub = Subproblem(self.cp, self.cfg)
                self.core_sub.deadline = self.deadline
            t = time.perf_counter()
            rc = self.core_sub.solve(self.b0)
            self.times["mw"] += time.perf_counter() - t
            if rc.status == FEASIBLE:
                pc = optimality_cut(self.cp, rc.alpha, rc.beta, rc.gamma, r.b, "opt_papadakos", st)
                if self._verify(pc, {"alpha": rc.alpha, "beta": rc.beta, "gamma": rc.gamma,
                                     "phi": r.phi, "dual_optimal": False}):
                    self.counts["opt_papadakos"] += 1
                    cuts.append(pc)          # added together with the classical cut (convergence)
                else:
                    self.counts["papadakos_fallback_invalid"] += 1
            else:
                self.counts["papadakos_fallback_core_" + rc.status] += 1
        if not ok_cl:
            raise CutValidityError(f"classical optimality cut at b={_key(r.b)} failed verification")
        self.counts["opt_classical"] += 1
        return cuts + [classical]

    def _feasibility_cut(self, r) -> Cut:
        st = self.vc["support_tol"]
        classical = feasibility_cut(self.cp, r.alpha, r.beta, r.gamma, r.b, "feas_classical", st)
        ok_cl = self._verify(classical, {"alpha": r.alpha, "beta": r.beta, "gamma": r.gamma})
        if self.v["mis"]:
            t = time.perf_counter()
            icfg = self._capped_cfg("iis_time_limit")
            if self.bc["iis_path"] == "B":
                res = iis.path_b(self.sub, r.b, icfg)
            else:
                res = iis.path_a(self.cp, r.b, r.alpha, r.beta, r.gamma, icfg)
            self.times["iis"] += time.perf_counter() - t
            if res.ok:
                c2 = feasibility_cut(self.cp, res.alpha, res.beta, res.gamma, r.b, "feas_iis", st,
                                     {"rows_before": res.rows_before, "rows_after": res.rows_after,
                                      "completed": res.completed})
                if self._verify(c2, {"alpha": res.alpha, "beta": res.beta, "gamma": res.gamma}):
                    self.counts["feas_iis"] += 1
                    self.counts["iis_incomplete"] += int(not res.completed)
                    return c2
            self.counts["iis_fallback"] += 1
            log.info("IIS cut unavailable or invalid at b=%s: falling back (counted)", _key(r.b))
        if ok_cl:
            self.counts["feas_classical"] += 1
            return classical
        self.counts["no_good_fallback"] += 1
        ng = no_good_cut(r.b)
        if not self._verify(ng, {}):
            raise CutValidityError(f"no-good cut at b={_key(r.b)} failed verification")
        return ng

    def repeat_cut(self, b: np.ndarray) -> Cut:
        """Safeguard for an already-evaluated b̄ that the master proposes again although its
        stored cut is satisfied at solver tolerance: a no-good cut (Prop. 4.6) if b̄ is
        infeasible, else the integer optimality cut η ≥ Φ(b̄)(1 − dist(b, b̄)). Both remove
        (b̄, η < Φ(b̄)) exactly and are verified like every other cut."""
        st, phi = self.seen[_key(b)]
        if st == INFEASIBLE:
            cut, ctx, name = no_good_cut(b, {"source": "repeat"}), {}, "no_good_repeat"
        else:
            cut, ctx, name = integer_optimality_cut(b, phi, {"source": "repeat"}), {"phi": phi}, "opt_integer_repeat"
        if not self._verify(cut, ctx):
            raise CutValidityError(f"{cut.kind} cut at b={_key(b)} failed verification")
        self.counts[name] += 1
        return cut

    # ------------------------------------------------------------------ Algorithm 2 + 3
    def evaluate(self, b: np.ndarray, source: str) -> list[Cut]:
        """Solve (3.4.1) at b̄, update UB / core point, and return the verified cut(s)."""
        b = np.round(np.asarray(b, float))
        t = time.perf_counter()
        r = self.sub.solve(b)
        self.times["sub"] += time.perf_counter() - t
        self.counts["subproblems"] += 1
        if r.status == ERROR:
            raise RuntimeError(f"subproblem ERROR at b={_key(b)} ({r.solver_status}); stopping (a cut "
                               "on an undecided b could remove a feasible point)")
        self.seen[_key(b)] = (r.status, r.phi)
        self.registry.add(b, r.phi if r.status == FEASIBLE else np.inf)
        if r.status == FEASIBLE:
            if r.phi < self.UB:
                self.UB, self.best_b, self.best_x = r.phi, b.copy(), r.x.copy()
            cuts = self._optimality_cuts(r)
            new = self.bc["lam"] * self.b0 + (1.0 - self.bc["lam"]) * b
            if np.all((new > 0) & (new < 1)) and (self.exact or new.sum() < self.n):
                self.b0 = new
            else:
                self.counts["core_update_rejected"] += 1
        else:
            cuts = [self._feasibility_cut(r)]
            self.feas_support.append(cuts[0].support_size)
        for c in cuts:
            c.provenance["source"] = source
            self.master.add_cut(c)
        return cuts

    def bound_cuts(self) -> None:
        """Valid lower-bounding optimality cuts from beam sets OUTSIDE B (config
        benders.warm_start_all_beams / warm_start_leave_one_out).

        The dual feasible region of (3.5.2) does not depend on b̄, so the classical cut
        (3.5.4) built at ANY b̄ ∈ {0,1}^N is valid for every b (Prop. 4.2 uses only dual
        feasibility). At b̄ = 1 (all beams) it gives η ≥ Φ(1) − gᵀb, with g = 0 wherever
        a linking row is slack — usually a flat bound η ≥ Φ(1), because opening beams can
        only enlarge the FMO feasible set. At b̄ = 1 − e_i it bounds every b with b_i = 0.
        These b̄ violate Σb ≤ n, so they never update UB or the registry of evaluated points."""
        cands = []
        if self.bc["warm_start_all_beams"]:
            cands.append(np.ones(self.cp.N))
        if self.bc["warm_start_leave_one_out"]:
            cands += [1.0 - np.eye(self.cp.N)[i] for i in range(self.cp.N)]
        st = self.vc["support_tol"]
        for b in cands:
            t = time.perf_counter()
            if b.sum() == self.cp.N:      # C-1: all-beams LP from the offline cache (src/allbeams_cache.py)
                r = all_beams(self.sub, self.cp, self.cfg, self.counts)
            else:
                r = self.sub.solve(b)
            self.times["sub"] += time.perf_counter() - t
            self.counts["bound_subproblems"] += 1
            if r.status != FEASIBLE:          # an infeasible superset gives no bound; logged
                self.counts["bound_cut_skipped_" + r.status] += 1
                continue
            cut = optimality_cut(self.cp, r.alpha, r.beta, r.gamma, b, "opt_classical", st)
            if not self._verify(cut, {"alpha": r.alpha, "beta": r.beta, "gamma": r.gamma,
                                      "phi": r.phi, "dual_optimal": True}):
                raise CutValidityError(f"bound cut at b={_key(b)} failed verification")
            cut.provenance["source"] = "bound"
            self.counts["opt_bound"] += 1
            self.master.add_cut(cut)
            log.info("bound cut from %d open beams: Φ = %.6g, support %d", int(b.sum()), r.phi, cut.support_size)

    def warm_start(self) -> None:
        """§5.9: evaluate equispaced beams and the n beams with the smallest Σ_p c_ip."""
        self.bound_cuts()
        cp, n = self.cp, self.n
        cand = [equispaced_beams(cp.N, n)]
        csum = np.bincount(cp.gate_of_gated, weights=cp.c[cp.gated], minlength=cp.N)
        b = np.zeros(cp.N)
        b[np.argsort(csum)[:n]] = 1.0
        cand.append(b)
        for b in cand:
            if _key(b) not in self.seen:
                ts = dict(self.times)
                cuts = self.evaluate(b, "warm_start")
                self._log_iter(0, b, cuts, {k: self.times[k] - ts.get(k, 0.0) for k in ("sub", "iis", "mw")})

    # ------------------------------------------------------------------ Algorithm 1
    def run(self, time_limit: float | None = None, iter_limit: int | None = None) -> BendersResult:
        bc = self.bc
        time_limit = bc["time_limit"] if time_limit is None else time_limit
        iter_limit = bc["iter_limit"] if iter_limit is None else iter_limit
        self._start_clock(time_limit)
        t0 = self.t0
        status, it, stalls = "time_limit", 0, 0
        try:
            if bc["warm_start_heuristics"]:
                self.warm_start()
            while True:
                if time.perf_counter() - t0 > time_limit:
                    status = "time_limit"
                    break
                if it >= iter_limit:
                    status = "iter_limit"
                    break
                it += 1
                tm = time.perf_counter()
                try:
                    b, eta, lb = self.master.solve(max(time_limit - (time.perf_counter() - t0), 1.0))
                except MasterInfeasible:
                    self.times["master"] += time.perf_counter() - tm
                    status = "infeasible_instance" if not np.isfinite(self.UB) else "master_infeasible_with_UB"
                    if np.isfinite(self.UB):
                        raise RuntimeError("master infeasible although a feasible b is known: a cut is invalid")
                    self.LB = np.inf
                    break
                except RuntimeError as e:          # master stopped by the deadline (I-5)
                    if self._remaining() > 0:
                        raise
                    raise TimeUp("run deadline reached in the master") from e
                dt_master = time.perf_counter() - tm
                self.times["master"] += dt_master
                if lb < self.LB - bc["lb_monotone_tol"] * max(1.0, abs(self.LB)):
                    raise RuntimeError(f"LB decreased from {self.LB} to {lb} (trap 12)")
                self.LB = max(self.LB, lb)
                if self._gap() <= bc["eps_gap"]:
                    status = "optimal"
                    self._log_iter(it, b, [], {"master": dt_master})
                    break
                k = _key(b)
                if k in self.seen:
                    st, ph = self.seen[k]
                    stalls += 1
                    self.counts["repeated_bbar"] += 1
                    log.warning("master returned evaluated b=%s (%s, Φ=%g) with gap %.2e", k, st, ph, self._gap())
                    self.master.add_cut(self.repeat_cut(b))
                    if stalls >= bc["master_stall_limit"]:
                        status = "stalled"
                        break
                    continue
                ts = dict(self.times)
                cuts = self.evaluate(b, "master")
                self._log_iter(it, b, cuts, {"master": dt_master, **{k_: self.times[k_] - ts.get(k_, 0.0)
                                                                    for k_ in ("sub", "iis", "mw")}})
        except TimeUp as e:                         # I-5: stop cleanly at the deadline
            log.info("time limit reached: %s", e)
            self.counts["stopped_by_deadline"] += 1
            status = "time_limit"
        finally:
            self.times["total"] = time.perf_counter() - t0
            self.master.dispose()
            self.sub.dispose()
            if self.core_sub is not None:
                self.core_sub.dispose()
        return BendersResult(status, self.variant, self.n, self.LB, self.UB, self._gap(), self.best_b,
                             self.best_x, it, self.history, self.counts, self.times, self.feas_support,
                             len(self.seen))

    def _gap(self) -> float:
        if not np.isfinite(self.UB):
            return np.inf
        return (self.UB - self.LB) / max(1.0, abs(self.UB))

    def _log_iter(self, it: int, b: np.ndarray, cuts: list[Cut], dt: dict) -> None:
        kinds = "+".join(c.kind for c in cuts) or "-"
        sup = "+".join(str(c.support_size) for c in cuts if not c.is_optimality) or "-"
        rec = {"iter": it, "LB": self.LB, "UB": self.UB, "gap": self._gap(), "cut": kinds, "support": sup,
               "beams": " ".join(str(i + 1) for i in _key(b)), "t_elapsed": time.perf_counter() - self.t0,
               **{f"t_{k}": v for k, v in dt.items()}}
        self.history.append(rec)
        log.info("%4d | LB %.6g | UB %.6g | gap %.2e | %s | support %s | t_master %.2f t_sub %.1f "
                 "t_iis %.1f t_mw %.1f | beams %s", it, self.LB, self.UB, rec["gap"], kinds, sup,
                 dt.get("master", 0.0), dt.get("sub", 0.0), dt.get("iis", 0.0), dt.get("mw", 0.0), rec["beams"])


class _CutSink:
    """Stands in for Master in the single-tree mode: keeps every cut (for reporting and the
    §6.4 checks) and queues the new ones for the callback to add as lazy constraints."""

    def __init__(self) -> None:
        self.cuts: list[Cut] = []
        self.pending: list[Cut] = []

    def add_cut(self, cut: Cut) -> None:
        self.cuts.append(cut)
        self.pending.append(cut)

    def dispose(self) -> None:
        pass


class LazyBenders(Benders):
    """V5 — Algorithm 1 inside ONE branch-and-bound tree of (3.4.2) (spec §5.7 Version B).

    At every new integer incumbent (b̄, η̄) of the master tree (Gurobi MIPSOL callback):
    every stored cut violated at (b̄, η̄) is re-added; if none is and b̄ was already
    evaluated, the candidate is accepted (η̄ ≥ Φ(b̄) by the tight optimality cut at b̄);
    otherwise b̄ is evaluated exactly as in V4 (verified IIS / MW cuts) and the new cuts
    are added with cbLazy. The tree's proven bound is LB; UB comes only from evaluated
    subproblems, so it is always a true Φ(b) (non-negotiable 1.7). Gurobi only."""

    def __init__(self, cp: Compact, cfg: dict, n: int, variant: str = "V5") -> None:
        super().__init__(cp, cfg, n, variant)
        if cfg["solver"]["backend"] != "gurobi":
            raise ValueError("V5 (lazy constraints) needs solver.backend: gurobi")
        self.master.dispose()
        self.master = _CutSink()

    def _expr(self, gp, cut: Cut):
        """η + gᵀb (optimality) or gᵀb (feasibility); the cut is expr ≥ constant."""
        e = gp.LinExpr(cut.g.tolist(), self._bvars)
        if cut.is_optimality:
            e += self._eta
        return e

    def _violated(self, cut: Cut, b: np.ndarray, eta: float) -> bool:
        lhs = float(cut.g @ b) + (eta if cut.is_optimality else 0.0)
        return lhs < cut.constant - self.vc["registry_tol"] * max(1.0, abs(cut.constant))

    def run(self, time_limit: float | None = None, iter_limit: int | None = None) -> BendersResult:
        from .lp_backend import _gurobi_model  # Gurobi-specific by construction
        bc = self.bc
        time_limit = bc["time_limit"] if time_limit is None else time_limit
        iter_limit = bc["iter_limit"] if iter_limit is None else iter_limit
        self._start_clock(time_limit)
        t0 = self.t0
        m, gp = _gurobi_model(self.cfg, "master", "master_lazy")
        m.Params.LazyConstraints = 1
        m.Params.TimeLimit = time_limit
        N = self.cp.N
        self._bvars = [m.addVar(vtype=gp.GRB.BINARY, name=f"b{i}") for i in range(N)]
        self._eta = m.addVar(lb=0.0, obj=1.0, name="eta")
        m.addConstr(gp.quicksum(self._bvars) <= self.n)
        if self.exact:
            m.addConstr(gp.quicksum(self._bvars) >= self.n)
        status = "time_limit"
        state = {"it": 0, "error": None, "timeup": False}
        try:
            if bc["warm_start_heuristics"]:
                try:
                    self.warm_start()
                except TimeUp:
                    state["timeup"] = True
            m.Params.TimeLimit = max(self._remaining(), 0.0)
            for c in self.master.pending:        # warm-start cuts enter as ordinary rows
                m.addConstr(self._expr(gp, c) >= c.constant)
            self.master.pending.clear()

            def callback(model, where):
                if where != gp.GRB.Callback.MIPSOL or state["error"] is not None or state["timeup"]:
                    return
                if self._remaining() <= 0:           # I-5: never start an evaluation after the deadline
                    state["timeup"] = True
                    model.terminate()
                    return
                try:
                    b = np.round(np.asarray(model.cbGetSolution(self._bvars), float))
                    eta = float(model.cbGetSolution(self._eta))
                    bound = float(model.cbGet(gp.GRB.Callback.MIPSOL_OBJBND))
                    self.LB = max(self.LB, min(bound, self.UB))
                    if _key(b) not in self.seen and state["it"] < iter_limit:
                        state["it"] += 1
                        ts = dict(self.times)
                        cuts = self.evaluate(b, "lazy")
                        self._log_iter(state["it"], b, cuts, {k_: self.times[k_] - ts.get(k_, 0.0)
                                                              for k_ in ("sub", "iis", "mw")})
                    self.master.pending.clear()
                    added = 0
                    for c in self.master.cuts:
                        if self._violated(c, b, eta):
                            model.cbLazy(self._expr(gp, c) >= c.constant)
                            self.counts["lazy_rows"] += 1
                            added += 1
                    k = _key(b)
                    if added == 0 and k in self.seen:
                        st, phi = self.seen[k]
                        tol = self.vc["registry_tol"] * max(1.0, abs(phi))
                        if st == INFEASIBLE or eta < phi - tol:     # never accept a known-bad candidate
                            c = self.repeat_cut(b)
                            self.master.cuts.append(c)
                            model.cbLazy(self._expr(gp, c) >= c.constant)
                except TimeUp:                       # I-5: deadline inside an evaluation
                    state["timeup"] = True
                    model.terminate()
                except Exception as e:  # surfaced after optimize(); never swallowed
                    state["error"] = e
                    model.terminate()

            if not state["timeup"]:
                m.optimize(callback)
            if state["error"] is not None:
                raise state["error"]
            S = gp.GRB.Status
            if state["timeup"]:
                self.counts["stopped_by_deadline"] += 1
                if m.SolCount or m.Status != S.LOADED:
                    try:
                        self.LB = max(self.LB, min(float(m.ObjBound), self.UB))
                    except gp.GurobiError:
                        pass
            elif m.Status == S.INFEASIBLE:
                if np.isfinite(self.UB):
                    raise RuntimeError("master infeasible although a feasible b is known: a cut is invalid")
                status, self.LB = "infeasible_instance", np.inf
            else:
                self.LB = max(self.LB, min(float(m.ObjBound), self.UB))
                if m.Status == S.OPTIMAL:
                    status = "optimal"
                    self.LB = max(self.LB, min(float(m.ObjVal), self.UB))
                elif state["it"] >= iter_limit:
                    status = "iter_limit"
            self.times["master"] = (time.perf_counter() - t0) - sum(self.times[k] for k in ("sub", "iis", "mw", "verify"))
            if status == "optimal" and self._gap() > bc["eps_gap"]:
                raise RuntimeError(f"tree optimal but gap {self._gap():.2e} > eps: UB/LB inconsistent")
        finally:
            self.times["total"] = time.perf_counter() - t0
            m.dispose()
            self.sub.dispose()
            if self.core_sub is not None:
                self.core_sub.dispose()
        return BendersResult(status, self.variant, self.n, self.LB, self.UB, self._gap(), self.best_b,
                             self.best_x, state["it"], self.history, self.counts, self.times,
                             self.feas_support, len(self.seen))


def make_benders(cp: Compact, cfg: dict, n: int, variant: str) -> Benders:
    """The Benders object for a variant (V5 → single-tree LazyBenders, V7/V7c → ImprovedBenders)."""
    if VARIANTS[variant].get("improved"):
        from .benders_v7 import ImprovedBenders
        return ImprovedBenders(cp, cfg, n, variant)
    cls = LazyBenders if VARIANTS[variant].get("lazy") else Benders
    return cls(cp, cfg, n, variant)


def run_benders(cp: Compact, cfg: dict, n: int, variant: str, **kw) -> BendersResult:
    """Algorithm 1 for one variant; see Benders / LazyBenders."""
    return make_benders(cp, cfg, n, variant).run(**kw)
