"""V7 — the improved Benders method (Algorithm 1 + the improvements of the patient-107 study).

Same model (3.3.1), same subproblem (3.4.1), same master (3.4.2): only the SEARCH changes.

  I-1  Beam-level covering cuts. If b̄ is infeasible, grow T ⊇ supp(b̄) while T stays
       infeasible; add Σ_{i∉T} b_i ≥ 1 (cuts.cover_cut). Valid: opening beams only relaxes
       linking rows, so every subset of an infeasible set is infeasible (the opposite of the
       invalid superset cut of §4.8). Replaces the row-level IIS of V2/V4, which never
       finished on patient 107.
  I-2  Incumbent pruning cuts. If Φ(b̄) ≥ θ = UB − ε, grow T while Φ(T) ≥ θ; add
       Σ_{i∉T} b_i ≥ 1. Valid for the search: Φ is non-increasing in b, so every b ⊆ T has
       Φ(b) ≥ θ and cannot improve the incumbent by more than ε. LB = min(master LB, θ).
       Both I-1 and I-2 grow T cheaply first with the cut already in hand (certified
       additions, no LP), then by LP probes that add 1, 2, 4, … beams at a time.
       Every probe at a superset is also a valid Benders cut (classical optimality cut or
       Farkas cut at any b̄ ∈ {0,1}^N, Props. 4.2–4.4) and is added to the master.
  I-3  Several beam sets per iteration, evaluated in parallel (one Gurobi environment and
       a few threads per worker): the master's solution pool plus dual-guided swaps around
       the incumbent (add the unused beam with the largest optimality-cut coefficient,
       drop the selected beam with the smallest PTV dose share).
  I-4  Cheap Pareto cuts (Sherali & Lunday 2013): the subproblem at b̄ + μ b⁰ (b⁰ the core
       point) gives a dual solution that is optimal at b̄ for small μ and nondominated; it
       is a dual-feasible point, so the cut is valid (Prop. 4.2) whatever μ. Capped in time
       and switched off after repeated failures; the classical cut is always added too.
  I-5  The run deadline caps every LP (Subproblem.deadline), so the 1-h limit holds.
  G-4  Extra starting plans: LP rounding (the n beams with the largest PTV dose share in the
       all-beams optimum, as in Lin et al. 2016) and backward greedy elimination, next to the
       equispaced and the cheapest-beams starts of V1–V6.

Every cut is verified (validity.verify) before it enters the master, as in V1–V6.
"""

from __future__ import annotations

import copy
import logging
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .allbeams_cache import all_beams
from .benders import Benders, BendersResult, _key
from .compact import Compact
from .cuts import Cut, cover_cut, coverage_cuts, feasibility_cut, no_good_cut, optimality_cut
from .lp_backend import n_threads
from .master import MasterInfeasible
from .metrics import equispaced_beams
from .subproblem import ERROR, FEASIBLE, INFEASIBLE, Subproblem, TimeUp
from .validity import CutValidityError

log = logging.getLogger(__name__)


class ImprovedBenders(Benders):
    """V7 (see module docstring)."""

    def __init__(self, cp: Compact, cfg: dict, n: int, variant: str = "V7") -> None:
        super().__init__(cp, cfg, n, variant)
        self.c7 = cfg["v7"]
        K = max(1, int(self.c7["workers"]))
        per = max(1, n_threads(cfg) // K)
        self.wcfg = copy.deepcopy(cfg)
        self.wcfg["solver"]["threads_override"] = per
        self.K = K
        self.workers: list[Subproblem] = [Subproblem(cp, self.wcfg) for _ in range(K)]
        self.pareto_sub: Subproblem | None = None
        # one single-thread executor per worker: a Gurobi model stays in the thread (and the
        # Gurobi environment) that created it
        self.pools = [ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"v7w{i}") for i in range(K)]
        self.theta_min = np.inf            # smallest θ of any prune cut (I-2): LB = min(master LB, θ_min)
        self.best_cut: Cut | None = None   # classical optimality cut at the incumbent (I-3 swaps)
        self.tried_swaps: set[tuple] = set()
        self.pareto_fail = 0
        self.pareto_on = bool(self.c7["pareto"]["enabled"])
        colsumA = np.asarray(cp.A.sum(axis=0)).ravel()
        self.ptv_weight = colsumA[cp.gated]          # PTV dose per unit fluence of each gated column
        if self.v.get("coverage"):                   # V8 (#2): valid for every b, added before iteration 1
            self._add_coverage(cfg)

    # ------------------------------------------------------------------ helpers
    def _add_coverage(self, cfg: dict) -> None:
        """V8 (#2): target coverage cuts (cuts.coverage_cuts), each verified, then put in the master."""
        cc = cfg["v8"]["coverage"]
        t = time.perf_counter()
        cuts, stats = coverage_cuts(self.cp, self.n, int(cc["max_rows"]), self.vc["support_tol"])
        for c in cuts:
            if self._verify(c, {}):
                self.master.add_cut(c)
                self.counts["feas_coverage"] += 1
        self.times["coverage"] += time.perf_counter() - t
        self.counts.update({k: v for k, v in stats.items() if isinstance(v, int)})
        log.info("V8 coverage cuts: %s (%.1f s); per-beamlet bounds u: min %.3g median %.3g max %.3g",
                 stats, time.perf_counter() - t, float(self.cp.u.min()), float(np.median(self.cp.u)),
                 float(self.cp.u.max()))

    def _start_clock(self, time_limit: float) -> None:
        super()._start_clock(time_limit)
        for s in self.workers:
            s.deadline = self.deadline

    def _beam_share(self, x: np.ndarray) -> np.ndarray:
        """PTV dose delivered by each beam in plan x (used to rank beams, I-3 / G-4)."""
        return np.bincount(self.cp.gate_of_gated, weights=self.ptv_weight * x[self.cp.gated], minlength=self.cp.N)

    def _theta(self) -> float:
        if not np.isfinite(self.UB):
            return np.inf
        return self.UB - 0.5 * self.bc["eps_gap"] * max(1.0, abs(self.UB))

    def _cut_excludes(self, b: np.ndarray) -> bool:
        """True if a stored feasibility / cover / prune cut already removes b, or every
        optimality cut says b cannot beat the incumbent (then evaluating b is wasted)."""
        tol = self.vc["registry_tol"]
        best = 0.0
        for c in self.master.cuts:
            v = c.value(b)
            if c.is_optimality:
                best = max(best, v)
            elif v > tol:
                return True
        return np.isfinite(self.UB) and best >= self._theta()

    # ------------------------------------------------------------------ worker side (threads)
    def _grow(self, sub: Subproblem, b: np.ndarray, r, mode: str, theta: float) -> dict:
        """Grow T ⊇ supp(b̄): mode 'cover' keeps T infeasible (I-1), 'prune' keeps Φ(T) ≥ θ (I-2).
        Returns T, the certificate (ray or optimality duals) for T, and every probe result."""
        gc = self.c7["grow"]
        t_end = time.perf_counter() + gc["time_limit"]
        N = self.cp.N
        T = np.asarray(b, float) > 0.5
        cert = (r.alpha, r.beta, r.gamma, None if mode == "cover" else r.phi, T.copy())
        rejected = np.zeros(N, bool)
        probes: list[tuple[np.ndarray, object]] = []
        margin = gc["certify_margin"]

        def coef(alpha, beta, gamma):
            from .validity import normalise_ray
            if mode == "cover":
                a, be, ga, _ = normalise_ray(alpha, beta, gamma)
                return float(self.cp.h @ a - self.cp.q @ be), self.cp.beam_coef(ga)
            return float(self.cp.h @ alpha - self.cp.q @ beta), self.cp.beam_coef(gamma)

        def certify(T, const, g):
            """Add beams (smallest coefficient first) while the cut in hand still proves the
            property for T: Farkas value > margin (cover) or optimality bound ≥ θ (prune)."""
            for j in np.argsort(g):
                if T[j] or rejected[j]:
                    continue
                val = const - g[T].sum() - g[j]
                if (mode == "cover" and val > margin) or (mode == "prune" and val >= theta + margin * max(1.0, abs(theta))):
                    T[j] = True
            return T

        const, g = coef(*cert[:3])
        T = certify(T, const, g)
        cert = (*cert[:4], T.copy())
        m, n_probe = 1, 0
        while n_probe < gc["max_probes"] and time.perf_counter() < t_end:
            order = [j for j in np.argsort(g) if not T[j] and not rejected[j]]
            if not order:
                break
            C = order[:m]
            bt = T.astype(float)
            bt[C] = 1.0
            rr = sub.solve(bt)
            n_probe += 1
            probes.append((bt, rr))
            ok = (rr.status == INFEASIBLE) if mode == "cover" else (rr.status == FEASIBLE and rr.phi >= theta)
            if rr.status == ERROR:
                break
            if ok:
                T = bt > 0.5
                const, g = coef(rr.alpha, rr.beta, rr.gamma)
                T = certify(T, const, g)
                cert = (rr.alpha, rr.beta, rr.gamma, None if mode == "cover" else rr.phi, bt > 0.5)
                m *= 2
            else:
                if m == 1:
                    rejected[C[0]] = True
                m = max(1, m // 2)
        return {"T": T, "cert": cert, "probes": probes, "mode": mode}

    def _pareto(self, b: np.ndarray):
        """I-4: Sherali–Lunday point = optimal duals of the subproblem at b̄ + μ b⁰ (time-capped)."""
        pc = self.c7["pareto"]
        if self.pareto_sub is None:
            self.pareto_sub = Subproblem(self.cp, self.wcfg)
        t = time.perf_counter()
        first = self.pareto_sub.n_solves == 0          # cold all-beams LP: longer cap the first time
        cap = pc["first_time_limit"] if first else pc["time_limit"]
        self.pareto_sub.deadline = min(self.deadline, t + cap)
        try:
            rr = self.pareto_sub.solve(np.asarray(b, float) + pc["mu"] * self.b0)
        except TimeUp:
            if self._remaining() <= 0:
                raise
            rr = None
        return rr, time.perf_counter() - t

    def _task(self, i: int, b: np.ndarray, theta: float, want_pareto: bool) -> dict:
        """Evaluate b̄ on worker i, then grow a cover / prune set (runs in worker thread i)."""
        sub = self.workers[i]
        t = time.perf_counter()
        r = sub.solve(b)
        out = {"b": b, "res": r, "t_sub": time.perf_counter() - t, "grow": None, "pareto": None, "t_pareto": 0.0}
        t = time.perf_counter()
        if r.status == INFEASIBLE and self.c7["cover"]:
            out["grow"] = self._grow(sub, b, r, "cover", theta)
        elif r.status == FEASIBLE and self.c7["prune"] and np.isfinite(theta) and r.phi >= theta:
            out["grow"] = self._grow(sub, b, r, "prune", theta)
        out["t_grow"] = time.perf_counter() - t
        if want_pareto and r.status == FEASIBLE and i == 0:
            out["pareto"], out["t_pareto"] = self._pareto(b)
        return out

    def _greedy_task(self, i: int, x_all: np.ndarray) -> dict:
        """G-4 backward greedy: from all beams, drop the beams with the smallest PTV dose share
        (half of the surplus at a time), re-solving after each step; returns the n-beam set and
        the probe results (supersets: valid cuts)."""
        sub, N, n = self.workers[i], self.cp.N, self.n
        S = np.ones(N, bool)
        share = self._beam_share(x_all)
        probes = []
        while S.sum() > n:
            k = max(1, int(np.ceil((S.sum() - n) / 2)))
            cand = np.flatnonzero(S)[np.argsort(share[S])][:k]
            S2 = S.copy()
            S2[cand] = False
            if S2.sum() == n:
                S = S2
                break
            rr = sub.solve(S2.astype(float))
            probes.append((S2.astype(float), rr))
            if rr.status != FEASIBLE:           # cannot shrink this way: keep the top-n of the last plan
                break
            S, share = S2, self._beam_share(rr.x)
        if S.sum() > n:
            keep = np.flatnonzero(S)[np.argsort(share[S])[::-1][:n]]
            S = np.zeros(N, bool)
            S[keep] = True
        return {"b": S.astype(float), "probes": probes}

    # ------------------------------------------------------------------ main thread
    def _register_probe(self, bt: np.ndarray, rr) -> None:
        """A probe at a superset (|T| > n): add its classical Benders cut (valid at any b̄)."""
        st = self.vc["support_tol"]
        self.counts["probe_subproblems"] += 1
        if rr.status == FEASIBLE:
            self.registry.add(bt, rr.phi)
            cut = optimality_cut(self.cp, rr.alpha, rr.beta, rr.gamma, bt, "opt_classical", st)
            if self._verify(cut, {"alpha": rr.alpha, "beta": rr.beta, "gamma": rr.gamma, "phi": rr.phi,
                                  "dual_optimal": True}):
                cut.provenance["source"] = "probe"
                self.master.add_cut(cut)
                self.counts["opt_probe"] += 1
        elif rr.status == INFEASIBLE:
            cut = feasibility_cut(self.cp, rr.alpha, rr.beta, rr.gamma, bt, "feas_classical", st)
            if self._verify(cut, {"alpha": rr.alpha, "beta": rr.beta, "gamma": rr.gamma}):
                cut.provenance["source"] = "probe"
                self.master.add_cut(cut)
                self.counts["feas_probe"] += 1

    def _absorb(self, out: dict, source: str, it: int) -> None:
        """Turn one worker result into verified cuts (main thread only)."""
        b, r = out["b"], out["res"]
        st = self.vc["support_tol"]
        self.times["sub"] += out["t_sub"]
        self.times["grow"] += out.get("t_grow", 0.0)
        self.times["mw"] += out.get("t_pareto", 0.0)
        self.counts["subproblems"] += 1
        if r.status == ERROR:
            raise RuntimeError(f"subproblem ERROR at b={_key(b)} ({r.solver_status})")
        self.seen[_key(b)] = (r.status, r.phi)
        self.registry.add(b, r.phi if r.status == FEASIBLE else np.inf)
        cuts: list[Cut] = []
        if r.status == FEASIBLE:
            if r.phi < self.UB:
                self.UB, self.best_b, self.best_x = r.phi, b.copy(), r.x.copy()
                self.counts["ub_improvements"] += 1
                self.best_cut = None
            classical = optimality_cut(self.cp, r.alpha, r.beta, r.gamma, b, "opt_classical", st)
            if not self._verify(classical, {"alpha": r.alpha, "beta": r.beta, "gamma": r.gamma, "phi": r.phi,
                                            "dual_optimal": True}):
                raise CutValidityError(f"classical optimality cut at b={_key(b)} failed verification")
            self.counts["opt_classical"] += 1
            cuts.append(classical)
            if self.best_b is not None and _key(b) == _key(self.best_b):
                self.best_cut = classical
            pr = out.get("pareto")
            if pr is not None and pr.status == FEASIBLE:
                pc = optimality_cut(self.cp, pr.alpha, pr.beta, pr.gamma, b, "opt_pareto", st)
                if self._verify(pc, {"alpha": pr.alpha, "beta": pr.beta, "gamma": pr.gamma, "phi": r.phi,
                                     "dual_optimal": False}):
                    self.counts["opt_pareto"] += 1
                    cuts.append(pc)
                    self.pareto_fail = 0
                else:
                    self.counts["pareto_invalid"] += 1
                    self.pareto_fail += 1
            elif out.get("t_pareto", 0.0) > 0:
                self.counts["pareto_timeout"] += 1
                self.pareto_fail += 1
            if self.pareto_fail >= self.c7["pareto"]["max_fail"] and self.pareto_on:
                self.pareto_on = False
                log.info("Pareto cuts switched off after %d consecutive failures", self.pareto_fail)
            new = self.bc["lam"] * self.b0 + (1.0 - self.bc["lam"]) * b
            if np.all((new > 0) & (new < 1)):
                self.b0 = new
        else:
            fc = feasibility_cut(self.cp, r.alpha, r.beta, r.gamma, b, "feas_classical", st)
            if self._verify(fc, {"alpha": r.alpha, "beta": r.beta, "gamma": r.gamma}):
                self.counts["feas_classical"] += 1
                cuts.append(fc)
            else:
                self.counts["no_good_fallback"] += 1
                ng = no_good_cut(b)
                if not self._verify(ng, {}):
                    raise CutValidityError(f"no-good cut at b={_key(b)} failed verification")
                cuts.append(ng)
        gr = out.get("grow")
        if gr is not None:
            for bt, rr in gr["probes"]:
                self._register_probe(bt, rr)
            T = np.flatnonzero(gr["T"])
            al, be, ga, phi_T, T_cert = gr["cert"]
            if gr["mode"] == "cover":
                cc = cover_cut(T, "feas_cover", b, {"size_T": int(T.size)})
                # the ray is checked on the FULL system at b = 1_T itself (certified additions
                # keep its Farkas value above the margin)
                if self._verify(cc, {"alpha": al, "beta": be, "gamma": ga}):
                    self.counts["feas_cover"] += 1
                    self.feas_support.append(cc.support_size)
                    cuts.append(cc)
                else:
                    self.counts["cover_invalid"] += 1
            else:
                theta = out["theta"]
                src = optimality_cut(self.cp, al, be, ga, T_cert.astype(float), "opt_classical", st)
                pc = cover_cut(T, "prune", b, {"theta": theta, "size_T": int(T.size)})
                if self._verify(pc, {"alpha": al, "beta": be, "gamma": ga, "theta": theta, "source_cut": src}):
                    self.counts["prune"] += 1
                    self.theta_min = min(self.theta_min, theta)
                    cuts.append(pc)
                else:
                    self.counts["prune_invalid"] += 1
            self.counts[f"grow_{gr['mode']}_size_sum"] += int(T.size)
        for c in cuts:
            c.provenance["source"] = source
            self.master.add_cut(c)
        self._log_iter(it, b, cuts, {"sub": out["t_sub"], "grow": out.get("t_grow", 0.0),
                                     "mw": out.get("t_pareto", 0.0)})

    def _run_batch(self, items: list[tuple[np.ndarray, str]], it: int) -> None:
        """Evaluate up to K beam sets in parallel, then absorb the results in order."""
        theta = self._theta()
        want_pareto = self.pareto_on
        futs = []
        for i, (b, src) in enumerate(items[: self.K]):
            futs.append((self.pools[i].submit(self._task, i, b, theta, want_pareto and i == 0), src))
        errors = []
        outs = []
        for f, src in futs:
            try:
                o = f.result()
                o["theta"] = theta
                outs.append((o, src))
            except TimeUp as e:
                errors.append(e)
        for o, src in outs:          # absorb whatever finished, even at the deadline
            self._absorb(o, src, it)
        if errors:
            raise errors[0]

    def _swaps(self, k: int) -> list[np.ndarray]:
        """I-3: dual-guided swaps around the incumbent."""
        if self.best_b is None or self.best_cut is None or k <= 0:
            return []
        S = self.best_b > 0.5
        g = self.best_cut.g
        share = self._beam_share(self.best_x)
        adds = [j for j in np.argsort(-g) if not S[j]]
        rems = [j for j in np.argsort(share) if S[j]]
        out = []
        for rank in range(len(adds) + len(rems)):
            for ri in range(min(rank + 1, len(rems))):
                ai = rank - ri
                if ai >= len(adds):
                    continue
                b = self.best_b.copy()
                b[rems[ri]], b[adds[ai]] = 0.0, 1.0
                key = _key(b)
                if key in self.seen or key in self.tried_swaps or self._cut_excludes(b):
                    continue
                self.tried_swaps.add(key)
                out.append(b)
                if len(out) >= k:
                    return out
            if rank > self.c7["swap_max_rank"]:
                break
        return out

    def _starts(self) -> list[tuple[np.ndarray, str]]:
        """Bound cut from all beams (as V1–V6) + the start plans (V1–V6 starts and G-4)."""
        N, n = self.cp.N, self.n
        t = time.perf_counter()
        r = all_beams(self.sub, self.cp, self.cfg, self.counts)     # C-1: offline cache
        self.times["sub"] += time.perf_counter() - t
        self.counts["bound_subproblems"] += 1
        starts = [(equispaced_beams(N, n), "start_equispaced")]
        csum = np.bincount(self.cp.gate_of_gated, weights=self.cp.c[self.cp.gated], minlength=N)
        b = np.zeros(N)
        b[np.argsort(csum)[:n]] = 1.0
        starts.append((b, "start_cheapest"))
        if r.status != FEASIBLE:
            self.counts["bound_cut_skipped_" + r.status] += 1
            return starts
        self._register_probe(np.ones(N), r)          # the V1–V6 bound cut, η ≥ Φ(1) − gᵀb
        if self.c7["start_lp_rounding"]:
            share = self._beam_share(r.x)
            b = np.zeros(N)
            b[np.argsort(-share)[:n]] = 1.0
            starts.append((b, "start_lp_rounding"))
        self._x_all = r.x
        return starts

    def run(self, time_limit: float | None = None, iter_limit: int | None = None) -> BendersResult:
        bc = self.bc
        time_limit = bc["time_limit"] if time_limit is None else time_limit
        iter_limit = bc["iter_limit"] if iter_limit is None else iter_limit
        self._start_clock(time_limit)
        status, it, stalls = "time_limit", 0, 0
        self._x_all = None
        try:
            starts = self._starts()
            greedy = None
            if self.c7["start_backward_greedy"] and self._x_all is not None:
                greedy = self.pools[self.K - 1].submit(self._greedy_task, self.K - 1, self._x_all)
            uniq, seen_k = [], set()
            for b, src in starts:
                if _key(b) not in seen_k:
                    seen_k.add(_key(b))
                    uniq.append((b, src))
            K0 = self.K - 1 if greedy is not None else self.K
            while uniq:
                batch, uniq = uniq[:max(1, K0)], uniq[max(1, K0):]
                self._run_batch(batch, 0)
            if greedy is not None:
                g = greedy.result()
                for bt, rr in g["probes"]:
                    self.counts["subproblems_greedy"] += 1
                    self._register_probe(bt, rr)
                if _key(g["b"]) not in self.seen:
                    self._run_batch([(g["b"], "start_greedy")], 0)
            while True:
                if self._remaining() <= 0:
                    break
                if it >= iter_limit:
                    status = "iter_limit"
                    break
                it += 1
                tm = time.perf_counter()
                try:
                    b, eta, lb = self.master.solve(max(self._remaining(), 1.0))
                    pool = self.master.pool(self.c7["pool_solutions"])
                except MasterInfeasible:
                    self.times["master"] += time.perf_counter() - tm
                    if np.isfinite(self.UB):
                        if not np.isfinite(self.theta_min):
                            raise RuntimeError("master infeasible although a feasible b is known and no "
                                               "prune cut exists: a cut is invalid")
                        self.LB = max(self.LB, min(self.theta_min, self.UB))
                        status = "optimal"        # every remaining b is pruned: incumbent within eps
                    else:
                        status, self.LB = "infeasible_instance", np.inf
                    break
                except RuntimeError as e:
                    if self._remaining() > 0:
                        raise
                    raise TimeUp("run deadline reached in the master") from e
                self.times["master"] += time.perf_counter() - tm
                self.LB = max(self.LB, min(lb, self.theta_min))
                if self._gap() <= bc["eps_gap"]:
                    status = "optimal"
                    self._log_iter(it, b, [], {"master": time.perf_counter() - tm})
                    break
                items: list[tuple[np.ndarray, str]] = []
                keys = set()
                for pb in [b] + [np.round(p) for p in pool]:
                    k = _key(pb)
                    if k not in self.seen and k not in keys:
                        keys.add(k)
                        items.append((pb, "master" if not items else "pool"))
                    if len(items) >= self.K:
                        break
                if _key(b) in self.seen:
                    stalls += 1
                    self.counts["repeated_bbar"] += 1
                    self.master.add_cut(self.repeat_cut(b))
                    if stalls >= bc["master_stall_limit"] and not items:
                        status = "stalled"
                        break
                for sb in self._swaps(self.K - len(items)):
                    items.append((sb, "swap"))
                if items:
                    self._run_batch(items, it)
        except TimeUp as e:
            log.info("time limit reached: %s", e)
            self.counts["stopped_by_deadline"] += 1
            status = "time_limit"
        finally:
            self.times["total"] = time.perf_counter() - self.t0
            for p in self.pools:
                p.shutdown(wait=True, cancel_futures=True)
            self._dispose_in_threads()
            self.master.dispose()
            self.sub.dispose()
        return BendersResult(status, self.variant, self.n, self.LB, self.UB, self._gap(), self.best_b,
                             self.best_x, it, self.history, self.counts, self.times, self.feas_support,
                             len(self.seen))

    def _dispose_in_threads(self) -> None:
        for s in self.workers + ([self.pareto_sub] if self.pareto_sub is not None else []):
            try:
                s.dispose()
            except Exception:  # noqa: BLE001 - disposal at shutdown must not mask the result
                pass
