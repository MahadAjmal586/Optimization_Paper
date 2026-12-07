"""LP and MIP models of Lin et al. (2016) in Gurobi.

Row generation keeps the Benders subproblem and the LP relaxation small. It is exact: a
restricted LP is a relaxation, and when no omitted row is violated its optimum is the
optimum of the full LP; zero duals on the omitted rows then give an optimal dual of (3).
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass

import gurobipy as gp
import numpy as np
import scipy.sparse as sp
from gurobipy import GRB

from .lin_data import LinData

_ENV = None
EPS = 1e-9


class OutOfTime(Exception):
    pass


def env():
    global _ENV
    if _ENV is None:
        _ENV = gp.Env(empty=True)
        _ENV.setParam("OutputFlag", 0)
        _ENV.start()
    return _ENV


class Res:
    """Solver resources; identical to the thesis runs unless overridden by a test."""
    def __init__(self, exp: dict, threads: int | None = None):
        self.threads = threads or max(1, math.floor(exp["cpu_fraction"] * os.cpu_count()))
        self.seed, self.mip_gap, self.nodefile = exp["seed"], exp["mip_gap"], exp["nodefile_start"]
        self.soft_mem = exp.get("soft_mem_limit_gb")
        self.mem_hits = 0

    def check(self, m: gp.Model) -> None:
        """Count solves stopped by the memory cap (they keep their best solution, if any)."""
        if m.Status == GRB.MEM_LIMIT:
            self.mem_hits += 1

    def model(self, name: str, **params) -> gp.Model:
        m = gp.Model(name, env=env())
        m.setParam("Threads", self.threads)
        m.setParam("Seed", self.seed)
        if self.soft_mem:
            m.setParam("SoftMemLimit", self.soft_mem)
        for k, v in params.items():
            m.setParam(k, v)
        return m


class Active:
    """Rows currently in the restricted LPs (shared within one run)."""
    def __init__(self, d: LinData, rg: dict):
        self.d, self.rg = d, rg
        self.T = np.zeros(d.T.shape[0], bool)
        self.O = np.zeros(d.O.shape[0], bool)
        rt = np.asarray(d.T.sum(axis=1)).ravel()
        k = min(rg["seed_T"] // 2, rt.size)
        self.T[np.argsort(rt)[:k]] = self.T[np.argsort(rt)[-k:]] = True
        ro = np.asarray(d.O.sum(axis=1)).ravel()
        self.O[np.argsort(ro)[-min(rg["seed_O"], ro.size):]] = True
        self.H = np.zeros(d.H.shape[0], bool)
        if self.H.size:
            rh = np.asarray(d.H.sum(axis=1)).ravel() / d.hq
            self.H[np.argsort(rh)[-min(rg["seed_H"], rh.size):]] = True

    def all_rows(self):
        """Every row active: the LP relaxation is then solved once, without generation."""
        self.T[:] = True
        self.O[:] = True
        self.H[:] = True
        return self

    def update(self, DT, DO, zp, zm, DH) -> int:
        """Add the most violated omitted rows; return how many were added."""
        p, tol = self.d.p, self.rg["viol_tol"]
        vT = np.max([DT - p["theta_u"] - zp, p["theta_l"] - zm - DT, p["Lv"] - DT, DT - p["Uv"]], axis=0)
        vO = DO - p["phi"]
        nT = np.flatnonzero((vT > tol) & ~self.T)
        nO = np.flatnonzero((vO > tol) & ~self.O)
        nT = nT[np.argsort(vT[nT])[::-1][: self.rg["add_T"]]]
        nO = nO[np.argsort(vO[nO])[::-1][: self.rg["add_O"]]]
        vH = DH - self.d.hq
        nH = np.flatnonzero((vH > tol) & ~self.H)
        nH = nH[np.argsort(vH[nH])[::-1][: self.rg["add_H"]]]
        self.T[nT] = True
        self.O[nO] = True
        self.H[nH] = True
        return nT.size + nO.size + nH.size


def _add_rows(m, v, TA, OA, p, extra: int, nc: int, HA=None, hq=None):
    """Rows over v = [x, extra, zp, zm, y, D], with the D_v variables of (2f).
    Returns (zp row, zm row, OAR row, hard row) constraint handles."""
    nT, nO = TA.shape[0], OA.shape[0]
    n_v = nc + extra + 2 + nO + nT
    ix, iy, iD = nc + extra, nc + extra + 2, nc + extra + 2 + nO
    I = sp.identity(nT, format="csr")
    left = sp.csr_matrix((nT, n_v - nc - nT))
    m.addMConstr(sp.hstack([TA, left, -I], format="csr"), v, "=", np.zeros(nT))                  # (2f)
    def single(col):
        e = sp.csr_matrix((np.ones(nT), (np.arange(nT), np.full(nT, col))), shape=(nT, n_v))
        D = sp.csr_matrix((np.ones(nT), (np.arange(nT), iD + np.arange(nT))), shape=(nT, n_v))
        return e, D
    e1, D1 = single(ix)
    e2, D2 = single(ix + 1)
    c1 = m.addMConstr((e1 - D1).tocsr(), v, ">", np.full(nT, -p["theta_u"]))                     # (2b)
    c2 = m.addMConstr((e2 + D2).tocsr(), v, ">", np.full(nT, p["theta_l"]))                      # (2c)
    Y = sp.csr_matrix((np.ones(nO), (np.arange(nO), iy + np.arange(nO))), shape=(nO, n_v))
    X = sp.hstack([OA, sp.csr_matrix((nO, n_v - nc))], format="csr")
    c3 = m.addMConstr((Y - X).tocsr(), v, ">", np.full(nO, -p["phi"]))                           # (2d)
    c4 = None
    if HA is not None and HA.shape[0]:
        c4 = m.addMConstr(sp.hstack([HA, sp.csr_matrix((HA.shape[0], n_v - nc))], format="csr"), v, "<", hq)   # thesis G w <= q
    return c1, c2, c3, c4


@dataclass
class SubRes:
    feasible: bool
    h: float = np.inf
    x: np.ndarray | None = None
    b: float = 0.0
    c: np.ndarray | None = None
    gap_check: float = 0.0


class Subproblem:
    """The LP behind (3) for fixed psi; returns h(psi) and the cut data b, c of (5)."""
    def __init__(self, d: LinData, act: Active, res: Res):
        self.d, self.act, self.res = d, act, res
        self.n_solves = 0

    def solve(self, psi: np.ndarray, deadline: float) -> SubRes:
        d, p, act = self.d, self.d.p, self.act
        self.n_solves += 1
        cols = np.flatnonzero(psi[d.beam_of_col] > EPS)
        if cols.size == 0:
            return SubRes(False)
        Tc, Oc, Hc = d.Tc[:, cols].tocsr(), d.Oc[:, cols].tocsr(), d.Hc[:, cols].tocsr()
        ub = psi[d.beam_of_col[cols]]
        while True:
            left = deadline - time.perf_counter()
            if left <= 0:
                raise OutOfTime
            aT, aO, aH = np.flatnonzero(act.T), np.flatnonzero(act.O), np.flatnonzero(act.H)
            nT, nO, nc = aT.size, aO.size, cols.size
            m = self.res.model("sub", TimeLimit=left, DualReductions=0)
            v = m.addMVar(nc + 2 + nO + nT,
                          lb=np.r_[np.zeros(nc + 2 + nO), np.full(nT, p["Lv"])],
                          ub=np.r_[ub, np.full(2 + nO, GRB.INFINITY), np.full(nT, p["Uv"])],
                          obj=np.r_[np.zeros(nc), p["lam_plus"], p["lam_minus"], p["lam_s"] * d.oar_w[aO], np.zeros(nT)])
            c1, c2, c3, c4 = _add_rows(m, v, Tc[aT], Oc[aO], p, 0, nc, Hc[aH], d.hq[aH])
            m.optimize()
            self.res.check(m)
            if m.Status == GRB.INFEASIBLE:
                m.dispose()
                return SubRes(False)
            if m.Status != GRB.OPTIMAL:
                m.dispose()
                raise OutOfTime
            X = v.X
            xv, zp, zm = X[:nc], X[nc], X[nc + 1]
            DT, DO = Tc @ xv, Oc @ xv
            if act.update(DT, DO, zp, zm, Hc @ xv) == 0:
                break
            m.dispose()
        rc = np.asarray(v.RC)[nc + 2 + nO:]
        mp, mm, mu = (np.maximum(np.asarray(c1.Pi), 0.0), np.maximum(np.asarray(c2.Pi), 0.0),
                      np.maximum(np.asarray(c3.Pi), 0.0))
        sm, sp_ = np.maximum(rc, 0.0), np.maximum(-rc, 0.0)        # duals of the D bounds (2e)
        rho = np.maximum(-np.asarray(c4.Pi), 0.0) if c4 is not None else np.zeros(0)   # hard rows
        h = m.ObjVal
        m.dispose()
        # numerical projection onto (3b)-(3d), so that the cut stays valid
        mp = mp * min(1.0, p["lam_plus"] / max(mp.sum(), EPS))
        mm = mm * min(1.0, p["lam_minus"] / max(mm.sum(), EPS))
        mu = np.minimum(mu, p["lam_s"] * d.oar_w[aO])
        rT, rO = np.zeros(d.T.shape[0]), np.zeros(d.O.shape[0])
        rT[aT] = -sp_ + sm - mp + mm
        rO[aO] = mu
        rH = np.zeros(d.H.shape[0])
        if rho.size:
            rH[aH] = rho
        pi = np.maximum(d.Tt @ rT - d.Ot @ rO - d.Ht @ rH, 0.0)   # smallest feasible pi (Lemma 1)
        c = np.bincount(d.beam_of_col, pi, d.N)
        b = -p["theta_u"] * mp.sum() + p["theta_l"] * mm.sum() + p["Lv"] * sm.sum() \
            - p["Uv"] * sp_.sum() - p["phi"] * mu.sum()\
            - (d.hq[aH] @ rho if rho.size else 0.0)
        x = np.zeros(d.nw)
        x[cols] = xv
        return SubRes(True, h, x, b, c, abs(b - c @ psi - h) / max(1.0, abs(h)))


class RelaxLP:
    """LP relaxation of model (2) with psi_a = 0 on the eliminated angles (Figs. 1 and 3)."""
    def __init__(self, d: LinData, act: Active, res: Res, n: int):
        self.d, self.act, self.res, self.n = d, act, res, n
        self.link = sp.hstack([-sp.identity(d.nw, format="csr"),
                               sp.csr_matrix((np.ones(d.nw), (np.arange(d.nw), d.beam_of_col)), shape=(d.nw, d.N))],
                              format="csr")

    def solve(self, eliminated: np.ndarray, deadline: float):
        d, p, act, N = self.d, self.d.p, self.act, self.d.N
        while True:
            left = deadline - time.perf_counter()
            if left <= 0:
                raise OutOfTime
            aT, aO, aH = np.flatnonzero(act.T), np.flatnonzero(act.O), np.flatnonzero(act.H)
            nT, nO, nw = aT.size, aO.size, d.nw
            m = self.res.model("relax", TimeLimit=left, Method=2, Crossover=0, PreDual=1)
            ubpsi = np.where(eliminated, 0.0, 1.0)
            v = m.addMVar(nw + N + 2 + nO + nT,
                          lb=np.r_[np.zeros(nw + N + 2 + nO), np.full(nT, p["Lv"])],
                          ub=np.r_[np.ones(nw), ubpsi, np.full(2 + nO, GRB.INFINITY), np.full(nT, p["Uv"])],
                          obj=np.r_[np.zeros(nw + N), p["lam_plus"], p["lam_minus"], p["lam_s"] * d.oar_w[aO], np.zeros(nT)])
            _add_rows(m, v, d.T[aT], d.O[aO], p, N, nw, d.H[aH], d.hq[aH])
            pad = sp.csr_matrix((nw, 2 + nO + nT))
            m.addMConstr(sp.hstack([self.link, pad], format="csr"), v, ">", np.zeros(nw))
            card = sp.hstack([sp.csr_matrix((1, nw)), sp.csr_matrix(np.ones((1, N))), sp.csr_matrix((1, 2 + nO + nT))], format="csr")
            m.addMConstr(card, v, "=" if p.get("exact_cardinality") else "<", np.array([self.n], float))
            m.optimize()
            self.res.check(m)
            if m.Status == GRB.INFEASIBLE:
                m.dispose()
                return None
            if m.Status != GRB.OPTIMAL:
                m.dispose()
                raise OutOfTime
            X, obj = v.X, m.ObjVal
            m.dispose()
            x, psi, zp, zm = X[:nw], X[nw:nw + N], X[nw + N], X[nw + N + 1]
            if act.update(d.T @ x, d.O @ x, zp, zm, d.H @ x) == 0:
                return obj, psi, x


class Master:
    """Restricted master (7); psi continuous in phase 1 (McDaniel & Devine)."""
    def __init__(self, d: LinData, res: Res, n: int):
        self.d, self.res, self.n = d, res, n
        self.m = res.model("master", MIPGap=0.0, MIPGapAbs=1e-9, IntFeasTol=1e-9, FeasibilityTol=1e-9)
        self.psi = self.m.addMVar(d.N, lb=0.0, ub=1.0)
        self.W = self.m.addVar(lb=0.0, obj=1.0)
        if d.p.get("exact_cardinality"):
            self.m.addConstr(self.psi.sum() == n)
        else:
            self.m.addConstr(self.psi.sum() <= n)
        self.W1 = None
        self.cuts = []

    def set_integer(self, W1: float):
        """Phase 2: integer psi; W >= W_LP is the bound W1 of Lemma 2."""
        self.psi.vtype = GRB.BINARY
        self.W1 = W1
        self.W.lb = W1

    def cut_terms(self, b, c):
        """Return (b, c) of (6) when W1 is known, else of (5)."""
        if self.W1 is not None:
            c = np.minimum(c, max(b - self.W1, 0.0))
        return b, c

    def add_opt(self, b, c):
        b, c = self.cut_terms(b, c)
        self.m.addConstr(self.W + c @ self.psi >= b)
        self.cuts.append(("opt", b, c))

    def nogood(self, delta):
        """Lhs and rhs of (4c), in the form sum (1-2 delta_a) psi_a >= 1 - sum delta_a."""
        return 1.0 - 2.0 * delta, 1.0 - float(delta.sum())

    def add_nogood(self, delta):
        co, r = self.nogood(delta)
        self.m.addConstr(co @ self.psi >= r)
        self.cuts.append(("feas", r, co))

    def solve(self, deadline: float):
        left = deadline - time.perf_counter()
        if left <= 0:
            raise OutOfTime
        self.m.Params.TimeLimit = left
        self.m.optimize()
        self.res.check(self.m)
        if self.m.Status == GRB.INFEASIBLE:
            return None
        if self.m.Status != GRB.OPTIMAL:
            raise OutOfTime
        return self.m.ObjVal, self.psi.X.copy()


class FullMIP:
    """Model (2) solved directly, keeping the D_v variables as the paper does."""
    def __init__(self, d: LinData, res: Res, n: int, act: Active):
        self.d, self.res, self.n = d, res, n
        self.add_H = act.rg["add_H"]
        self.tol = act.rg["viol_tol"]
        self.in_model = act.H.copy()      # the other hard rows are enforced lazily (exact)
        p, nT, nO, nw, N = d.p, d.T.shape[0], d.O.shape[0], d.nw, d.N
        m = res.model("full", MIPGap=res.mip_gap, NodefileStart=res.nodefile)
        self.m = m
        self.x = m.addMVar(nw, lb=0.0, ub=1.0)
        self.psi = m.addMVar(N, vtype=GRB.BINARY)
        self.zp = m.addMVar(1, lb=0.0, obj=p["lam_plus"])
        self.zm = m.addMVar(1, lb=0.0, obj=p["lam_minus"])
        self.y = m.addMVar(nO, lb=0.0, obj=p["lam_s"] * d.oar_w)
        self.D = m.addMVar(nT, lb=p["Lv"], ub=p["Uv"])
        I = sp.identity(nT, format="csr")
        V = gp.hstack([self.x, self.D])
        m.addMConstr(sp.hstack([d.T, -I], format="csr"), V, "=", np.zeros(nT))         # (2f)
        m.addConstr(self.zp - self.D >= -p["theta_u"])                                 # (2b)
        m.addConstr(self.zm + self.D >= p["theta_l"])                                  # (2c)
        W = gp.hstack([self.x, self.y])
        m.addMConstr(sp.hstack([-d.O, sp.identity(nO, format="csr")], format="csr"), W, ">", np.full(nO, -p["phi"]))  # (2d)
        L = gp.hstack([self.x, self.psi])
        link = sp.hstack([sp.identity(nw, format="csr"),
                          -sp.csr_matrix((np.ones(nw), (np.arange(nw), d.beam_of_col)), shape=(nw, N))], format="csr")
        m.addMConstr(link, L, "<", np.zeros(nw))                                       # (2h)
        if p.get("exact_cardinality"):
            m.addConstr(self.psi.sum() == n)                                           # thesis Σb = n
        else:
            m.addConstr(self.psi.sum() <= n)                                           # (2g)
        if self.in_model.any():
            m.addMConstr(d.H[self.in_model], self.x, "<", d.hq[self.in_model])
        self.xl = self.x.tolist()
        self.local = None

    def set_eliminated(self, mask):
        self.psi.ub = np.where(mask, 0.0, 1.0)

    def set_start(self, x, psi):
        d, p = self.d, self.d.p
        DT = d.T @ x
        self.x.Start, self.psi.Start, self.D.Start = x, psi, DT
        self.zp.Start = np.array([max(0.0, float((DT - p["theta_u"]).max()))])
        self.zm.Start = np.array([max(0.0, float((p["theta_l"] - DT).max()))])
        self.y.Start = np.maximum(d.O @ x - p["phi"], 0.0)

    def delta(self, ref):
        return (1.0 - ref) @ self.psi

    def set_local(self, ref, k):
        if self.local is not None:
            self.m.remove(self.local)
        self.local = self.m.addConstr(self.delta(ref) <= k)                            # (8), left branch

    def add_right(self, ref, k):
        self.m.addConstr(self.delta(ref) >= k + 1)                                     # right branch

    def solve(self, time_limit: float):
        """Return (solved, proven_empty, obj, psi, x, bound)."""
        self.m.Params.TimeLimit = max(time_limit, 1.0)
        d, pending = self.d, []

        def cb(model, where):
            if where != GRB.Callback.MIPSOL:
                return
            viol = d.H @ model.cbGetSolution(self.x) - d.hq
            idx = np.flatnonzero((viol > self.tol) & ~self.in_model)
            for i in idx[np.argsort(viol[idx])[::-1][: self.add_H]]:
                r = d.H.getrow(i)
                model.cbLazy(gp.LinExpr(r.data.tolist(), [self.xl[j] for j in r.indices]) <= d.hq[i])
                self.in_model[i] = True
                pending.append(i)

        if d.H.shape[0]:
            self.m.Params.LazyConstraints = 1
            self.m.optimize(cb)
        else:
            self.m.optimize()
        self.res.check(self.m)
        st = self.m.Status
        if st == GRB.INFEASIBLE:
            return True, True, np.inf, None, None, np.inf
        bound = self.m.ObjBound if self.m.SolCount or st == GRB.TIME_LIMIT else 0.0
        if self.m.SolCount == 0:
            self._keep(pending)
            return False, False, np.inf, None, None, bound
        out = st == GRB.OPTIMAL, False, self.m.ObjVal, np.round(self.psi.X), self.x.X.copy(), bound
        self._keep(pending)
        return out

    def _keep(self, pending):
        """Lazy rows are not retained between solves, so make them ordinary rows."""
        if pending:
            i = np.array(pending)
            self.m.addMConstr(self.d.H[i], self.x, "<", self.d.hq[i])
            self.m.update()

    def dispose(self):
        self.m.dispose()
