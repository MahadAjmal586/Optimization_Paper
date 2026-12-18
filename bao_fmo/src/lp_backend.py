"""LP / MILP layer on Gurobi (default) or IBM CPLEX (spec §3 tech stack).

Every LP in the package — the persistent subproblem (3.4.1), the IIS subsystems
(§5.6) and the calibration LPs (§3.5, §5.2) — is built through `make_lp`; the
master (3.4.2) and the monolithic model (3.3.1) through `MIP`. The solver is
`solver.backend` in the config; its parameters come from the `<backend>.<role>`
section (Gurobi parameter names, or dotted CPLEX parameter paths such as
`preprocessing.presolve`). Both backends use `solver.cpu_fraction` of the CPU
threads. If the solver is missing or size-limited, `check_backend` raises (spec §8).

Rows are added in named blocks of a single sense (">=" or "<="). For each block
the backend returns RAW row multipliers: `duals(block)` at an optimum and
`farkas(block)` (Gurobi `FarkasDual`, CPLEX `dual_farkas`) when infeasible.
Their signs are derived by farkas.calibrate(), never assumed.
"""

from __future__ import annotations

import logging
import math
import threading
import os
from functools import reduce

import numpy as np
import scipy.sparse as sp

log = logging.getLogger(__name__)

OPTIMAL, INFEASIBLE = "OPTIMAL", "INFEASIBLE"
BACKENDS = ("gurobi", "cplex")


class BackendUnavailable(RuntimeError):
    """The solver cannot be imported, or is a size-limited licence / edition."""


def backend_name(cfg: dict) -> str:
    b = cfg["solver"]["backend"]
    if b not in BACKENDS:
        raise ValueError(f"solver.backend must be one of {BACKENDS}, got {b!r}")
    return b


def n_threads(cfg: dict) -> int:
    """Threads given to the solver: floor(cpu_fraction · #CPUs), at least 1.
    `solver.threads_override` (set per worker by V7's parallel evaluation) wins when present."""
    ov = cfg["solver"].get("threads_override")
    if ov:
        return int(ov)
    return max(1, math.floor(cfg["solver"]["cpu_fraction"] * (os.cpu_count() or 1)))


def solver_version(cfg: dict) -> str:
    if backend_name(cfg) == "gurobi":
        gp = _import_gurobi()
        return "gurobi " + ".".join(map(str, gp.gurobi.version()))
    cplex = _import_cplex()
    with cplex.Cplex() as c:
        return "cplex " + c.get_version()


def check_backend(cfg: dict) -> None:
    """Fail fast if the solver cannot solve real-size LPs (missing package, the pip
    Gurobi restricted licence capped at 2000 variables, or the pip CPLEX Community
    Edition capped at 1000), instead of failing mid-calibration."""
    n = 3000                                      # above both size caps
    if backend_name(cfg) == "gurobi":
        gp = _import_gurobi()
        try:
            with gp.Model(env=_gurobi_env()) as m:
                x = m.addMVar(n, lb=0.0, obj=1.0)
                m.addConstr(x.sum() >= 1.0)
                m.optimize()
        except gp.GurobiError as e:
            raise BackendUnavailable(
                f"Gurobi cannot solve real patients ({e}). The pip 'gurobipy' licence is size-limited: "
                f"install the free academic licence (grbgetkey) to ~/gurobi.lic.") from e
        return
    cplex = _import_cplex()
    with cplex.Cplex() as c:
        _cplex_silence(c)
        c.variables.add(obj=[1.0] * n, lb=[0.0] * n)
        c.linear_constraints.add(lin_expr=[[list(range(n)), [1.0] * n]], senses="G", rhs=[1.0])
        try:
            c.solve()
        except cplex.exceptions.CplexError as e:
            raise BackendUnavailable(
                f"CPLEX cannot solve real patients ({e}). The pip 'cplex' package is the size-limited "
                f"Community Edition: install the full CPLEX Optimization Studio (free via the IBM "
                f"Academic Initiative) and its Python API.") from e


def make_lp(cfg: dict, role: str, n: int, lb, ub, name: str = "lp"):
    """New LP with n variables lb ≤ x ≤ ub; `role` selects the parameter set
    ('subproblem', 'fallback' or 'calibration')."""
    lb = np.broadcast_to(np.asarray(lb, float), (n,)).copy()
    ub = np.broadcast_to(np.asarray(ub, float), (n,)).copy()
    cls = GurobiLP if backend_name(cfg) == "gurobi" else CplexLP
    return cls(cfg, role, n, lb, ub, name)


def MIP(cfg: dict, role: str, lb, ub, integer, name: str = "mip"):
    """Small MILP for the master (3.4.2) and the monolithic model (3.3.1):
    continuous/integer columns, rows added in `<=`/`>=` blocks, solved to the gap
    tolerances of the `role` parameter set."""
    cls = GurobiMIP if backend_name(cfg) == "gurobi" else CplexMIP
    return cls(cfg, role, lb, ub, integer, name)


# =========================================================================== Gurobi
_GRB_LOCAL = threading.local()


def _import_gurobi():
    try:
        import gurobipy
    except ImportError as e:
        raise BackendUnavailable(f"gurobipy not importable: {e}") from e
    return gurobipy


def _gurobi_env():
    """One silent Gurobi environment per thread (Gurobi environments are not thread-safe;
    V7 evaluates subproblems in worker threads, each with its own environment)."""
    env = getattr(_GRB_LOCAL, "env", None)
    if env is None:
        gp = _import_gurobi()
        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 0)
        env.start()
        _GRB_LOCAL.env = env
    return env


def _gurobi_model(cfg: dict, role: str, name: str):
    """Model with the `gurobi.<role>` parameters plus the seed and thread count."""
    gp = _import_gurobi()
    m = gp.Model(name, env=_gurobi_env())
    for k, v in cfg["gurobi"][role].items():
        m.setParam(k, v)
    m.setParam("Seed", cfg["solver"]["seed"])
    m.setParam("Threads", n_threads(cfg))
    return m, gp


def _grb_status_name(gp, code: int) -> str:
    names = {getattr(gp.GRB.Status, a): a for a in dir(gp.GRB.Status) if a.isupper()}
    return names.get(code, str(code))


def _grb_sense(gp, sense: str):
    return gp.GRB.GREATER_EQUAL if sense == ">=" else gp.GRB.LESS_EQUAL


class GurobiLP:
    """Persistent Gurobi LP with row blocks (warm-started across re-solves)."""
    backend = "gurobi"

    def __init__(self, cfg, role, n, lb, ub, name):
        m, gp = _gurobi_model(cfg, role, name)
        self.gp, self.m, self.n = gp, m, n
        self.inf = gp.GRB.INFINITY
        self.time_limit = m.Params.TimeLimit            # the role's limit, restored after overrides
        self._x = m.addMVar(n, lb=self._inf(lb), ub=self._inf(ub))
        self.blocks: dict[str, list[np.ndarray]] = {}     # block → list of row-index arrays
        self.cons: dict[str, list] = {}                   # block → list of MConstr (same order)
        self.n_rows = 0
        self._ray: dict[str, np.ndarray] = {}

    def _inf(self, v):
        return np.clip(np.asarray(v, float), -self.inf, self.inf)

    def add_block(self, name, M, sense, rhs):
        M = sp.csr_matrix(M, dtype=float)
        k = M.shape[0]
        mc = self.m.addMConstr(M, self._x, _grb_sense(self.gp, sense), self._inf(np.ravel(rhs)))
        self.m.update()
        rows = np.arange(self.n_rows, self.n_rows + k)
        self.n_rows += k
        self.blocks.setdefault(name, []).append(rows)   # rows appended to an existing block (row generation)
        self.cons.setdefault(name, []).append(mc)

    def _block_attr(self, name, attr):
        return np.concatenate([np.atleast_1d(np.asarray(mc.getAttr(attr), float)) for mc in self.cons[name]])

    def set_rhs(self, name, rhs):
        rhs = np.atleast_1d(self._inf(rhs))
        i = 0
        for mc in self.cons[name]:
            k = mc.shape[0]
            mc.RHS = rhs[i:i + k]
            i += k

    def set_objective(self, c, maximize=False):
        self._x.Obj = np.asarray(c, float)
        self.m.ModelSense = self.gp.GRB.MAXIMIZE if maximize else self.gp.GRB.MINIMIZE

    def solve(self):
        self._ray = {}
        self.m.optimize()
        st = self.m.Status
        S = self.gp.GRB.Status
        if st == S.OPTIMAL:
            return OPTIMAL
        if st == S.INFEASIBLE:
            return INFEASIBLE
        return f"OTHER:gurobi_{_grb_status_name(self.gp, st)}"

    def objective(self):
        return float(self.m.ObjVal)

    def x(self):
        return np.asarray(self._x.X, float)

    def duals(self, name):
        return self._block_attr(name, "Pi")

    def farkas(self, name):
        if name not in self._ray:
            self._ray[name] = self._block_attr(name, "FarkasDual")
        return self._ray[name]

    def has_ray(self):
        """True if Gurobi holds a Farkas certificate (needs InfUnbdInfo=1 and an INFEASIBLE status)."""
        try:
            for k in self.cons:
                self.farkas(k)
            return bool(self.cons)
        except (self.gp.GurobiError, AttributeError):
            return False

    def set_ub(self, ub):
        self._x.UB = self._inf(ub)

    def set_time_limit(self, seconds):
        self.m.Params.TimeLimit = self.time_limit if seconds is None else max(float(seconds), 0.0)

    def kappa(self):
        try:
            return float(self.m.KappaExact)
        except (self.gp.GurobiError, AttributeError):
            return None

    def compute_iis(self, time_limit: float) -> tuple[dict, bool]:
        """Gurobi computeIIS on the linear rows (Path B); variable bounds are forced into the
        IIS so that, as with the CPLEX conflict refiner, only rows are filtered. Returns row
        membership per block and whether the IIS was proven minimal (IISMinimal)."""
        self._x.IISLBForce = 1
        self._x.IISUBForce = 1
        self.set_time_limit(time_limit)
        try:
            self.m.computeIIS()
            minimal = bool(self.m.IISMinimal)
            member = {k: self._block_attr(k, "IISConstr") > 0.5 for k in self.cons}
        finally:
            self.set_time_limit(None)
            self._x.IISLBForce = -1
            self._x.IISUBForce = -1
        return member, minimal

    def dispose(self):
        self.m.dispose()


class GurobiMIP:
    """Gurobi MILP wrapper (see `MIP`)."""
    backend = "gurobi"

    def __init__(self, cfg: dict, role: str, lb, ub, integer, name: str = "mip") -> None:
        m, gp = _gurobi_model(cfg, role, name)
        self.gp, self.m, self.name = gp, m, name
        lb, ub = np.asarray(lb, float), np.asarray(ub, float)
        integer = np.asarray(integer, bool)
        self.n = lb.size
        self.n_rows = 0
        self.time_limit = m.Params.TimeLimit
        binary = np.all(ub[integer] <= 1)
        vtype = np.where(integer, gp.GRB.BINARY if binary else gp.GRB.INTEGER, gp.GRB.CONTINUOUS)
        inf = gp.GRB.INFINITY
        self.x = m.addMVar(self.n, lb=np.clip(lb, -inf, inf), ub=np.clip(ub, -inf, inf), vtype=vtype)
        m.ModelSense = gp.GRB.MINIMIZE
        self.status = None

    def add_rows(self, M, sense: str, rhs) -> None:
        """Append rows M x (sense) rhs."""
        M = sp.csr_matrix(M, dtype=float)
        self.m.addMConstr(M, self.x, _grb_sense(self.gp, sense), np.asarray(rhs, float).ravel())
        self.n_rows += M.shape[0]

    def set_objective(self, c) -> None:
        self.x.Obj = np.asarray(c, float)

    def set_time_limit(self, seconds: float | None) -> None:
        self.m.Params.TimeLimit = self.time_limit if seconds is None else max(float(seconds), 0.0)

    def solve(self) -> dict:
        """Returns status (OPTIMAL | INFEASIBLE | TIME_LIMIT | OTHER:...), x, objective, bound."""
        self.m.optimize()
        st, S = self.m.Status, self.gp.GRB.Status
        if st == S.OPTIMAL:
            status = OPTIMAL
        elif st == S.INFEASIBLE:
            status = INFEASIBLE
        elif st == S.TIME_LIMIT:
            status = "TIME_LIMIT"
        else:
            status = f"OTHER:gurobi_{_grb_status_name(self.gp, st)}"
        has_x = self.m.SolCount > 0
        self.status = status
        return {"status": status, "x": np.asarray(self.x.X, float) if has_x else None,
                "obj": float(self.m.ObjVal) if has_x else float("inf"),
                "bound": float(self.m.ObjBound) if status != INFEASIBLE else float("inf")}

    def pool(self, k: int) -> list[np.ndarray]:
        """Up to k solutions from Gurobi's solution pool of the last solve (best first).
        Used by V7 to evaluate several master proposals per iteration (I-3)."""
        out = []
        for i in range(min(int(k), int(self.m.SolCount))):
            self.m.Params.SolutionNumber = i
            out.append(np.asarray(self.x.Xn, float))
        return out

    def dispose(self) -> None:
        self.m.dispose()


# =========================================================================== CPLEX
def _import_cplex():
    try:
        import cplex
    except ImportError as e:
        raise BackendUnavailable(f"cplex not importable: {e}") from e
    return cplex


def _cplex_silence(c) -> None:
    c.set_log_stream(None)
    c.set_results_stream(None)
    c.set_warning_stream(None)


def _cplex_apply_params(c, cfg: dict, role: str) -> None:
    """Set the `cplex.<role>` parameters (dotted paths) plus the seed and thread count."""
    for path, v in cfg["cplex"][role].items():
        reduce(getattr, path.split("."), c.parameters).set(v)
    c.parameters.randomseed.set(cfg["solver"]["seed"])
    c.parameters.threads.set(n_threads(cfg))


def _rows(M: sp.csr_matrix) -> list:
    """CSR rows as CPLEX [indices, values] pairs."""
    ip, ind, val = M.indptr, M.indices.tolist(), M.data.tolist()
    return [[ind[ip[r]:ip[r + 1]], val[ip[r]:ip[r + 1]]] for r in range(M.shape[0])]


class CplexLP:
    """Persistent CPLEX LP with row blocks (warm-started across re-solves)."""
    backend = "cplex"

    def __init__(self, cfg, role, n, lb, ub, name):
        cplex = _import_cplex()
        self.cplex = cplex
        c = cplex.Cplex()
        _cplex_silence(c)
        c.set_problem_name(name)
        _cplex_apply_params(c, cfg, role)
        self.inf = cplex.infinity
        c.variables.add(lb=self._inf(lb).tolist(), ub=self._inf(ub).tolist())
        self.c, self.n = c, n
        self.blocks: dict[str, list[np.ndarray]] = {}     # block → list of row-index arrays
        self.n_rows = 0
        self._ray = None

    def _inf(self, v):
        return np.clip(np.asarray(v, float), -self.inf, self.inf)

    def add_block(self, name, M, sense, rhs):
        M = sp.csr_matrix(M, dtype=float)
        k = M.shape[0]
        self.c.linear_constraints.add(lin_expr=_rows(M), senses=("G" if sense == ">=" else "L") * k,
                                      rhs=self._inf(rhs).tolist())
        rows = np.arange(self.n_rows, self.n_rows + k)
        self.n_rows += k
        self.blocks.setdefault(name, []).append(rows)   # rows appended to an existing block (row generation)

    def _block_rows(self, name):
        return np.concatenate(self.blocks[name])

    def set_rhs(self, name, rhs):
        rows = self._block_rows(name)
        self.c.linear_constraints.set_rhs(list(zip(rows.tolist(), self._inf(rhs).tolist())))

    def set_objective(self, c, maximize=False):
        self.c.objective.set_linear(list(enumerate(np.asarray(c, float).tolist())))
        s = self.c.objective.sense
        self.c.objective.set_sense(s.maximize if maximize else s.minimize)

    def solve(self):
        self._ray = None
        self.c.solve()
        st = self.c.solution.get_status()
        S = self.c.solution.status
        if st == S.optimal:
            return OPTIMAL
        if st == S.infeasible:
            return INFEASIBLE
        return f"OTHER:cplex_{self.c.solution.get_status_string()}"

    def objective(self):
        return float(self.c.solution.get_objective_value())

    def x(self):
        return np.asarray(self.c.solution.get_values(), float)

    def duals(self, name):
        return np.asarray(self.c.solution.get_dual_values(self._block_rows(name).tolist()), float)

    def _farkas_all(self):
        if self._ray is None:
            y, _ = self.c.solution.advanced.dual_farkas()
            self._ray = np.asarray(y, float)
        return self._ray

    def farkas(self, name):
        return self._farkas_all()[self._block_rows(name)]

    def has_ray(self):
        """True if CPLEX holds a Farkas certificate (dual simplex proved infeasibility)."""
        try:
            self._farkas_all()
            return True
        except self.cplex.exceptions.CplexError:
            return False

    def set_ub(self, ub):
        self.c.variables.set_upper_bounds(list(enumerate(self._inf(ub).tolist())))

    def set_time_limit(self, seconds):
        if seconds is None:
            self.c.parameters.timelimit.reset()
        else:
            self.c.parameters.timelimit.set(max(float(seconds), 0.0))

    def kappa(self):
        try:
            return float(self.c.solution.get_float_quality(self.c.solution.quality_metric.exact_kappa))
        except self.cplex.exceptions.CplexError:
            return None

    def compute_iis(self, time_limit: float) -> tuple[dict, bool]:
        """CPLEX conflict refiner on the linear rows (Path B). For an LP the refined conflict
        is an IIS; variable bounds are always kept. Returns row membership per block and
        whether the conflict was proven minimal (no 'possible member' left at the time limit)."""
        c = self.c
        self.set_time_limit(time_limit)
        try:
            c.conflict.refine(c.conflict.linear_constraints())
            status = np.asarray(c.conflict.get(), int)
        finally:
            self.set_time_limit(None)
        gs = c.conflict.group_status
        member = status != gs.excluded
        minimal = not np.any(status == gs.possible_member)
        return {k: member[self._block_rows(k)] for k in self.blocks}, minimal

    def dispose(self):
        self.c.end()


class CplexMIP:
    """CPLEX MILP wrapper (see `MIP`)."""
    backend = "cplex"

    def __init__(self, cfg: dict, role: str, lb, ub, integer, name: str = "mip") -> None:
        cplex = _import_cplex()
        self.cplex, self.name = cplex, name
        lb, ub = np.asarray(lb, float), np.asarray(ub, float)
        integer = np.asarray(integer, bool)
        self.n = lb.size
        self.n_rows = 0
        c = cplex.Cplex()
        _cplex_silence(c)
        c.set_problem_name(name)
        _cplex_apply_params(c, cfg, role)
        binary = np.all(ub[integer] <= 1)
        types = "".join(np.where(integer, "B" if binary else "I", "C"))
        c.variables.add(lb=lb.tolist(), ub=np.clip(ub, -cplex.infinity, cplex.infinity).tolist(), types=types)
        c.objective.set_sense(c.objective.sense.minimize)
        self.c = c
        self.status = None

    def add_rows(self, M, sense: str, rhs) -> None:
        """Append rows M x (sense) rhs."""
        M = sp.csr_matrix(M, dtype=float)
        rhs = np.asarray(rhs, float).ravel()
        self.c.linear_constraints.add(lin_expr=_rows(M), senses=("G" if sense == ">=" else "L") * M.shape[0],
                                      rhs=rhs.tolist())
        self.n_rows += M.shape[0]

    def set_objective(self, c) -> None:
        self.c.objective.set_linear(list(enumerate(np.asarray(c, float).tolist())))

    def set_time_limit(self, seconds: float | None) -> None:
        if seconds is None:
            self.c.parameters.timelimit.reset()
        else:
            self.c.parameters.timelimit.set(max(float(seconds), 0.0))

    def solve(self) -> dict:
        """Returns status (OPTIMAL | INFEASIBLE | TIME_LIMIT | OTHER:...), x, objective, bound."""
        self.c.solve()
        sol = self.c.solution
        st, S = sol.get_status(), sol.status
        if st in (S.MIP_optimal, S.optimal_tolerance):
            status = OPTIMAL
        elif st in (S.MIP_infeasible, S.infeasible):
            status = INFEASIBLE
        elif st in (S.MIP_time_limit_feasible, S.MIP_time_limit_infeasible):
            status = "TIME_LIMIT"
        else:
            status = f"OTHER:cplex_{sol.get_status_string()}"
        has_x = sol.get_solution_type() != sol.type.none
        return {"status": status, "x": np.asarray(sol.get_values(), float) if has_x else None,
                "obj": float(sol.get_objective_value()) if has_x else float("inf"),
                "bound": float(sol.MIP.get_best_objective()) if status != INFEASIBLE else float("inf")}

    def dispose(self) -> None:
        self.c.end()
