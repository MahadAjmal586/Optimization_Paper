"""Offline cache of the all-beams subproblem (3.4.1) at b̄ = 1 (change C-1, 2026-12-12).

Every Benders variant (V1–V7c) starts with the bound cut η ≥ Φ(1) − gᵀb built from the
optimal dual of the all-beams subproblem (src/benders.py::bound_cuts; valid by Prop. 4.2,
because the dual feasible region of (3.5.2) does not depend on b̄). This LP is the same for
every variant and every n of one patient, so it is solved ONCE, outside the timed runs, and
reused. On patient 301 (3068 beamlets, ~52k rows) it does not fit in the 1 h run budget
on uog-serv, so every run ended with 0 iterations.

Safety: the cache is keyed by a SHA-1 of the full compact data (A, h, G, q, c, gate, u,
scale), so a cached result is never used for a different instance. In addition, the cut
built from the cached (α, β, γ) passes the same verify() as an in-run cut (dual
feasibility + strong duality with the cached Φ); a failure raises CutValidityError.

The offline solve time is stored in the cache file and reported in runs.csv as
cnt_allbeams_offline_s (it is not charged to the run's wall time); cnt_allbeams_cached = 1
marks runs that used the cache.
"""
from __future__ import annotations

import hashlib
import logging
import time
from pathlib import Path

import numpy as np

from .compact import Compact
from .config import resolve
from .subproblem import FEASIBLE, SubResult, Subproblem

log = logging.getLogger(__name__)


def compact_key(cp: Compact) -> str:
    """SHA-1 (first 16 hex digits) of every array that defines (3.5.1)."""
    h = hashlib.sha1()
    for M in (cp.A, cp.G):
        h.update(np.asarray(M.shape, np.int64).tobytes())
        for a in (M.data, M.indices, M.indptr):
            h.update(np.ascontiguousarray(a).tobytes())
    for a in (cp.h, cp.q, cp.c, cp.gate, cp.u):
        h.update(np.ascontiguousarray(a).tobytes())
    h.update(np.float64(cp.scale).tobytes())
    return h.hexdigest()[:16]


def cache_path(cp: Compact, cfg: dict) -> Path:
    return resolve(cfg["data"]["processed_dir"]) / f"allbeams_{compact_key(cp)}.npz"


def _save(path: Path, r: SubResult, sub: Subproblem, t_solve: float) -> None:
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, phi=r.phi, x=r.x, alpha=r.alpha, beta=r.beta, gamma=r.gamma,
             active_A=sub.active["A"], active_G=sub.active["G"], t_solve=t_solve,
             solver_status=r.solver_status, created=time.strftime("%Y-%m-%d %H:%M:%S"))
    tmp.replace(path)


def all_beams(sub: Subproblem, cp: Compact, cfg: dict, counts=None) -> SubResult:
    """Return the subproblem result at b̄ = 1 (3.4.1), from the cache when it exists.

    Cache hit: the result is loaded, its active row sets are merged into sub.active
    (the rows an in-run solve would have generated), counts get allbeams_cached = 1 and
    allbeams_offline_s. Cache miss: solved here with sub.solve (old behaviour) and, if
    FEASIBLE, saved for later runs. benders.all_beams_cache false: plain solve, no cache."""
    b = np.ones(cp.N)
    if not cfg["benders"].get("all_beams_cache", False):
        return sub.solve(b)
    path = cache_path(cp, cfg)
    if path.exists():
        z = np.load(path)
        if z["active_A"].shape == sub.active["A"].shape and z["active_G"].shape == sub.active["G"].shape:
            sub.active["A"] |= z["active_A"]
            sub.active["G"] |= z["active_G"]
        sub.key = None                    # rebuild the LP with the merged rows at the next b̄
        if counts is not None:
            counts["allbeams_cached"] = 1
            counts["allbeams_offline_s"] = int(round(float(z["t_solve"])))
        log.info("all-beams subproblem from cache %s: Φ = %.6g (offline %.0f s)", path.name,
                 float(z["phi"]), float(z["t_solve"]))
        return SubResult(FEASIBLE, b, float(z["phi"]), z["x"], z["alpha"], z["beta"], z["gamma"],
                         solver_status="CACHED", raw={"info": {"cached": path.name}})
    t = time.perf_counter()
    r = sub.solve(b)
    t_solve = time.perf_counter() - t
    if r.status == FEASIBLE:
        _save(path, r, sub, t_solve)
        log.info("all-beams subproblem solved in %.0f s and cached as %s", t_solve, path.name)
    return r
