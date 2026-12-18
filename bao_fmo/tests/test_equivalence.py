"""§6.3 / §6.4 / §6.6 — Prop. 4.1 as a test oracle on the synthetic instance:
every Benders variant and the monolithic MILP (3.3.1) reach the enumerated optimum
min_{b∈B} Φ(b), and no generated cut removes ANY feasible b of the full enumeration."""

from __future__ import annotations

import numpy as np
import pytest

from conftest import all_selections
from src.benders import VARIANTS, make_benders
from src.compact import build_compact
from src.instance import build_instance
from src.monolithic import solve_monolithic
from src.subproblem import FEASIBLE, Subproblem
from synthetic import L_SYN, WL_SYN, synthetic_raw


def _cp(cfg):
    return build_compact(build_instance(synthetic_raw(), cfg, L=L_SYN, WL=WL_SYN), cfg)


def _enumerate(cp, cfg, n):
    sub = Subproblem(cp, cfg)
    res = [sub.solve(b) for b in all_selections(cp.N, n)]
    sub.dispose()
    feas = [(r.b, r.phi) for r in res if r.status == FEASIBLE]
    return feas, min((p for _, p in feas), default=np.inf)


@pytest.mark.parametrize("n", [2, 3, 4])
def test_all_variants_match_enumeration_and_monolithic(cfg, n):
    cp = _cp(cfg)
    feas, opt = _enumerate(cp, cfg, n)
    rel = cfg["validation"]["equivalence_rel"]
    mono = solve_monolithic(cp, cfg, n)
    if np.isfinite(opt):
        assert mono.status == "optimal"
        assert abs(mono.obj - opt) <= cfg["benders"]["eps_gap"] * max(1.0, abs(opt)) + rel, (mono.obj, opt)
    else:
        assert mono.status == "infeasible"
    for variant in VARIANTS:
        bd = make_benders(cp, cfg, n, variant)
        res = bd.run(time_limit=600)
        if not np.isfinite(opt):
            assert res.status == "infeasible_instance", (variant, res.status)
            continue
        assert res.status == "optimal", (variant, res.status, res.counts)
        assert abs(res.UB - opt) <= rel * max(1.0, abs(opt)), (variant, res.UB, opt)
        assert res.LB <= opt + rel * max(1.0, abs(opt))
        # §6.4: no generated cut may remove any feasible b of the full enumeration
        tol = cfg["validation"]["registry_tol"]
        for cut in bd.master.cuts:
            for b, phi in feas:
                v = cut.value(b)
                if cut.is_optimality:
                    assert v <= phi + tol * max(1.0, abs(phi)), (variant, cut.kind, np.flatnonzero(b), v, phi)
                elif cut.kind == "prune":       # V7 (I-2): may remove only b that cannot beat θ
                    if phi < cut.provenance["theta"] - tol * max(1.0, abs(phi)):
                        assert v <= tol, (variant, cut.kind, np.flatnonzero(b), v, phi)
                else:
                    assert v <= tol, (variant, cut.kind, np.flatnonzero(b), v)
        hist_lb = [h["LB"] for h in res.history]
        assert all(b >= a - 1e-9 for a, b in zip(hist_lb, hist_lb[1:])), "LB must be non-decreasing"
