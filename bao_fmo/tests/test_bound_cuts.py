"""Bound cuts from beam sets outside B (Benders.bound_cuts, Prop. 4.2 for any b̄):
with all-beams and leave-one-out cuts on, every variant still reaches the enumerated
optimum, and no cut removes a feasible b or over-estimates its Φ."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from conftest import all_selections
from src.benders import make_benders
from src.compact import build_compact
from src.instance import build_instance
from src.subproblem import FEASIBLE, Subproblem
from synthetic import L_SYN, WL_SYN, synthetic_raw


@pytest.mark.parametrize("variant", ["V1", "V4", "V5"])
@pytest.mark.parametrize("n", [2, 3])
def test_bound_cuts_keep_optimum(cfg, variant, n):
    cfg = copy.deepcopy(cfg)
    cfg["benders"].update(warm_start_all_beams=True, warm_start_leave_one_out=True)
    cp = build_compact(build_instance(synthetic_raw(), cfg, L=L_SYN, WL=WL_SYN), cfg)
    sub = Subproblem(cp, cfg)
    feas = [(r.b, r.phi) for r in (sub.solve(b) for b in all_selections(cp.N, n)) if r.status == FEASIBLE]
    sub.dispose()
    opt = min((p for _, p in feas), default=np.inf)
    bd = make_benders(cp, cfg, n, variant)
    res = bd.run(time_limit=600)
    rel = cfg["validation"]["equivalence_rel"]
    if not np.isfinite(opt):
        assert res.status == "infeasible_instance"
        return
    assert res.status == "optimal", (variant, res.status)
    assert abs(res.UB - opt) <= rel * max(1.0, abs(opt))
    assert res.counts["opt_bound"] >= 1
    tol = cfg["validation"]["registry_tol"]
    for cut in bd.master.cuts:
        for b, phi in feas:
            v = cut.value(b)
            assert (v <= phi + tol * max(1.0, abs(phi))) if cut.is_optimality else (v <= tol)
