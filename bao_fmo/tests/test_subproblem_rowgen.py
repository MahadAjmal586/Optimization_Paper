"""Exact row generation inside the subproblem (3.4.1): forced to start from ONE row
per block, it must give the same status and Φ as the full LP for every b ∈ B, and
its zero-filled duals / Farkas rays must pass the full-system checks (3.5.2), (F1)–(F3)."""

from __future__ import annotations

from conftest import all_selections
from src.compact import build_compact
from src.cuts import feasibility_cut, optimality_cut
from src.instance import build_instance
from src.subproblem import FEASIBLE, INFEASIBLE, Subproblem
from src.validity import CutRegistry, check_dual_feasible, check_farkas, verify
from synthetic import L_SYN, WL_SYN, synthetic_raw


def test_rowgen_matches_full_lp_and_certificates_are_valid(cfg):
    cp = build_compact(build_instance(synthetic_raw(), cfg, L=L_SYN, WL=WL_SYN), cfg)
    full_cfg = {**cfg, "subproblem_rowgen": {**cfg["subproblem_rowgen"], "enabled": False}}
    rg_cfg = {**cfg, "subproblem_rowgen": {**cfg["subproblem_rowgen"], "enabled": True,
                                           "initial_top": 1, "max_add": 2}}
    full, rg = Subproblem(cp, full_cfg), Subproblem(cp, rg_cfg)
    assert rg.n_active_rows < cp.A.shape[0] + cp.G.shape[0]
    vc, st = cfg["validation"], cfg["validation"]["support_tol"]
    B = all_selections(cp.N, 4)
    rf_all = [full.solve(b) for b in B]
    reg = CutRegistry(cp.N)
    for r in rf_all:
        reg.add(r.b, r.phi)
    n_feas = n_inf = rounds_gt1 = 0
    for b, rf in zip(B, rf_all):
        r = rg.solve(b)
        assert r.status == rf.status, b
        rounds_gt1 += r.raw["info"]["rounds"] > 1
        if r.status == FEASIBLE:
            n_feas += 1
            assert abs(r.phi - rf.phi) <= vc["equivalence_rel"] * max(1.0, abs(rf.phi)), (b, r.phi, rf.phi)
            assert check_dual_feasible(cp, r.alpha, r.beta, r.gamma, vc["feas_tol"])[0]
            cut = optimality_cut(cp, r.alpha, r.beta, r.gamma, b, "opt_classical", st)
            ok, d = verify(cut, {"cp": cp, "bbar": b, "phi": rf.phi, "alpha": r.alpha, "beta": r.beta,
                                 "gamma": r.gamma, "dual_optimal": True, "registry": reg}, vc)
            assert ok, d
        elif r.status == INFEASIBLE:
            n_inf += 1
            assert check_farkas(cp, b, r.alpha, r.beta, r.gamma, vc["feas_tol"], vc["farkas_margin"])[0]
            cut = feasibility_cut(cp, r.alpha, r.beta, r.gamma, b, "feas_classical", st)
            ok, d = verify(cut, {"cp": cp, "bbar": b, "registry": reg, "alpha": r.alpha, "beta": r.beta,
                                 "gamma": r.gamma}, vc)
            assert ok, d
    assert n_feas >= 5 and n_inf >= 5, "must compare both feasible and infeasible selections"
    assert rounds_gt1 > 0, "row generation must actually have added rows"
    full.dispose()
    rg.dispose()
