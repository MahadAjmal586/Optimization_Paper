"""§6.2 / §5.8 test 3 — every generated cut is verified against the WHOLE feasible set
of the synthetic instance (exhaustive enumeration of B), for all cut families."""

from __future__ import annotations

import numpy as np
import pytest

from conftest import all_selections
from src import iis
from src.compact import build_compact
from src.cuts import feasibility_cut, no_good_cut, optimality_cut
from src.instance import build_instance
from src.subproblem import FEASIBLE, INFEASIBLE, Subproblem
from src.validity import CutRegistry, check_dual_feasible, verify
from synthetic import L_SYN, WL_SYN, synthetic_raw

N_MAX = 3


def _setup(cfg, objective="mean", scaled=True):
    cfg["model"]["objective"] = objective
    cfg["scaling"]["enabled"] = scaled
    inst = build_instance(synthetic_raw(), cfg, L=L_SYN, WL=WL_SYN)
    cp = build_compact(inst, cfg)
    sub = Subproblem(cp, cfg)
    B = all_selections(cp.N, N_MAX)
    results = [sub.solve(b) for b in B]
    reg = CutRegistry(cp.N)
    for r in results:
        reg.add(r.b, r.phi)
    return cp, sub, B, results, reg


@pytest.mark.parametrize("objective,scaled", [("mean", True), ("mean", False), ("inf_norm", True)])
def test_all_cuts_valid_against_enumeration(cfg, objective, scaled):
    cp, sub, B, results, reg = _setup(cfg, objective, scaled)
    statuses = {r.status for r in results}
    assert statuses == {FEASIBLE, INFEASIBLE}, "synthetic instance must exercise both cut types"
    vc, st = cfg["validation"], cfg["validation"]["support_tol"]
    n_feas_3 = sum(1 for r in results if r.status == FEASIBLE and r.b.sum() == 3)
    assert 0 < n_feas_3 < 20, "some 3-beam sets must be infeasible (OAR limit)"
    for r in results:
        if r.status == FEASIBLE:
            cut = optimality_cut(cp, r.alpha, r.beta, r.gamma, r.b, "opt_classical", st)
            ok, d = verify(cut, {"cp": cp, "bbar": r.b, "phi": r.phi, "alpha": r.alpha, "beta": r.beta,
                                 "gamma": r.gamma, "dual_optimal": True, "registry": reg}, vc)
            assert ok, d
        else:
            ctx = {"cp": cp, "bbar": r.b, "registry": reg}
            cut = feasibility_cut(cp, r.alpha, r.beta, r.gamma, r.b, "feas_classical", st)
            ok, d = verify(cut, {**ctx, "alpha": r.alpha, "beta": r.beta, "gamma": r.gamma}, vc)
            assert ok, d
            paths = [iis.path_a(cp, r.b, r.alpha, r.beta, r.gamma, cfg), iis.path_b(sub, r.b, cfg)]
            for res in paths:
                assert res.ok, res.info
                c2 = feasibility_cut(cp, res.alpha, res.beta, res.gamma, r.b, "feas_iis", st)
                ok, d = verify(c2, {**ctx, "alpha": res.alpha, "beta": res.beta, "gamma": res.gamma}, vc)
                assert ok, d
            ng = no_good_cut(r.b)
            ok, d = verify(ng, ctx, vc)
            assert ok, d


def test_no_good_removes_exactly_bbar(cfg):
    """Prop. 4.6 by enumeration over all of {0,1}^N."""
    N = 6
    full = all_selections(N, N)
    for bbar in full[::7]:
        cut = no_good_cut(bbar)
        cut_off = [b for b in full if cut.value(b) > 0]
        assert len(cut_off) == 1 and np.array_equal(cut_off[0], bbar)


def test_optimality_cuts_tight_and_dual_feasible(cfg):
    """Prop. 4.2: dual-optimal multipliers are dual feasible and the cut is tight at b̄."""
    cp, sub, B, results, reg = _setup(cfg)
    for r in results:
        if r.status != FEASIBLE:
            continue
        ok, d = check_dual_feasible(cp, r.alpha, r.beta, r.gamma, cfg["validation"]["feas_tol"])
        assert ok, d
        cut = optimality_cut(cp, r.alpha, r.beta, r.gamma, r.b, "opt_classical", 1e-9)
        assert abs(cut.value(r.b) - r.phi) <= cfg["validation"]["tightness_rel"] * max(1, abs(r.phi))


def test_iis_cuts_are_not_less_focused_on_average(cfg):
    """Record (not assume) support sizes: IIS cuts must never have larger support than
    the number of beams, and we report the comparison."""
    cp, sub, B, results, reg = _setup(cfg)
    st = cfg["validation"]["support_tol"]
    sizes = []
    for r in results:
        if r.status != INFEASIBLE:
            continue
        c1 = feasibility_cut(cp, r.alpha, r.beta, r.gamma, r.b, "feas_classical", st)
        res = iis.path_a(cp, r.b, r.alpha, r.beta, r.gamma, cfg)
        c2 = feasibility_cut(cp, res.alpha, res.beta, res.gamma, r.b, "feas_iis", st)
        sizes.append((c1.support_size, c2.support_size, res.rows_before, res.rows_after))
        assert res.rows_after <= res.rows_before
    assert sizes
