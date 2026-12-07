"""Benders.repeat_cut — the safeguard for a re-proposed, already evaluated b̄:
the integer optimality cut (feasible b̄) and the no-good cut (infeasible b̄) are verified,
remove b̄ with η < Φ(b̄), and never cut off any feasible b of the full enumeration."""

from __future__ import annotations

import numpy as np

from conftest import all_selections
from src.benders import Benders
from src.compact import build_compact
from src.cuts import integer_optimality_cut
from src.instance import build_instance
from src.subproblem import FEASIBLE, Subproblem
from synthetic import L_SYN, WL_SYN, synthetic_raw


def _setup(cfg, n=3):
    cp = build_compact(build_instance(synthetic_raw(), cfg, L=L_SYN, WL=WL_SYN), cfg)
    sub = Subproblem(cp, cfg)
    res = [sub.solve(b) for b in all_selections(cp.N, n)]
    sub.dispose()
    return cp, res


def test_integer_optimality_cut_valid_everywhere(cfg):
    cp, res = _setup(cfg)
    feas = [(r.b, r.phi) for r in res if r.status == FEASIBLE]
    tol = cfg["validation"]["registry_tol"]
    for bbar, phi in feas:
        cut = integer_optimality_cut(bbar, phi)
        assert abs(cut.value(bbar) - phi) <= 1e-12 * max(1.0, phi)
        for b, p in feas:
            assert cut.value(b) <= p + tol * max(1.0, p)


def test_repeat_cut_for_seen_points(cfg):
    cp, res = _setup(cfg)
    bd = Benders(cp, cfg, 3, "V1")
    feas = next(r for r in res if r.status == FEASIBLE)
    infeas = next((r for r in res if r.status != FEASIBLE), None)
    for r in [feas] + ([infeas] if infeas is not None else []):
        bd.evaluate(r.b, "test")
        cut = bd.repeat_cut(r.b)
        if r.status == FEASIBLE:
            assert cut.kind == "opt_integer" and abs(cut.value(r.b) - r.phi) <= 1e-9 * max(1.0, r.phi)
        else:
            assert cut.kind == "no_good" and cut.value(r.b) > 0
    bd.master.dispose()
    bd.sub.dispose()
    assert np.isfinite(bd.UB)
