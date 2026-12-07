"""Exact cardinality Σb = n gives the same optimum as Σb ≤ n (model.exact_cardinality).

Reason: opening a beam only relaxes its linking rows w_ip ≤ WL·b_i, so Φ is
non-increasing in b and some optimal b has exactly n beams (n ≤ N). The test checks
this on the synthetic instance for the enumerated optimum, every Benders variant and V0.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest

from conftest import all_selections
from src.benders import VARIANTS, make_benders
from src.compact import build_compact
from src.instance import build_instance
from src.monolithic import solve_monolithic
from src.subproblem import FEASIBLE, Subproblem
from synthetic import L_SYN, WL_SYN, synthetic_raw


def _opt(cp, cfg, n):
    sub = Subproblem(cp, cfg)
    phis = [r.phi for r in (sub.solve(b) for b in all_selections(cp.N, n)) if r.status == FEASIBLE]
    sub.dispose()
    return min(phis, default=np.inf)


def test_phi_is_monotone(cfg):
    """Φ(b + e_i) ≤ Φ(b) for every b and every closed beam i (the reason Σb = n is exact)."""
    cp = build_compact(build_instance(synthetic_raw(), cfg, L=L_SYN, WL=WL_SYN), cfg)
    sub = Subproblem(cp, cfg)
    phi = {tuple(b): sub.solve(b).phi for b in all_selections(cp.N, cp.N)}
    sub.dispose()
    for b, p in phi.items():
        for i in np.flatnonzero(np.asarray(b) == 0):
            up = list(b)
            up[i] = 1.0
            assert phi[tuple(up)] <= p + 1e-9 * max(1.0, abs(p))


@pytest.mark.parametrize("n", [2, 3, 4])
def test_exact_cardinality_same_optimum(cfg, n):
    ex = copy.deepcopy(cfg)
    ex["model"]["exact_cardinality"] = True
    cp = build_compact(build_instance(synthetic_raw(), cfg, L=L_SYN, WL=WL_SYN), cfg)
    opt = _opt(cp, cfg, n)
    rel = cfg["validation"]["equivalence_rel"]
    if not np.isfinite(opt):
        return
    mono = solve_monolithic(cp, ex, n)
    assert mono.status == "optimal" and abs(mono.obj - opt) <= cfg["benders"]["eps_gap"] * max(1.0, opt) + rel
    for v in VARIANTS:
        res = make_benders(cp, ex, n, v).run(time_limit=600)
        assert res.status == "optimal", (v, res.status)
        assert abs(res.UB - opt) <= rel * max(1.0, abs(opt)), (v, res.UB, opt)
        assert int(res.b.sum()) == n
