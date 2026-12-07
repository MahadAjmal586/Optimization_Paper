"""§5.3 — the persistent, warm-started subproblem returns the same Φ(b̄) as a fresh build."""

from __future__ import annotations

import numpy as np

from conftest import all_selections
from src.compact import build_compact
from src.instance import build_instance
from src.subproblem import Subproblem
from synthetic import L_SYN, WL_SYN, synthetic_raw


def test_warm_equals_fresh(cfg):
    cp = build_compact(build_instance(synthetic_raw(), cfg, L=L_SYN, WL=WL_SYN), cfg)
    rng = np.random.default_rng(1)
    B = all_selections(cp.N, 4)
    seq = [B[i] for i in rng.permutation(len(B))]
    warm = Subproblem(cp, cfg)
    rel = cfg["validation"]["warm_start_rel"]
    n_feasible = 0
    for b in seq:
        rw = warm.solve(b)
        fresh = Subproblem(cp, cfg)
        rf = fresh.solve(b)
        fresh.dispose()
        assert rw.status == rf.status
        if np.isfinite(rf.phi):
            n_feasible += 1
            assert abs(rw.phi - rf.phi) <= rel * max(1.0, abs(rf.phi)), (b, rw.phi, rf.phi)
    assert n_feasible >= 5, "test must compare feasible selections"
