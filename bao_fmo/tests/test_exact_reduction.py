"""§5.4 — exact reduction removes only provably redundant rows: the reduced optimum
equals the unreduced optimum for every b ∈ B."""

from __future__ import annotations

import numpy as np
import pytest

from conftest import all_selections
from src.compact import build_compact
from src.instance import TargetInfeasible, build_instance
from src.subproblem import FEASIBLE, Subproblem
from synthetic import L_SYN, WL_SYN, synthetic_raw


def _phis(cfg, exact):
    cfg["reduction"]["exact"] = exact
    inst = build_instance(synthetic_raw(), cfg, L=L_SYN, WL=WL_SYN)
    sub = Subproblem(build_compact(inst, cfg), cfg)
    return inst, np.array([(lambda r: r.phi if r.status == FEASIBLE else np.inf)(sub.solve(b))
                           for b in all_selections(inst.N, 3)])


def test_reduced_equals_unreduced(cfg):
    inst_r, pr = _phis(cfg, True)
    inst_u, pu = _phis(cfg, False)
    assert inst_r.reduction_log["oar_max:O2"]["kept"] == 0          # far OAR fully redundant
    assert inst_u.reduction_log["oar_max:O2"]["kept"] == inst_u.reduction_log["oar_max:O2"]["full"]
    assert np.array_equal(np.isfinite(pr), np.isfinite(pu))
    f = np.isfinite(pr)
    assert f.sum() >= 5, "test must compare feasible selections"
    assert np.allclose(pr[f], pu[f], rtol=cfg["validation"]["equivalence_rel"], atol=0)


def test_objective_uses_full_matrices(cfg):
    raw = synthetic_raw()
    inst = build_instance(raw, cfg, L=L_SYN, WL=WL_SYN)
    expect = sum(A.sum(axis=0) / A.shape[0] for A, _ in raw.oars.values())
    assert np.allclose(inst.c, expect, rtol=1e-12)


def test_target_pretest_raises(cfg):
    with pytest.raises(TargetInfeasible):
        build_instance(synthetic_raw(), cfg, L=L_SYN, WL=1e-3)
