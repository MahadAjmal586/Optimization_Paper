"""Toy checks: every exact Lin method must match brute force; heuristics must be feasible."""
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.lin_algos import run                    # noqa: E402
from src.lin_data import from_arrays             # noqa: E402
from src.lin_models import Active, Res, Subproblem  # noqa: E402

CFG = yaml.safe_load(open(ROOT / "config" / "lin.yaml"))
HARD = (6.0, 6.5)      # binding on some beam sets, feasible on others
RES = Res(CFG["experiment"], threads=2)


def instance(seed):
    r = np.random.default_rng(seed)
    N, per = 6, 5
    boc = np.repeat(np.arange(N), per)
    T = (r.random((12, N * per)) + 0.2) / (N * per) * 3
    O1 = r.random((20, N * per)) * (r.random((20, N * per)) < 0.5)
    O2 = r.random((15, N * per)) * 0.6
    p = dict(CFG["model"], exact_cardinality=True)
    return from_arrays(T, [O1, O2], 1.0, boc, N, p, hard=[(O1, HARD[0]), (O2, HARD[1])], WL=9.0)


def brute(d, n):
    sub = Subproblem(d, Active(d, CFG["rowgen"]), RES)
    best = np.inf
    for s in itertools.combinations(range(d.N), n):
        psi = np.zeros(d.N)
        psi[list(s)] = 1
        r = sub.solve(psi, time.perf_counter() + 60)
        if r.feasible:
            assert r.gap_check < 1e-5, "dual cut is not tight at psi"
            best = min(best, r.h)
    return best


@pytest.mark.parametrize("seed,n", [(1, 2), (2, 3), (3, 2)])
def test_methods(seed, n):
    d = instance(seed)
    opt = brute(d, n)
    if not np.isfinite(opt):
        for v in ("L0", "L1", "L2"):
            assert run(v, d, n, CFG, RES, 120).status == "infeasible", v
        return
    for v in ("L0", "L1", "L2"):
        o = run(v, d, n, CFG, RES, 120)
        assert o.status == "optimal", (v, o.status)
        assert o.UB == pytest.approx(opt, rel=2e-4, abs=2e-4), v
        assert o.LB <= opt + 2e-4, v
    for v in ("L3", "L4"):
        o = run(v, d, n, CFG, RES, 60)
        assert o.UB >= opt - 2e-4, v
        assert o.psi.sum() <= n + 1e-9, v
