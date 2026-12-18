"""V7 (src/benders_v7.py): covering cuts (I-1) on the thesis §4.8 counterexample, the
deadline (I-5), and V7 = enumeration on the synthetic instance with several worker counts.
(V7 is also in tests/test_equivalence.py, with every cut checked against the enumeration.)"""

from __future__ import annotations

import copy
import time

import numpy as np
import pytest

from conftest import all_selections
from src import farkas
from src.benders import make_benders
from src.compact import build_compact
from src.cuts import cover_cut
from src.instance import build_instance
from src.subproblem import FEASIBLE, INFEASIBLE, Subproblem
from src.validity import CutRegistry, verify
from synthetic import L_SYN, WL_SYN, synthetic_raw

B110 = np.array([1.0, 1.0, 0.0])
B111 = np.array([1.0, 1.0, 1.0])


def test_cover_cut_on_counterexample(cfg):
    """§4.8: (1,1,0) infeasible, (1,1,1) feasible. The covering cut Σ_{i∉T} b_i ≥ 1 with
    T = {1,2} is b_3 ≥ 1: violated by (1,1,0), satisfied by (1,1,1), verified on the full
    system. The superset cut b_1 + b_2 ≤ 1 stays invalid (tests/test_counterexample.py)."""
    cp = farkas.counterexample_compact()
    sub = Subproblem(cp, cfg)
    r = sub.solve(B110)
    assert r.status == INFEASIBLE
    phi111 = sub.solve(B111).phi
    cut = cover_cut(np.flatnonzero(B110), "feas_cover", B110)
    assert cut.value(B110) > 0 and cut.value(B111) <= 0
    reg = CutRegistry(3)
    reg.add(B111, phi111)
    ok, d = verify(cut, {"cp": cp, "bbar": B110, "alpha": r.alpha, "beta": r.beta, "gamma": r.gamma,
                         "registry": reg, "raise_on_fail": False}, cfg["validation"])
    assert ok, d
    # a "cover" of a set that is NOT infeasible must be rejected: T = all beams is feasible
    bad = cover_cut(np.arange(3), "feas_cover", B110)
    ok, _ = verify(bad, {"cp": cp, "bbar": B110, "alpha": r.alpha, "beta": r.beta, "gamma": r.gamma,
                         "registry": reg, "raise_on_fail": False}, cfg["validation"])
    assert not ok


def test_v7_grow_cover_is_infeasible(cfg):
    """Every grown cover set T must itself be infeasible (checked by a fresh LP)."""
    cp = build_compact(build_instance(synthetic_raw(), cfg, L=L_SYN, WL=WL_SYN), cfg)
    bd = make_benders(cp, cfg, 2, "V7")
    bd._start_clock(600)
    sub = Subproblem(cp, cfg)
    checked = 0
    for b in all_selections(cp.N, 2):
        if b.sum() != 2:
            continue
        r = bd.workers[0].solve(b)
        if r.status != INFEASIBLE:
            continue
        gr = bd._grow(bd.workers[0], b, r, "cover", np.inf)
        assert sub.solve(gr["T"].astype(float)).status == INFEASIBLE
        checked += 1
    assert checked > 0
    for p in bd.pools:
        p.shutdown()


@pytest.mark.parametrize("workers", [1, 3])
def test_v7_matches_enumeration(cfg, workers):
    cfg = copy.deepcopy(cfg)
    cfg["v7"]["workers"] = workers
    cp = build_compact(build_instance(synthetic_raw(), cfg, L=L_SYN, WL=WL_SYN), cfg)
    sub = Subproblem(cp, cfg)
    for n in (2, 3):
        res = [sub.solve(b) for b in all_selections(cp.N, n) if b.sum() == n]
        opt = min((r.phi for r in res if r.status == FEASIBLE), default=np.inf)
        out = make_benders(cp, cfg, n, "V7").run(time_limit=600)
        if not np.isfinite(opt):
            assert out.status == "infeasible_instance"
            continue
        assert out.status == "optimal", out.status
        assert abs(out.UB - opt) <= 1e-6 * max(1.0, opt), (out.UB, opt)
        assert out.LB <= opt + 1e-6 * max(1.0, opt)


def test_v7_respects_deadline(cfg):
    """I-5: the run returns promptly after its time limit."""
    cp = build_compact(build_instance(synthetic_raw(), cfg, L=L_SYN, WL=WL_SYN), cfg)
    t = time.perf_counter()
    out = make_benders(cp, cfg, 3, "V7").run(time_limit=0.05)
    assert time.perf_counter() - t < 5.0
    assert out.status in ("time_limit", "optimal", "infeasible_instance")


def _random_compact(seed: int, N: int = 9, per: int = 3):
    """Random BAO-FMO toy (Compact.from_arrays) with many near-equal beam sets, so the
    pruning cuts (I-2) and the master's solution pool are exercised."""
    from src.compact import Compact
    rng = np.random.default_rng(seed)
    nw = N * per
    boc = np.repeat(np.arange(N), per)
    T = rng.uniform(0.1, 1.0, (12, nw))
    O = rng.uniform(0.0, 1.0, (20, nw)) * rng.uniform(0.2, 1.0, N)[boc]
    A, h = T, np.full(12, 1.0)
    G, q = np.vstack([T, O]), np.r_[np.full(12, 1.15), np.full(20, 0.9)]
    c = O.mean(axis=0)
    return Compact.from_arrays(A, h, G, q, c, boc, WL=2.0, scaled=True)


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_v7_random_instances_match_enumeration(cfg, seed):
    cp = _random_compact(seed)
    sub = Subproblem(cp, cfg)
    n = 3
    feas = []
    for b in all_selections(cp.N, n):
        if b.sum() == n:
            r = sub.solve(b)
            if r.status == FEASIBLE:
                feas.append((b, r.phi))
    opt = min((p for _, p in feas), default=np.inf)
    bd = make_benders(cp, cfg, n, "V7")
    out = bd.run(time_limit=600)
    if not np.isfinite(opt):
        assert out.status == "infeasible_instance"
        return
    assert out.status == "optimal", (out.status, out.counts)
    assert abs(out.UB - opt) <= 1e-6 * max(1.0, opt), (out.UB, opt)
    tol = cfg["validation"]["registry_tol"]
    for cut in bd.master.cuts:                 # no cut may remove a b that could beat its θ
        for b, phi in feas:
            v = cut.value(b)
            if cut.is_optimality:
                assert v <= phi + tol * max(1.0, phi), (cut.kind, v, phi)
            elif cut.kind == "prune":
                if phi < cut.provenance["theta"] - tol * max(1.0, phi):
                    assert v <= tol, (cut.kind, np.flatnonzero(b))
            else:
                assert v <= tol, (cut.kind, np.flatnonzero(b))
