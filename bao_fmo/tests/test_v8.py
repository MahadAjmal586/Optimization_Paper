"""V8: per-beamlet bounds (#1) and target coverage cuts (#2).

Both must leave the model unchanged: the same Φ(b) for every beam set (so the same optimum),
and no coverage cut may remove a feasible beam set. Checked by full enumeration on the
synthetic instance and on random toys."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from conftest import all_selections
from src.benders import make_benders
from src.compact import Compact, build_compact
from src.cuts import coverage_cuts
from src.instance import build_instance
from src.subproblem import FEASIBLE, Subproblem
from src.validity import verify
from synthetic import L_SYN, WL_SYN, synthetic_raw
from test_v7 import _random_compact


def _v8_cfg(cfg: dict) -> dict:
    c = copy.deepcopy(cfg)
    c["model"]["beamlet_bounds"] = True
    return c


def _tight(cp: Compact) -> Compact:
    """The same toy with u tightened exactly as build_compact does for V8 (pure-w toys)."""
    from src.compact import beamlet_bounds
    u = np.minimum(cp.u, beamlet_bounds([cp.G], [cp.q])[cp.gated])
    return Compact(cp.A, cp.h, cp.G, cp.q, cp.c, cp.gate, u, cp.N, cp.scale, cp.n_w,
                   [("target_lower:toy", 0, cp.A.shape[0])], cp.G_blocks)


def _sparse_compact(seed: int, N: int = 8, per: int = 3, nv: int = 16) -> Compact:
    """Toy with beam geometry: beam i reaches only a window of the target voxels, so small beam
    sets can fail to cover some voxels and the coverage cuts (#2) are not redundant."""
    rng = np.random.default_rng(seed)
    boc = np.repeat(np.arange(N), per)
    T = np.zeros((nv, N * per))
    for i in range(N):
        win = (np.arange(nv) - i * nv // N) % nv < nv // 2          # half the target per beam
        T[np.ix_(win, boc == i)] = rng.uniform(0.2, 1.0, (win.sum(), per))
    O = rng.uniform(0.0, 1.0, (20, N * per)) * rng.uniform(0.2, 1.0, N)[boc]
    G, q = np.vstack([T, O]), np.r_[np.full(nv, 1.15), np.full(20, 1.6)]
    cp = Compact.from_arrays(T, np.full(nv, 1.0), G, q, O.mean(axis=0), boc, WL=4.0, scaled=True)
    return _tight(cp)


def _phis(cp, cfg, n):
    sub = Subproblem(cp, cfg)
    out = {}
    for b in all_selections(cp.N, n):
        r = sub.solve(b)
        out[tuple(b)] = r.phi if r.status == FEASIBLE else np.inf
    return out


def test_beamlet_bounds_keep_phi_synthetic(cfg):
    """#1: Φ(b) is unchanged for EVERY b (same feasible set), and the bounds really tighten."""
    inst = build_instance(synthetic_raw(), cfg, L=L_SYN, WL=20 * WL_SYN)   # loose WL: room to tighten
    cp0 = build_compact(inst, cfg)
    cp1 = build_compact(inst, _v8_cfg(cfg))
    assert np.all(cp1.u <= cp0.u + 1e-15) and cp1.u.min() < cp0.u.min()
    p0, p1 = _phis(cp0, cfg, 3), _phis(cp1, cfg, 3)
    for k in p0:
        if np.isfinite(p0[k]):
            assert abs(p0[k] - p1[k]) <= 1e-6 * max(1.0, p0[k]), (k, p0[k], p1[k])
        else:
            assert not np.isfinite(p1[k]), k


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_beamlet_bounds_keep_phi_random(cfg, seed):
    cp0 = _random_compact(seed)
    cp1 = _tight(cp0)
    p0, p1 = _phis(cp0, cfg, 3), _phis(cp1, cfg, 3)
    for k in p0:
        assert (np.isfinite(p0[k]) == np.isfinite(p1[k])), k
        if np.isfinite(p0[k]):
            assert abs(p0[k] - p1[k]) <= 1e-6 * max(1.0, p0[k])


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_coverage_cuts_valid(cfg, seed):
    """#2: every coverage cut passes verify() and keeps every feasible b (all n)."""
    cp = _sparse_compact(seed)
    for n in (2, 3):
        cuts, stats = coverage_cuts(cp, n, 1000, cfg["validation"]["support_tol"])
        assert stats["coverage_rows"] == cp.A.shape[0]
        phis = _phis(cp, cfg, n)
        for c in cuts:
            ok, d = verify(c, {"cp": cp, "bbar": c.bbar, "raise_on_fail": False}, cfg["validation"])
            assert ok, d
            for k, phi in phis.items():
                if np.isfinite(phi):
                    assert c.value(np.array(k)) <= 1e-9, (seed, n, k)


def test_coverage_cut_rejects_wrong_row(cfg):
    cp = _sparse_compact(1)
    cuts, _ = coverage_cuts(cp, 2, 1000, cfg["validation"]["support_tol"])
    assert cuts
    bad = copy.deepcopy(cuts[0])
    bad.g = bad.g * 0.5                       # claims less coverage than the row allows
    ok, _ = verify(bad, {"cp": cp, "bbar": bad.bbar, "raise_on_fail": False}, cfg["validation"])
    assert not ok


def test_v8_matches_enumeration_synthetic(cfg):
    cfg8 = _v8_cfg(cfg)
    inst = build_instance(synthetic_raw(), cfg8, L=L_SYN, WL=WL_SYN)
    cp = build_compact(inst, cfg8)
    for n in (2, 3):
        phis = _phis(cp, cfg8, n)
        opt = min((p for k, p in phis.items() if sum(k) == n), default=np.inf)
        bd = make_benders(cp, cfg8, n, "V8")
        out = bd.run(time_limit=600)
        if not np.isfinite(opt):
            assert out.status == "infeasible_instance"
            continue
        assert out.status == "optimal", out.status
        assert abs(out.UB - opt) <= 1e-6 * max(1.0, opt), (out.UB, opt)
        assert out.LB <= opt + 1e-6 * max(1.0, opt)
        assert not any(k.startswith("verify_fail") for k in out.counts), out.counts


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_coverage_cuts_remove_infeasible_sets(cfg, seed):
    """#2 does real work on the geometric toy: some infeasible beam sets are removed by the
    coverage cuts alone, before any subproblem is solved."""
    cp = _sparse_compact(seed)
    n = 2
    cuts, _ = coverage_cuts(cp, n, 1000, cfg["validation"]["support_tol"])
    phis = _phis(cp, cfg, n)
    removed = [k for k, p in phis.items() if sum(k) == n and any(c.value(np.array(k)) > 1e-9 for c in cuts)]
    assert removed and all(not np.isfinite(phis[k]) for k in removed)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_v8_matches_enumeration_geometric(cfg, seed):
    cp = _sparse_compact(seed)
    for n in (2, 3, 4):
        phis = _phis(cp, cfg, n)
        opt = min((p for k, p in phis.items() if sum(k) == n), default=np.inf)
        out = make_benders(cp, _v8_cfg(cfg), n, "V8").run(time_limit=600)
        if not np.isfinite(opt):
            assert out.status == "infeasible_instance"
            continue
        assert out.status == "optimal", out.status
        assert abs(out.UB - opt) <= 1e-6 * max(1.0, opt), (out.UB, opt)
        assert not any(k.startswith("verify_fail") for k in out.counts), out.counts
