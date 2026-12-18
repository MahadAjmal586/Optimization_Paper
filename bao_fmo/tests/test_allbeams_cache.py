"""C-1: the offline all-beams cache (src/allbeams_cache.py) changes nothing but where Φ(1)
is computed: a run from the cache reaches the same optimum with the same bound cut, the
cache is keyed to the instance, and a corrupted cache is caught by cut verification."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from src.allbeams_cache import all_beams, cache_path
from src.benders import make_benders
from src.compact import build_compact
from src.instance import build_instance
from src.subproblem import Subproblem
from src.validity import CutValidityError
from synthetic import L_SYN, WL_SYN, synthetic_raw


def _setup(cfg, tmp_path):
    cfg = copy.deepcopy(cfg)
    cfg["data"]["processed_dir"] = str(tmp_path)
    cfg["benders"].update(warm_start_all_beams=True, all_beams_cache=True)
    return cfg, build_compact(build_instance(synthetic_raw(), cfg, L=L_SYN, WL=WL_SYN), cfg)


@pytest.mark.parametrize("variant", ["V1", "V4", "V5", "V7"])
def test_cached_run_equals_fresh_run(cfg, tmp_path, variant):
    cfg, cp = _setup(cfg, tmp_path)
    off = copy.deepcopy(cfg)
    off["benders"]["all_beams_cache"] = False
    ref = make_benders(cp, off, 3, variant).run(time_limit=600)
    assert not cache_path(cp, cfg).exists()
    sub = Subproblem(cp, cfg)
    r0 = all_beams(sub, cp, cfg)                      # the offline step
    sub.dispose()
    assert cache_path(cp, cfg).exists()
    bd = make_benders(cp, cfg, 3, variant)
    res = bd.run(time_limit=600)
    assert res.counts["allbeams_cached"] == 1
    assert res.status == ref.status
    assert abs(res.UB - ref.UB) <= cfg["validation"]["equivalence_rel"] * max(1.0, abs(ref.UB))
    bound = [c for c in bd.master.cuts if c.provenance.get("source") == "bound"] if variant != "V7" else []
    for c in bound:
        assert c.value(np.ones(cp.N)) == pytest.approx(r0.phi, rel=1e-6)


def test_cache_key_depends_on_instance(cfg, tmp_path):
    cfg, cp = _setup(cfg, tmp_path)
    cp2 = copy.copy(cp)
    cp2.c = cp.c * 2.0
    assert cache_path(cp, cfg) != cache_path(cp2, cfg)


def test_corrupted_cache_is_rejected(cfg, tmp_path):
    cfg, cp = _setup(cfg, tmp_path)
    sub = Subproblem(cp, cfg)
    all_beams(sub, cp, cfg)
    sub.dispose()
    p = cache_path(cp, cfg)
    z = dict(np.load(p))
    z["phi"] = float(z["phi"]) * 3.0 + 1.0            # Φ no longer matches the duals
    np.savez(p, **z)
    with pytest.raises(CutValidityError):
        make_benders(cp, cfg, 3, "V1").run(time_limit=600)
