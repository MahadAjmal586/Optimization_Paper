"""§5.2 — scaled (w' = w/WL) and unscaled models give the same Φ(b) for every b ∈ B,
hence the same optimal b and the same physical objective."""

from __future__ import annotations

import numpy as np

from conftest import all_selections
from src.compact import build_compact
from src.instance import build_instance
from src.subproblem import FEASIBLE, Subproblem
from synthetic import L_SYN, synthetic_raw


def _phis(cfg, scaled, raw, WL):
    cfg["scaling"]["enabled"] = scaled
    cp = build_compact(build_instance(raw, cfg, L=L_SYN, WL=WL), cfg)
    sub = Subproblem(cp, cfg)
    out = []
    for b in all_selections(cp.N, 3):
        r = sub.solve(b)
        out.append((r.phi if r.status == FEASIBLE else np.inf,
                    cp.physical_w(r.x) if r.status == FEASIBLE else None))
    return out


def test_scaled_equals_unscaled(cfg):
    # TROTS-like conditioning: tiny dose coefficients, large fluence bound
    raw = synthetic_raw(dose_scale=1e-3)
    WL = 1000.0
    a = _phis(cfg, False, raw, WL)
    b = _phis(cfg, True, raw, WL)
    pa = np.array([x[0] for x in a])
    pb = np.array([x[0] for x in b])
    assert np.array_equal(np.isfinite(pa), np.isfinite(pb))
    f = np.isfinite(pa)
    assert f.sum() >= 5, "test must compare feasible selections"
    assert np.allclose(pa[f], pb[f], rtol=1e-7, atol=0)
    assert int(np.argmin(pa)) == int(np.argmin(pb)) or np.isclose(pa.min(), pb[np.argmin(pa)], rtol=1e-7)
    for (_, wa), (_, wb) in zip(a, b):     # physical fluence respects the same bound
        if wa is not None:
            assert wa.max() <= WL * (1 + 1e-9) and wb.max() <= WL * (1 + 1e-9)
