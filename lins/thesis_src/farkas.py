"""Solver → thesis sign calibration — spec §6.1, §4, trap 3.

The signs of solver row duals (Gurobi `Pi` / CPLEX `get_dual_values`) and Farkas rays
(Gurobi `FarkasDual` / CPLEX `dual_farkas`)
depend on the solver's conventions and the constraint sense. Rather than
hard-coding a guess, `calibrate()` DERIVES the mapping

    α = s_A · y_A,   β = s_G · y_G      (s ∈ {+1, −1}),  γ completed (subproblem.py)

from small LPs with known answers, built on the thesis §4.8 counterexample:
every one of the 4 sign combinations is tried, and exactly one must satisfy
(F1)–(F3) on all infeasible calibration LPs (for FarkasDual) and dual
feasibility + strong duality on all feasible ones (for Pi). The result is
cached once and used by every module via `duals_to_thesis` / `farkas_to_thesis`.
"""

from __future__ import annotations

import itertools
import logging

import numpy as np

from .compact import Compact
from .config import load_config
from .validity import check_dual_feasible, check_farkas

log = logging.getLogger(__name__)

_SIGNS: dict[str, tuple[int, int]] = {}     # {"pi", "farkas"} → signs (s_A, s_G)
_CAL_TOL = 1e-9          # exact toy data: answers known to machine precision


def counterexample_compact(c=(0.0, 0.0, 0.0), lower: float = 2.5, upper: float = 3.0) -> Compact:
    """Thesis §4.8: 3 beams × 1 beamlet, one target voxel, D = w1+w2+w3,
    lower ≤ D ≤ upper, 0 ≤ w_i ≤ b_i."""
    return Compact.from_arrays([[1, 1, 1]], [lower], [[1, 1, 1]], [upper], c, [0, 1, 2], WL=1.0)


def _calibration_cases() -> list[tuple[str, Compact, np.ndarray]]:
    """Feasible and infeasible LPs that jointly make α, β and γ nonzero."""
    cex = counterexample_compact
    return [
        # infeasible: lower bound binds against the linking rows (α̂, γ̂ ≠ 0)
        ("infeasible", cex(), np.array([1.0, 1.0, 0.0])),
        # infeasible: lower vs upper bound conflict (α̂, β̂ ≠ 0)
        ("infeasible", cex(lower=3.0, upper=2.0), np.array([1.0, 1.0, 1.0])),
        # feasible, min cost: lower bound and links bind (α, γ ≠ 0)
        ("feasible", cex(c=(1.0, 2.0, 3.0)), np.array([1.0, 1.0, 1.0])),
        # feasible, negative cost, upper bound 2 < Σ links: the unique dual is β = 1, γ = 0
        ("feasible", cex(c=(-1.0, -1.0, -1.0), lower=0.5, upper=2.0), np.array([1.0, 1.0, 1.0])),
    ]


def calibrate(force: bool = False) -> dict[str, tuple[int, int]]:
    """Derive and assert the solver sign mapping for row duals and Farkas rays (§6.1)."""
    from .subproblem import FEASIBLE, INFEASIBLE, Subproblem
    if _SIGNS and not force:
        return _SIGNS
    cfg = load_config()
    combos = list(itertools.product((1, -1), repeat=2))
    ok_pi, ok_fk = set(combos), set(combos)
    for kind, cp, b in _calibration_cases():
        sub = Subproblem(cp, cfg)
        r = sub.solve_raw(b)
        sub.dispose()
        want = FEASIBLE if kind == "feasible" else INFEASIBLE
        assert r.status == want, f"calibration LP expected {want}, got {r.status}"
        good = set()
        for s in combos:
            a, be = s[0] * r.raw["yA"], s[1] * r.raw["yG"]
            g = complete_gamma(cp, a, be, kind == "feasible")
            if kind == "feasible":
                feas, _ = check_dual_feasible(cp, a, be, g, _CAL_TOL)
                dual_obj = cp.h @ a - cp.q @ be - cp.link_rhs(b) @ g
                if feas and abs(dual_obj - r.phi) <= _CAL_TOL * max(1.0, abs(r.phi)):
                    good.add(s)
            else:
                if check_farkas(cp, b, a, be, g, _CAL_TOL, _CAL_TOL)[0]:
                    good.add(s)
        if kind == "feasible":
            ok_pi &= good
        else:
            ok_fk &= good
    if len(ok_pi) != 1 or len(ok_fk) != 1:
        raise AssertionError(f"{cfg['solver']['backend']}: sign calibration not unique: duals {ok_pi}, Farkas {ok_fk}")
    _SIGNS.update(pi=ok_pi.pop(), farkas=ok_fk.pop())
    log.info("calibrated %s sign mapping (α, β) = s ⊙ (y_A, y_G): duals s=%s, Farkas s=%s",
             cfg["solver"]["backend"], _SIGNS["pi"], _SIGNS["farkas"])
    return _SIGNS


def complete_gamma(cp: Compact, alpha, beta, optimality: bool) -> np.ndarray:
    """Smallest γ ≥ 0 with Aᵀα − Gᵀβ − γ ≤ c (optimality, (3.5.2)) or ≤ 0 (Farkas, (F1))
    on gated columns:  γ_v = max(0, (Aᵀα − Gᵀβ − c·[optimality])_v)."""
    r = cp.AT @ alpha - cp.GT @ beta
    if optimality:
        r = r - cp.c
    return np.maximum(r[cp.gated], 0.0)


def _apply(raw: dict, s: tuple[int, int], cp: Compact, optimality: bool):
    a, b = s[0] * raw["yA"], s[1] * raw["yG"]
    return a, b, complete_gamma(cp, a, b, optimality)


def duals_to_thesis(raw: dict, cp: Compact):
    """Solver row duals → thesis (α, β, γ) of (3.5.2), via the calibrated signs and γ completion."""
    return _apply(raw, calibrate()["pi"], cp, True)


def farkas_to_thesis(raw: dict, cp: Compact):
    """Solver Farkas ray → thesis ray (α̂, β̂, γ̂) of (3.5.6), via the calibrated signs and γ completion."""
    return _apply(raw, calibrate()["farkas"], cp, False)


def phase1_to_thesis(raw: dict, cp: Compact):
    """Row duals of the phase-1 LP (subproblem._phase1) → Farkas ray (α̂, β̂, γ̂): the rows
    have the same senses as in (3.4.1), so the calibrated row-dual signs apply; γ̂ is
    completed for (F1)."""
    return _apply(raw, calibrate()["pi"], cp, False)
