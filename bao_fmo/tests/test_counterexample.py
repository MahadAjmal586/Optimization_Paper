"""§6.1 — thesis §4.8 counterexample; also calibrates the CPLEX sign convention (trap 3)."""

from __future__ import annotations

import numpy as np
import pytest

from src import farkas, iis
from src.cuts import CardinalityCutRefused, cardinality_cut, feasibility_cut
from src.subproblem import FEASIBLE, INFEASIBLE, Subproblem
from src.validity import CutRegistry, check_cardinality_cut, check_farkas, verify

B110 = np.array([1.0, 1.0, 0.0])
B111 = np.array([1.0, 1.0, 1.0])


@pytest.fixture
def cp():
    return farkas.counterexample_compact()


def test_sign_calibration_is_unique_and_derived(cfg):
    signs = farkas.calibrate(force=True)
    assert set(signs) == {"pi", "farkas"}
    for s in signs.values():
        assert len(s) == 2 and all(x in (1, -1) for x in s)


def test_feasibility_status(cp, cfg):
    sub = Subproblem(cp, cfg)
    r110 = sub.solve(B110)
    assert r110.status == INFEASIBLE                 # (1): max dose 2.0 < 2.5
    r111 = sub.solve(B111)
    assert r111.status == FEASIBLE                   # (2)
    w = np.array([1.0, 1.0, 0.5])                    # the thesis witness
    assert 2.5 <= w.sum() <= 3.0 and np.all(w <= B111)


def test_farkas_cut_separates(cp, cfg):
    sub = Subproblem(cp, cfg)
    r = sub.solve(B110)
    ok, diag = check_farkas(cp, B110, r.alpha, r.beta, r.gamma, cfg["validation"]["feas_tol"],
                            cfg["validation"]["farkas_margin"])
    assert ok, diag
    cut = feasibility_cut(cp, r.alpha, r.beta, r.gamma, B110, "feas_classical", cfg["validation"]["support_tol"])
    assert cut.value(B110) > 0                       # (3) violated by (1,1,0)
    assert cut.value(B111) <= 0                      # (3) satisfied by (1,1,1)
    reg = CutRegistry(3)
    reg.add(B111, sub.solve(B111).phi)
    ok, diag = verify(cut, {"cp": cp, "bbar": B110, "alpha": r.alpha, "beta": r.beta, "gamma": r.gamma,
                            "registry": reg}, cfg["validation"])
    assert ok, diag


def test_cardinality_cut_flagged_invalid(cp, cfg):
    sub = Subproblem(cp, cfg)
    feasible = lambda b: sub.solve(b).status == FEASIBLE  # noqa: E731
    valid, diag = check_cardinality_cut({0, 1}, N=3, n=3, is_feasible=feasible)
    assert not valid                                  # (4)
    assert diag["witness"] == [0, 1, 2]


def test_generator_never_emits_b1_plus_b2_le_1(cp, cfg):
    with pytest.raises(CardinalityCutRefused):       # (5) Σ b ≤ n model: always refused
        cardinality_cut(B110, n=3, exact_cardinality=False)
    with pytest.raises(CardinalityCutRefused):       # exact cardinality but |S| = 2 ≠ n = 3
        cardinality_cut(B110, n=3, exact_cardinality=True)
    sub = Subproblem(cp, cfg)
    r = sub.solve(B110)
    cut = feasibility_cut(cp, r.alpha, r.beta, r.gamma, B110, "feas_classical", cfg["validation"]["support_tol"])
    assert cut.value(B111) <= 0                      # the emitted cut is not b1 + b2 ≤ 1


@pytest.mark.parametrize("path", ["A", "B"])
def test_iis_cut_on_counterexample(cp, cfg, path):
    sub = Subproblem(cp, cfg)
    r = sub.solve(B110)
    res = iis.path_a(cp, B110, r.alpha, r.beta, r.gamma, cfg) if path == "A" else iis.path_b(sub, B110, cfg)
    assert res.ok, res.info
    ok, diag = check_farkas(cp, B110, res.alpha, res.beta, res.gamma, cfg["validation"]["feas_tol"],
                            cfg["validation"]["farkas_margin"])
    assert ok, diag
    cut = feasibility_cut(cp, res.alpha, res.beta, res.gamma, B110, "feas_iis", cfg["validation"]["support_tol"])
    assert cut.value(B110) > 0 and cut.value(B111) <= 0


def test_phase1_ray_is_valid_farkas_certificate(cp, cfg):
    """Robustness ladder, step 3: the phase-1 LP proves infeasibility at (1,1,0) with a
    ray that passes (F1)–(F3), and has value 0 at the feasible (1,1,1)."""
    sub = Subproblem(cp, cfg)
    sub.set_b(B110)
    val, yA, yG = sub._phase1(B110)
    assert val > 0
    raw = {"yA": yA, "yG": yG}
    a, b_, g = farkas.phase1_to_thesis(raw, cp)
    ok, diag = check_farkas(cp, B110, a, b_, g, cfg["validation"]["feas_tol"], cfg["validation"]["farkas_margin"])
    assert ok, diag
    sub.set_b(B111)
    assert sub._phase1(B111)[0] <= cfg["subproblem_rowgen"]["phase1_tol"]


def test_ladder_recovers_when_primary_lp_fails(cp, cfg, monkeypatch):
    """Robustness ladder: if the primary LP returns an unusable status, the fallback /
    phase-1 path still yields a verified result (infeasible at (1,1,0), feasible at (1,1,1))."""
    from src import lp_backend
    real_make = lp_backend.make_lp

    def flaky_make(cfg_, role, *a, **k):
        lp = real_make(cfg_, role, *a, **k)
        if role == "subproblem":
            lp.solve = lambda: "OTHER:forced"
            lp.has_ray = lambda: False
        return lp

    monkeypatch.setattr("src.subproblem.make_lp", flaky_make)
    sub = Subproblem(cp, cfg)
    r = sub.solve(B110)
    assert r.status == INFEASIBLE and "fallback" in r.raw["info"]["ladder"]
    ok, diag = check_farkas(cp, B110, r.alpha, r.beta, r.gamma, cfg["validation"]["feas_tol"],
                            cfg["validation"]["farkas_margin"])
    assert ok, diag
    r = sub.solve(B111)
    assert r.status == FEASIBLE and "fallback" in r.raw["info"]["ladder"]
