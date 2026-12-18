"""Cut validity — spec §2.5, §6.2, Propositions 4.2–4.7.

Every cut is verified before it enters the master (non-negotiable 1.2):
  * optimality cuts: dual feasibility Aᵀα − Gᵀβ − γ ≤ c, nonnegativity, and
    tightness cut(b̄) ≈ Φ(b̄) for dual-optimal points (Prop. 4.2);
  * feasibility cuts: (F1) Aᵀα̂ − Gᵀβ̂ − γ̂ ≤ 0, (F2) nonnegativity,
    (F3) hᵀα̂ − qᵀβ̂ − (Hb̄)ᵀγ̂ > 0, all on the FULL system (Props. 4.3, 4.4);
  * no-good cuts remove exactly b̄ (Prop. 4.6);
  * cardinality cuts only when no superset of S is feasible (Prop. 4.5);
  * all cuts: never violated by any feasible point evaluated so far (registry).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .compact import Compact


class CutValidityError(RuntimeError):
    """A cut failed verification in strict mode."""


def normalise_ray(alpha, beta, gamma):
    """Scale a Farkas ray to unit ∞-norm (rays are scale-free)."""
    s = max(np.max(np.abs(alpha), initial=0.0), np.max(np.abs(beta), initial=0.0),
            np.max(np.abs(gamma), initial=0.0))
    if s == 0.0:
        return alpha, beta, gamma, 0.0
    return alpha / s, beta / s, gamma / s, s


# --------------------------------------------------------------------------
# Condition checks
# --------------------------------------------------------------------------

def check_dual_feasible(cp: Compact, alpha, beta, gamma, tol: float) -> tuple[bool, dict]:
    """(3.5.2) feasibility: Aᵀα − Gᵀβ − γ ≤ c + tol·max(1,|c|∞), and α, β, γ ≥ −tol."""
    scale = max(1.0, float(np.max(np.abs(cp.c), initial=0.0)))
    viol = float(np.max(cp.reduced_lhs(alpha, beta, gamma) - cp.c, initial=-np.inf))
    neg = float(min(np.min(alpha, initial=0.0), np.min(beta, initial=0.0), np.min(gamma, initial=0.0)))
    ok = viol <= tol * scale and neg >= -tol
    return ok, {"dual_viol": viol, "min_mult": neg}


def farkas_value(cp: Compact, b: np.ndarray, alpha, beta, gamma) -> float:
    """hᵀα̂ − qᵀβ̂ − (Hb)ᵀγ̂, the left-hand side of (F3)."""
    return float(cp.h @ alpha - cp.q @ beta - cp.link_rhs(b) @ gamma)


def check_farkas(cp: Compact, bbar: np.ndarray, alpha, beta, gamma, tol: float,
                 margin: float) -> tuple[bool, dict]:
    """Conditions (F1)–(F3) of §2.5.2 on the FULL system, for a ray normalised to unit ∞-norm."""
    a, b_, g, s = normalise_ray(np.asarray(alpha, float), np.asarray(beta, float), np.asarray(gamma, float))
    if s == 0.0:
        return False, {"reason": "zero ray"}
    f1 = float(np.max(cp.reduced_lhs(a, b_, g), initial=-np.inf))
    f2 = float(min(np.min(a, initial=0.0), np.min(b_, initial=0.0), np.min(g, initial=0.0)))
    f3 = farkas_value(cp, bbar, a, b_, g)
    ok = f1 <= tol and f2 >= -tol and f3 > margin
    return ok, {"F1_max": f1, "F2_min": f2, "F3": f3, "ray_norm": s}


def check_tightness(cut, bbar: np.ndarray, phi: float, rel: float) -> tuple[bool, dict]:
    """Prop. 4.2: an optimality cut from a dual-optimal point is tight at b̄."""
    v = cut.value(bbar)
    ok = abs(v - phi) <= rel * max(1.0, abs(phi))
    return ok, {"cut_at_bbar": v, "phi": phi}


def check_no_good(cut, bbar: np.ndarray, tol: float) -> tuple[bool, dict]:
    """Prop. 4.6: b̄ violates the cut; every single-coordinate flip of b̄ satisfies it."""
    bbar = np.asarray(bbar, float)
    flips = np.abs(np.eye(bbar.size) - bbar[None, :])      # row i = b̄ with coordinate i flipped
    vals = cut.constant - flips @ cut.g
    ok = cut.value(bbar) > tol and bool(np.all(vals <= tol))
    return ok, {"at_bbar": cut.value(bbar), "max_at_flips": float(vals.max())}


def check_cardinality_cut(S: set[int] | list[int], N: int, n: int,
                          is_feasible: Callable[[np.ndarray], bool]) -> tuple[bool, dict]:
    """Prop. 4.5: Σ_{i∈S} b_i ≤ |S|−1 is valid iff every b ∈ B with S ⊆ supp(b) is
    infeasible. Enumerates all supersets of S with at most n beams."""
    S = sorted(int(i) for i in S)
    rest = [i for i in range(N) if i not in S]
    for extra in range(0, n - len(S) + 1):
        for T in itertools.combinations(rest, extra):
            b = np.zeros(N)
            b[S + list(T)] = 1.0
            if is_feasible(b):
                return False, {"witness": np.flatnonzero(b).tolist()}
    return True, {}


# --------------------------------------------------------------------------
# Registry of evaluated points and the §6.2 dispatcher
# --------------------------------------------------------------------------

@dataclass
class CutRegistry:
    """Every (b, Φ(b)) evaluated so far; new cuts are checked against all feasible ones."""
    N: int
    B: list[np.ndarray] = field(default_factory=list)
    phi: list[float] = field(default_factory=list)

    def add(self, b: np.ndarray, phi: float) -> None:
        self.B.append(np.asarray(b, float).copy())
        self.phi.append(float(phi))

    def feasible(self) -> tuple[np.ndarray, np.ndarray]:
        ph = np.asarray(self.phi)
        mask = np.isfinite(ph)
        if not mask.any():
            return np.zeros((0, self.N)), np.zeros(0)
        return np.vstack(self.B)[mask], ph[mask]

    def check(self, cut, tol: float) -> tuple[bool, dict]:
        """No evaluated feasible point may be cut off (§6.2 'all cuts')."""
        Bf, ph = self.feasible()
        if Bf.shape[0] == 0:
            return True, {"n_points": 0}
        vals = cut.constant - Bf @ cut.g
        if cut.is_optimality:
            slack = vals - ph - tol * np.maximum(1.0, np.abs(ph))
        else:
            slack = vals - tol
        worst = int(np.argmax(slack))
        ok = bool(slack[worst] <= 0.0)
        return ok, {"n_points": int(Bf.shape[0]), "worst_excess": float(slack[worst]),
                    "worst_b": np.flatnonzero(Bf[worst]).tolist()}


def verify(cut, context: dict, vcfg: dict) -> tuple[bool, dict]:
    """§6.2 dispatcher. context: cp, bbar, and for optimality cuts phi, alpha, beta, gamma,
    dual_optimal; for feasibility cuts alpha, beta, gamma; optional registry."""
    diag: dict = {"kind": cut.kind}
    ok = True
    cp, bbar = context["cp"], context["bbar"]
    if cut.kind == "opt_integer":
        o1, d1 = check_tightness(cut, bbar, context["phi"], vcfg["tightness_rel"])
        ok &= o1 and float(np.max(np.abs(cut.g))) <= abs(context["phi"]) * (1 + vcfg["tightness_rel"])
        diag.update(d1)
    elif cut.is_optimality:
        o1, d1 = check_dual_feasible(cp, context["alpha"], context["beta"], context["gamma"], vcfg["feas_tol"])
        ok &= o1
        diag.update(d1)
        if context.get("dual_optimal", False):
            o2, d2 = check_tightness(cut, bbar, context["phi"], vcfg["tightness_rel"])
            ok &= o2
            diag.update(d2)
    elif cut.kind in ("feas_classical", "feas_iis"):
        o1, d1 = check_farkas(cp, bbar, context["alpha"], context["beta"], context["gamma"],
                              vcfg["feas_tol"], vcfg["farkas_margin"])
        ok &= o1
        diag.update(d1)
    elif cut.kind == "no_good":
        o1, d1 = check_no_good(cut, bbar, vcfg["feas_tol"])
        ok &= o1
        diag.update(d1)
    elif cut.kind == "feas_cover":
        # T must be certified infeasible by a Farkas ray checked on the FULL system at b = 1_T,
        # and b̄ ⊆ T (the cut removes the evaluated point)
        T = np.zeros(cp.N)
        T[cut.provenance["T"]] = 1.0
        o1, d1 = check_farkas(cp, T, context["alpha"], context["beta"], context["gamma"],
                              vcfg["feas_tol"], vcfg["farkas_margin"])
        o2 = cut.value(bbar) > 0.5 and bool(np.all((cut.g == 0) | (cut.g == 1)))
        ok &= o1 and o2
        diag.update(d1)
        diag["removes_bbar"] = o2
    elif cut.kind == "prune":
        # Φ(b) ≥ src(b) ≥ src(1_T) ≥ θ for every b ⊆ T, where src is a VALID optimality cut
        # (dual feasible, verified here) with g ≥ 0, so src(b) is non-increasing in b.
        src = context["source_cut"]
        T = np.zeros(cp.N)
        T[cut.provenance["T"]] = 1.0
        o1, d1 = check_dual_feasible(cp, context["alpha"], context["beta"], context["gamma"], vcfg["feas_tol"])
        theta = float(context["theta"])
        bound_T = src.value(T)
        o2 = bool(np.all(src.g >= -vcfg["feas_tol"])) and bound_T >= theta - vcfg["registry_tol"] * max(1.0, abs(theta))
        ok &= o1 and o2
        diag.update(d1)
        diag.update({"bound_T": bound_T, "theta": theta})
        reg = context.get("registry")
        if reg is not None:                 # only points that could still beat θ must survive
            Bf, ph = reg.feasible()
            keep = ph < theta - vcfg["registry_tol"] * max(1.0, abs(theta))
            vals = cut.constant - Bf[keep] @ cut.g if keep.any() else np.zeros(0)
            o3 = bool(np.all(vals <= vcfg["registry_tol"]))
            ok &= o3
            diag["registry"] = {"n_points": int(keep.sum()), "ok": o3}
            context = {**context, "registry": None}
    elif cut.kind == "feas_coverage":
        # V8 (#2): multipliers α = e_j, β = 0, γ = A_j (gated) must be a valid Farkas-type
        # certificate (Aᵀα − Gᵀβ − γ ≤ 0, nonnegative), and the stored cut must equal it.
        j = int(cut.provenance["row"])
        alpha = np.zeros(cp.A.shape[0])
        alpha[j] = 1.0
        gamma = np.asarray(cp.A[j].todense()).ravel()[cp.gated]
        red = float(np.max(cp.reduced_lhs(alpha, np.zeros(cp.G.shape[0]), gamma), initial=-np.inf))
        o1 = red <= vcfg["feas_tol"] and float(np.min(gamma, initial=0.0)) >= 0
        d1 = {"ray_viol": red}
        hj = float(cp.h[j])
        o2 = hj > 0 and abs(cut.constant - 1.0) <= vcfg["feas_tol"] and \
            np.allclose(cut.g, cp.beam_coef(gamma) / hj, rtol=1e-9, atol=1e-12)
        ok &= o1 and bool(o2)
        diag.update(d1)
        diag["matches_row"] = bool(o2)
    elif cut.kind == "cardinality":
        o1, d1 = check_cardinality_cut(np.flatnonzero(bbar), cp.N, context["n"], context["is_feasible"])
        ok &= o1
        diag.update(d1)
    else:
        raise ValueError(f"unknown cut kind {cut.kind}")
    reg = context.get("registry")
    if reg is not None:
        o3, d3 = reg.check(cut, vcfg["registry_tol"])
        ok &= o3
        diag["registry"] = d3
    diag["valid"] = bool(ok)
    if not ok and vcfg["mode"] == "strict" and context.get("raise_on_fail", True):
        raise CutValidityError(f"cut failed verification: {diag}")
    return bool(ok), diag
