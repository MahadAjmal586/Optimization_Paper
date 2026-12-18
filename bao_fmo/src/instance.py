"""Instance builder — spec §2.2, §5.2, §5.4, §5.5, §8.

`RawDose` holds the full, unreduced float64 dose matrices of one patient; it is
used for calibration (§3.5) and for every final dose evaluation (§1.4).
`Instance` is the solver-side object: c from the FULL OAR matrices, exact row
reduction, optional audited sampling, and an `.npz` cache keyed by the source
file hash plus every parameter that changes the reduced model.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from .config import resolve
from .trots_loader import TrotsPatient, trots_mean_weights

log = logging.getLogger(__name__)


class TargetInfeasible(RuntimeError):
    """A target voxel cannot reach its floor even with every beamlet at WL (§5.4)."""


# --------------------------------------------------------------------------
# Full dose data
# --------------------------------------------------------------------------

@dataclass
class RawDose:
    """Full float64 dose matrices of one patient (physical units, Gy per unit fluence)."""
    pid: int
    N: int
    beam_of_col: np.ndarray
    cols_of_beam: list[np.ndarray]
    angles: np.ndarray
    targets: dict[str, tuple[np.ndarray, float]]        # name -> (A, PD); first = primary
    ptv_max: float
    oars: dict[str, tuple[np.ndarray, float]]           # name -> (A full, DL)
    extra_max: dict[str, tuple[np.ndarray, float]]      # name -> (A full, limit)
    trots_weights: dict[str, float]
    solutions: dict[str, np.ndarray]

    @property
    def n_w(self) -> int:
        return len(self.beam_of_col)


def _dense(A) -> np.ndarray:
    return A.toarray() if sp.issparse(A) else np.ascontiguousarray(A, dtype=np.float64)


def load_raw_dose(tp: TrotsPatient, cfg: dict) -> RawDose:
    """Load every dose matrix the model needs, selected by name and row count (trap 9)."""
    dcfg = cfg["data"]
    p = tp.params
    targets = {dcfg["target_name"]: (_dense(tp.load(dcfg["target_name"])), p["PD"])}
    t2 = dcfg["second_target_name"]
    if t2 in p["targets"]:
        targets[t2] = (_dense(tp.load(t2)), p["targets"][t2])
    oars = {k: (_dense(tp.load(k)), p["max_limits"][k]) for k in dcfg["oar_names"]}
    extra = {}
    if dcfg["extra_max_structures"]:
        extra = {k: (_dense(tp.load(k)), p["max_limits"][k])
                 for k in dcfg["extra_max_names"] if k in p["max_limits"]}
    for name, (A, _) in {**targets, **oars, **extra}.items():
        if A.min() < 0:
            raise ValueError(f"patient {tp.pid}: negative dose coefficients in '{name}'")
    bm = tp.mapping
    return RawDose(tp.pid, bm.N, bm.beam_of_col, bm.cols_of_beam, bm.gantry, targets,
                   p["PTV_max"], oars, extra, trots_mean_weights(tp.problem, tp.matrices),
                   tp.solutions)


def objective_vector(oars: dict[str, tuple[np.ndarray, float]], PF: dict[str, float]) -> np.ndarray:
    """Implements (3.3.1) objective coefficients c_ip = Σ_k (PF_k/M_k) Σ_{j∈V_k} d^k_ipj,
    computed from the FULL OAR matrices, before any reduction (§2.2)."""
    return sum((PF[k] / A.shape[0]) * np.asarray(A.sum(axis=0)).ravel() for k, (A, _) in oars.items())


def priority_weights(raw: RawDose, cfg: dict) -> dict[str, float]:
    """PF_k: uniform by default; TROTS weights only when pf_source: trots (§3.6);
    pf_source: custom takes model.pf_custom (G-1, clinical priorities; a modelling choice)."""
    src = cfg["model"]["pf_source"]
    if src == "uniform":
        return {k: float(cfg["model"]["pf_uniform"]) for k in raw.oars}
    if src == "custom":
        return {k: float(cfg["model"]["pf_custom"][k]) for k in raw.oars}
    if src == "trots":
        return {k: raw.trots_weights[k] for k in raw.oars}
    raise ValueError(f"unknown pf_source {src}")


# --------------------------------------------------------------------------
# Solver-side instance
# --------------------------------------------------------------------------

@dataclass
class Block:
    """One constraint block of the compact form (3.5.1), physical units."""
    name: str
    kind: str              # "target_lower" | "target_upper" | "oar_max" | "extra_max" | "hd" (G-2)
    A: sp.csr_matrix       # rows kept after reduction / sampling
    rhs: float
    rows: np.ndarray       # indices of the kept rows in the full matrix
    n_full: int


@dataclass
class Instance:
    """Solver-side BAO-FMO instance (§2.1 symbols). Matrices in physical units;
    the scaling w' = w/WL is applied in compact.py (§5.2)."""
    pid: int
    N: int
    n_w: int
    beam_of_col: np.ndarray
    cols_of_beam: list[np.ndarray]
    angles: np.ndarray
    blocks: list[Block]
    c: np.ndarray                  # physical objective vector (FULL OAR matrices)
    PF: dict[str, float]
    M: dict[str, int]              # FULL OAR voxel counts
    PD: float
    L: float
    U: float
    WL: float
    PD_2: float | None = None
    L_2: float | None = None
    U_2: float | None = None
    reduction_log: dict = field(default_factory=dict)
    sampled: bool = False


def exact_reduction_mask(A: np.ndarray, rhs: float, WL: float, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """§5.4 exact reduction of a <= block: row j can bind only if
    maxdose_j = WL * Σ_ip d_ipj exceeds its RHS. Returns (keep mask, row_max)."""
    row_max = WL * np.asarray(A.sum(axis=1)).ravel()
    return row_max > rhs + tol * max(1.0, abs(rhs)), row_max


def sample_rows(row_max: np.ndarray, keep: np.ndarray, k: int, top_fraction: float,
                rng: np.random.Generator) -> np.ndarray:
    """§5.5 sampling of an OAR block: every k-th candidate row (random offset)
    plus the rows with the largest row_max. Returns the selected row indices."""
    cand = np.flatnonzero(keep)
    if cand.size == 0:
        return cand
    offset = int(rng.integers(k))
    every_k = cand[offset::k]
    n_top = int(np.ceil(top_fraction * cand.size))
    top = cand[np.argsort(row_max[cand])[::-1][:n_top]]
    return np.union1d(every_k, top)


def build_instance(raw: RawDose, cfg: dict, L: float, WL: float, L_2: float | None = None) -> Instance:
    """Assemble the (3.3.1) data: target lower/upper blocks, OAR max blocks and
    extra max blocks, with exact reduction (§5.4) and optional sampling (§5.5).
    c is computed from the FULL OAR matrices (§2.2)."""
    rcfg, scfg = cfg["reduction"], cfg["sampling"]
    tol = rcfg["tol"]
    PF = priority_weights(raw, cfg)
    c = objective_vector(raw.oars, PF)
    rng = np.random.default_rng(scfg["seed"])
    tnames = list(raw.targets)
    PD = raw.targets[tnames[0]][1]
    U = raw.ptv_max / PD
    PD_2 = raw.targets[tnames[1]][1] if len(tnames) > 1 else None
    U_2 = None
    if PD_2 is not None:
        if L_2 is None:
            raise ValueError("two-target patient needs L_2 (spec §3.5)")
        U_2 = cfg["model"]["U_2"] if cfg["model"]["U_2"] is not None else raw.ptv_max / PD_2

    blocks: list[Block] = []
    red: dict[str, dict] = {}

    def add_le(name: str, kind: str, A: np.ndarray, rhs: float, may_sample: bool) -> None:
        keep, row_max = (exact_reduction_mask(A, rhs, WL, tol) if rcfg["exact"]
                         else (np.ones(A.shape[0], bool), None))
        rows = np.flatnonzero(keep)
        if may_sample and scfg["enabled"]:
            if row_max is None:
                row_max = WL * A.sum(axis=1)
            rows = sample_rows(row_max, keep, scfg["k"], scfg["top_rows_fraction"], rng)
        blocks.append(Block(name, kind, sp.csr_matrix(A[rows]), rhs, rows, A.shape[0]))
        red[f"{kind}:{name}"] = {"full": int(A.shape[0]), "after_exact": int(keep.sum()),
                                 "kept": int(rows.size)}

    for t, (L_t, U_t) in zip(tnames, [(L, U), (L_2, U_2)]):
        A, pd_t = raw.targets[t]
        row_max = WL * A.sum(axis=1)
        cold = np.flatnonzero(row_max < L_t * pd_t)
        if cold.size:   # §5.4 feasibility pre-test, not a reduction
            raise TargetInfeasible(f"patient {raw.pid}: {cold.size} voxels of '{t}' cannot reach "
                                   f"{L_t * pd_t:.3f} Gy even with every beamlet at WL={WL}")
        blocks.append(Block(t, "target_lower", sp.csr_matrix(A), L_t * pd_t, np.arange(A.shape[0]), A.shape[0]))
        red[f"target_lower:{t}"] = {"full": int(A.shape[0]), "after_exact": int(A.shape[0]), "kept": int(A.shape[0])}
        add_le(t, "target_upper", A, U_t * pd_t, may_sample=False)    # all PTV voxels kept (§5.5)
    for k, (A, DL) in raw.oars.items():
        add_le(k, "oar_max", A, DL, may_sample=True)
    for k, (A, lim) in raw.extra_max.items():
        add_le(k, "extra_max", A, lim, may_sample=True)
    hd = cfg["model"].get("high_dose") or {}
    if hd.get("enabled"):
        # G-2: rows D_v − s_v ≤ T_k for the voxels that CAN exceed T_k (exact: WL·rowsum > T_k);
        # the excess variables s_v ≥ 0 are added in compact.py
        for k, T_k in hd["threshold_Gy"].items():
            add_le(k, "hd", raw.oars[k][0], float(T_k), may_sample=False)

    for key, v in red.items():
        log.info("reduction %-28s full=%6d after_exact=%6d kept=%6d (removed %.1f%%)", key,
                 v["full"], v["after_exact"], v["kept"], 100.0 * (1 - v["kept"] / max(1, v["full"])))
    return Instance(raw.pid, raw.N, raw.n_w, raw.beam_of_col, raw.cols_of_beam, raw.angles, blocks, c, PF,
                    {k: A.shape[0] for k, (A, _) in raw.oars.items()}, PD, L, U, WL, PD_2, L_2, U_2,
                    red, bool(scfg["enabled"]))


# --------------------------------------------------------------------------
# .npz cache (§8): keyed by source-file hash + reduction parameters
# --------------------------------------------------------------------------

def file_digest(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while b := fh.read(chunk):
            h.update(b)
    return h.hexdigest()


def cache_key(source: Path, cfg: dict, L: float, WL: float, L_2: float | None) -> str:
    """Hash of the source file plus every parameter that changes the reduced model."""
    params = {"L": float(L), "WL": float(WL), "L_2": None if L_2 is None else float(L_2), "reduction": cfg["reduction"], "sampling": cfg["sampling"],
              "data": {k: cfg["data"][k] for k in ("oar_names", "extra_max_structures", "extra_max_names")},
              "pf": [cfg["model"]["pf_source"], cfg["model"]["pf_uniform"]], "U_2": cfg["model"]["U_2"]}
    if cfg["model"]["pf_source"] == "custom":           # G-1 / G-2 keys only when used: old cache keys unchanged
        params["pf_custom"] = cfg["model"]["pf_custom"]
    if (cfg["model"].get("high_dose") or {}).get("enabled"):
        params["high_dose"] = cfg["model"]["high_dose"]
    h = hashlib.sha256((file_digest(source) + json.dumps(params, sort_keys=True)).encode())
    return h.hexdigest()[:16]


def save_instance(inst: Instance, path: Path) -> None:
    arrays: dict[str, np.ndarray] = {"beam_of_col": inst.beam_of_col, "angles": inst.angles, "c": inst.c}
    meta = {k: getattr(inst, k) for k in ("pid", "N", "n_w", "PD", "L", "U", "WL", "PD_2", "L_2", "U_2", "sampled")}
    meta.update({"PF": inst.PF, "M": inst.M, "reduction_log": inst.reduction_log, "blocks": []})
    for i, b in enumerate(inst.blocks):
        arrays.update({f"b{i}_data": b.A.data, f"b{i}_indices": b.A.indices, f"b{i}_indptr": b.A.indptr,
                       f"b{i}_rows": b.rows})
        meta["blocks"].append({"name": b.name, "kind": b.kind, "rhs": b.rhs, "n_full": b.n_full,
                               "shape": list(b.A.shape)})
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, meta=np.array(json.dumps(meta)), **arrays)


def load_instance(path: Path) -> Instance:
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    blocks = [Block(m["name"], m["kind"],
                    sp.csr_matrix((z[f"b{i}_data"], z[f"b{i}_indices"], z[f"b{i}_indptr"]), shape=tuple(m["shape"])),
                    m["rhs"], z[f"b{i}_rows"], m["n_full"]) for i, m in enumerate(meta["blocks"])]
    boc = z["beam_of_col"]
    cols = [np.flatnonzero(boc == i) for i in range(meta["N"])]
    return Instance(meta["pid"], meta["N"], meta["n_w"], boc, cols, z["angles"], blocks, z["c"], meta["PF"],
                    meta["M"], meta["PD"], meta["L"], meta["U"], meta["WL"], meta["PD_2"], meta["L_2"],
                    meta["U_2"], meta["reduction_log"], meta["sampled"])


def get_instance(tp: TrotsPatient, cfg: dict, L: float, WL: float, L_2: float | None = None,
                 raw: RawDose | None = None) -> Instance:
    """Return the cached instance if the key matches, else build and cache it."""
    key = cache_key(tp.path, cfg, L, WL, L_2)
    path = resolve(cfg["data"]["processed_dir"]) / f"P{tp.pid}_{key}.npz"
    if path.exists():
        log.info("loading cached instance %s", path.name)
        return load_instance(path)
    inst = build_instance(raw if raw is not None else load_raw_dose(tp, cfg), cfg, L, WL, L_2)
    save_instance(inst, path)
    log.info("cached instance %s", path.name)
    return inst
