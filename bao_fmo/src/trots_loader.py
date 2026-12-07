"""TROTS Prostate_VMAT reader (MATLAB v7.3 / HDF5) — spec §3.

Ported from prostate_vmat/src/trots_io.py (the Milestone-1 exploration code)
with two deliberate changes:
  * dose matrices are returned in float64 (spec §5.1, trap 11) — the stored
    data is float32, but every downstream computation runs in float64;
  * the four beamlet->beam mapping checks of §3.3 RAISE on failure instead of
    only being reported.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np
import scipy.sparse as sp

from .config import resolve

log = logging.getLogger(__name__)


class MappingError(RuntimeError):
    """A §3.3 beamlet->beam mapping check failed: refuse to build the instance."""


class ClinicalParameterMismatch(RuntimeError):
    """The file's PD / U / DL_k differ from the validated §3.4 table: stop and report."""


# --------------------------------------------------------------------------
# Generic MATLAB v7.3 (HDF5) readers
# --------------------------------------------------------------------------

def matlab_class(obj) -> str | None:
    mc = obj.attrs.get("MATLAB_class")
    if mc is None:
        return None
    return mc.decode() if isinstance(mc, bytes) else mc


def is_sparse_group(obj) -> bool:
    return isinstance(obj, h5py.Group) and "MATLAB_sparse" in obj.attrs


def load_sparse(obj) -> sp.csc_matrix:
    """Rebuild a MATLAB sparse matrix from its (data, ir, jc) HDF5 group (§3.2)."""
    nrows = int(obj.attrs["MATLAB_sparse"])
    jc = obj["jc"][()]
    return sp.csc_matrix((obj["data"][()].astype(np.float64), obj["ir"][()], jc),
                         shape=(nrows, len(jc) - 1))


def load_value(f: h5py.File, obj):
    """Recursively load an HDF5 object, dereferencing MATLAB struct/cell
    references, rebuilding sparse matrices and transposing 2-D dense arrays
    back to MATLAB orientation (§3.2)."""
    if isinstance(obj, h5py.Group):
        if is_sparse_group(obj):
            return load_sparse(obj)
        return {k: load_value(f, obj[k]) for k in obj.keys()}
    cls = matlab_class(obj)
    raw = obj[()]
    if cls == "char":
        return "".join(map(chr, np.asarray(raw).flatten()))
    if raw.dtype == h5py.special_dtype(ref=h5py.Reference):
        items = [load_value(f, f[r]) if r else None for r in np.asarray(raw).flatten()]
        return items[0] if len(items) == 1 else items
    arr = np.asarray(raw)
    if cls == "logical":
        arr = arr.astype(bool)
    return arr.T if arr.ndim == 2 else arr


def scalar(x):
    """Collapse a 1-element array (TROTS stores scalars as 1x1) to a Python number."""
    if isinstance(x, np.ndarray) and x.size == 1:
        return x.flatten()[0].item()
    return x


def load_struct_array(f: h5py.File, group) -> list[dict]:
    """A MATLAB struct array is a group with one reference dataset per field."""
    columns, n = {}, 0
    for name in group.keys():
        refs = group[name][()].flatten()
        columns[name] = [load_value(f, f[r]) if r else None for r in refs]
        n = max(n, len(refs))
    return [{k: (v[i] if i < len(v) else None) for k, v in columns.items()} for i in range(n)]


# --------------------------------------------------------------------------
# TROTS containers
# --------------------------------------------------------------------------

@dataclass
class MatrixInfo:
    """Metadata of one data.matrix entry, readable without loading A."""
    index: int
    name: str
    nrows: int
    ncols: int
    storage: str            # "dense" | "sparse"
    nnz: int | None


@dataclass
class BeamMapping:
    """Beamlet -> beam mapping P_i (§3.3): contiguous column blocks in gantry order."""
    N: int
    counts: np.ndarray                  # |P_i| = ElementIndex[i]
    gantry: np.ndarray                  # degrees
    couch: np.ndarray
    collimator: np.ndarray
    starts: np.ndarray                  # block starts, length N+1
    beam_of_col: np.ndarray             # beam index of every column 0..real-1
    cols_of_beam: list[np.ndarray]      # P[i] as global column indices
    fields: list                        # BEV grids (1-based local beamlet ids)
    beamlet_mm: np.ndarray
    checks: dict = field(default_factory=dict)   # name -> (passed, detail)


@dataclass
class TrotsPatient:
    """Light-weight handle on one TROTS file: everything except the dose matrices."""
    pid: int
    path: Path
    matrices: list[MatrixInfo]
    misc: dict
    problem: list[dict]
    mapping: BeamMapping
    params: dict
    solutions: dict[str, np.ndarray]

    @property
    def real(self) -> int:
        return int(self.misc["real"])

    def matrix_info(self, name: str, multi_row: bool = True) -> MatrixInfo:
        """Select a data.matrix entry by name AND row count (trap 9): mean-dose
        matrices are stored pre-collapsed as single rows."""
        hits = [m for m in self.matrices if m.name == name and ((m.nrows > 1) == multi_row)]
        if len(hits) != 1:
            raise KeyError(f"patient {self.pid}: expected exactly one matrix '{name}' "
                           f"(multi_row={multi_row}), found {len(hits)}")
        return hits[0]

    def load(self, name: str, multi_row: bool = True) -> np.ndarray | sp.csr_matrix:
        """Load one dose matrix in float64, columns 0..real-1 only."""
        info = self.matrix_info(name, multi_row)
        with h5py.File(self.path, "r") as f:
            return load_matrix(f, info.index, self.real)


def list_matrices(f: h5py.File) -> list[MatrixInfo]:
    """Names / shapes / storage of every data.matrix entry, from metadata only."""
    refs_a = f["data/matrix/A"][()].flatten()
    refs_n = f["data/matrix/Name"][()].flatten()
    out = []
    for i, (ra, rn) in enumerate(zip(refs_a, refs_n)):
        name = load_value(f, f[rn])
        o = f[ra]
        if is_sparse_group(o):
            out.append(MatrixInfo(i, name, int(o.attrs["MATLAB_sparse"]), len(o["jc"]) - 1,
                                  "sparse", int(o["data"].shape[0])))
        else:
            shp = o.shape[::-1] if len(o.shape) == 2 else o.shape
            out.append(MatrixInfo(i, name, int(shp[0]), int(shp[1]), "dense", None))
    return out


def load_matrix(f: h5py.File, index: int, ncols: int | None = None):
    """Load data.matrix(index).A as float64 (dense ndarray or CSR), truncated to
    the first `ncols` (= data.misc.real) columns (§3.2)."""
    o = f[f["data/matrix/A"][()].flatten()[index]]
    if is_sparse_group(o):
        A = load_sparse(o).tocsr()
    else:
        A = np.asarray(o[()], dtype=np.float64).T
    if ncols is not None and A.shape[1] > ncols:
        A = A[:, :ncols]
    return A


def load_problem(f: h5py.File, key: str = "problem") -> list[dict]:
    rows = load_struct_array(f, f[key])
    for r in rows:
        for k in ("Type", "IsConstraint", "Minimise", "Objective", "Weight", "Priority",
                  "Active", "dataID", "Sufficient"):
            if k in r:
                r[k] = scalar(r[k])
        p = r.get("Parameters")
        r["Parameters"] = np.asarray(p).flatten() if isinstance(p, np.ndarray) else p
    return rows


def load_misc(f: h5py.File) -> dict:
    return {k: scalar(v) for k, v in load_value(f, f["data/misc"]).items()}


def load_solutions(f: h5py.File, real: int) -> dict[str, np.ndarray]:
    """TROTS reference plans solutionX* (all 23 beams; a dose yardstick only, §3.7)."""
    return {k: np.asarray(f[k][()], dtype=np.float64).flatten()[:real]
            for k in f.keys() if k.lower().startswith("solution")}


def is_dose_structure(name: str) -> bool:
    n = name.lower()
    return not (n.startswith("smoothing") or n.startswith("sm2 beam"))


# --------------------------------------------------------------------------
# §3.3 beamlet -> beam mapping with the four mandatory checks
# --------------------------------------------------------------------------

def beam_mapping(f: h5py.File, real: int, matrices: list[MatrixInfo]) -> BeamMapping:
    """Derive P_i from patient.Beams.ElementIndex and run the four §3.3 checks.
    Raises MappingError if any check fails."""
    beams = load_value(f, f["patient/Beams"])
    bc = beams["BeamConfig"]
    counts = np.asarray(beams["ElementIndex"]).flatten().astype(int)
    N = len(counts)

    def as_arr(v):
        return np.array([scalar(x) for x in (v if isinstance(v, list) else [v])], dtype=float)

    gantry, couch, coll = as_arr(bc["Gantry"]), as_arr(bc["Couch"]), as_arr(bc["Collimator"])
    fields = bc["Field"] if isinstance(bc["Field"], list) else [bc["Field"]]
    starts = np.concatenate([[0], np.cumsum(counts)])
    beam_of_col = np.repeat(np.arange(N), counts)
    cols_of_beam = [np.arange(starts[i], starts[i + 1]) for i in range(N)]

    checks = {}
    checks["1 sum(ElementIndex) == data.misc.real"] = (
        int(counts.sum()) == int(real), f"{counts.sum()} vs {real}")
    num = int(scalar(beams["Num"]))
    checks["2 len(Gantry) == Beams.Num == #blocks"] = (
        len(gantry) == num == N, f"Gantry={len(gantry)}, Num={num}, blocks={N}")
    field_ok = all(sorted(F[F > 0].astype(int).tolist()) == list(range(1, c + 1))
                   for F, c in zip(fields, counts)) and len(fields) == N
    checks["3 Field[i] holds exactly local beamlets 1..ElementIndex[i]"] = (field_ok, f"{len(fields)} grids")

    sm2 = sorted((m for m in matrices if m.name.lower().startswith("sm2 beam")),
                 key=lambda m: int(m.name.split()[-1]))
    refs_a = f["data/matrix/A"][()].flatten()
    bad = []
    for m in sm2:                      # loop over the 23 beams, not over beamlets
        k = int(m.name.split()[-1]) - 1
        o = f[refs_a[m.index]]
        if is_sparse_group(o):
            nzcols = np.nonzero(np.diff(o["jc"][()]))[0]
        else:
            nzcols = np.nonzero(np.any(np.asarray(o[()]).T != 0, axis=0))[0]
        if nzcols.size == 0 or nzcols.min() < starts[k] or nzcols.max() >= starts[k + 1]:
            bad.append(m.name)
    checks["4 'Sm2 beam k' nonzero columns only inside block k"] = (
        len(sm2) == N and not bad, f"{len(sm2)} matrices, bad={bad}")

    res = np.asarray(beams.get("Resolution", np.array([np.nan, np.nan]))).flatten()
    bm = BeamMapping(N, counts, gantry, couch, coll, starts, beam_of_col, cols_of_beam, fields, res, checks)
    failed = [k for k, (ok, _) in checks.items() if not ok]
    if failed:
        raise MappingError(f"beam mapping checks failed: {failed}; details={checks}")
    return bm


# --------------------------------------------------------------------------
# Clinical parameters (§3.4) read from `problem` and asserted
# --------------------------------------------------------------------------

def extract_clinical_params(problem: list[dict], matrices: list[MatrixInfo]) -> dict:
    """PD, PTV max and every voxel-wise max-dose limit, exactly as TROTS states them.
    PD = LTCP reference dose of the PTV; targets = every LTCP-constrained structure.
    For a linear constraint, Minimise=True means a MAXIMUM-dose constraint."""
    by_idx = {m.index: m for m in matrices}
    pd = ptv_max = ptv_min = None
    max_limits, mean_limits, targets = {}, {}, {}
    for r in problem:
        if not bool(round(r["IsConstraint"])):
            continue
        m = by_idx.get(int(r["dataID"]) - 1)
        if m is None or not is_dose_structure(m.name):
            continue
        t = int(r["Type"])
        if t == 4:
            targets[m.name] = float(r["Parameters"][0])
            if m.name == "PTV":
                pd = float(r["Parameters"][0])
        if t != 1:
            continue
        is_max = bool(round(r["Minimise"]))
        if m.name == "PTV":
            if is_max:
                ptv_max = float(r["Objective"])
            else:
                ptv_min = float(r["Objective"])
        elif m.nrows == 1:
            mean_limits[m.name] = float(r["Objective"])
        elif is_max:
            max_limits[m.name] = float(r["Objective"])
    return {"PD": pd, "PTV_max": ptv_max, "PTV_min": ptv_min, "max_limits": max_limits,
            "mean_limits": mean_limits, "targets": targets}


def trots_mean_weights(problem: list[dict], matrices: list[MatrixInfo]) -> dict[str, float]:
    """TROTS weights of the OAR mean-dose objectives (only for pf_source: trots, §3.6)."""
    by_idx = {m.index: m for m in matrices}
    out = {}
    for r in problem:
        m = by_idx.get(int(r["dataID"]) - 1)
        if (m is not None and m.nrows == 1 and not bool(round(r["IsConstraint"]))
                and int(r["Type"]) == 1 and m.name.endswith(" (mean)")):
            out[m.name[: -len(" (mean)")]] = float(r["Weight"])
    return out


def assert_clinical(params: dict, pid: int, cfg: dict) -> None:
    """Assert PD, U, DL_k, extra limits and the second target against §3.4.
    Raises ClinicalParameterMismatch on any difference (stop and report)."""
    exp, tol = cfg["expected"], cfg["expected"]["abs_tol"]
    problems = []

    def chk(label, got, want):
        if got is None or abs(got - want) > tol:
            problems.append(f"{label}: file={got} expected={want}")

    chk("PD", params["PD"], exp["PD"])
    chk("PTV max", params["PTV_max"], exp["PTV_max"])
    if params["PD"] and params["PTV_max"]:
        chk("U", round(params["PTV_max"] / params["PD"], 6), exp["U"])
    if params["PTV_min"] is not None:
        problems.append(f"unexpected linear PTV min constraint {params['PTV_min']}")
    for name, want in exp["DL"].items():
        if name.startswith("Hip") and pid in exp["DL_hip_exceptions"]["patients"]:
            want = exp["DL_hip_exceptions"]["value"]
        chk(f"DL[{name}]", params["max_limits"].get(name), want)
    two_target = pid in cfg["data"]["patients_two_target"]
    for name, want in exp["extra_max"].items():
        if name == "PTV low Maximum" and not two_target:
            if name in params["max_limits"]:
                problems.append(f"unexpected '{name}' in single-target patient")
            continue
        chk(f"extra max [{name}]", params["max_limits"].get(name), want)
    t2 = cfg["data"]["second_target_name"]
    if two_target:
        chk(f"PD_2 [{t2}]", params["targets"].get(t2), exp["PD_2"])
    elif t2 in params["targets"]:
        problems.append(f"unexpected second target in patient {pid}")
    known = set(exp["DL"]) | set(exp["extra_max"])
    extra = set(params["max_limits"]) - known
    if extra:
        problems.append(f"unvalidated max-dose structures: {sorted(extra)}")
    if problems:
        raise ClinicalParameterMismatch(f"patient {pid}: " + "; ".join(problems))


def patient_path(pid: int, cfg: dict) -> Path:
    return resolve(cfg["data"]["raw_dir"]) / cfg["data"]["file_pattern"].format(pid=pid)


def open_patient(pid: int, cfg: dict) -> TrotsPatient:
    """Open a TROTS file: matrices metadata, misc, problem, mapping (checked),
    clinical params (asserted), reference solutions. Dose matrices load lazily."""
    path = patient_path(pid, cfg)
    with h5py.File(path, "r") as f:
        matrices = list_matrices(f)
        misc = load_misc(f)
        problem = load_problem(f)
        real = int(misc["real"])
        mapping = beam_mapping(f, real, matrices)
        params = extract_clinical_params(problem, matrices)
        solutions = load_solutions(f, real)
    if mapping.N != cfg["expected"]["N"]:
        raise ClinicalParameterMismatch(f"patient {pid}: N={mapping.N}, expected {cfg['expected']['N']}")
    assert_clinical(params, pid, cfg)
    log.info("patient %d: N=%d beamlets=%d, mapping checks passed, clinical params match §3.4",
             pid, mapping.N, real)
    return TrotsPatient(pid, path, matrices, misc, problem, mapping, params, solutions)
