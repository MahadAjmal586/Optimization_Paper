"""M1 — loader and data inspection (spec §10 M1).

Prints every problem entry, every data.matrix with shape and density,
data.misc, the full patient.Beams contents, the derived beamlet->beam mapping
with the four §3.3 checks, and the extracted PD, U, DL_k.
Usage:  python experiments/inspect_m1.py --patient 101
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config, setup_logging  # noqa: E402
from src.trots_loader import (load_matrix, load_value, open_patient,  # noqa: E402
                              patient_path)

TYPE_NAMES = {1: "linear", 2: "quadratic", 3: "gEUD", 4: "LTCP", 5: "DVH", 6: "chain"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--patient", type=int, default=101)
    args = ap.parse_args()
    cfg = load_config()
    log = setup_logging(cfg, f"m1_inspect_{args.patient}")
    tp = open_patient(args.patient, cfg)          # raises on any mapping / parameter mismatch
    by_idx = {m.index: m for m in tp.matrices}

    log.info("=== problem entries (%d) ===", len(tp.problem))
    for r in tp.problem:
        m = by_idx[int(r["dataID"]) - 1]
        kind = "constraint" if bool(round(r["IsConstraint"])) else "objective"
        log.info("  %-22s mat=%-22s rows=%-6d type=%-9s %-10s Minimise=%d bound/obj=%-10g params=%s weight=%.4g",
                 r.get("Name", ""), m.name, m.nrows, TYPE_NAMES.get(int(r["Type"]), r["Type"]), kind,
                 int(round(r["Minimise"])), r["Objective"], np.round(r["Parameters"], 4).tolist()
                 if isinstance(r["Parameters"], np.ndarray) else r["Parameters"], r["Weight"])

    log.info("=== data.matrix (%d) ===", len(tp.matrices))
    with h5py.File(patient_path(args.patient, cfg), "r") as f:
        for m in tp.matrices:
            A = load_matrix(f, m.index, tp.real)
            nnz = A.nnz if hasattr(A, "nnz") else int(np.count_nonzero(A))
            log.info("  [%2d] %-22s %6d x %-5d %-6s density=%.3f  max=%.4g  dtype=%s",
                     m.index, m.name, A.shape[0], A.shape[1], m.storage,
                     nnz / max(1, A.shape[0] * A.shape[1]), float(abs(A).max()), A.dtype)
            del A
        beams = load_value(f, f["patient/Beams"])

    log.info("=== data.misc ===")
    for k, v in tp.misc.items():
        log.info("  %s = %s", k, v)

    log.info("=== patient.Beams (raw) ===")
    for k, v in beams.items():
        if k == "BeamConfig":
            for kk, vv in v.items():
                if kk == "Field":
                    log.info("  BeamConfig.Field: %d grids, shapes %s", len(vv), sorted({g.shape for g in vv}))
                else:
                    log.info("  BeamConfig.%s = %s", kk, np.round(np.asarray(
                        [float(np.asarray(x).flatten()[0]) for x in (vv if isinstance(vv, list) else [vv])]), 3).tolist())
        else:
            log.info("  %s = %s", k, np.asarray(v).flatten().tolist() if isinstance(v, np.ndarray) else v)

    bm = tp.mapping
    log.info("=== beamlet -> beam mapping (contiguous blocks, gantry order) ===")
    for i in range(bm.N):
        log.info("  beam %2d  gantry=%7.2f  couch=%g coll=%g  cols %4d..%4d  |P_i|=%d",
                 i + 1, bm.gantry[i], bm.couch[i], bm.collimator[i], bm.starts[i], bm.starts[i + 1] - 1, bm.counts[i])
    log.info("  angle spacing: %s", np.unique(np.round(np.diff(bm.gantry), 2)).tolist())
    for name, (ok, detail) in bm.checks.items():
        log.info("  check %-55s %s (%s)", name, "PASS" if ok else "FAIL", detail)

    p = tp.params
    log.info("=== clinical parameters (asserted against spec §3.4) ===")
    log.info("  PD = %g Gy, PTV max = %g Gy, U = %.4f, linear PTV min = %s", p["PD"], p["PTV_max"],
             p["PTV_max"] / p["PD"], p["PTV_min"])
    for k, v in p["max_limits"].items():
        log.info("  max-dose limit  %-18s %g Gy", k, v)
    log.info("  targets (LTCP reference doses): %s", p["targets"])
    for k, x in tp.solutions.items():
        log.info("  reference %s: %d nonzero beamlets, max=%.4g", k, int(np.count_nonzero(x)), x.max())


if __name__ == "__main__":
    main()
