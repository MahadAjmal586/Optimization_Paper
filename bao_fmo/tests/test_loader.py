"""§3.3 / §3.4 — mapping checks and clinical parameters on real TROTS files."""

from __future__ import annotations

import numpy as np
import pytest

from src.trots_loader import open_patient, patient_path


@pytest.mark.parametrize("pid", [101, 201, 301])
def test_mapping_and_parameters(cfg, pid):
    if not patient_path(pid, cfg).exists():
        pytest.skip(f"TROTS file for patient {pid} not present")
    tp = open_patient(pid, cfg)                      # raises on any failed check / mismatch
    bm = tp.mapping
    assert all(ok for ok, _ in bm.checks.values()) and len(bm.checks) == 4
    assert bm.N == 23 and bm.counts.sum() == tp.real
    assert np.allclose(np.diff(bm.gantry), 360 / 23, atol=0.01)
    assert np.array_equal(np.concatenate(bm.cols_of_beam), np.arange(tp.real))
    p = tp.params
    assert p["PD"] == 78.0 and p["PTV_max"] == 81.12
    hip = 45.0 if pid in (301, 304, 309) else 40.0
    assert p["max_limits"]["Hip (L)"] == hip and p["max_limits"]["Hip (R)"] == hip
    assert ("PTV Vesicles" in p["targets"]) == (200 <= pid < 300)
