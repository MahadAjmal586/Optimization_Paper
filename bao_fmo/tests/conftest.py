"""Shared fixtures: package path, config, and the synthetic instance (spec §5.8 / §6)."""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from src.config import load_config  # noqa: E402


pytest.importorskip(load_config()["solver"]["backend"].replace("gurobi", "gurobipy"))


@pytest.fixture
def cfg():
    """Default config (solver.backend; the toy models fit even the size-limited licences)."""
    return load_config()


def all_selections(N: int, n: int) -> list[np.ndarray]:
    """Every b ∈ B = {b ∈ {0,1}^N : Σ b ≤ n}."""
    out = []
    for k in range(n + 1):
        for S in itertools.combinations(range(N), k):
            b = np.zeros(N)
            b[list(S)] = 1.0
            out.append(b)
    return out
