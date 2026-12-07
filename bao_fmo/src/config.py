"""Configuration loading and logging setup (spec §8)."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config" / "default.yaml"


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict[str, Any]:
    """Load the YAML config, then merge `overrides` recursively on top."""
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if overrides:
        _merge(cfg, overrides)
    return cfg


def _merge(base: dict, upd: dict) -> None:
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v


def resolve(path: str | Path) -> Path:
    """Resolve a config path relative to the package root."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def setup_logging(cfg: dict, name: str) -> logging.Logger:
    """Log to console and to logs/<name>.log (spec §8)."""
    log_dir = resolve(cfg["logging"]["dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(cfg["logging"]["level"])
    for h in list(root.handlers):
        root.removeHandler(h)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_dir / f"{name}.log")):
        h.setFormatter(fmt)
        root.addHandler(h)
    return logging.getLogger(name)
