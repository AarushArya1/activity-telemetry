"""Benchmark config loading. Kept separate from workflow_recon's config on purpose."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from workflow_recon.config import REPO_ROOT

BENCH_DIR = Path(__file__).resolve().parent
DEFAULT_PATH = BENCH_DIR / "config.yaml"


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def load_bench_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    with open(path or DEFAULT_PATH) as f:
        cfg = yaml.safe_load(f) or {}
    if overrides:
        cfg = _merge(cfg, overrides)
    dev, test = set(cfg["dev_ids"]), set(cfg["test_ids"])
    if dev & test:
        raise ValueError(f"dev_ids and test_ids overlap: {sorted(dev & test)}")
    return cfg


def rpath(p: str | Path) -> Path:
    """Resolve a path relative to the repo root."""
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def threshold_for(cfg: dict, method: str) -> float | None:
    t = cfg.get("confidence_threshold")
    if isinstance(t, dict):
        return t.get(method)
    return t
