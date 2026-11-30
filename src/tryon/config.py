from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def _merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str | Path = "default.yaml") -> dict[str, Any]:
    """Load YAML; a file may say `extends: other.yaml` and override only what differs."""
    p = Path(path)
    if not p.exists():
        p = CONFIG_DIR / p
    cfg = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    parent = cfg.pop("extends", None)
    return _merge(load_config(p.parent / parent), cfg) if parent else cfg


def config_hash(cfg: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]
