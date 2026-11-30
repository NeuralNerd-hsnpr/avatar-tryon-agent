"""Run manifest: what is needed to reproduce a run and explain any decision in it later."""

from __future__ import annotations

import json
import platform
import subprocess
import time
from importlib import metadata
from pathlib import Path
from typing import Any

from .config import config_hash

PACKAGES = ("numpy", "opencv-python-headless", "scikit-image", "langgraph", "langchain", "torch", "diffusers",
            "transformers")


def git_sha() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def build_manifest(cfg: dict[str, Any], generator: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    versions = {}
    for p in PACKAGES:
        try:
            versions[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    return {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "git_sha": git_sha(),
            "config_hash": config_hash(cfg), "generator": generator, "models": cfg.get("models", {}),
            "thresholds": cfg.get("thresholds", {}), "seeds": cfg["generation"]["seeds"],
            "python": platform.python_version(), "packages": versions, **(extra or {})}


def write_manifest(m: dict[str, Any], out_dir: str | Path) -> Path:
    p = Path(out_dir) / "manifest.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(m, indent=2))
    return p
