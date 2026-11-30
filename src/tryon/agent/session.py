"""Shared state the chat tools act on: catalog, models, results, review verdicts. Models load lazily, once."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import load_config
from .graph import JobResult

ROOT = Path(__file__).resolve().parents[3]


@dataclass
class Session:
    profile: str = "demo"                     # "demo" (CPU, synthetic) or "real" (GPU, free HF models)
    catalog_csv: str | None = None
    models_csv: str | None = None
    cfg: dict[str, Any] = field(default_factory=dict)
    products: dict[str, Any] = field(default_factory=dict)
    models: dict[str, Any] = field(default_factory=dict)
    results: dict[str, JobResult] = field(default_factory=dict)
    reviews: dict[str, dict[str, str]] = field(default_factory=dict)
    run_dir: Path = field(default_factory=lambda: ROOT / "runs" / time.strftime("chat-%Y%m%d-%H%M%S"))
    _cache: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.cfg = self.cfg or load_config("demo.yaml" if self.profile == "demo" else "default.yaml")
        if not self.products:
            if self.catalog_csv:
                from ..io import load_catalog

                self.products = {p.sku: p for p in load_catalog(self.catalog_csv)}
            elif self.profile == "demo":
                from ..synth import synthetic_catalog

                self.products = {p.sku: p for p in synthetic_catalog(12)}
        if not self.models:
            if self.models_csv:
                from ..io import load_models

                self.models = {m.model_id: m for m in load_models(self.models_csv)}
            elif self.profile == "demo":
                from ..synth import synthetic_model

                self.models = {m: synthetic_model(m) for m in ("M1", "M2")}

    def seg(self):
        if "seg" not in self._cache:
            if self.profile == "demo":
                from ..segment import SimSegmenter

                self._cache["seg"] = SimSegmenter()
            else:
                from ..segment import SegFormerSegmenter

                self._cache["seg"] = SegFormerSegmenter(self.cfg["models"]["garment_segmenter"])
        return self._cache["seg"]

    def tryon(self):
        if "tryon" not in self._cache:
            if self.profile == "demo":
                from ..generators import SimulatedTryOn

                self._cache["tryon"] = SimulatedTryOn()
            else:
                from ..generators import LeffaTryOn

                self._cache["tryon"] = LeffaTryOn()
        return self._cache["tryon"]

    def scene(self):
        if "scene" not in self._cache:
            if self.profile == "demo":
                from ..generators import SimScene

                self._cache["scene"] = SimScene()
            else:
                from ..generators import SDXLScene

                self._cache["scene"] = SDXLScene(self.cfg)
        return self._cache["scene"]
