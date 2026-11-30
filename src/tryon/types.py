"""Domain types. Images are RGB uint8 arrays (H, W, 3); masks are bool arrays (H, W)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

CATEGORIES = ("upper_body", "lower_body", "dresses")
# where the hem should end, as a fraction of body height measured from the top of the head
LENGTH_TARGETS = {"hip": 0.52, "knee": 0.72, "midi": 0.82, "maxi": 0.95}


@dataclass
class Product:
    sku: str
    image: np.ndarray                     # flat-lay or ghost-mannequin photo on a light background
    category: str | None = None        # from the catalog; inferred if missing
    length_class: str | None = None    # hip | knee | midi | maxi
    has_print: bool | None = None      # logo / graphic that must survive try-on
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class ModelPhoto:
    model_id: str
    image: np.ndarray
    consent: bool = True                  # only consented in-house models are ever used


@dataclass
class Job:
    product: Product
    model: ModelPhoto
    scene_prompt: str | None = None    # optional background for lifestyle shots

    @property
    def job_id(self) -> str:
        return f"{self.product.sku}@{self.model.model_id}"


@dataclass
class Checks:
    """Garment QA results for one image. Each check is measured on its own."""

    colour_de: float | None = None         # CIEDE2000 between product and garment palettes
    texture_chi2: float | None = None      # LBP histogram distance
    print_match: float | None = None       # share of product print keypoints found again (None: no print)
    hem_pos: float | None = None           # hem position, fraction of body height
    length_err: float | None = None        # |hem_pos - target|
    face_ssim: float | None = None         # model's face unchanged?
    outside_change: float | None = None    # mean change outside the garment zone (0..1)
    bleed: float | None = None             # garment pixels outside the body
    passes: dict[str, bool] = field(default_factory=dict)

    @property
    def failing(self) -> list[str]:
        return [k for k, ok in self.passes.items() if not ok]

    @property
    def all_pass(self) -> bool:
        return bool(self.passes) and all(self.passes.values())


@dataclass
class Attempt:
    image: np.ndarray
    seed: int
    round: int
    params: dict[str, Any]
    actions: list[str] = field(default_factory=list)   # repairs applied to reach this image
    checks: Checks | None = None


@dataclass
class Decision:
    action: str        # accept | colour_correct | fix_category | raise_detail | new_seeds | review
    reason: str
    chosen: int | None = None
