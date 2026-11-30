"""Human parsing: person, garment and face masks.

SegFormerSegmenter  free `mattmdjaga/segformer_b2_clothes` (ATR labels), CPU or GPU
SimSegmenter        demo only, reads the synthetic layout from synth.py
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

UPPER, SKIRT, PANTS, DRESS, BELT, FACE = 4, 5, 6, 7, 8, 11
GARMENT_LABELS = (UPPER, SKIRT, PANTS, DRESS, BELT)


class Segmenter(Protocol):
    def person(self, img: np.ndarray) -> np.ndarray: ...
    def garment(self, img: np.ndarray) -> np.ndarray: ...
    def face(self, img: np.ndarray) -> np.ndarray: ...


class SegFormerSegmenter:
    def __init__(self, repo: str = "mattmdjaga/segformer_b2_clothes", device: str | None = None):
        import torch
        from transformers import (
            AutoModelForSemanticSegmentation,
            SegformerImageProcessor,
        )

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.proc = SegformerImageProcessor.from_pretrained(repo)
        self.model = AutoModelForSemanticSegmentation.from_pretrained(repo).to(self.device).eval()
        self._cache: dict[int, np.ndarray] = {}

    def labels(self, img: np.ndarray) -> np.ndarray:
        key = hash(img.tobytes())
        if key not in self._cache:
            t = self.torch
            inputs = self.proc(images=img, return_tensors="pt").to(self.device)
            with t.no_grad():
                logits = self.model(**inputs).logits
            up = t.nn.functional.interpolate(logits, size=img.shape[:2], mode="bilinear", align_corners=False)
            self._cache = {key: up.argmax(1)[0].cpu().numpy()}       # keep only the latest image
        return self._cache[key]

    def person(self, img: np.ndarray) -> np.ndarray:
        return self.labels(img) != 0

    def garment(self, img: np.ndarray) -> np.ndarray:
        return np.isin(self.labels(img), GARMENT_LABELS)

    def face(self, img: np.ndarray) -> np.ndarray:
        return self.labels(img) == FACE


class SimSegmenter:
    """DEMO ONLY: background, skin and base-clothes colours are known constants of the synthetic data."""

    def person(self, img: np.ndarray) -> np.ndarray:
        from .synth import BG_MODEL

        return np.abs(img.astype(int) - BG_MODEL).sum(-1) > 24

    def face(self, img: np.ndarray) -> np.ndarray:
        from .synth import HEAD

        cx, cy, r = HEAD
        yy, xx = np.mgrid[0: img.shape[0], 0: img.shape[1]]
        return (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r

    def garment(self, img: np.ndarray) -> np.ndarray:
        from .synth import BASE, SKIN

        px = img.astype(int)
        skin = np.abs(px - SKIN).sum(-1) < 40
        base = np.abs(px - BASE).sum(-1) < 30
        return self.person(img) & ~self.face(img) & ~skin & ~base
