"""Catalog I/O.

data/catalog.csv   sku, image, category, length_class, has_print, print_bbox      (empty cells allowed)
data/models.csv    model_id, image, consent
Image paths are relative to the CSV's folder. print_bbox is "x0 y0 x1 y1" in product-image pixels.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .types import CATEGORIES, ModelPhoto, Product


def load_rgb(path: str | Path, max_side: int | None = 1024) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    if max_side and max(im.size) > max_side:
        im.thumbnail((max_side, max_side))
    return np.array(im)


def _val(row: pd.Series, key: str):
    v = row.get(key)
    return None if v is None or (isinstance(v, float) and np.isnan(v)) or v == "" else v


def load_catalog(csv: str | Path) -> list[Product]:
    root = Path(csv).parent
    out = []
    for _, r in pd.read_csv(csv, dtype=str).iterrows():
        cat = _val(r, "category")
        bb = _val(r, "print_bbox")
        hp = _val(r, "has_print")
        out.append(Product(
            sku=r["sku"], image=load_rgb(root / r["image"]),
            category=cat if cat in CATEGORIES else None, length_class=_val(r, "length_class"),
            has_print=None if hp is None else hp.lower() in ("1", "true", "yes"),
            meta={"print_bbox": [int(x) for x in bb.split()]} if bb else {}))
    return out


def load_models(csv: str | Path) -> list[ModelPhoto]:
    root = Path(csv).parent
    return [ModelPhoto(r["model_id"], load_rgb(root / r["image"]),
                       consent=str(r.get("consent", "true")).lower() in ("1", "true", "yes"))
            for _, r in pd.read_csv(csv, dtype=str).iterrows()]
