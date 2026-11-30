"""Synthetic catalog for CPU demos and tests: flat-lay products and in-house model photos.

The layout constants are shared with SimSegmenter and SimulatedTryOn, so the whole pipeline can run
without downloading a model. Nothing here is used in the real (GPU) profile.
"""

from __future__ import annotations

import zlib

import cv2
import numpy as np

from .types import LENGTH_TARGETS, ModelPhoto, Product

W, H = 256, 384
BG_MODEL = (240, 240, 236)
BG_PRODUCT = (248, 248, 248)
SKIN = (214, 176, 150)
BASE = (128, 128, 128)          # base clothes the model wears before try-on
HEAD = (128, 40, 22)            # cx, cy, r
BODY_TOP, BODY_BOTTOM = 18, 370
SHOULDER_Y, HIP_Y = 70, 200
TORSO_X = (94, 162)


def body_y(frac: float) -> int:
    return int(BODY_TOP + frac * (BODY_BOTTOM - BODY_TOP))


def _rng(*keys: object) -> np.random.Generator:
    return np.random.default_rng([zlib.crc32(str(k).encode()) for k in keys])


def _far_colour(rng: np.random.Generator) -> np.ndarray:
    """A garment colour well away from skin, base grey and both backgrounds (keeps demo segmentation clean)."""
    avoid = np.array([SKIN, BASE, BG_MODEL, BG_PRODUCT], float)
    while True:
        c = rng.integers(20, 236, 3)
        if np.min(np.linalg.norm(avoid - c, axis=1)) > 70:
            return c.astype(np.uint8)


def _pattern(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    c1, c2 = _far_colour(rng), _far_colour(rng)
    kind = rng.choice(["stripes", "checks", "solid"], p=[0.45, 0.35, 0.2])
    yy, xx = np.mgrid[0:h, 0:w]
    if kind == "solid":
        return np.tile(c1, (h, w, 1))
    p = int(rng.integers(7, 16))
    if kind == "stripes":
        a = rng.uniform(0, np.pi)
        band = ((xx * np.cos(a) + yy * np.sin(a)) // p) % 2
    else:
        band = ((xx // p) + (yy // p)) % 2
    return np.where(band[..., None] == 0, c1, c2).astype(np.uint8)


def _draw_print(img: np.ndarray, cx: int, cy: int, rng: np.random.Generator) -> tuple[int, int, int, int]:
    ink = (20, 20, 20) if img[cy, cx].mean() > 120 else (245, 245, 245)
    letters = "".join(rng.choice(list("AKMRTVXZ"), 3))
    cv2.rectangle(img, (cx - 30, cy - 16), (cx + 30, cy + 16), ink, 2)
    cv2.putText(img, letters, (cx - 25, cy + 9), cv2.FONT_HERSHEY_SIMPLEX, 0.75, ink, 2, cv2.LINE_AA)
    return cx - 34, cy - 20, cx + 34, cy + 20


def synthetic_product(sku: str, category: str, length_class: str, has_print: bool) -> Product:
    rng = _rng("product", sku)
    img = np.full((H, W, 3), BG_PRODUCT, np.uint8)
    mask = np.zeros((H, W), np.uint8)
    top = 40
    half = int(rng.integers(44, 56))
    if category == "upper_body":
        bottom = top + int(half * 2.1)
        cv2.rectangle(mask, (W // 2 - half, top), (W // 2 + half, bottom), 1, -1)
        cv2.rectangle(mask, (W // 2 - half - 28, top), (W // 2 - half, top + 40), 1, -1)
        cv2.rectangle(mask, (W // 2 + half, top), (W // 2 + half + 28, top + 40), 1, -1)
    else:
        aspect = {"knee": 1.8, "midi": 2.25, "maxi": 2.75}.get(length_class, 1.2)
        start = top if category == "dresses" else top + 60
        bottom = min(H - 10, start + int(2 * half * aspect))
        flare = int(half * rng.uniform(1.15, 1.45))
        poly = np.array([[W // 2 - half, start], [W // 2 + half, start],
                         [W // 2 + flare, bottom], [W // 2 - flare, bottom]], np.int32)
        cv2.fillPoly(mask, [poly], 1)
        if category == "dresses":
            cv2.rectangle(mask, (W // 2 - half - 22, top), (W // 2 - half, top + 34), 1, -1)
            cv2.rectangle(mask, (W // 2 + half, top), (W // 2 + half + 22, top + 34), 1, -1)
    pat = _pattern(H, W, rng)
    m = mask.astype(bool)
    img[m] = pat[m]
    meta = {"true_category": category, "true_length": length_class}
    if has_print:
        meta["print_bbox"] = _draw_print(img, W // 2, top + 55 if category != "lower_body" else top + 110, rng)
    return Product(sku, img, category, length_class, has_print, meta=meta)


def synthetic_model(model_id: str) -> ModelPhoto:
    rng = _rng("model", model_id)
    img = np.full((H, W, 3), BG_MODEL, np.uint8)
    cx, cy, r = HEAD
    cv2.rectangle(img, (cx - 7, cy + r - 2), (cx + 7, SHOULDER_Y), SKIN, -1)                     # neck
    cv2.rectangle(img, (TORSO_X[0] - 14, SHOULDER_Y + 2), (TORSO_X[0], HIP_Y - 10), SKIN, -1)   # arms
    cv2.rectangle(img, (TORSO_X[1], SHOULDER_Y + 2), (TORSO_X[1] + 14, HIP_Y - 10), SKIN, -1)
    cv2.rectangle(img, (100, HIP_Y), (126, BODY_BOTTOM), SKIN, -1)                               # legs
    cv2.rectangle(img, (130, HIP_Y), (156, BODY_BOTTOM), SKIN, -1)
    cv2.rectangle(img, (TORSO_X[0], SHOULDER_Y), (TORSO_X[1], HIP_Y), BASE, -1)                 # base top
    cv2.rectangle(img, (100, HIP_Y), (156, HIP_Y + 30), BASE, -1)                               # base shorts
    cv2.circle(img, (cx, cy), r, SKIN, -1)
    for _ in range(5):                                                                           # face features
        ex, ey = cx + int(rng.integers(-r // 2, r // 2)), cy + int(rng.integers(-r // 2, r // 2))
        cv2.ellipse(img, (ex, ey), (int(rng.integers(2, 6)), int(rng.integers(2, 5))), 0, 0, 360,
                    rng.integers(30, 120, 3).tolist(), -1)
    return ModelPhoto(model_id, img)


def synthetic_catalog(n: int = 12, seed: int = 0) -> list[Product]:
    """A mixed catalog. Some rows have no category, like real supplier feeds, so it must be inferred."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        cat = ["upper_body", "dresses", "dresses", "lower_body"][i % 4]
        length = "hip" if cat == "upper_body" else str(rng.choice(["knee", "midi", "maxi"]))
        missing = i % 5 == 2
        if missing:             # supplier feed without category: a knee dress that looks like a long top
            cat, length = "dresses", "knee"
        p = synthetic_product(f"SKU-{100 + i}", cat, length, has_print=bool(i % 3 == 0))
        if missing:
            p.category, p.length_class = None, None
        elif i % 7 == 5 and cat == "dresses":
            p.category = "upper_body"          # feed error: a dress listed as a top. Not auto-fixed: a human checks
        out.append(p)
    return out


def hem_target(length_class: str) -> float:
    return LENGTH_TARGETS[length_class]
