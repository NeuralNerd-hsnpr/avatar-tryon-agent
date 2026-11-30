"""Product and model analysis, computed once per product / model and cached (keyed by image hash).

Product: garment mask on a light background, category and length inference when the feed lacks them,
mean Lab colour, LBP texture histogram, and the print artwork (crop) when there is one.
Model: person, face and body extent.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import cv2
import numpy as np
from skimage.color import rgb2lab
from skimage.feature import local_binary_pattern

from .segment import Segmenter
from .types import CATEGORIES, ModelPhoto, Product

# ---------- primitives ---------------------------------------------------------------------------


def largest_component(mask: np.ndarray) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n <= 1:
        return mask.astype(bool)
    return lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))


def product_mask(img: np.ndarray, tol: int = 30) -> np.ndarray:
    """Flat-lays are shot on a light, even background: estimate it from the border and keep the garment."""
    border = np.concatenate([img[:4].reshape(-1, 3), img[-4:].reshape(-1, 3),
                             img[:, :4].reshape(-1, 3), img[:, -4:].reshape(-1, 3)])
    bg = np.median(border, 0)
    m = (np.abs(img.astype(int) - bg).sum(-1) > tol).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return largest_component(m)


def bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def mean_lab(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    inner = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    if inner.sum() < 20:
        return np.full(3, np.nan)
    return rgb2lab(img[inner][None].astype(np.float64) / 255.0)[0].mean(0)


def lbp_hist(img: np.ndarray, mask: np.ndarray, p: int = 8, r: float = 1.0) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    inner = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    codes = local_binary_pattern(gray, p, r, method="uniform")[inner]
    h, _ = np.histogram(codes, bins=p + 2, range=(0, p + 2))
    return h / max(h.sum(), 1)


def _hash(img: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(img).tobytes()).hexdigest()


# ---------- product ------------------------------------------------------------------------------


@dataclass
class ProductProfile:
    mask: np.ndarray
    category: str
    category_source: str           # catalog | inferred
    length_class: str
    has_print: bool
    mean_lab: np.ndarray
    lbp: np.ndarray
    print_patch: np.ndarray | None        # the artwork crop (catalog bbox), matched on the worn garment
    aspect: float


def infer_category(aspect: float) -> str:
    """Height/width of the flat-lay. Long garments are dresses; short ones look like tops.

    A knee-length dress (aspect ~1.25) is easy to mistake for a long top. The QA loop catches this: the hem
    lands at the hip, the length check fails, and the `fix_category` repair re-runs it as a dress.
    Skirts and trousers cannot be told from a silhouette alone: they need the catalog field.
    """
    return "dresses" if aspect > 1.45 else "upper_body"


def infer_length(category: str | None, aspect: float) -> str:
    """Length class from flat-lay proportions (thresholds measured on the shapes, see tests).

    With no catalog category, length is read from the silhouette alone (not from the guessed category):
    if the category guess is wrong, the hem check then fails and the agent can repair it.
    """
    if category == "lower_body":
        return "knee" if aspect < 1.55 else "midi" if aspect < 1.9 else "maxi"
    return "hip" if aspect < 0.9 else "knee" if aspect < 1.4 else "midi" if aspect < 1.75 else "maxi"


def profile_product(p: Product) -> ProductProfile:
    pb = p.meta.get("print_bbox")
    return _profile_product(_hash(p.image), p.image, p.category, p.length_class, p.has_print,
                            tuple(pb) if pb else None)


_PRODUCT_CACHE: dict[tuple, ProductProfile] = {}


def _profile_product(key: str, img: np.ndarray, category, length_class, has_print, print_bbox) -> ProductProfile:
    ck = (key, category, length_class, has_print, print_bbox)
    if ck in _PRODUCT_CACHE:
        return _PRODUCT_CACHE[ck]
    m = product_mask(img)
    x0, y0, x1, y1 = bbox(m)
    aspect = (y1 - y0) / max(x1 - x0, 1)
    src = "catalog" if category in CATEGORIES else "inferred"
    cat = category if src == "catalog" else infer_category(aspect)
    length = length_class or infer_length(category if src == "catalog" else None, aspect)
    patch = None
    if print_bbox is not None:                     # the artwork only, not the weave around it
        bx0, by0, bx1, by1 = print_bbox
        patch = img[by0:by1, bx0:bx1].copy()
    prof = ProductProfile(m, cat, src, length, bool(has_print) and patch is not None,
                          mean_lab(img, m), lbp_hist(img, m), patch, aspect)
    _PRODUCT_CACHE[ck] = prof
    return prof


# ---------- model --------------------------------------------------------------------------------


@dataclass
class ModelProfile:
    person: np.ndarray
    face: np.ndarray
    body_top: int
    body_bottom: int


_MODEL_CACHE: dict[str, ModelProfile] = {}


def profile_model(m: ModelPhoto, seg: Segmenter) -> ModelProfile:
    key = _hash(m.image) + type(seg).__name__
    if key not in _MODEL_CACHE:
        person = seg.person(m.image)
        ys = np.nonzero(person.any(1))[0]
        _MODEL_CACHE[key] = ModelProfile(person, seg.face(m.image), int(ys.min()), int(ys.max()))
    return _MODEL_CACHE[key]
