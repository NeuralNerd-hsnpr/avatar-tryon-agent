"""Per-defect garment checks. Each one measures a single thing, so a failure says what to repair.

colour        CIEDE2000 between the mean Lab colour of the product and of the worn garment
pattern       LBP texture histogram distance (chi-square)
print         locate the artwork by multi-scale NCC (anisotropic: try-on stretches a print differently across
              and along the body), then score the detail kept vs the original artwork (Laplacian variance ratio)
length        hem position as a fraction of body height vs the target for the length class
preservation  the model's face is unchanged (SSIM) and nothing changed outside the try-on zone
bleed         garment pixels painted outside the model's body
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from skimage.color import deltaE_ciede2000
from skimage.metrics import structural_similarity

from ..preprocess import ModelProfile, ProductProfile, bbox, lbp_hist, mean_lab
from ..segment import Segmenter
from ..types import LENGTH_TARGETS, Checks


def delta_e(lab_a: np.ndarray, lab_b: np.ndarray) -> float:
    if np.isnan(lab_a).any() or np.isnan(lab_b).any():
        return float("inf")
    return float(deltaE_ciede2000(lab_a[None, None], lab_b[None, None])[0, 0])


def allowed_zone(model: ModelProfile, frac: float = 0.10, flare: float = 0.45) -> np.ndarray:
    """Where a garment may appear: the body's convex hull plus a margin scaled to body height, widened below
    the hip by a drape envelope (a long skirt flares out). Paint outside this zone is bleed."""
    pts = cv2.findNonZero(model.person.astype(np.uint8))
    zone = np.zeros(model.person.shape, np.uint8)
    cv2.fillConvexPoly(zone, cv2.convexHull(pts), 1)
    h_body = model.body_bottom - model.body_top
    hip = model.body_top + int(0.52 * h_body)
    for y in range(hip, model.body_bottom + 1):
        xs = np.nonzero(zone[y])[0]
        if len(xs):
            grow = int(flare * (y - hip))
            zone[y, max(0, xs.min() - grow): xs.max() + grow + 1] = 1
    k = max(3, int(frac * h_body) | 1)
    return cv2.dilate(zone, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(bool)


def chi2(h1: np.ndarray, h2: np.ndarray) -> float:
    return float(0.5 * np.sum((h1 - h2) ** 2 / (h1 + h2 + 1e-10)))


SCALES_X = np.linspace(0.4, 1.2, 9)
SCALES_Y = np.linspace(0.5, 1.8, 11)


def print_match(prod: ProductProfile, img: np.ndarray, garment: np.ndarray, min_ncc: float = 0.45) -> float | None:
    """Locate the artwork (best multi-scale NCC), then score its fidelity as the detail kept: Laplacian
    variance of the found print over that of the original artwork at the same scale (1.0 = as sharp).
    Absolute NCC depends on the artwork; the detail ratio is comparable across products. 0 if not found."""
    if not prod.has_print or prod.print_patch is None:
        return None
    x0, y0, x1, y1 = bbox(garment)
    hay = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
    tpl = cv2.cvtColor(prod.print_patch, cv2.COLOR_RGB2GRAY)
    best, where, t_best = -1.0, (0, 0), None
    for sx in SCALES_X:
        for sy in SCALES_Y:
            t = cv2.resize(tpl, (max(8, int(tpl.shape[1] * sx)), max(8, int(tpl.shape[0] * sy))),
                           interpolation=cv2.INTER_AREA)
            if t.shape[0] < hay.shape[0] and t.shape[1] < hay.shape[1]:
                r = cv2.matchTemplate(hay, t, cv2.TM_CCOEFF_NORMED)
                _, v, _, loc = cv2.minMaxLoc(r)
                if v > best:
                    best, where, t_best = float(v), loc, t
    if t_best is None or best < min_ncc:
        return 0.0
    found = hay[where[1]: where[1] + t_best.shape[0], where[0]: where[0] + t_best.shape[1]]
    detail = lambda a: float(cv2.Laplacian(a.astype(np.float64), cv2.CV_64F).var())  # noqa: E731
    return float(min(1.0, detail(found) / max(detail(t_best), 1e-6)))


def hem_position(garment: np.ndarray, model: ModelProfile) -> float | None:
    rows = np.nonzero(garment.sum(1) > 6)[0]
    if len(rows) == 0:
        return None
    return float((rows.max() - model.body_top) / max(model.body_bottom - model.body_top, 1))


def face_ssim(a: np.ndarray, b: np.ndarray, face: np.ndarray) -> float | None:
    if face.sum() < 30:
        return None
    x0, y0, x1, y1 = bbox(face)
    ga = cv2.cvtColor(a[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
    gb = cv2.cvtColor(b[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
    win = min(7, (min(ga.shape) // 2) * 2 - 1)
    return float(structural_similarity(ga, gb, win_size=max(win, 3), data_range=255))


def run_checks(img: np.ndarray, model_img: np.ndarray, prod: ProductProfile, model: ModelProfile,
               seg: Segmenter, cfg: dict[str, Any]) -> Checks:
    t = cfg["thresholds"]
    c = Checks()
    garment = seg.garment(img)
    if garment.sum() < 50:
        c.passes = {"colour": False, "pattern": False, "length": False, "preservation": True, "bleed": True}
        return c

    c.colour_de = delta_e(prod.mean_lab, mean_lab(img, garment))
    c.passes["colour"] = c.colour_de <= t["colour_de_max"]

    c.texture_chi2 = chi2(prod.lbp, lbp_hist(img, garment))
    pm = print_match(prod, img, garment)
    c.print_match = pm
    c.passes["pattern"] = c.texture_chi2 <= t["texture_chi2_max"] and (pm is None or pm >= t["print_match_min"])

    c.hem_pos = hem_position(garment, model)
    target = LENGTH_TARGETS[prod.length_class]
    c.length_err = None if c.hem_pos is None else abs(c.hem_pos - target)
    c.passes["length"] = c.length_err is not None and c.length_err <= t["length_err_max"]

    c.face_ssim = face_ssim(model_img, img, model.face)
    zone = allowed_zone(model)
    outside = ~zone
    diff = np.abs(img.astype(int) - model_img.astype(int)).sum(-1) > 30
    c.outside_change = float(diff[outside].mean()) if outside.any() else 0.0
    c.passes["preservation"] = ((c.face_ssim is None or c.face_ssim >= t["face_ssim_min"])
                                and c.outside_change <= t["outside_change_max"])

    c.bleed = float((garment & ~zone).sum() / max(garment.sum(), 1))
    c.passes["bleed"] = c.bleed <= t["bleed_max"]
    return c
