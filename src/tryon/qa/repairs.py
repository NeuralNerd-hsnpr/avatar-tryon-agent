"""Repairs that fix an image without a new generation."""

from __future__ import annotations

import cv2
import numpy as np
from skimage.color import lab2rgb, rgb2lab


def colour_correct(img: np.ndarray, garment: np.ndarray, product_img: np.ndarray, product_mask: np.ndarray,
                   strength: float = 1.0) -> np.ndarray:
    """Reinhard colour transfer in Lab, inside the garment only: match the garment's per-channel mean and
    spread to the product photo. Edges are feathered so the correction does not draw a halo on the body."""
    if garment.sum() < 50:
        return img
    lab = rgb2lab(img.astype(np.float64) / 255.0)
    ref = rgb2lab(product_img[product_mask][None].astype(np.float64) / 255.0)[0]
    src = lab[garment]
    mu_s, sd_s = src.mean(0), src.std(0) + 1e-6
    mu_r, sd_r = ref.mean(0), ref.std(0) + 1e-6
    corrected = lab.copy()
    corrected[garment] = (src - mu_s) * (sd_r / sd_s) + mu_r
    rgb = np.clip(lab2rgb(corrected) * 255, 0, 255)
    alpha = cv2.GaussianBlur(garment.astype(np.float32), (0, 0), 1.5)[..., None] * strength
    return (rgb * alpha + img * (1 - alpha)).astype(np.uint8)
