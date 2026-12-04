"""Per-frame image quality measures (owner: Quality).

Both functions take the small grayscale analysis frame (uint8).
"""
from __future__ import annotations

import cv2
import numpy as np


def sharpness(gray: np.ndarray) -> float:
    """Variance of the Laplacian: high for crisp detail, low for blur.

    Known weakness: it measures detail, not focus. A sharp shot of fog or
    plain sky scores lower than a slightly soft shot of a forest, and sensor
    noise raises the score. `selection` therefore only compares it on a log
    scale after normalising over the whole footage.
    """
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def color(bgr: np.ndarray) -> tuple[float, float]:
    """Return (warmth, colorfulness) of a small BGR frame.

    warmth        mean of (red - blue), -1 (blue, cold) .. +1 (orange, warm)
    colorfulness  Hasler and Suesstrunk's measure divided by 100; about 0 for
                  gray, 0.3 to 0.5 for a normal outdoor scene, above 0.8 for
                  very saturated pictures
    """
    b, g, r = [c.astype(np.float32) for c in cv2.split(bgr)]
    warmth = float((r - b).mean()) / 255.0
    rg, yb = r - g, 0.5 * (r + g) - b
    colorful = (np.sqrt(rg.std() ** 2 + yb.std() ** 2)
                + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))
    return warmth, float(colorful) / 100.0


def exposure(gray: np.ndarray) -> tuple[float, float, float]:
    """Return (score, brightness, clipped) for a frame.

    brightness  mean gray level, 0..1
    clipped     fraction of pixels that are almost pure black or white
    score       0..1 heuristic: 1 for a mid-toned frame without clipping,
                falling off for very dark/bright frames and for clipping
    """
    brightness = float(gray.mean()) / 255.0
    clipped = float(((gray <= 5) | (gray >= 250)).mean())
    score = (1.0 - clipped) * (1.0 - (2.0 * abs(brightness - 0.5)) ** 2)
    return float(score), brightness, clipped
