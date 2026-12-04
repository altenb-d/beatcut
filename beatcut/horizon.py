"""Horizon detection and a coarse sketch of the frame's composition (owner: Quality).

Both feed the match cuts: a cut looks smooth when the horizon stays at about
the same height and bright and dark areas sit in about the same places, and
a generated transition between two such frames has much less to invent.

The horizon is found as the lower edge of the sky: smooth, fairly bright
pixels connected to the top of the frame. Every column whose top pixel is sky
gives one point of the skyline, and a robust line through those points gives
the height and the tilt. Deep in a canyon or under trees there is no sky
along most of the top edge; then the detector says so (NaN) instead of
guessing, and the composition sketch alone describes the frame.
"""
from __future__ import annotations

import cv2
import numpy as np

SKETCH = (8, 4)        # columns x rows of the composition sketch
MIN_SKY_COLUMNS = 0.5  # share of columns that must start in sky for a horizon


def sky_mask(bgr: np.ndarray) -> np.ndarray:
    """Boolean mask of sky pixels connected to the top edge of the frame.

    Sky here means smooth (little local texture) and either fairly bright or
    bluish, which also covers sunset and overcast skies. Rock, trees and
    buildings are textured, so they stop the sky from growing downwards.
    """
    img = bgr.astype(np.float32)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mean = cv2.blur(gray, (5, 5))
    texture = np.sqrt(np.maximum(cv2.blur(gray * gray, (5, 5)) - mean * mean, 0.0))
    blue = img[..., 0] >= img[..., 2] - 10.0
    candidate = (texture < 6.0) & ((mean > 110.0) | (blue & (mean > 60.0)))
    candidate = cv2.morphologyEx(candidate.astype(np.uint8), cv2.MORPH_OPEN,
                                 np.ones((3, 3), np.uint8))
    count, labels = cv2.connectedComponents(candidate, connectivity=4)
    top = set(np.unique(labels[0][candidate[0] > 0]).tolist()) - {0}
    if not top:
        return np.zeros(gray.shape, dtype=bool)
    return np.isin(labels, list(top))


def detect_horizon(bgr: np.ndarray) -> tuple[float, float, float]:
    """Return (height, tilt in degrees, confidence) of the horizon in a small BGR frame.

    height      0 = top of the frame, 1 = bottom; NaN without enough sky
    tilt        positive when the horizon falls towards the right; NaN as above
    confidence  share of columns that start in sky and end above the bottom
    """
    h, w = bgr.shape[:2]
    sky = sky_mask(bgr)
    starts_in_sky = sky[0]
    # depth of the sky in each column: first row from the top that is not sky
    depth = np.where(sky.all(axis=0), h, np.argmin(sky, axis=0))
    valid = starts_in_sky & (depth > 1) & (depth < h - 1)
    confidence = float(valid.mean())
    if confidence < MIN_SKY_COLUMNS:
        return float("nan"), float("nan"), confidence
    x = np.arange(w, dtype=float)[valid]
    y = depth[valid].astype(float)
    keep = np.ones(len(x), dtype=bool)
    for _ in range(2):  # drop the worst 30 %: peaks, trees on the skyline
        slope, offset = np.polyfit(x[keep], y[keep], 1)
        residual = np.abs(y - (slope * x + offset))
        keep = residual <= np.percentile(residual, 70)
    slope, offset = np.polyfit(x[keep], y[keep], 1)
    height = float(np.median(y[keep])) / h
    return height, float(np.degrees(np.arctan(slope))), confidence


def sketch(gray: np.ndarray) -> np.ndarray:
    """Coarse composition: mean brightness in an 8 x 4 grid, normalised to the frame.

    Normalising by the frame's own mean and spread compares where things are
    bright and dark, not how bright the whole frame is (exposure and mood are
    handled elsewhere). Returns 32 values, row by row.
    """
    small = cv2.resize(gray, SKETCH, interpolation=cv2.INTER_AREA).astype(np.float32)
    return ((small - small.mean()) / (small.std() + 8.0)).ravel()
