"""Motion analysis from dense optical flow (owner: Motion).

First version: one Farneback flow field per analysis step, summarised as an
overall magnitude and a mean direction. Camera and scene motion are still
mixed together, see `split_camera_scene`.
"""
from __future__ import annotations

import cv2
import numpy as np


def dense_flow(prev_gray: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """Farneback optical flow from `prev_gray` to `gray`, shape (H, W, 2) in pixels."""
    return cv2.calcOpticalFlowFarneback(
        prev_gray, gray, None,
        pyr_scale=0.5, levels=3, winsize=15, iterations=3,
        poly_n=5, poly_sigma=1.2, flags=0,
    )


def motion_stats(prev_gray: np.ndarray, gray: np.ndarray, dt: float) -> tuple[float, float, float]:
    """Return (magnitude, dx, dy) of the image motion between two frames `dt` seconds apart.

    All three are in frame widths per second, so they do not depend on the
    analysis resolution or sample rate. dx/dy describe how the image content
    moves (+x right, +y down); a camera panning right gives a negative dx.
    """
    flow = dense_flow(prev_gray, gray)
    scale = 1.0 / (gray.shape[1] * dt)
    magnitude = float(np.linalg.norm(flow, axis=2).mean() * scale)
    dx = float(flow[..., 0].mean() * scale)
    dy = float(flow[..., 1].mean() * scale)
    return magnitude, dx, dy


def split_camera_scene(flow: np.ndarray):
    """TODO: separate camera motion from scene motion.

    Plan: sample the flow on a grid, fit a homography to the point pairs with
    cv2.findHomography(..., cv2.RANSAC), and treat the fitted motion as the
    camera and the residual as scene motion (waves, people, cars). Add
    `camera_motion` and `scene_motion` columns to the score files so that
    selection can weight smooth pans and moving subjects separately.

    This also fixes a bias of the current mean: Farneback reports almost no
    flow in textureless sky, so pans over a big sky are underestimated.
    """
    raise NotImplementedError("camera/scene separation is not implemented yet")
