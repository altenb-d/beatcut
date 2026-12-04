"""Match cuts by motion direction and composition.

A cut feels smooth when the movement just before it carries on just after it:
a pan to the right followed by another pan to the right reads as one long
pan, a pan to the right followed by one to the left jolts. It also helps when
the horizon stays at about the same height and bright and dark areas sit in
about the same places. The story mode adds `cut_cost` (motion) and
`composition_cost` (horizon and layout) for every pair of neighbouring shots
and prefers clips that continue each other across the cut.

Motion here is the mean optical flow of the frame (flow_dx, flow_dy in the
score files, frame widths per second). It moves opposite to the camera: a
camera panning right makes the image move left.
"""
from __future__ import annotations

import numpy as np

EDGE = 0.5     # seconds at the end / start of a shot whose motion counts for the cut
STILL = 0.05   # frame widths per second below which a shot counts as standing still


def _edge(s: dict, start: float, length: float, end: bool | None) -> np.ndarray:
    """Samples in the last (end=True) or first (end=False) EDGE seconds of a
    stretch of a clip, or the EDGE seconds around its middle (end=None)."""
    t = np.asarray(s["t"])
    if end is None:
        lo = start + 0.5 * (length - EDGE)
        hi = lo + EDGE
    else:
        lo, hi = (start + length - EDGE, start + length) if end else (start, start + EDGE)
    inside = (t >= lo - 1e-9) & (t < hi)
    if not inside.any():
        inside = np.zeros(len(t), dtype=bool)
        inside[int(np.argmin(np.abs(t - (hi if end else lo))))] = True
    return inside


def motion_at(s: dict, start: float, length: float, end: bool) -> np.ndarray:
    """Mean image motion (dx, dy) in the last (end=True) or first EDGE seconds of a stretch."""
    inside = _edge(s, start, length, end)
    return np.array([float(np.mean(s["flow_dx"][inside])), float(np.mean(s["flow_dy"][inside]))])


def look_at(s: dict, start: float, length: float, end: bool | None) -> tuple[np.ndarray, float]:
    """Composition sketch and horizon height at the end (end=True), start
    (end=False) or middle (end=None) of a stretch."""
    inside = _edge(s, start, length, end)
    layout = np.asarray(s["layout"])[inside].mean(axis=0)
    heights = np.asarray(s["horizon"])[inside]
    heights = heights[np.isfinite(heights)]
    # a horizon only counts if it is seen in most of these samples
    height = float(np.median(heights)) if len(heights) * 2 > inside.sum() else float("nan")
    return layout, height


def composition_cost(layout_a, layout_b, horizon_a, horizon_b) -> np.ndarray:
    """How differently two frames are built, from 0 (alike) to about 2. Broadcasts.

    Half of it is the mean difference of the composition sketches. The other
    half is the jump of the horizon: 4 x the difference in height, so a jump
    of a quarter of the frame costs 1, capped at 2. A horizon on one side
    only (open sky cut against a canyon wall) costs 0.7; no horizon on
    either side leaves just the sketches to compare.
    """
    layout = np.mean(np.abs(np.asarray(layout_a) - np.asarray(layout_b)), axis=-1)
    ha, hb = np.asarray(horizon_a, dtype=float), np.asarray(horizon_b, dtype=float)
    both = np.isfinite(ha) & np.isfinite(hb)
    one = np.isfinite(ha) ^ np.isfinite(hb)
    jump = np.where(both, np.minimum(2.0, 4.0 * np.abs(np.nan_to_num(ha) - np.nan_to_num(hb))),
                    np.where(one, 0.7, 0.0))
    return np.where(both | one, 0.5 * layout + 0.5 * jump, layout)


def cut_cost(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """How badly the motion breaks at a cut, from 0 (it carries on) to about 2 (it reverses).

    Works on arrays of motion vectors (..., 2) and broadcasts. The difference
    of the two motions is measured relative to the faster of them, so two
    equally fast pans in the same direction cost 0, a still shot followed by
    a pan costs about 1, and opposite pans cost about 2. Two still shots cost
    nothing.
    """
    before, after = np.asarray(before, dtype=float), np.asarray(after, dtype=float)
    diff = np.linalg.norm(before - after, axis=-1)
    scale = np.maximum(np.linalg.norm(before, axis=-1), np.linalg.norm(after, axis=-1)) + STILL
    return diff / scale


def describe(v: np.ndarray) -> str:
    """Plain words for a motion vector, from the camera's point of view."""
    dx, dy = float(v[0]), float(v[1])
    if np.hypot(dx, dy) < STILL:
        return "still"
    if abs(dx) >= abs(dy):
        return "pan right" if dx < 0 else "pan left"
    return "tilt down" if dy < 0 else "tilt up"
