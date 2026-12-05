"""Measure finished edits the same way, whatever mode made them.

`evaluate` reads EDLs and the score files of their clips and computes, for
every edit, numbers that say how well it is cut:

  order       share of cuts that go forward in recording time (1 = the trip
              is told in order)
  places      how many sections of the trip appear
  motion      mean motion break at the cuts (matchcuts.cut_cost: 0 = the
              movement carries on, about 2 = it reverses)
  layout      mean composition change at the cuts (matchcuts.composition_cost)
  repeats     cuts between two shots of the same view (filmed within
              repeat_minutes, alike at start, middle or end)
  tilted      shots that open or end in a tilt, or tilt a lot overall
  sharpness   mean log Laplacian variance of the shown frames
  motion~loud correlation of shot motion with the song's loudness

All of them come from the score files, so a random baseline, the story mode
and an ablation are measured with the same yardstick. None of them uses the
selection's own fit values.
"""
from __future__ import annotations

import numpy as np

from . import matchcuts
from .selection import (REPEAT_LOOK, REPEAT_MINUTES, TILT_EDGE, TILT_SHOT, clip_time,
                        clip_order, sections)

COLUMNS = ("shots", "order", "places", "motion", "layout", "repeats", "tilted",
           "sharpness", "motion~loud")


def _shot(s: dict, start: float, length: float) -> dict:
    t = np.asarray(s["t"])
    inside = (t >= start - 1e-9) & (t < start + length)
    if not inside.any():
        inside[int(np.argmin(np.abs(t - start)))] = True
    dy = np.abs(np.asarray(s["flow_dy"]))
    first = matchcuts._edge(s, start, length, end=False)
    last = matchcuts._edge(s, start, length, end=True)
    looks = {p: matchcuts.look_at(s, start, length, end=e)
             for p, e in (("in", False), ("mid", None), ("out", True))}
    return {
        "motion_in": matchcuts.motion_at(s, start, length, end=False),
        "motion_out": matchcuts.motion_at(s, start, length, end=True),
        "looks": looks,
        "tilted": bool(dy[first].mean() > 0.66 * TILT_EDGE or dy[last].mean() > 0.66 * TILT_EDGE
                       or dy[inside].mean() > 0.5 * TILT_SHOT),
        "sharpness": float(np.mean(np.log1p(np.asarray(s["sharpness"])[inside]))),
        "motion": float(np.mean(np.asarray(s["motion"])[inside])),
    }


def evaluate_edl(edl: dict, scores: dict[str, dict], settings: dict) -> dict:
    """Numbers for one edit (see the module docstring)."""
    fps = float(edl["fps"])
    segments = [seg for seg in edl["segments"] if seg["clip"] in scores]
    missing = len(edl["segments"]) - len(segments)
    shots = [_shot(scores[seg["clip"]], float(seg["start"]), seg["frames"] / fps)
             for seg in segments]
    times = [clip_time(seg["clip"], scores[seg["clip"]]) for seg in segments]
    order = clip_order(scores)
    labels, _ = sections(order, scores, settings)
    section_of = dict(zip(order, labels))
    minutes = float(settings.get("repeat_minutes", REPEAT_MINUTES))

    forward, motion, layout, repeats = [], [], [], 0
    for a, b, ta, tb in zip(shots, shots[1:], times, times[1:]):
        if ta is not None and tb is not None:
            forward.append(tb > ta)
        motion.append(float(matchcuts.cut_cost(a["motion_out"], b["motion_in"])))
        (la, ha), (lb, hb) = a["looks"]["out"], b["looks"]["in"]
        layout.append(float(matchcuts.composition_cost(la, lb, ha, hb)))
        alike = min(float(matchcuts.composition_cost(x[0], y[0], x[1], y[1]))
                    for x in a["looks"].values() for y in b["looks"].values())
        close = ta is not None and tb is not None and abs(tb - ta) / 60.0 <= minutes
        repeats += int(close and alike < 0.5 * REPEAT_LOOK)

    strengths = np.array([seg["strength"] for seg in segments])
    motions = np.array([shot["motion"] for shot in shots])
    corr = (float(np.corrcoef(strengths, motions)[0, 1])
            if len(shots) > 2 and strengths.std() > 0 and motions.std() > 0 else float("nan"))
    return {
        "shots": len(shots),
        "order": float(np.mean(forward)) if forward else float("nan"),
        "places": len({section_of[seg["clip"]] for seg in segments}),
        "motion": float(np.mean(motion)) if motion else float("nan"),
        "layout": float(np.mean(layout)) if layout else float("nan"),
        "repeats": repeats,
        "tilted": sum(shot["tilted"] for shot in shots),
        "sharpness": float(np.mean([shot["sharpness"] for shot in shots])) if shots else float("nan"),
        "motion~loud": corr,
        "missing": missing,
    }


def table(rows: list[tuple[str, dict]]) -> str:
    """A plain-text table of `evaluate_edl` results, one row per edit."""
    def cell(v):
        if isinstance(v, float):
            return "n/a" if not np.isfinite(v) else f"{v:.2f}"
        return str(v)

    width = max([len(name) for name, _ in rows] + [4])
    lines = ["edit".ljust(width) + "  " + "  ".join(c.rjust(11) for c in COLUMNS)]
    for name, result in rows:
        lines.append(name.ljust(width) + "  "
                     + "  ".join(cell(result[c]).rjust(11) for c in COLUMNS))
    return "\n".join(lines)
