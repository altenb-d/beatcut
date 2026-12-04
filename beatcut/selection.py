"""Turn per-clip scores and beat slots into an edit decision list (owner: Selection).

Three strategies fill the slots:

    story    default: the clips stay in the order they were filmed, and the
             music decides which of them make it in. Calm, darker footage for
             sad songs, bright and moving footage for happy and loud parts.
    scored   best-looking window of each clip; clips with more motion go on
             the more energetic parts of the song; order ignores time
    random   baseline: random clip, random position inside it

Both cut on the same beat grid, so comparing them isolates what the vision
side adds. The result (EDL) is a plain dict that `render` turns into video:

    {"mode": ..., "fps": 30, "segments": [
        {"slot": 0, "clip": "DJI_0042", "start": 3.2, "frames": 30,
         "out_start": 0.0, "strength": 0.7, "score": 0.81, "motion": 0.4}, ...]}

`start` is seconds into the clip, `frames` the length in output frames.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import matchcuts
from .beats import Slot


@dataclass
class Track:
    """Scores of one clip, normalised so they can be compared across clips."""
    clip: str
    t: np.ndarray       # sample times in seconds
    value: np.ndarray   # weighted mix of sharpness, exposure and motion, 0..1
    motion: np.ndarray  # motion, 0..1
    duration: float
    low: float = 0.0    # usable part of the clip, see usable_range
    high: float = -1.0  # -1 = until the end

    @property
    def dt(self) -> float:
        return float(self.t[1] - self.t[0]) if len(self.t) > 1 else self.duration


@dataclass
class Window:
    """A candidate stretch of one clip."""
    clip: str
    start: float
    length: float
    score: float   # mean `value` inside the window
    motion: float  # mean `motion` inside the window


def build_tracks(scores: dict[str, dict], weights: dict,
                 trim: dict | None = None, margin: float = 0.5) -> dict[str, Track]:
    """Normalise raw scores over the whole footage and mix them into one value.

    Sharpness is compared on a log scale between the 5th and 95th percentile
    of all samples; motion is divided by its 95th percentile. Percentiles keep
    a single extreme clip from flattening everything else.
    """
    if not scores:
        raise ValueError("no scores to select from; run `analyze` first")
    w_sharp, w_exp, w_motion = weights["sharpness"], weights["exposure"], weights["motion"]
    total = w_sharp + w_exp + w_motion
    if total <= 0:
        raise ValueError("selection.weights must not all be zero")

    log_sharp = {clip: np.log1p(s["sharpness"]) for clip, s in scores.items()}
    low, high = np.percentile(np.concatenate(list(log_sharp.values())), [5, 95])
    motion_high = np.percentile(np.concatenate([s["motion"] for s in scores.values()]), 95)

    tracks = {}
    for clip, s in scores.items():
        if high > low:
            sharp = np.clip((log_sharp[clip] - low) / (high - low), 0.0, 1.0)
        else:
            sharp = np.full(len(s["t"]), 0.5)
        if motion_high > 0:
            moving = np.clip(s["motion"] / motion_high, 0.0, 1.0)
        else:
            moving = np.zeros(len(s["t"]))
        value = (w_sharp * sharp + w_exp * s["exposure"] + w_motion * moving) / total
        track = Track(clip, s["t"], value, moving, float(s["duration"]))
        if trim is not None and "flow_dy" in s:
            track.low, track.high = usable_range(s, **_trim_args({"edge_margin": margin,
                                                                  "trim": trim}))
        tracks[clip] = track
    return tracks


def best_window(track: Track, length: float, margin: float = 0.0,
                exclude: list[tuple[float, float]] | None = None) -> Window | None:
    """Highest-scoring window of `length` seconds, or None if nothing fits.

    The window stays `margin` seconds away from both ends of the clip (start
    and stop of a recording are usually shaky) unless the clip is too short
    for that. Windows overlapping an interval in `exclude` are not considered.
    """
    n = max(1, int(round(length / track.dt)))
    if n > len(track.t):
        return None
    low, high = margin, track.duration - margin
    if track.high > track.low:  # trimmed: never fall back into the camera tilts
        low, high = max(low, track.low), min(high, track.high)
    elif high - low < length:
        low, high = 0.0, track.duration
    if high - low < length:
        return None

    starts = track.t[: len(track.t) - n + 1]
    allowed = (starts >= low - 1e-9) & (starts + length <= high + 1e-9)
    for a, b in exclude or []:
        allowed &= (starts + length <= a + 1e-9) | (starts >= b - 1e-9)
    if not allowed.any():
        return None

    # Sliding-window means from cumulative sums.
    value_sum = np.concatenate([[0.0], np.cumsum(track.value)])
    motion_sum = np.concatenate([[0.0], np.cumsum(track.motion)])
    means = (value_sum[n:] - value_sum[:-n]) / n
    best = int(np.argmax(np.where(allowed, means, -np.inf)))
    return Window(track.clip, float(starts[best]), length, float(means[best]),
                  float((motion_sum[best + n] - motion_sum[best]) / n))


def window_stats(track: Track, start: float, length: float) -> tuple[float, float]:
    """Mean (value, motion) of an arbitrary stretch of a clip."""
    inside = (track.t >= start - 1e-9) & (track.t < start + length)
    if not inside.any():
        inside = np.zeros(len(track.t), dtype=bool)
        inside[int(np.argmin(np.abs(track.t - start)))] = True
    return float(track.value[inside].mean()), float(track.motion[inside].mean())


def _fit(start: float, length: float, track: "Track", margin: float) -> float:
    """Clamp a window start so the window stays inside the usable part of the clip if possible."""
    low, high = _bounds(track, margin)
    high -= length
    if high < low:
        low, high = 0.0, max(0.0, track.duration - length)
    return round(float(min(max(start, low), high)), 3)


def _bounds(track: "Track", margin: float) -> tuple[float, float]:
    low, high = margin, track.duration - margin
    if track.high > track.low:
        low, high = max(low, track.low), min(high, track.high)
    return low, high


def _segment(slot: Slot, fps: float, track: Track, start: float) -> dict:
    score, moving = window_stats(track, start, slot.frames / fps)
    return {
        "slot": slot.index,
        "clip": track.clip,
        "start": start,
        "frames": slot.frames,
        "out_start": round(slot.start, 4),
        "strength": round(slot.strength, 4),
        "score": round(score, 4),
        "motion": round(moving, 4),
    }


def edl_random(tracks: dict[str, Track], slots: list[Slot], fps: float,
               margin: float, seed: int) -> list[dict]:
    """Baseline: every slot gets a random position in a random clip.

    Clips are drawn without replacement until all have been used once, so the
    baseline shows as much of the footage as the scored edit does.
    """
    rng = random.Random(seed)
    clips = sorted(tracks)
    pool: list[str] = []
    segments = []
    for slot in slots:
        length = slot.frames / fps
        for _ in range(len(clips)):
            if not pool:
                pool = clips[:]
                rng.shuffle(pool)
                if segments and len(pool) > 1 and pool[-1] == segments[-1]["clip"]:
                    pool[0], pool[-1] = pool[-1], pool[0]  # no clip twice in a row
            track = tracks[pool.pop()]
            low, high = _bounds(track, margin)
            high -= length
            if high < low:
                low, high = 0.0, track.duration - length
            if high >= low:
                segments.append(_segment(slot, fps, track, round(rng.uniform(low, high), 3)))
                break
        else:
            raise ValueError(f"no clip is long enough for a {length:.2f}s slot")
    return segments


def _avoid_repeats(order: list[Window], strengths: list[float]) -> None:
    """Keep a clip from following itself, which would look like a jump cut.

    Works in place: a window that sits next to another window of the same
    clip trades places with the window of another slot, if that removes the
    clash without creating a new one. Among the slots that work, the one
    closest in loudness is taken, so the motion matching is disturbed as
    little as possible. Best effort: with very little footage some repeats
    cannot be avoided.
    """
    def clashes(i: int) -> bool:
        return any(0 <= j < len(order) and order[j].clip == order[i].clip
                   for j in (i - 1, i + 1))

    for _ in range(3):  # a swap can free up options for an earlier clash
        changed = False
        for i in range(len(order)):
            if not clashes(i):
                continue
            best = None
            for j in range(len(order)):
                if j == i:
                    continue
                order[i], order[j] = order[j], order[i]
                solved = not clashes(i) and not clashes(j)
                order[i], order[j] = order[j], order[i]
                if solved and (best is None or abs(strengths[i] - strengths[j])
                               < abs(strengths[i] - strengths[best])):
                    best = j
            if best is not None:
                order[i], order[best] = order[best], order[i]
                changed = True
        if not changed:
            break


def edl_scored(tracks: dict[str, Track], slots: list[Slot], fps: float, margin: float,
               motion_on_strong_beats: bool = True, reuse_penalty: float = 0.3,
               seed: int = 0) -> list[dict]:
    """Pick the best windows of the footage and match motion to the loudness of the song."""
    typical = float(np.median([s.frames / fps for s in slots]))

    # 1. Collect one window per slot, best first. Each clip offers its best
    #    remaining window; taking another window from a clip that is already
    #    in the edit costs `reuse_penalty` per earlier use. So a clip is only
    #    repeated when its next window still beats what the unused clips
    #    offer, and weak clips are left out as long as there is enough footage.
    used: dict[str, list[tuple[float, float]]] = {clip: [] for clip in sorted(tracks)}
    offers = {clip: best_window(tracks[clip], typical, margin) for clip in used}
    picks: list[Window] = []
    while len(picks) < len(slots):
        ranked = [(window.score - reuse_penalty * len(used[clip]), clip)
                  for clip, window in offers.items() if window is not None]
        if not ranked:
            break
        clip = max(ranked, key=lambda item: item[0])[1]
        window = offers[clip]
        picks.append(window)
        used[clip].append((window.start, window.start + window.length))
        offers[clip] = best_window(tracks[clip], typical, margin, used[clip])

    if not picks:
        raise ValueError(f"no clip is long enough for a {typical:.2f}s slot")
    if len(picks) < len(slots):
        print(f"warning: footage only fills {len(picks)} of {len(slots)} slots; "
              "the edit ends early")
        slots = slots[: len(picks)]

    # 2. Decide which window goes into which slot.
    order: list[Window] = [None] * len(slots)
    if motion_on_strong_beats:
        by_motion = sorted(picks, key=lambda w: w.motion, reverse=True)
        by_strength = sorted(range(len(slots)), key=lambda i: slots[i].strength, reverse=True)
        for i, window in zip(by_strength, by_motion):
            order[i] = window
    else:
        order = picks[:]
        random.Random(seed).shuffle(order)
    _avoid_repeats(order, [s.strength for s in slots])

    # 3. Slots differ slightly in length, so re-centre each window on its slot.
    segments = []
    for slot, window in zip(slots, order):
        track = tracks[window.clip]
        length = slot.frames / fps
        centre = window.start + window.length / 2
        start = _fit(centre - length / 2, length, track, margin)
        segments.append(_segment(slot, fps, track, start))
    return segments


# ---------------------------------------------------------------- story mode

def usable_range(s: dict, margin: float = 0.5, window: float = 3.0,
                 vertical: float = 0.2, start_vertical: float = 0.1,
                 unsteady: float = 0.15) -> tuple[float, float]:
    """Part of a clip worth using: without the start and stop of the recording.

    Starting and stopping a recording comes with moving the camera into place:
    raising or lowering it, extending the stick, tilting up from the ground or
    a railing to the view, and a wobble until the gimbal settles. Within
    `window` seconds of either end, a sample counts as unsettled when

      * its vertical image motion exceeds `start_vertical` (at the start) or
        `vertical` (at the end) frame widths per second, or
      * the motion jerks: it changes by more than `unsteady` frame widths
        per second within 0.3 s (and clearly more than usual for the clip),
        as when the gimbal swings back and forth after the stick is extended.

    Everything up to the last unsettled sample at the start and from the
    first one at the end is cut off, plus `margin` seconds in any case. A
    pan, however fast, moves steadily in one direction, so it stays.

    Vertical motion is smoothed over 0.3 s first, so a single bump while
    walking does not count. Lowering the camera to stop a recording is
    often a swing or a roll whose mean flow stays small (wide-angle lens);
    it shows anyway when the sky leaves the frame: if the horizon was seen in
    most of the clip and is gone for good within `window` seconds of the
    end, the clip ends where it disappeared.
    """
    t = np.asarray(s["t"])
    dy = np.abs(np.asarray(s["flow_dy"], dtype=float))
    if len(dy) >= 3:
        dy = np.convolve(np.pad(dy, 1, mode="edge"), np.ones(3) / 3, mode="valid")
    duration = float(s["duration"])
    step = float(t[1] - t[0]) if len(t) > 1 else 0.1
    restless = np.zeros(len(t), dtype=bool)
    lag = 3  # samples, 0.3 s at the usual 10 per second
    if "flow_dx" in s and len(t) > lag + 1:
        v = np.stack([np.asarray(s["flow_dx"]), np.asarray(s["flow_dy"])], axis=1)
        jerk = np.zeros(len(t))
        jerk[lag:] = np.linalg.norm(v[lag:] - v[:-lag], axis=1)
        restless = jerk > max(unsteady, 3.0 * float(np.median(jerk)))
    start, end = margin, duration - margin
    head = np.where((t < window) & ((dy > start_vertical) | restless))[0]
    if len(head):
        start = max(start, float(t[head[-1]]) + step + 0.2)
    tail = np.where((t > duration - window) & ((dy > vertical) | restless))[0]
    if len(tail):
        # flow at sample i measures the motion between samples i-1 and i
        end = min(end, float(t[tail[0]]) - step - 0.2)
    if "horizon" in s and len(t) > 10:
        sky = np.isfinite(np.asarray(s["horizon"], dtype=float))
        before = sky[t <= duration - window]
        if len(before) and before.mean() >= 0.6 and not sky[-1]:
            last_seen = int(np.where(sky)[0][-1]) if sky.any() else -1
            gone = last_seen + 1
            if gone < len(t) and t[gone] > duration - window and t[-1] - t[gone] >= 0.5:
                end = min(end, float(t[gone]) - step - 0.2)
    return start, end


def _trim_args(settings: dict) -> dict:
    trim = settings.get("trim", {})
    return {"margin": float(settings.get("edge_margin", 0.5)),
            "window": float(trim.get("window", 3.0)),
            "vertical": float(trim.get("vertical", 0.2)),
            "start_vertical": float(trim.get("start_vertical", 0.1)),
            "unsteady": float(trim.get("unsteady", 0.15))}


def is_skipped(clip: str, patterns: list[str] | None) -> bool:
    """True if `clip` (a file name without extension) matches one of the
    `selection.skip` patterns. Patterns may carry an extension and use * and ?;
    case does not matter."""
    from fnmatch import fnmatch

    name = clip.lower()
    for pattern in patterns or []:
        stem = Path(str(pattern).strip()).stem.lower() if "." in str(pattern) else str(pattern).strip().lower()
        if fnmatch(name, stem):
            return True
    return False


def _normalise(values: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Map each clip's array to 0..1 using the 5th and 95th percentile of all clips."""
    low, high = np.percentile(np.concatenate(list(values.values())), [5, 95])
    if high <= low:
        return {k: np.full(len(v), 0.5) for k, v in values.items()}
    return {k: np.clip((v - low) / (high - low), 0.0, 1.0) for k, v in values.items()}


def clip_order(scores: dict[str, dict]) -> list[str]:
    """Clip ids in the order they were filmed.

    Uses the recording time where known. Clips without one keep the position
    their name gives them among their neighbours, so a folder with day
    prefixes (D03_DJI_0001) or without any times still sorts sensibly.
    """
    names = sorted(scores)
    known = [n for n in names if np.isfinite(scores[n].get("created", np.nan))]
    if not known:
        return names
    order = sorted(known, key=lambda n: (scores[n]["created"], n))
    for name in names:  # slot each unknown clip in right after its predecessor by name
        if name in order:
            continue
        before = [n for n in names if n < name and n in order]
        order.insert(order.index(before[-1]) + 1 if before else 0, name)
    return order


TIME_IN_NAME = re.compile(r"(20\d{2})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})")  # DJI_20261121165950_0077_D


def _name_time(name: str) -> float | None:
    """Recording time from a DJI-style file name, in seconds (camera's local time)."""
    m = TIME_IN_NAME.search(name)
    if not m:
        return None
    from datetime import datetime
    try:
        return datetime(*map(int, m.groups())).timestamp()
    except ValueError:
        return None


def clip_time(name: str, s: dict) -> float | None:
    """Recording time of a clip on the camera's clock: from a DJI file name if it
    has one, otherwise from the time stored in the file (shown in this computer's
    time zone). Comparable with the `from` times in selection.places."""
    t = _name_time(name)
    if t is None and np.isfinite(s.get("created", np.nan)):
        t = float(s["created"])
    return t


def chapters(order: list[str], scores: dict[str, dict], gap_hours: float = 2.0,
             split_at_night: bool = False) -> list[int]:
    """Section of the trip of every clip in `order`: a new one after every long pause.

    A pause of more than `gap_hours` between two recordings on the same day,
    usually a drive to the next park, starts a new section. A night does not,
    unless `split_at_night` is set: on a road trip you often reach the next
    place in the evening and carry on there the next morning.

    The length of a pause comes from the recording times stored in the files
    (UTC, so a camera clock that switches time zone on the way does not fake
    a pause); whether it spans a night comes from the camera's local clock in
    DJI file names. Times alone cannot tell a long break inside a park from a
    drive of the same length; `selection.places` settles that by hand.
    """
    from datetime import datetime

    result, section, last = [], 0, None
    for name in order:
        s = scores[name]
        utc = s.get("created", np.nan)
        local = clip_time(name, s)
        if local is not None:
            now = (float(utc) if np.isfinite(utc) else local, local)
            if last is not None:
                pause = now[0] - last[0] if np.isfinite(utc) and np.isfinite(last[2]) \
                    else now[1] - last[1]
                overnight = (datetime.fromtimestamp(now[1]).date()
                             != datetime.fromtimestamp(last[1]).date())
                if pause > gap_hours * 3600 and (split_at_night or not overnight):
                    section += 1
            last = (*now, utc)
        result.append(section)
    return result


def sections(order: list[str], scores: dict[str, dict], settings: dict) -> tuple[list[int], list[str]]:
    """Section index and section name of every clip in `order`.

    With `selection.places` (a list of {from: "YYYY-MM-DD HH:MM", name: ...},
    camera time), every clip belongs to the last place that started before it.
    Without it, `chapters` splits the trip at long pauses.
    """
    from datetime import datetime

    places = settings.get("places") or []
    if not places:
        labels = chapters(order, scores, float(settings.get("chapter_gap_hours", 2.0)),
                          bool(settings.get("split_at_night", False)))
        return labels, [f"section {k + 1}" for k in range(max(labels, default=-1) + 1)]
    starts = []
    for place in places:
        try:
            when = datetime.strptime(str(place["from"]).strip(), "%Y-%m-%d %H:%M").timestamp()
        except (KeyError, ValueError):
            raise ValueError(f"selection.places: each entry needs from: \"YYYY-MM-DD HH:MM\" "
                             f"and a name, got {place}") from None
        starts.append((when, str(place.get("name", f"place {len(starts) + 1}"))))
    starts.sort()
    raw = []
    for name in order:
        t = clip_time(name, scores[name])
        index = 0
        if t is not None:
            for k, (when, _) in enumerate(starts):
                if t >= when:
                    index = k
        raw.append(index)
    used = sorted(set(raw))  # places without clips drop out
    return [used.index(r) for r in raw], [starts[k][1] for k in used]


def trip_positions(order: list[str], scores: dict[str, dict], balance: str = "sections",
                   labels: list[int] | None = None) -> np.ndarray:
    """Where in the trip each clip lies, from 0 (start) to 1 (end).

    balance="clips": every clip counts the same, so a place with twice as many
    clips gets about twice as many shots. balance="sections" (or "days"):
    every section of the trip (`labels`, see `sections`) gets the same share
    of the song, however much was filmed there.
    """
    n = len(order)
    if balance == "clips":
        return (np.arange(n) + 0.5) / n
    if balance not in ("sections", "days"):
        raise ValueError(f"selection.balance must be 'sections' or 'clips', not '{balance}'")
    chapter = np.array(labels if labels is not None else chapters(order, scores))
    count = int(chapter.max()) + 1 if n else 0
    positions = np.zeros(n)
    for k in range(count):
        members = np.where(chapter == k)[0]
        positions[members] = (k + (np.arange(len(members)) + 0.5) / len(members)) / count
    return positions


def _story_fit(slots: list[Slot], fps: float, order: list[str], scores: dict[str, dict],
               mood: float, settings: dict):
    """Score every (slot, clip) pair; returns (fit, start) arrays of shape slots x clips."""
    w = settings["story_weights"]
    q_w = settings["weights"]
    sharp = _normalise({c: np.log1p(scores[c]["sharpness"]) for c in order})
    moving = _normalise({c: scores[c]["motion"] for c in order})
    look_parts = [_normalise({c: scores[c][key] for c in order})
                  for key in ("brightness", "warmth", "colorful")]
    quality_total = q_w["sharpness"] + q_w["exposure"]

    fit = np.full((len(slots), len(order)), -np.inf)
    start = np.zeros((len(slots), len(order)))
    ends = {  # what each shot looks like at its start ("in") and its end ("out")
        "motion_in": np.zeros((len(slots), len(order), 2)),
        "motion_out": np.zeros((len(slots), len(order), 2)),
        "layout_in": np.zeros((len(slots), len(order), 32)),
        "layout_out": np.zeros((len(slots), len(order), 32)),
        "horizon_in": np.full((len(slots), len(order)), np.nan),
        "horizon_out": np.full((len(slots), len(order)), np.nan),
        # the middle of the shot, only for spotting the same view twice in a row
        "layout_mid": np.zeros((len(slots), len(order), 32)),
        "horizon_mid": np.full((len(slots), len(order)), np.nan),
    }
    labels, _ = sections(order, scores, settings)
    position = trip_positions(order, scores, settings.get("balance", "sections"), labels)
    look_target = 0.15 + 0.7 * mood                         # sad = darker, colder, grayer
    for j, clip in enumerate(order):
        s = scores[clip]
        t = np.asarray(s["t"])
        if len(t) < 2:
            continue
        quality = (q_w["sharpness"] * sharp[clip] + q_w["exposure"] * s["exposure"]) / quality_total
        look = sum(part[clip] for part in look_parts) / len(look_parts)
        low, high = usable_range(s, **_trim_args(settings))
        sums = {name: np.concatenate([[0.0], np.cumsum(v)])
                for name, v in (("q", quality), ("m", moving[clip]), ("l", look))}
        dt = float(t[1] - t[0])
        means_cache: dict[int, tuple] = {}
        # How much the picture moves up or down: in the first and the last half
        # second of a shot (it should neither open nor end in the middle of a
        # tilt: still on the railing, or already dropping to the ground) and
        # over the whole shot (landscape shots read best as level pans).
        k = max(1, min(len(t), int(round(0.5 / dt))))
        tilt_sum = np.concatenate([[0.0], np.cumsum(np.abs(s["flow_dy"]))])
        tilt_edge = np.clip((tilt_sum[k:] - tilt_sum[:-k]) / k / TILT_EDGE, 0.0, 1.0)
        tilt_in = np.concatenate([tilt_edge, np.full(k - 1, tilt_edge[-1])])
        # Share of samples with sky in every half second: a shot that opens on
        # the view and ends without any sky has lost its view (the camera
        # swung down onto the ground or the rock).
        sky_sum = np.concatenate([[0.0], np.cumsum(np.isfinite(np.asarray(
            s.get("horizon", np.full(len(t), np.nan)), dtype=float)))])
        sky_edge = (sky_sum[k:] - sky_sum[:-k]) / k
        for i, slot in enumerate(slots):
            length = slot.frames / fps
            n = max(1, int(round(length / dt)))
            if n > len(t):
                continue
            starts = t[: len(t) - n + 1]
            allowed = (starts >= low - 1e-9) & (starts + length <= high + 1e-9)
            if not allowed.any():
                continue
            if n not in means_cache:
                means_cache[n] = tuple((v[n:] - v[:-n]) / n for v in sums.values())
            q, m, l = means_cache[n]
            motion_target = slot.strength * (0.15 + 0.85 * mood)  # sad songs want calm shots
            first = np.arange(len(starts))
            tilt_out = tilt_edge[np.clip(first + n - k, 0, len(tilt_edge) - 1)]
            tilt_all = np.clip((tilt_sum[first + n] - tilt_sum[first]) / n / TILT_SHOT, 0.0, 1.0)
            sky_in = sky_edge[np.clip(first, 0, len(sky_edge) - 1)]
            sky_out = sky_edge[np.clip(first + n - k, 0, len(sky_edge) - 1)]
            view_lost = np.clip(sky_in - sky_out, 0.0, 1.0)
            value = (w["quality"] * q
                     + w["motion"] * (1.0 - np.abs(m - motion_target))
                     + w["look"] * (1.0 - np.abs(l - look_target))
                     - w.get("steady_start", 0.0) * tilt_in[: len(starts)]
                     - w.get("steady_end", 0.0) * tilt_out
                     - w.get("tilt", 0.0) * tilt_all
                     - w.get("keep_view", 0.0) * view_lost)
            value = np.where(allowed, value, -np.inf)
            best = int(np.argmax(value))
            song_position = (i + 0.5) / len(slots)
            fit[i, j] = value[best] - w["timeline"] * abs(song_position - position[j])
            start[i, j] = float(starts[best])
            ends["motion_in"][i, j] = matchcuts.motion_at(s, start[i, j], length, end=False)
            ends["motion_out"][i, j] = matchcuts.motion_at(s, start[i, j], length, end=True)
            ends["layout_in"][i, j], ends["horizon_in"][i, j] = matchcuts.look_at(
                s, start[i, j], length, end=False)
            ends["layout_out"][i, j], ends["horizon_out"][i, j] = matchcuts.look_at(
                s, start[i, j], length, end=True)
            ends["layout_mid"][i, j], ends["horizon_mid"][i, j] = matchcuts.look_at(
                s, start[i, j], length, end=None)
    return fit, start, ends


TILT_EDGE = 0.15   # vertical motion (frame widths/s) at a shot's start or end that counts fully
TILT_SHOT = 0.1    # mean vertical motion over a whole shot that counts fully
REPEAT_MINUTES = 20.0   # clips filmed this close together are likely the same spot
REPEAT_LOOK = 0.6       # composition cost below which two frames look the same
POINTS = ("in", "mid", "out")


def _same_view(ends: dict, i: int) -> np.ndarray:
    """[k, j]: lowest composition cost between any of start, middle and end of
    the shot of clip k in slot i - 1 and any of those of clip j in slot i.

    Two shots of the same view rarely line up at the cut itself: one ends on
    the railing, the next opens on the view again. Comparing all three points
    catches that.
    """
    best = None
    for a in POINTS:
        for b in POINTS:
            cost = matchcuts.composition_cost(ends[f"layout_{a}"][i - 1][:, None, :],
                                              ends[f"layout_{b}"][i][None, :, :],
                                              ends[f"horizon_{a}"][i - 1][:, None],
                                              ends[f"horizon_{b}"][i][None, :])
            best = cost if best is None else np.minimum(best, cost)
    return best


def _cut_penalties(ends: dict, match: float, composition: float, repeat: float = 0.0,
                   times: np.ndarray | None = None, minutes: float = REPEAT_MINUTES):
    """Function giving, for slot i, the cost [k, j] of cutting from clip k (slot i-1) into clip j.

    Besides the motion and composition terms, `repeat` punishes cutting
    between two clips that were filmed close together and look alike at any
    point (see _same_view): that is the same view twice, which reads as a
    jump cut, not as a match cut. The penalty fades with the time between
    the clips (to a third after `minutes`) and with how different they look.
    """
    if times is not None:
        t = np.where(np.isfinite(times), times, np.nan)
        apart = np.abs(t[:, None] - t[None, :]) / 60.0
        close = np.where(np.isfinite(apart), np.exp(-apart / max(minutes, 1e-6)), 0.0)
    else:
        close = None
    has_mid = "layout_mid" in ends

    def penalty(i: int) -> np.ndarray:
        motion = matchcuts.cut_cost(ends["motion_out"][i - 1][:, None, :],
                                    ends["motion_in"][i][None, :, :])
        look = matchcuts.composition_cost(ends["layout_out"][i - 1][:, None, :],
                                          ends["layout_in"][i][None, :, :],
                                          ends["horizon_out"][i - 1][:, None],
                                          ends["horizon_in"][i][None, :])
        cost = match * motion + composition * look
        if repeat > 0 and close is not None:
            alike = _same_view(ends, i) if has_mid else look
            cost = cost + repeat * close * np.clip(1.0 - alike / REPEAT_LOOK, 0.0, 1.0)
        return cost
    return penalty


def _monotone_assignment(fit: np.ndarray, penalty=None) -> list[int]:
    """Clip index for every slot, strictly increasing, maximising the total fit.

    Dynamic programming over (slot, clip): best[i, j] is the best total for
    the first i + 1 slots when slot i shows clip j. Because clip indices must
    increase, the edit follows the order of filming and never repeats a clip.

    `penalty(i)`, if given, returns the cost [k, j] of a cut from clip k in
    slot i - 1 to clip j in slot i (see _cut_penalties), so the edit prefers
    neighbours that continue each other across the cut. O(slots x clips^2),
    vectorised per slot.
    """
    n_slots, n_clips = fit.shape
    best = np.full((n_slots, n_clips), -np.inf)
    came_from = np.zeros((n_slots, n_clips), dtype=int)
    best[0] = fit[0]
    earlier = np.tril(np.ones((n_clips, n_clips), dtype=bool), k=-1).T  # [k, j]: k < j
    for i in range(1, n_slots):
        candidates = np.repeat(best[i - 1][:, None], n_clips, axis=1)    # [k, j]
        if penalty is not None:
            candidates = candidates - penalty(i)
        candidates = np.where(earlier, candidates, -np.inf)
        came_from[i] = np.argmax(candidates, axis=0)
        reach = candidates[came_from[i], np.arange(n_clips)]
        best[i] = np.where(np.isfinite(reach) & np.isfinite(fit[i]), reach + fit[i], -np.inf)
    if not np.isfinite(best[-1]).any():
        return []
    path = [int(np.argmax(best[-1]))]
    for i in range(n_slots - 1, 0, -1):
        path.append(int(came_from[i, path[-1]]))
    return path[::-1]


def edl_story(scores: dict[str, dict], slots: list[Slot], fps: float, mood: float,
              settings: dict) -> list[dict]:
    """Clips in the order they were filmed, chosen and placed by the music."""
    order = clip_order(scores)
    if len(order) < len(slots):
        print(f"warning: {len(order)} clips for {len(slots)} slots; the edit ends after "
              f"{len(order)} shots (use more clips, a shorter max_duration or longer shots)")
        slots = slots[: len(order)]
    if any("layout" not in scores[c] for c in order):
        raise ValueError("some score files are from an older version (no horizon and layout); "
                         "run `analyze` again")
    fit, start, ends = _story_fit(slots, fps, order, scores, mood, settings)
    weights = settings["story_weights"]
    penalty = None
    times = np.array([np.nan if clip_time(c, scores[c]) is None else clip_time(c, scores[c])
                      for c in order], dtype=float)
    minutes = float(settings.get("repeat_minutes", REPEAT_MINUTES))
    if settings.get("match_cuts"):
        penalty = _cut_penalties(ends, float(weights.get("match", 0.0)),
                                 float(weights.get("composition", 0.0)),
                                 float(weights.get("repeat", 0.0)), times, minutes)
    elif float(weights.get("repeat", 0.0)) > 0:
        penalty = _cut_penalties(ends, 0.0, 0.0, float(weights["repeat"]), times, minutes)
    # Shorter edits if some clips are too short for their slot: drop slots from the end.
    wanted = len(slots)
    while slots:
        n = len(slots)
        path = _monotone_assignment(fit[:n], penalty)
        if path:
            break
        slots = slots[:-1]
    if slots and len(slots) < wanted:
        print(f"warning: only {len(slots)} of {wanted} shots could be filled in recording "
              "order (too few clips are long enough); the edit ends early. Shorter shots "
              "(beats.shot_range) or a shorter beats.max_duration help.")
    if not slots:
        raise ValueError("no clip is long enough for the shots; try a smaller "
                         "beats.shot_range or check the score files")
    chapter, place_names = sections(order, scores, settings)
    segments = []
    for i, (slot, j) in enumerate(zip(slots, path)):
        clip = order[j]
        s = scores[clip]
        begin = round(float(start[i, j]), 3)
        inside = (s["t"] >= begin) & (s["t"] < begin + slot.frames / fps)
        k = path[i - 1] if i else None
        cost = (None if i == 0 else round(float(matchcuts.cut_cost(
            ends["motion_out"][i - 1, k], ends["motion_in"][i, j])), 3))
        look = (None if i == 0 else round(float(matchcuts.composition_cost(
            ends["layout_out"][i - 1, k], ends["layout_in"][i, j],
            ends["horizon_out"][i - 1, k], ends["horizon_in"][i, j])), 3))
        heights = [ends["horizon_in"][i, j], ends["horizon_out"][i, j]]
        segments.append({
            "slot": slot.index,
            "clip": clip,
            "start": begin,
            "frames": slot.frames,
            "out_start": round(slot.start, 4),
            "strength": round(slot.strength, 4),
            "score": round(float(fit[i, j]), 4),
            "motion": round(float(np.mean(s["motion"][inside])) if inside.any() else 0.0, 4),
            "brightness": round(float(np.mean(s["brightness"][inside])) if inside.any() else 0.0, 4),
            "created": None if not np.isfinite(s.get("created", np.nan)) else float(s["created"]),
            "chapter": chapter[j],
            "place": place_names[chapter[j]],
            "motion_in": matchcuts.describe(ends["motion_in"][i, j]),
            "motion_out": matchcuts.describe(ends["motion_out"][i, j]),
            "horizon": [None if not np.isfinite(h) else round(float(h), 3) for h in heights],
            "cut_cost": cost,         # 0 = motion carries on across the cut, 2 = it reverses
            "composition_cost": look,  # 0 = frames built alike, about 2 = very different
        })
    return segments


def build_edl(mode: str, scores: dict[str, dict], slots: list[Slot], fps: float,
              settings: dict, seed: int | None = None, mood: float = 0.5) -> dict:
    """Build the full EDL dict for `mode` ("story", "scored" or "random")."""
    if not slots:
        raise ValueError("the beat grid is empty; check the song and the beats settings")
    seed = settings["seed"] if seed is None else seed
    margin = float(settings["edge_margin"])

    if mode == "story":
        missing = sorted(c for c, s in scores.items() if "warmth" not in s)
        if missing:
            raise ValueError(f"{len(missing)} score files are from an older version "
                             "(no color columns); run `analyze` again")
        segments = edl_story(scores, slots, fps, mood, settings)
        return {"version": 2, "mode": mode, "seed": seed, "fps": fps, "mood": round(mood, 3),
                "duration": round(sum(x["frames"] for x in segments) / fps, 4),
                "segments": segments}

    tracks = build_tracks(scores, settings["weights"], settings.get("trim"), margin)
    if mode == "random":
        segments = edl_random(tracks, slots, fps, margin, seed)
    elif mode == "scored":
        segments = edl_scored(tracks, slots, fps, margin, settings["motion_on_strong_beats"],
                              float(settings["reuse_penalty"]), seed)
    else:
        raise ValueError(f"unknown mode '{mode}' (use 'story', 'scored' or 'random')")

    return {
        "version": 1,
        "mode": mode,
        "seed": seed,
        "fps": fps,
        "duration": round(sum(s["frames"] for s in segments) / fps, 4),
        "segments": segments,
    }


def summarise(edl: dict) -> str:
    """One-line summary used by the CLI; handy for comparing edits."""
    segments = edl["segments"]
    quality = float(np.mean([s["score"] for s in segments]))
    strengths = np.array([s["strength"] for s in segments])
    motions = np.array([s["motion"] for s in segments])
    if len(segments) > 2 and strengths.std() > 0 and motions.std() > 0:
        corr = f"{float(np.corrcoef(strengths, motions)[0, 1]):+.2f}"
    else:
        corr = "n/a"
    line = (f"{edl['mode']}: {len(segments)} segments from "
            f"{len({s['clip'] for s in segments})} clips, {edl['duration']:.1f}s, "
            f"mean score {quality:.3f}, motion/loudness correlation {corr}")
    if edl["mode"] == "story":
        line += f", mean brightness {np.mean([s['brightness'] for s in segments]):.2f}"
        times = [s["created"] for s in segments if s.get("created")]
        if times:
            from datetime import datetime
            first, last = (datetime.fromtimestamp(x).strftime("%Y-%m-%d") for x in (times[0], times[-1]))
            line += f", filmed {first} to {last}"
        costs = [s["cut_cost"] for s in segments if s.get("cut_cost") is not None]
        if costs:
            line += f", motion break at cuts {np.mean(costs):.2f} (0 = flows on, 2 = reverses)"
        looks = [s["composition_cost"] for s in segments if s.get("composition_cost") is not None]
        if looks:
            line += f", composition change at cuts {np.mean(looks):.2f}"
        places = [s.get("place") for s in segments]
        if len(set(places)) > 1:
            counts = {}
            for place in places:
                counts[place] = counts.get(place, 0) + 1
            line += ", shots: " + ", ".join(f"{p} {c}" for p, c in counts.items())
    return line
