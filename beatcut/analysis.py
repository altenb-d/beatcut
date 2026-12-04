"""Per-clip analysis: decode a clip once and write its score file.

Score file format (`<scores>/<clip id>.npz`), every array has one entry per
analysis sample:

    t           sample time in seconds from the start of the clip
    sharpness   variance of the Laplacian (raw, not normalised)
    exposure    0..1 exposure score
    brightness  mean gray level, 0..1
    clipped     fraction of nearly black/white pixels
    motion      mean optical-flow magnitude, frame widths per second
    flow_dx     mean horizontal image motion, frame widths per second
    flow_dy     mean vertical image motion, frame widths per second
    warmth      mean of (red - blue), -1 cold .. +1 warm
    colorful    colorfulness (Hasler and Suesstrunk / 100), 0 = gray
    horizon     height of the horizon, 0 = top .. 1 = bottom; NaN where no sky is seen
    tilt        tilt of the horizon in degrees, positive = falls to the right; NaN as above
    layout      (samples x 32) coarse composition sketch, see horizon.sketch

plus the scalars duration (s), src_fps, sample_fps, src_width, src_height,
created (recording time as a POSIX timestamp, NaN if unknown) and version.
Address samples by time (`t`), never by index, so that clips with different
frame rates behave the same.
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from . import horizon, motion, quality
from .media import creation_time, list_clips

VERSION = 3  # bump when the score file gains columns; older files are redone
SCALARS = ("duration", "src_fps", "sample_fps", "src_width", "src_height", "created",
           "version")
COLUMNS = ("t", "sharpness", "exposure", "brightness", "clipped",
           "motion", "flow_dx", "flow_dy", "warmth", "colorful", "horizon", "tilt")


def analyze_clip(path: str | Path, fps: float = 10.0, width: int = 320) -> dict:
    """Compute the score arrays for one clip, sampling about `fps` times a second."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if not (1.0 <= src_fps <= 240.0):  # also catches 0 and NaN from odd files
        src_fps = 30.0
    step = max(1, int(round(src_fps / fps)))
    dt = step / src_fps

    cols: dict[str, list] = {name: [] for name in COLUMNS}
    layouts: list[np.ndarray] = []
    prev = None
    src_size = small_size = None
    index = 0
    try:
        while cap.grab():  # grab() skips decoding to an image for frames we do not need
            if index % step == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                if src_size is None:
                    h, w = frame.shape[:2]
                    src_size = (w, h)
                    small_size = (width, max(2, int(round(h * width / w))))
                small = cv2.resize(frame, small_size, interpolation=cv2.INTER_AREA)
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

                score, brightness, clipped = quality.exposure(gray)
                warmth, colorful = quality.color(small)
                height, tilt, _ = horizon.detect_horizon(small)
                layouts.append(horizon.sketch(gray))
                if prev is None:
                    mag = dx = dy = 0.0
                else:
                    mag, dx, dy = motion.motion_stats(prev, gray, dt)
                for name, value in zip(COLUMNS, (index / src_fps, quality.sharpness(gray),
                                                 score, brightness, clipped, mag, dx, dy,
                                                 warmth, colorful, height, tilt)):
                    cols[name].append(value)
                prev = gray
            index += 1
    finally:
        cap.release()

    if not cols["t"]:
        raise RuntimeError(f"no frames decoded from {path}")

    arrays = {name: np.asarray(values, dtype=np.float64) for name, values in cols.items()}
    if len(arrays["t"]) > 1:
        # The first sample has no predecessor: reuse the motion of the second.
        for name in ("motion", "flow_dx", "flow_dy"):
            arrays[name][0] = arrays[name][1]
    arrays["layout"] = np.asarray(layouts, dtype=np.float32)
    arrays.update(
        duration=np.float64(index / src_fps),
        src_fps=np.float64(src_fps),
        sample_fps=np.float64(src_fps / step),
        src_width=np.float64(src_size[0]),
        src_height=np.float64(src_size[1]),
        created=np.float64(np.nan),
        version=np.float64(VERSION),
    )
    return arrays


def _is_current(path: Path) -> bool:
    try:
        with np.load(path) as data:
            return "version" in data.files and float(data["version"]) >= VERSION
    except (OSError, ValueError):
        return False


def analyze_folder(clips_dir: Path, scores_dir: Path, fps: float = 10.0,
                   width: int = 320, force: bool = False,
                   originals: Path | None = None) -> int:
    """Write a score file for every clip that does not have an up-to-date one.

    The recording time is read from the clip itself, or from the original
    with the same name in `originals` if the clip has none. Returns the
    number of clips analysed in this call.
    """
    clips = list_clips(clips_dir)
    if not clips:
        raise FileNotFoundError(f"no video clips in {clips_dir}")
    scores_dir.mkdir(parents=True, exist_ok=True)

    done = 0
    for i, clip in enumerate(clips, 1):
        out = scores_dir / f"{clip.stem}.npz"
        if out.exists() and not force and _is_current(out):
            continue
        started = time.time()
        arrays = analyze_clip(clip, fps=fps, width=width)
        arrays["created"] = np.float64(_recording_time(clip, originals))
        tmp = scores_dir / f".{clip.stem}.tmp.npz"
        np.savez_compressed(tmp, **arrays)
        tmp.replace(out)
        done += 1
        print(f"[{i}/{len(clips)}] {clip.name}: {float(arrays['duration']):.1f}s, "
              f"{len(arrays['t'])} samples, {time.time() - started:.1f}s")
    return done


def _recording_time(clip: Path, originals: Path | None) -> float:
    stamp = creation_time(clip)
    if stamp is None and originals is not None and Path(originals).is_dir():
        for original in Path(originals).glob(f"{clip.stem}.*"):
            stamp = creation_time(original)
            if stamp is not None:
                break
    return np.nan if stamp is None else stamp


def load_scores(scores_dir: Path, only: list[str] | None = None) -> dict[str, dict]:
    """Load score files as {clip id: {name: array or float}}.

    With `only`, load just those clip ids and silently skip ids without a
    score file (the caller decides whether that is a problem).
    """
    scores_dir = Path(scores_dir)
    if only is None:
        files = sorted(p for p in scores_dir.glob("*.npz") if not p.name.startswith("."))
    else:
        files = [scores_dir / f"{clip}.npz" for clip in only]
    scores: dict[str, dict] = {}
    for path in files:
        if not path.exists():
            continue
        with np.load(path) as data:
            scores[path.stem] = {
                key: float(data[key]) if key in SCALARS else data[key] for key in data.files
            }
    return scores
