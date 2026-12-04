"""Synthetic clips and songs with known properties.

Lets anyone run the whole pipeline without the real footage, and gives the
tests ground truth: known motion, blur, exposure, recording order, beat
positions and key (a happy song in C major, a sad one in A minor).
"""
from __future__ import annotations

import subprocess
import wave
from pathlib import Path

import cv2
import numpy as np

FPS = 30
SIZE = (640, 360)       # width, height (16:9)
SIZE_4X3 = (480, 360)
SECONDS = 10
BPM = 120
SONG_SECONDS = 16

# Recording order of the demo clips: deliberately not the order of their
# names, so the story mode has to read the recording times to get it right.
RECORDED = {
    "03_static_sharp": "2026-08-24T09:00:00Z",
    "07_calm_then_fast": "2026-08-24T15:30:00Z",
    "01_pan_right_fast": "2026-09-05T11:00:00Z",
    "09_pan_then_tilt_down": "2026-09-05T17:45:00Z",
    "02_pan_left_slow": "2026-09-19T10:15:00Z",
    "05_dark": "2026-09-19T19:50:00Z",
    "08_sharp_then_blurry": "2026-10-10T13:00:00Z",
    "06_zoom_4x3": "2026-10-31T12:00:00Z",
    "04_static_blurry": "2026-11-14T16:20:00Z",
}

DEMO_CONFIG = """\
# Written by `python -m beatcut demo-data`. Paths are relative to this file.
paths:
  originals: clips
  proxies: clips
  scores: scores
  song: happy.wav
  out: out
beats:
  max_duration: null
  shot_range: [6.0, 3.0]  # the demo clips are 10 s long, so shots can be longer
selection:
  edge_margin: 0.5
render:
  preview: {width: 640, height: 360}
"""


def _texture(width: int, height: int, seed: int, tint: tuple[float, float, float]) -> np.ndarray:
    """A noisy landscape-like image (BGR, uint8) with detail at several scales."""
    rng = np.random.default_rng(seed)
    img = np.zeros((height, width), np.float32)
    for cell, weight in ((96, 1.0), (32, 0.6), (12, 0.4), (4, 0.3)):
        noise = rng.random((height // cell + 2, width // cell + 2)).astype(np.float32)
        img += weight * cv2.resize(noise, (width, height), interpolation=cv2.INTER_CUBIC)
    img = (img - img.min()) / (img.max() - img.min())
    img = 0.15 + 0.7 * img  # stay away from pure black and white
    bgr = np.stack([img * channel for channel in tint], axis=2)
    return (np.clip(bgr, 0.0, 1.0) * 255).astype(np.uint8)


def _pan(canvas: np.ndarray, size: tuple[int, int], speeds: list[int]):
    """Slide a window over `canvas`. Positive speed = camera pans right = content moves left."""
    width, height = size
    x = max(0, -sum(speeds))
    for speed in speeds:
        yield canvas[:height, x:x + width]
        x += speed


def _zoom(canvas: np.ndarray, size: tuple[int, int], frames: int, amount: float = 0.5):
    width, height = size
    for i in range(frames):
        scale = 1.0 + amount * i / frames
        w, h = int(width / scale), int(height / scale)
        x, y = (width - w) // 2, (height - h) // 2
        yield cv2.resize(canvas[y:y + h, x:x + w], (width, height), interpolation=cv2.INTER_LINEAR)


def _pan_then_tilt(canvas: np.ndarray, size: tuple[int, int], frames: int, tilt_frames: int):
    """Pan right slowly, then tilt the camera down fast, like stopping a recording."""
    width, height = size
    for i in range(frames):
        x = 3 * min(i, frames - tilt_frames)
        y = 14 * max(0, i - (frames - tilt_frames))
        yield canvas[y:y + height, x:x + width]


def _blur(frame: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(frame, (0, 0), 4)


def _write_clip(path: Path, frames, size: tuple[int, int], created: str | None = None) -> None:
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{size[0]}x{size[1]}", "-r", str(FPS), "-i", "-",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
           "-pix_fmt", "yuv420p"]
    if created:
        cmd += ["-metadata", f"creation_time={created}"]
    cmd.append(str(path))
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for frame in frames:
        proc.stdin.write(np.ascontiguousarray(frame).tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed while writing {path}")


def make_clips(folder: Path) -> list[Path]:
    """Write nine short clips, each with one property the pipeline should pick up."""
    folder.mkdir(parents=True, exist_ok=True)
    n = FPS * SECONDS
    half = n // 2

    def canvas(seed, tint):
        return _texture(SIZE[0] * 6, SIZE[1], seed, tint)

    clips = {
        # name: (frames, size)
        "01_pan_right_fast": (_pan(canvas(1, (1.0, 0.8, 0.6)), SIZE, [8] * n), SIZE),
        "02_pan_left_slow": (_pan(canvas(2, (0.6, 1.0, 0.7)), SIZE, [-2] * n), SIZE),
        "03_static_sharp": (_pan(canvas(3, (0.7, 0.8, 1.0)), SIZE, [0] * n), SIZE),
        "04_static_blurry": ((_blur(f) for f in _pan(canvas(4, (1.0, 0.7, 0.9)), SIZE, [0] * n)),
                             SIZE),
        "05_dark": (((f * 0.12).astype(np.uint8)
                     for f in _pan(canvas(5, (0.9, 0.9, 0.9)), SIZE, [0] * n)), SIZE),
        "06_zoom_4x3": (_zoom(_texture(SIZE_4X3[0], SIZE_4X3[1], 6, (0.6, 0.9, 1.0)),
                              SIZE_4X3, n), SIZE_4X3),
        "07_calm_then_fast": (_pan(canvas(7, (1.0, 0.9, 0.5)), SIZE,
                                   [0] * half + [10] * (n - half)), SIZE),
        "08_sharp_then_blurry": ((f if i < half else _blur(f) for i, f in enumerate(
            _pan(canvas(8, (0.8, 0.6, 1.0)), SIZE, [2] * n))), SIZE),
        "09_pan_then_tilt_down": (_pan_then_tilt(
            _texture(SIZE[0] * 3, SIZE[1] * 3, 9, (0.9, 1.0, 0.8)), SIZE, n, 45), SIZE),
    }
    paths = []
    for name, (frames, size) in clips.items():
        path = folder / f"{name}.mp4"
        _write_clip(path, frames, size, RECORDED[name])
        paths.append(path)
    return paths


def make_song(path: Path, seconds: float = SONG_SECONDS, sr: int = 22050) -> Path:
    """A click track at 120 BPM (a beat every 0.5 s): quiet first half, loud second half."""
    path.parent.mkdir(parents=True, exist_ok=True)
    y = np.zeros(int(seconds * sr))
    beat = 60.0 / BPM
    n = int(0.08 * sr)
    t = np.arange(n) / sr
    rng = np.random.default_rng(0)

    for k in range(int(seconds / beat)):
        at = k * beat
        accent = k % 4 == 0
        # A drum-like hit: a decaying tone plus a short burst of noise.
        hit = (np.sin(2 * np.pi * (110 if accent else 440) * t) * np.exp(-t * 60.0)
               + 0.4 * rng.standard_normal(n) * np.exp(-t * 200.0))
        gain = (0.9 if at >= seconds / 2 else 0.3) * (1.0 if accent else 0.7)
        i = int(round(at * sr))
        chunk = hit[: max(0, len(y) - i)]
        y[i:i + len(chunk)] += gain * chunk

    y = y / np.abs(y).max() * 0.9
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes((y * 32767).astype(np.int16).tobytes())
    return path


def make_chord_song(path: Path, bpm: float, minor: bool, seconds: float,
                    sr: int = 22050) -> Path:
    """A simple song: a chord per bar of four beats, bass and a kick on every beat.

    Major: C - F - G - C. Minor: Am - Dm - Em - Am. Loud enough to have beats,
    harmonic enough for key detection to find the mode.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    progression = ([[57, 60, 64], [62, 65, 69], [64, 67, 71], [57, 60, 64]] if minor
                   else [[60, 64, 67], [65, 69, 72], [67, 71, 74], [60, 64, 67]])
    y = np.zeros(int(seconds * sr))
    beat = 60.0 / bpm
    bar = 4 * beat
    t_bar = np.arange(int(bar * sr)) / sr
    for k in range(int(np.ceil(seconds / bar))):
        notes = progression[k % len(progression)]
        chord = sum(np.sin(2 * np.pi * 440.0 * 2 ** ((n - 69) / 12) * t_bar) for n in notes)
        bass = np.sin(2 * np.pi * 440.0 * 2 ** ((notes[0] - 12 - 69) / 12) * t_bar)
        sound = (0.25 * chord + 0.3 * bass) * np.exp(-t_bar * 0.6)
        i = int(round(k * bar * sr))
        chunk = sound[: max(0, len(y) - i)]
        y[i:i + len(chunk)] += chunk
    n = int(0.12 * sr)
    t = np.arange(n) / sr
    kick = np.sin(2 * np.pi * 60.0 * t) * np.exp(-t * 35.0)
    for k in range(int(seconds / beat)):
        i = int(round(k * beat * sr))
        chunk = kick[: max(0, len(y) - i)]
        y[i:i + len(chunk)] += (1.0 if k % 4 == 0 else 0.7) * chunk
    y = y / np.abs(y).max() * 0.9
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes((y * 32767).astype(np.int16).tobytes())
    return path


def make_demo(folder: Path) -> Path:
    """Write clips, songs and a matching config into `folder`; returns the config path."""
    folder = Path(folder)
    make_clips(folder / "clips")
    make_song(folder / "song.wav")
    make_chord_song(folder / "happy.wav", bpm=128, minor=False, seconds=34)
    make_chord_song(folder / "sad.wav", bpm=72, minor=True, seconds=40)
    config = folder / "config.yaml"
    config.write_text(DEMO_CONFIG, encoding="utf-8")
    return config
