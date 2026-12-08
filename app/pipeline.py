"""Runs the music-driven edit for the UI, by calling the scripts in src/ the same way the README does.

Footage is prepared once into a library under outputs/app/library, in the layout the scripts expect
(raw/<name>/clip.mp4, 1920x1080 at 60 fps), and each clip's analysis is kept there, so a new song or
new settings only re-run the music, the plan and the render. Each run gets its own folder under
outputs/app/runs.

Every step is a generator that yields lines of log text and returns its result, so the UI can stream progress.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import imageio_ffmpeg

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
WORK = ROOT / "outputs" / "app"
LIBRARY = WORK / "library"
RAW, FEATURES, TOKENS, LOOK = (LIBRARY / d for d in ("raw", "features", "walk_tokens", "look"))
RUNS = WORK / "runs"
INDEX = LIBRARY / "index.json"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi"}
DEFAULT_SONG = ROOT / "data" / "music" / "mountain-king" / "track.wav"
SRC_SIZE, SRC_FPS = (1920, 1080), 60

_current = None  # the step running now, so the UI can stop it


class PipelineError(RuntimeError):
    pass


class NotEnoughFootage(PipelineError):
    pass


def stop():
    if _current is not None and _current.poll() is None:
        _current.terminate()


def run(args):
    """Run one script of src/ with this interpreter, yielding its output line by line."""
    global _current
    cmd = [sys.executable, "-I", str(SRC / args[0]), *map(str, args[1:])]
    yield f"$ {' '.join(Path(c).name if i < 3 else c for i, c in enumerate(cmd))}"
    env = dict(os.environ, PYTHONUNBUFFERED="1", TQDM_DISABLE="1", PYTORCH_ENABLE_MPS_FALLBACK="1")
    _current = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    for line in _current.stdout:
        if line.strip():
            yield line.rstrip()
    code = _current.wait()
    _current = None
    if code:
        raise PipelineError(f"{args[0]} stopped with exit code {code}" if code > 0 else f"{args[0]} was stopped")


def clean_name(text):
    return re.sub(r"[^a-z0-9_-]+", "_", text.lower()).strip("_") or "clip"


def find_clips(folder):
    """Videos in a folder: either <folder>/<name>/clip.mp4, as the project stores them, or video files directly inside it."""
    folder = Path(folder).expanduser()
    if not folder.is_dir():
        raise PipelineError(f"not a folder: {folder}")
    found = {}
    for path in sorted(folder.iterdir()):
        if path.is_dir() and (path / "clip.mp4").exists():
            source, name = path / "clip.mp4", clean_name(path.name)
        elif path.is_file() and path.suffix.lower() in VIDEO_EXT:
            source, name = path, clean_name(path.stem)
        else:
            continue
        unique, n = name, 2
        while unique in found:
            unique, n = f"{name}_{n}", n + 1
        found[unique] = source
    return found


def probe(path):
    """Size, frame rate, length and codec, read from the file's header without decoding it."""
    frames = imageio_ffmpeg.read_frames(str(path))
    try:
        meta = next(frames)
    finally:
        frames.close()
    return {"size": tuple(meta.get("size") or (0, 0)), "fps": float(meta.get("fps") or 0),
            "duration": float(meta.get("duration") or 0), "codec": str(meta.get("codec", ""))}


def _index():
    return json.loads(INDEX.read_text()) if INDEX.exists() else {}


def _signature(source, max_seconds):
    stat = Path(source).stat()
    return f"{Path(source).resolve()}|{stat.st_size}|{stat.st_mtime_ns}|{max_seconds or 0}"


def analyzed(name, source):
    """Whether this file has been prepared and analyzed under this name, so a run will not need to analyze it."""
    return _index().get(name) == _signature(source, 0) and (FEATURES / f"{name}.npz").exists()


def prepare(clips, max_minutes):
    """Put each clip into the library at 1920x1080 and 60 fps, trimmed to max_minutes if given (0 keeps all of it)."""
    for d in (RAW, FEATURES, TOKENS, LOOK):
        d.mkdir(parents=True, exist_ok=True)
    index = _index()
    max_seconds = max_minutes * 60 if max_minutes else 0
    for name, source in clips.items():
        signature = _signature(source, max_seconds)
        target = RAW / name / "clip.mp4"
        if index.get(name) != signature:
            # A different file under this name: forget what was worked out for the old one.
            shutil.rmtree(RAW / name, ignore_errors=True)
            for d in (FEATURES, TOKENS, LOOK):
                (d / f"{name}.npz").unlink(missing_ok=True)
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        info = probe(source)
        trim = max_seconds and info["duration"] > max_seconds + 1
        if info["size"] == SRC_SIZE and round(info["fps"]) == SRC_FPS and not trim:
            target.symlink_to(Path(source).resolve())
            yield f"{name}: already 1920x1080 at 60 fps, linked"
        else:
            w, h = info["size"]
            yield f"--- Preparing {name}"
            if h > w:
                yield f"{name}: warning, portrait video ({w}x{h}); most of it will be cropped away"
            yield f"{name}: converting {w}x{h} at {info['fps']:.0f} fps to 1920x1080 at 60 fps" + (f", first {max_minutes:g} min" if trim else "")
            partial = target.with_suffix(".part.mp4")
            cmd = [FFMPEG, "-v", "error", "-y", "-i", str(source), *(["-t", str(max_seconds)] if trim else []),
                   "-vf", "scale=1920:1080:force_original_aspect_ratio=increase,crop=1920:1080,fps=60",
                   "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-an", str(partial)]
            done = subprocess.run(cmd, capture_output=True, text=True)
            if done.returncode:
                raise PipelineError(f"could not convert {source}: {done.stderr.strip()[-400:]}")
            partial.rename(target)
        index[name] = signature
        INDEX.write_text(json.dumps(index, indent=1))


def walking_moments(name):
    """How many half-second moments of a clip pass the project's forward-walking filter."""
    sys.path.insert(0, str(SRC))
    from match import load_city
    return int(load_city(FEATURES / f"{name}.npz")["ok"].sum())


def _staged(names, files):
    """A temporary folder holding links to just these clips, for scripts that process everything they find."""
    folder = Path(tempfile.mkdtemp(prefix="stage_", dir=WORK))
    for name in names:
        if files == "raw":
            (folder / name).mkdir()
            (folder / name / "clip.mp4").symlink_to((RAW / name / "clip.mp4").resolve())
        else:
            (folder / f"{name}.npz").symlink_to((FEATURES / f"{name}.npz").resolve())
    return folder


def analyze(names):
    """Motion, depth, street layout and look for each clip not yet analyzed. Returns the clips with walking in them."""
    for number, name in enumerate(names, 1):
        if not (FEATURES / f"{name}.npz").exists():
            started = time.time()
            yield f"--- Analyzing footage: {name} ({number} of {len(names)}, done once per clip)"
            yield from run(["features.py", RAW / name / "clip.mp4", FEATURES / f"{name}.npz"])
            yield f"{name}: {time.time() - started:.0f}s"
    usable = []
    for name in names:
        count = walking_moments(name)
        if count == 0:
            yield f"{name}: no steady forward walking found, leaving it out"
        else:
            yield f"{name}: {count} usable walking moments ({count / 2:.0f}s)"
            usable.append(name)

    missing = [n for n in usable if not (TOKENS / f"{n}.npz").exists()]
    if missing:
        yield "--- Analyzing street layouts"
        staged, raw = _staged(missing, "features"), _staged(missing, "raw")
        try:
            yield from run(["walk_tokens.py", staged, raw, TOKENS])
        finally:
            shutil.rmtree(staged), shutil.rmtree(raw)
    missing = [n for n in usable if not (LOOK / f"{n}.npz").exists()]
    if missing:
        yield "--- Measuring the look of each clip"
        raw = _staged(missing, "raw")
        try:
            yield from run(["footage_look.py", raw, FEATURES, LOOK])
        finally:
            shutil.rmtree(raw)
    return usable


def new_run():
    folder = RUNS / time.strftime("%Y%m%d-%H%M%S")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def plan(folder, names, song, start, seconds, mood_weight, shot_calm, shot_energetic, zoom_energy):
    """Read the song and choose footage for every shot. Writes music.json and plan.json into the run folder."""
    if len({n.split("-")[0] for n in names}) < 2:
        raise PipelineError("the edit changes place at every cut, so it needs clips from at least two places "
                            "(clips named city-a and city-b count as one place)")
    track = folder / "track.wav"
    done = subprocess.run([FFMPEG, "-v", "error", "-y", "-i", str(song), "-ar", "44100", str(track)], capture_output=True, text=True)
    if done.returncode:
        raise PipelineError(f"could not read the song: {done.stderr.strip()[-400:]}")
    yield "--- Reading the music"
    yield from run(["music.py", track, folder / "music.json", "--start", start, *(["--seconds", seconds] if seconds else []),
                    "--shot-calm", shot_calm, "--shot-energetic", shot_energetic, "--zoom-energy", zoom_energy])
    yield "--- Choosing footage for each shot"
    others = [p.stem for p in FEATURES.glob("*.npz") if p.stem not in names]
    short = False
    try:
        for line in run(["conduct.py", FEATURES, TOKENS, LOOK, folder / "music.json", folder / "plan.json",
                         "--mood-weight", mood_weight, "--skip", *others]):
            short = short or line.startswith("no footage")
            yield line
    except PipelineError:
        if short:
            raise NotEnoughFootage("not enough walking footage for this much music") from None
        raise
    return folder / "plan.json"


def render(folder, blend, preview_seconds, align):
    """Render the planned edit into the run folder. Returns the video and its contact sheet of changes."""
    painted = blend == "generated"
    first_time = painted and not any((Path.home() / ".cache/huggingface/hub").glob("models--stabilityai--sd-turbo"))
    yield ("--- Rendering" + (" with AI-painted transitions" if painted else "")
           + (" (first time: downloading the 2.4 GB model)" if first_time else ""))
    yield from run(["render_conduct.py", folder / "plan.json", RAW, FEATURES, folder, "--name", "edit", "--blend", blend,
                    *(["--seconds", preview_seconds] if preview_seconds else []), *(["--align"] if align else [])])
    return folder / "edit.mp4", folder / "edit_changes.jpg"


def music_figure(folder):
    """Energy and mood over the song, with every change of place marked. Returns the PNG's path."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    music = json.loads((folder / "music.json").read_text())
    fig, ax = plt.subplots(figsize=(10, 2.6), dpi=110)
    ax.plot(music["times"], music["arousal"], color="#c2410c", lw=1.6, label="energy")
    ax.plot(music["times"], music["valence"], color="#1d4ed8", lw=1.6, label="mood (major = high)")
    for m in music["transitions"]:
        ax.axvline(m["time"], color="#111827" if m["kind"] == "zoom" else "#9ca3af", lw=1.4 if m["kind"] == "zoom" else 0.8,
                   ls="-" if m["kind"] == "zoom" else ":")
    ax.plot([], [], color="#111827", lw=1.4, label="zoom")
    ax.plot([], [], color="#9ca3af", lw=0.8, ls=":", label="blend")
    ax.set_xlim(0, music["duration"])
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("seconds")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=8)
    fig.tight_layout()
    out = folder / "music.png"
    fig.savefig(out)
    plt.close(fig)
    return out
