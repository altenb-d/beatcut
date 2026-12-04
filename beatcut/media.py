"""Small helpers around ffmpeg/ffprobe and folders of clips."""
from __future__ import annotations

import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".mkv", ".avi"}


def require_tools() -> None:
    missing = [tool for tool in ("ffmpeg", "ffprobe") if shutil.which(tool) is None]
    if missing:
        raise RuntimeError(
            f"{' and '.join(missing)} not found on PATH; install ffmpeg first (see README)"
        )


def run(cmd: list) -> subprocess.CompletedProcess:
    """Run a command quietly; on failure raise with the last lines of its stderr."""
    cmd = [str(c) for c in cmd]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        tail = proc.stderr.decode("utf-8", "replace").strip().splitlines()[-8:]
        raise RuntimeError("command failed: " + " ".join(cmd) + "\n" + "\n".join(tail))
    return proc


def list_clips(folder: str | Path) -> list[Path]:
    """All video files directly inside `folder`, sorted by name.

    The file name without extension is the clip id used everywhere else, so
    it has to be unique. Hidden files (macOS writes "._NAME.MP4" on SSDs) are
    skipped.
    """
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"clip folder not found: {folder}")
    clips = sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS and not p.name.startswith(".")
    )
    stems = [p.stem for p in clips]
    duplicates = sorted({s for s in stems if stems.count(s) > 1})
    if duplicates:
        raise ValueError(
            f"clip names must be unique, but {folder} has several files named: "
            + ", ".join(duplicates)
        )
    return clips


def clip_index(folder: str | Path) -> dict[str, Path]:
    return {p.stem: p for p in list_clips(folder)}


def probe_duration(path: str | Path) -> float:
    out = run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
               "-of", "json", path]).stdout
    return float(json.loads(out)["format"]["duration"])


def creation_time(path: str | Path) -> float | None:
    """Recording time the camera wrote into the file, as a POSIX timestamp.

    This is the `creation_time` tag inside the video container, not the file
    date on disk, so it survives copying. Returns None when the tag is missing
    (some apps drop it when they re-export a video). Only the order of the
    timestamps is used, so a camera clock in the wrong time zone does not matter.
    """
    try:
        out = run(["ffprobe", "-v", "error", "-show_entries",
                   "format_tags=creation_time:stream_tags=creation_time",
                   "-of", "json", path]).stdout
    except RuntimeError:
        return None
    data = json.loads(out)
    tags = [data.get("format", {}).get("tags", {})]
    tags += [s.get("tags", {}) for s in data.get("streams", [])]
    for tag in tags:
        value = tag.get("creation_time")
        if not value:
            continue
        try:
            stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            continue
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        if stamp.year > 1971:  # some exporters write 1970-01-01 instead of nothing
            return stamp.timestamp()
    return None
