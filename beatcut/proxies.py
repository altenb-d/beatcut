"""Create small proxy copies of the 4K originals for analysis and previews."""
from __future__ import annotations

from pathlib import Path

from .media import list_clips, run


def make_proxies(originals: Path, proxies: Path, height: int = 720, force: bool = False) -> int:
    """Downscale every clip in `originals` to `height` pixels, without audio.

    A proxy keeps the name of its original (always with .mp4), which is how
    the final render finds the 4K file again. Existing proxies are skipped.
    Returns the number of proxies written.
    """
    clips = list_clips(originals)
    if not clips:
        raise FileNotFoundError(f"no video clips in {originals}")
    proxies.mkdir(parents=True, exist_ok=True)

    written = 0
    for i, src in enumerate(clips, 1):
        dst = proxies / f"{src.stem}.mp4"
        if dst.exists() and not force:
            continue
        # Write to a hidden temp name first so an interrupted run never leaves
        # a half-written file that looks like a finished proxy.
        tmp = proxies / f".{src.stem}.tmp.mp4"
        # -map_metadata 0 keeps the recording time (creation_time), which
        # the story mode uses to put the clips in the order they were filmed.
        run(["ffmpeg", "-y", "-i", src, "-map_metadata", "0", "-vf", f"scale=-2:{height}",
             "-c:v", "libx264", "-crf", "23", "-preset", "veryfast",
             "-pix_fmt", "yuv420p", "-an", tmp])
        tmp.replace(dst)
        written += 1
        print(f"[{i}/{len(clips)}] {src.name} -> {dst.name}")
    return written
