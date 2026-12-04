"""Render an EDL to a video file with ffmpeg (owner: Selection).

Every segment is cut and encoded to exactly its number of frames as a raw
H.264 stream without B-frames. The raw streams are joined byte by byte and
muxed with a fixed frame rate, so the film has exactly the sum of all
segment frames: frame counts, not timestamps, define the cuts, which keeps
them on the beat. (Joining finished MP4 files with ffmpeg's concat demuxer
instead goes by timestamps, and some ffmpeg versions drop a frame at many
joins; over a minute the picture then runs half a second ahead of the music.)
"""
from __future__ import annotations

import shutil
from pathlib import Path

from .media import clip_index, probe_duration, run


def _video_filter(fps: float, width: int, height: int, fit: str, seconds: float) -> str:
    if fit == "crop":    # fill the frame, cutting off whatever does not fit (4:3 loses top/bottom)
        shape = [f"scale={width}:{height}:force_original_aspect_ratio=increase",
                 f"crop={width}:{height}"]
    elif fit == "pad":   # show the whole image with black bars
        shape = [f"scale={width}:{height}:force_original_aspect_ratio=decrease",
                 f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2"]
    else:
        raise ValueError(f"render.fit must be 'crop' or 'pad', not '{fit}'")
    # tpad repeats the last frame if a clip ends before the segment does, so
    # every segment always delivers its full number of frames.
    return ",".join([f"fps={fps}", *shape, "setsar=1",
                     f"tpad=stop_mode=clone:stop_duration={seconds + 1:.3f}",
                     "format=yuv420p"])


def render(edl: dict, clips_dir: Path, song: Path, out_path: Path, width: int, height: int,
           crf: int = 23, preset: str = "veryfast", fit: str = "crop",
           song_start: float = 0.0, keep_temp: bool = False) -> Path:
    """Render `edl` using the clips in `clips_dir` (proxies or originals)."""
    clips = clip_index(clips_dir)
    fps = edl["fps"]
    segments = edl["segments"]
    missing = sorted({s["clip"] for s in segments} - set(clips))
    if missing:
        raise FileNotFoundError(f"clips missing in {clips_dir}: {', '.join(missing)}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.parent / f".{out_path.stem}_segments"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()

    joined = tmp / "video.h264"
    with open(joined, "wb") as out:
        for i, seg in enumerate(segments):
            name = tmp / f"seg_{i:04d}.h264"
            run(["ffmpeg", "-y", "-v", "error",
                 "-ss", f"{seg['start']:.3f}", "-i", clips[seg["clip"]],
                 "-map", "0:v:0", "-map_metadata", "-1", "-an", "-sn", "-dn",
                 "-frames:v", seg["frames"],
                 "-vf", _video_filter(fps, width, height, fit, seg["frames"] / fps),
                 "-c:v", "libx264", "-preset", preset, "-crf", crf, "-bf", "0",
                 "-f", "h264", name])
            out.write(name.read_bytes())
            name.unlink()
            if (i + 1) % 10 == 0 or i + 1 == len(segments):
                print(f"  rendered {i + 1}/{len(segments)} segments")

    frames = sum(s["frames"] for s in segments)
    total = frames / fps
    cmd = ["ffmpeg", "-y", "-v", "error",
           "-fflags", "+genpts", "-framerate", fps, "-f", "h264", "-i", joined,
           "-ss", f"{song_start:.3f}", "-i", song,
           "-map", "0:v:0", "-map", "1:a:0",
           "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-map_metadata", "-1"]
    if probe_duration(song) - song_start > total + 0.1:
        # The edit stops before the song does: fade out instead of cutting off.
        fade = min(0.5, total / 4)
        cmd += ["-af", f"afade=t=out:st={total - fade:.3f}:d={fade:.3f}"]
    cmd += ["-t", f"{total:.4f}", "-movflags", "+faststart", out_path]
    run(cmd)

    # Check that no frame got lost on the way: otherwise the cuts drift off the beat.
    counted = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
                   "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0",
                   out_path]).stdout.decode().strip()
    if counted.isdigit() and int(counted) != frames:
        print(f"warning: the video has {counted} frames instead of {frames}; cuts may "
              "drift off the beat. Please report this with your ffmpeg version "
              "(ffmpeg -version).")

    if not keep_temp:
        shutil.rmtree(tmp, ignore_errors=True)
    return out_path
