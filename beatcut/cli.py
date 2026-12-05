"""Command line interface: `python -m beatcut <command>`."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .config import load_config


def _load(args) -> dict:
    if args.config != "config.yaml" and not Path(args.config).exists():
        raise FileNotFoundError(f"config file not found: {args.config}")
    return load_config(args.config)


def cmd_demo_data(args) -> None:
    from .media import require_tools
    from .testdata import make_demo

    require_tools()
    config = make_demo(Path(args.dir))
    print(f"demo data written to {args.dir}/\n"
          f"try it:  python -m beatcut --config {config.as_posix()} run")


def cmd_proxies(args) -> None:
    from .media import require_tools
    from .proxies import make_proxies

    cfg = _load(args)
    require_tools()
    written = make_proxies(cfg["paths"]["originals"], cfg["paths"]["proxies"],
                           cfg["proxies"]["height"], force=args.force)
    print(f"{written} proxies written to {cfg['paths']['proxies']}")


def _proxies_dir(cfg: dict) -> Path:
    folder = cfg["paths"]["proxies"]
    if not folder.is_dir():
        raise FileNotFoundError(
            f"proxies folder not found: {folder}\n"
            "set paths.proxies in config.local.yaml, or run `proxies` to create it "
            "from the originals")
    return folder


def _analyze(cfg: dict, force: bool = False) -> None:
    from .analysis import analyze_folder

    done = analyze_folder(_proxies_dir(cfg), cfg["paths"]["scores"],
                          cfg["analysis"]["fps"], cfg["analysis"]["width"], force=force,
                          originals=cfg["paths"]["originals"])
    print(f"{done} clips analysed, scores in {cfg['paths']['scores']}")


def cmd_analyze(args) -> None:
    _analyze(_load(args), force=args.force)


def _apply_overrides(cfg: dict, args) -> dict:
    """Command-line options that override the config: --song, --mood, --no-motion-matching."""
    if getattr(args, "song", None):
        cfg["paths"]["song"] = Path(args.song).expanduser().resolve()
    if getattr(args, "mood", None):
        cfg["beats"]["mood"] = args.mood
    if getattr(args, "start", None) is not None:
        cfg["beats"]["song_start"] = float(args.start)
    if getattr(args, "no_motion_matching", False):
        cfg["selection"]["motion_on_strong_beats"] = False
    if getattr(args, "no_match_cuts", False):
        cfg["selection"]["match_cuts"] = False
    return cfg


def cmd_order(args) -> None:
    """Print the clips in recording order, grouped by section, to check before editing."""
    from datetime import datetime

    from .analysis import load_scores
    from .media import list_clips
    from .selection import clip_order, clip_time, is_skipped, sections

    cfg = _load(args)
    clip_ids = [p.stem for p in list_clips(_proxies_dir(cfg))]
    scores = load_scores(cfg["paths"]["scores"], only=clip_ids)
    if not scores:
        raise FileNotFoundError("no score files yet; run `analyze` first")
    missing = 0
    order = clip_order(scores)
    labels, names = sections(order, scores, cfg["selection"])
    for i, clip in enumerate(order, 1):
        if i == 1 or labels[i - 1] != labels[i - 2]:
            count = labels.count(labels[i - 1])
            print(f"--- {names[labels[i - 1]]} ({count} clips) ---")
        t = clip_time(clip, scores[clip])
        if t is not None:
            when = datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M")
        else:
            when, missing = "no recording time (placed by name)", missing + 1
        skip = "  skipped" if is_skipped(clip, cfg["selection"].get("skip")) else ""
        print(f"{i:3d}  {when:<35}  {clip}  ({scores[clip]['duration']:.0f}s){skip}")
    if cfg["selection"].get("places"):
        print(f"\n{len(names)} places from selection.places (times on the camera clock, "
              "as in the file names).")
    else:
        night = "" if cfg["selection"]["split_at_night"] else " on the same day"
        print(f"\n{len(names)} sections; a new one starts after a pause of more than "
              f"{cfg['selection']['chapter_gap_hours']} h{night}. If they do not match your "
              "route, list the places with their start times in selection.places.")
    if missing:
        print(f"\n{missing} of {len(scores)} clips have no recording time. Make the proxies "
              "with `proxies` (it keeps the time), point paths.originals at the originals, "
              "or give the files a day prefix such as D03_.")


def _beats(cfg: dict):
    """Detect beats and mood, write out/beats_<song>.json, return (beats, slots, mood)."""
    from .beats import choose_beats_per_cut, detect_beats, make_slots, song_mood
    from .media import require_tools

    require_tools()
    song = cfg["paths"]["song"]
    if not song.exists():
        raise FileNotFoundError(f"song not found: {song} (set paths.song in config.local.yaml "
                                "or pass --song)")
    settings = cfg["beats"]
    beats = detect_beats(song)
    mood = song_mood(beats, settings["mood"])
    per_cut = settings["beats_per_cut"]
    if str(per_cut).lower() == "auto":
        per_cut = choose_beats_per_cut(beats, mood, tuple(settings["shot_range"]))
    slots = make_slots(beats, cfg["render"]["fps"], int(per_cut),
                       settings["beat_offset"], settings["song_start"],
                       settings["max_duration"], settings["shift"])
    out = cfg["paths"]["out"]
    out.mkdir(parents=True, exist_ok=True)
    suffix = "" if str(settings["mood"]).lower() in ("auto", "none", "") else f"_{settings['mood']}"
    (out / f"beats_{song.stem}{suffix}.json").write_text(json.dumps({
        "song": song.name,
        "tempo": round(beats["tempo"], 2),
        "key": beats["key"],
        "valence": round(beats["valence"], 3),
        "mood": round(mood, 3),
        "beats_per_cut": int(per_cut),
        "duration": round(beats["duration"], 3),
        "beat_times": [round(float(t), 4) for t in beats["beat_times"]],
        "slots": [vars(s) for s in slots],
    }, indent=1), encoding="utf-8")
    shot = np.median([s.frames for s in slots]) / cfg["render"]["fps"] if slots else 0
    source = "auto" if str(settings["mood"]).lower() in ("auto", "none", "") else "set by you"
    print(f"{song.name}: {beats['tempo']:.0f} BPM, sounds like {beats['key']}, "
          f"mood {mood:.2f} ({source}; 0 = sad, 1 = happy), cut every {per_cut} beats "
          f"(about {shot:.1f}s per shot), {len(slots)} shots")
    return beats, slots, mood


def cmd_beats(args) -> None:
    _beats(_apply_overrides(_load(args), args))


def _edit(cfg: dict, mode: str, seed: int | None = None, out: Path | None = None) -> Path:
    from .analysis import load_scores
    from .media import list_clips
    from .selection import build_edl, is_skipped, summarise

    clip_ids = [p.stem for p in list_clips(_proxies_dir(cfg))]
    skipped = [c for c in clip_ids if is_skipped(c, cfg["selection"].get("skip"))]
    if skipped:
        print(f"skipping {len(skipped)} clips listed in selection.skip")
    clip_ids = [c for c in clip_ids if c not in skipped]
    scores = load_scores(cfg["paths"]["scores"], only=clip_ids)
    if len(scores) < len(clip_ids):
        print(f"warning: {len(clip_ids) - len(scores)} of {len(clip_ids)} clips have no "
              "scores yet and are ignored (run `analyze`)")
    _, slots, mood = _beats(cfg)
    edl = build_edl(mode, scores, slots, cfg["render"]["fps"], cfg["selection"], seed, mood)
    song = cfg["paths"]["song"]
    edl["song"] = song.name
    edl["song_path"] = str(song)
    edl["song_start"] = cfg["beats"]["song_start"]

    if out is None:
        # Variants get their own file name so they can sit next to each other.
        name = f"edl_{mode}_{song.stem}"
        if mode == "scored" and not cfg["selection"]["motion_on_strong_beats"]:
            name += "_nomotion"
        if mode == "story" and not cfg["selection"]["match_cuts"]:
            name += "_nomatch"
        if str(cfg["beats"]["mood"]).lower() not in ("auto", "none", ""):
            name += f"_{cfg['beats']['mood']}"
        if seed is not None:
            name += f"_s{seed}"
        out = cfg["paths"]["out"] / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(edl, indent=1), encoding="utf-8")
    print(summarise(edl))
    print(f"EDL written to {out}")
    return out


def _load_for_edit(args) -> dict:
    return _apply_overrides(_load(args), args)


def cmd_edit(args) -> None:
    _edit(_load_for_edit(args), args.mode, args.seed, Path(args.out) if args.out else None)


def _render(cfg: dict, edl_path: Path, final: bool = False, out: Path | None = None,
            keep_temp: bool = False, song_given: bool = False) -> Path:
    from .media import require_tools
    from .render import render

    require_tools()
    if not edl_path.exists():
        raise FileNotFoundError(f"EDL not found: {edl_path} (run `edit` first)")
    edl = json.loads(edl_path.read_text(encoding="utf-8"))
    song = cfg["paths"]["song"]
    if not song_given and edl.get("song_path") and Path(edl["song_path"]).exists():
        song = Path(edl["song_path"])  # render with the song the edit was cut to
    if not song.exists():
        raise FileNotFoundError(f"song not found: {song}")
    settings = cfg["render"]["final" if final else "preview"]
    clips_dir = cfg["paths"]["originals" if final else "proxies"]
    if out is None:
        name = edl_path.stem.replace("edl_", "edit_", 1) + ("_final" if final else "")
        out = cfg["paths"]["out"] / f"{name}.mp4"
    print(f"rendering {len(edl['segments'])} segments from {clips_dir} "
          f"at {settings['width']}x{settings['height']}")
    render(edl, clips_dir, song, out, settings["width"], settings["height"],
           settings["crf"], settings["preset"], cfg["render"]["fit"],
           song_start=float(edl.get("song_start", 0.0)), keep_temp=keep_temp)
    print(f"video written to {out}")
    return out


def cmd_render(args) -> None:
    cfg = _apply_overrides(_load(args), args)
    if args.edl:
        edl = Path(args.edl)
        if not edl.exists():  # also accept a bare file name, or a path relative to paths.out
            for guess in (cfg["paths"]["out"] / edl.name, cfg["paths"]["out"] / edl):
                if guess.exists():
                    edl = guess
                    break
    else:
        found = sorted(cfg["paths"]["out"].glob("edl_*.json"), key=lambda p: p.stat().st_mtime)
        if not found:
            raise FileNotFoundError(f"no EDL in {cfg['paths']['out']} (run `edit` first)")
        edl = found[-1]  # the most recent edit
    _render(cfg, edl, args.final, Path(args.out) if args.out else None, args.keep_temp,
            song_given=bool(args.song))


def cmd_evaluate(args) -> None:
    """Measure edits with the same numbers, whatever mode made them (see evaluation.py)."""
    from .analysis import load_scores
    from .evaluation import COLUMNS, evaluate_edl, table

    cfg = _load(args)
    out_dir = cfg["paths"]["out"]
    if args.edls:
        paths = []
        for name in args.edls:
            path = Path(name)
            if not path.exists() and (out_dir / path.name).exists():
                path = out_dir / path.name
            if not path.exists():
                raise FileNotFoundError(f"EDL not found: {name}")
            paths.append(path)
    else:
        paths = sorted(out_dir.glob("edl_*.json"))
        if not paths:
            raise FileNotFoundError(f"no EDL in {out_dir} (run `edit` first)")
    rows, starts = [], set()
    for path in paths:
        edl = json.loads(path.read_text(encoding="utf-8"))
        scores = load_scores(cfg["paths"]["scores"], only=[s["clip"] for s in edl["segments"]])
        result = evaluate_edl(edl, scores, cfg["selection"])
        if result["missing"]:
            print(f"warning: {path.name}: {result['missing']} clips have no score file and are left out")
        rows.append((path.stem.replace("edl_", "", 1), result))
        starts.add((edl.get("song"), float(edl.get("song_start", 0.0))))
    print(table(rows))
    songs = {}
    for song, start in starts:
        songs.setdefault(song, set()).add(start)
    for song, values in songs.items():
        if len(values) > 1:
            print(f"warning: the edits of {song} start at different points of the song "
                  f"({', '.join(f'{v:g}s' for v in sorted(values))}); compare like with like "
                  "(--start)")
    csv = out_dir / "evaluation.csv"
    lines = ["edit," + ",".join(COLUMNS)]
    lines += [name + "," + ",".join(f"{r[c]:.4f}" if isinstance(r[c], float) else str(r[c])
                                    for c in COLUMNS) for name, r in rows]
    csv.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\norder: share of cuts forward in time; motion: 0 = flows on .. 2 = reverses; "
          f"layout: composition change at cuts; repeats: same view twice in a row; "
          f"tilted: shots opening/ending in a tilt. Written to {csv}")


def cmd_run(args) -> None:
    cfg = _load_for_edit(args)
    _analyze(cfg)
    edl = _edit(cfg, args.mode, args.seed)
    _render(cfg, edl, args.final, song_given=True)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m beatcut",
        description="Cut travel clips to the beat of a song.")
    parser.add_argument("--config", default="config.yaml",
                        help="config file (default: config.yaml, plus config.local.yaml)")
    parser.add_argument("--debug", action="store_true", help="show full tracebacks")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("demo-data", help="write synthetic clips and a click track to try things out")
    p.add_argument("--dir", default="demo")
    p.set_defaults(func=cmd_demo_data)

    p = sub.add_parser("proxies", help="make 720p proxies of the originals")
    p.add_argument("--force", action="store_true", help="redo existing proxies")
    p.set_defaults(func=cmd_proxies)

    p = sub.add_parser("analyze", help="compute the score file of every proxy")
    p.add_argument("--force", action="store_true", help="redo existing score files")
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("order", help="list the clips in recording order (check before editing)")
    p.set_defaults(func=cmd_order)

    def add_song(p):
        p.add_argument("--song", help="audio file to cut to (overrides paths.song)")
        p.add_argument("--mood", help="auto (default), sad, calm, neutral, happy, energetic, "
                                      "or a number from 0 (sad) to 1 (happy)")
        p.add_argument("--start", type=float, default=None,
                       help="seconds into the song where the film starts (overrides beats.song_start)")

    p = sub.add_parser("beats", help="detect beats and mood, write out/beats_<song>.json")
    add_song(p)
    p.set_defaults(func=cmd_beats)

    def add_mode(p):
        add_song(p)
        p.add_argument("--mode", choices=("story", "scored", "random"), default="story",
                       help="story = in the order filmed, chosen by the music (default); "
                            "scored = best footage in any order; random = baseline")
        p.add_argument("--seed", type=int, default=None, help="overrides selection.seed")
        p.add_argument("--no-motion-matching", action="store_true",
                       help="ablation for --mode scored: same footage, random order")
        p.add_argument("--no-match-cuts", action="store_true",
                       help="ablation for the story mode: ignore motion across cuts")

    p = sub.add_parser("edit", help="choose a clip segment for every beat slot (writes an EDL)")
    add_mode(p)
    p.add_argument("--out", help="EDL path (default: out/edl_<mode>_<song>.json)")
    p.set_defaults(func=cmd_edit)

    def add_final(p):
        p.add_argument("--final", action="store_true",
                       help="render from the originals with render.final settings")

    p = sub.add_parser("render", help="render an EDL to video")
    p.add_argument("edl", nargs="?", help="EDL file (default: the newest out/edl_*.json)")
    p.add_argument("--out", help="video path (default: out/edit_<mode>_<song>.mp4)")
    p.add_argument("--song", help="audio file (default: the song the EDL was cut to)")
    p.add_argument("--keep-temp", action="store_true", help="keep the per-segment files")
    add_final(p)
    p.set_defaults(func=cmd_render)

    p = sub.add_parser("evaluate", help="compare edits with the same numbers (writes out/evaluation.csv)")
    p.add_argument("edls", nargs="*", help="EDL files (default: every out/edl_*.json)")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("run", help="analyze (new clips only), edit and render in one go")
    add_mode(p)
    add_final(p)
    p.set_defaults(func=cmd_run)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        args.func(args)
    except (FileNotFoundError, NotImplementedError, RuntimeError, ValueError) as exc:
        if args.debug:
            raise
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0
