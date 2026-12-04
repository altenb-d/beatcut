"""Configuration handling.

Values are merged in this order (later wins):

    built-in DEFAULTS  <-  config.yaml  <-  config.local.yaml

config.local.yaml is git-ignored, so everyone can point `paths` at their own
copy of the footage without touching the shared file. Relative paths are
resolved against the folder that contains the config file.
"""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

DEFAULTS: dict = {
    "paths": {
        "originals": "data/originals",  # 4K clips: only for making proxies and the final render
        "proxies": "data/proxies",      # 720p proxies: everything else runs on these
        "scores": "data/scores",        # one .npz per clip, written by `analyze`
        "song": "data/song.mp3",
        "out": "out",
    },
    "proxies": {"height": 720},
    "analysis": {
        "fps": 10,     # sample rate of the score arrays
        "width": 320,  # frames are downscaled to this width before analysis
    },
    "beats": {
        "mood": "auto",       # auto, or sad / calm / neutral / happy / energetic, or 0..1
        "beats_per_cut": "auto",  # auto = from the mood and shot_range, or a number
        "shot_range": [4.0, 2.0],  # wanted seconds per shot for the saddest / happiest song
        "beat_offset": 0,     # start counting at a later beat (0 .. beats_per_cut - 1)
        "shift": 0.0,         # seconds added to every beat; negative = cut earlier
        "song_start": 0.0,    # seconds into the song where the edit starts
        "max_duration": 60,   # seconds; null = until the end of the song
    },
    "selection": {
        "edge_margin": 0.3,   # ignore the first/last seconds of every clip
        "weights": {"sharpness": 1.0, "exposure": 0.5, "motion": 0.5},
        # story mode: how much each part counts when choosing a clip for a shot
        "story_weights": {"quality": 1.0, "motion": 0.7, "look": 0.7, "timeline": 1.5,
                          "match": 0.5, "composition": 0.4, "repeat": 1.5,
                          "steady_start": 0.5, "steady_end": 0.5, "tilt": 0.3,
                          "keep_view": 1.0},
        "repeat_minutes": 20.0,     # clips filmed this close together may be the same view
        "skip": [],                 # clips never to use: file names, * and ? allowed
        # cut moving the camera into place at the ends of clips (see selection.usable_range)
        "trim": {"window": 3.5, "vertical": 0.1, "start_vertical": 0.1, "unsteady": 0.15},
        "balance": "sections",      # every section of the trip gets the same share; or "clips"
        "chapter_gap_hours": 2.0,   # a pause this long without filming starts a new section
        "split_at_night": False,    # False: a night alone does not start a new section
        "places": [],               # optional: [{from: "2026-11-22 14:00", name: Bryce}, ...]
        "reuse_penalty": 0.3,            # score a clip loses each time it is used again
        "motion_on_strong_beats": True,  # False = ablation without motion matching
        "match_cuts": True,              # story mode: keep the motion going across cuts
        "seed": 0,
    },
    "render": {
        "fps": 30,
        "fit": "crop",  # how 4:3 clips fill 16:9: "crop" or "pad" (black bars)
        "preview": {"width": 1280, "height": 720, "crf": 23, "preset": "veryfast"},
        "final": {"width": 1920, "height": 1080, "crf": 18, "preset": "medium"},
    },
}


def _merge(base: dict, override: dict, where: str = "") -> None:
    """Recursively copy `override` into `base`, rejecting keys that do not exist."""
    for key, value in override.items():
        if key not in base:
            raise ValueError(f"unknown config key '{where}{key}'")
        if isinstance(base[key], dict):
            if not isinstance(value, dict):
                raise ValueError(f"config key '{where}{key}' must be a mapping")
            _merge(base[key], value, f"{where}{key}.")
        else:
            base[key] = value


def load_config(path: str | Path = "config.yaml") -> dict:
    """Load the configuration; a missing file simply means "use the defaults"."""
    path = Path(path)
    cfg = copy.deepcopy(DEFAULTS)
    local = path.with_name(f"{path.stem}.local{path.suffix}")
    for candidate in (path, local):
        if candidate.exists():
            data = yaml.safe_load(candidate.read_text(encoding="utf-8")) or {}
            if not isinstance(data, dict):
                raise ValueError(f"{candidate}: expected a mapping at the top level")
            _merge(cfg, data)

    root = path.resolve().parent
    cfg["paths"] = {k: root / Path(str(v)).expanduser() for k, v in cfg["paths"].items()}
    return cfg
