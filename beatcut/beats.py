"""Beat detection, the mood of the song and the cut grid.

The audio side is deliberately small: librosa finds the beats and the key,
`song_mood` turns key and tempo into one number between sad (0) and happy
(1), and `make_slots` turns the beats into "slots", the gaps between two cuts
that the vision side then fills with footage.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .media import run

SAMPLE_RATE = 22050
HOP = 512
LEAD = 0.1  # seconds, see make_slots

# Krumhansl-Kessler key profiles: how strongly each of the 12 pitch classes
# belongs to a major or minor key built on the first one.
MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
NOTES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
SLOW, FAST = 70.0, 140.0  # BPM counted as fully calm / fully lively
NAMED_MOODS = {"sad": 0.1, "calm": 0.3, "neutral": 0.5, "happy": 0.8, "energetic": 1.0}


@dataclass
class Slot:
    """One gap between two cuts in the finished edit."""
    index: int
    start: float     # seconds from the start of the edit
    frames: int      # length in output frames
    strength: float  # 0..1, loudness of the song in this slot relative to the loudest slot


def load_audio(path: str | Path, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Decode any audio file ffmpeg understands (mp3, m4a, wav ...) to mono float32."""
    raw = run(["ffmpeg", "-v", "error", "-i", path, "-f", "f32le",
               "-ac", "1", "-ar", sr, "-"]).stdout
    return np.frombuffer(raw, dtype=np.float32)


def detect_beats(song: str | Path) -> dict:
    """Beat times of a song plus its loudness curve."""
    import librosa  # imported here because it is slow to load

    y = load_audio(song)
    if y.size == 0:
        raise RuntimeError(f"no audio decoded from {song}")
    envelope = librosa.onset.onset_strength(y=y, sr=SAMPLE_RATE, hop_length=HOP)
    # trim=False keeps the beat grid running through quiet passages. With the
    # default, librosa drops all beats of a soft intro or outro and the edit
    # would hold a single shot there.
    tempo, frames = librosa.beat.beat_track(
        onset_envelope=envelope, sr=SAMPLE_RATE, hop_length=HOP, trim=False
    )
    key, valence = detect_key(librosa.feature.chroma_cqt(y=y, sr=SAMPLE_RATE, hop_length=HOP * 4))
    return {
        "tempo": float(np.atleast_1d(tempo)[0]),
        "duration": y.size / SAMPLE_RATE,
        "beat_times": librosa.frames_to_time(frames, sr=SAMPLE_RATE, hop_length=HOP),
        "loudness": librosa.feature.rms(y=y, hop_length=HOP)[0],  # RMS per hop
        "loudness_rate": SAMPLE_RATE / HOP,
        "key": key,
        "valence": valence,
    }


def detect_key(chroma: np.ndarray) -> tuple[str, float]:
    """Most likely key of a chroma matrix (12 x frames) and how major it sounds.

    Correlates the average chroma with the 24 rotated key profiles. Valence
    is 0.5 when the best major and the best minor key fit equally well, and
    moves towards 1 (major) or 0 (minor) as one fits better. Relative keys
    (C major and A minor share all notes) are hard to tell apart, so treat
    the value as a hint, which `song_mood` lets the user override.
    """
    profile = np.asarray(chroma, dtype=float).mean(axis=1)
    if not np.isfinite(profile).all() or profile.std() == 0:
        return "unknown", 0.5
    fits = {}
    for root in range(12):
        for mode, template in (("major", MAJOR_PROFILE), ("minor", MINOR_PROFILE)):
            fits[(root, mode)] = float(np.corrcoef(profile, np.roll(template, root))[0, 1])
    best = max(fits, key=fits.get)
    major = max(v for (r, m), v in fits.items() if m == "major")
    minor = max(v for (r, m), v in fits.items() if m == "minor")
    valence = 1.0 / (1.0 + np.exp(-12.0 * (major - minor)))
    return f"{NOTES[best[0]]} {best[1]}", float(valence)


def song_mood(beats: dict, override=None) -> float:
    """One number from sad and slow (0) to happy and lively (1).

    By default it mixes how major the song sounds (60%) with its tempo (40%).
    `override` lets the user decide instead: a name from NAMED_MOODS ("sad",
    "happy" ...) or a number between 0 and 1.
    """
    if override not in (None, "", "auto"):
        if isinstance(override, str) and override.lower() in NAMED_MOODS:
            return NAMED_MOODS[override.lower()]
        try:
            value = float(override)
        except (TypeError, ValueError):
            raise ValueError(f"mood must be auto, a number from 0 to 1 or one of "
                             f"{', '.join(NAMED_MOODS)}; got '{override}'") from None
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"mood must be between 0 and 1, got {value}")
        return value
    lively = float(np.clip((beats["tempo"] - SLOW) / (FAST - SLOW), 0.0, 1.0))
    return float(0.6 * beats["valence"] + 0.4 * lively)


def choose_beats_per_cut(beats: dict, mood: float, shot_range=(4.5, 2.5)) -> int:
    """How many beats a shot lasts, so that shots are about as long as the mood asks.

    `shot_range` gives the wanted shot length in seconds for the saddest and
    the happiest song; the result is a power of two so that cuts keep
    falling on bar lines.
    """
    times = np.asarray(beats["beat_times"], dtype=float)
    period = float(np.median(np.diff(times))) if len(times) > 1 else 60.0 / max(beats["tempo"], 1)
    target = shot_range[0] + (shot_range[1] - shot_range[0]) * mood
    options = (1, 2, 4, 8, 16)
    return min(options, key=lambda n: abs(np.log(n * period / target)))


def make_slots(
    beats: dict,
    fps: float,
    beats_per_cut: int = 4,
    beat_offset: int = 0,
    song_start: float = 0.0,
    max_duration: float | None = None,
    shift: float = 0.0,
    min_slot: float = 0.3,
) -> list[Slot]:
    """Place a cut on every `beats_per_cut`-th beat and return the slots between cuts.

    Cut times are snapped to the output frame grid as absolute positions, so
    rounding errors never add up: every cut stays within half a frame of its
    beat no matter how long the edit is. `shift` moves all beats by a fixed
    number of seconds (negative = cut earlier).
    """
    if beats_per_cut < 1:
        raise ValueError("beats.beats_per_cut must be at least 1")
    times = np.asarray(beats["beat_times"], dtype=float) + shift
    duration = float(beats["duration"])
    if song_start >= duration:
        raise ValueError(f"beats.song_start ({song_start}s) is past the end of the song")

    end = duration if max_duration is None else min(duration, song_start + max_duration)
    stops_early = end < duration

    cuts = [float(song_start)]
    for beat in times[times >= song_start][beat_offset::beats_per_cut]:
        if beat > end + min_slot:  # small tolerance: max_duration is approximate
            break
        if beat - cuts[-1] >= min_slot:
            cuts.append(float(beat))

    if not stops_early:
        # Run to the end of the song; a very short tail joins the last slot.
        if end - cuts[-1] >= min_slot or len(cuts) == 1:
            cuts.append(end)
        else:
            cuts[-1] = end
    elif len(cuts) == 1:
        cuts.append(end)  # no usable beat: one slot for the whole edit
    # Otherwise the edit simply ends on the last cut beat before `end`.

    # A first or last shot much shorter than the others (the song starts just
    # before a beat, or the edit ends just after one) flashes by; it joins its
    # neighbour instead.
    if len(cuts) >= 4 and cuts[1] - cuts[0] < 0.5 * (cuts[2] - cuts[1]):
        del cuts[1]
    if len(cuts) >= 4 and cuts[-1] - cuts[-2] < 0.5 * (cuts[-2] - cuts[-3]):
        del cuts[-2]

    loudness = np.asarray(beats["loudness"], dtype=float)
    rate = float(beats["loudness_rate"])
    frame_cuts = [int(round((c - song_start) * fps)) for c in cuts]

    slots: list[Slot] = []
    for i in range(len(cuts) - 1):
        n_frames = frame_cuts[i + 1] - frame_cuts[i]
        if n_frames <= 0:
            continue
        # Strength = RMS loudness of the song during the slot. The window is
        # moved slightly ahead of the cuts so that the hit a cut lands on
        # counts for the slot it opens, not for the one it closes.
        a = int(max(0.0, cuts[i] - LEAD) * rate)
        b = max(int((cuts[i + 1] - LEAD) * rate), a + 1)
        energy = float(np.sqrt(np.mean(loudness[a:b] ** 2))) if a < len(loudness) else 0.0
        slots.append(Slot(len(slots), frame_cuts[i] / fps, n_frames, energy))

    top = max((s.strength for s in slots), default=0.0)
    for slot in slots:
        slot.strength = slot.strength / top if top > 0 else 0.0
    return slots
