"""Fast tests of the beat grid and the selection logic (no video, no ffmpeg)."""
import numpy as np
import pytest

from beatcut.beats import make_slots
from beatcut.selection import Track, best_window, build_edl

FPS = 30
SETTINGS = {
    "edge_margin": 0.5,
    "weights": {"sharpness": 1.0, "exposure": 0.5, "motion": 0.5},
    "reuse_penalty": 0.3,
    "motion_on_strong_beats": True,
    "match_cuts": True,
    "seed": 0,
}


def fake_beats(period=0.4878, count=80, first=0.03, rate=20.0):
    """Beats at a tempo that does not line up with the frame grid; loud second half."""
    times = first + period * np.arange(count)
    duration = float(times[-1] + period)
    loudness = np.where(np.arange(int(duration * rate)) / rate < duration / 2, 0.2, 1.0)
    return {"beat_times": times, "duration": duration,
            "loudness": loudness, "loudness_rate": rate}


def fake_scores(duration=8.0, sharpness=50.0, exposure=0.9, motion=0.1, fps=10):
    t = np.arange(int(duration * fps)) / fps
    return {"t": t, "duration": duration,
            "sharpness": np.full(len(t), float(sharpness)),
            "exposure": np.full(len(t), float(exposure)),
            "motion": np.full(len(t), float(motion))}


def test_cuts_stay_on_the_beat_without_drift():
    beats = fake_beats()
    slots = make_slots(beats, FPS, beats_per_cut=2)

    assert sum(s.frames for s in slots) == round(beats["duration"] * FPS)
    frame = 0
    for slot in slots:
        assert abs(slot.start - frame / FPS) < 1e-9  # slots are back to back
        frame += slot.frames
    for slot in slots[1:]:  # every cut is within half a frame of a real beat
        assert np.abs(beats["beat_times"] - slot.start).min() <= 0.5 / FPS + 1e-9


def test_max_duration_ends_on_a_beat():
    beats = fake_beats()
    slots = make_slots(beats, FPS, beats_per_cut=4, max_duration=10)
    end = slots[-1].start + slots[-1].frames / FPS

    assert 8.0 < end <= 10.0 + 0.5 / FPS
    assert np.abs(beats["beat_times"] - end).min() <= 0.5 / FPS + 1e-9


def test_slot_strength_follows_loudness():
    beats = fake_beats()
    slots = make_slots(beats, FPS)
    middle = beats["duration"] / 2
    quiet = [s.strength for s in slots if s.start + s.frames / FPS < middle]
    loud = [s.strength for s in slots if s.start > middle]

    assert max(quiet) < 0.5 < min(loud)
    assert max(s.strength for s in slots) == 1.0


def test_best_window_finds_the_good_part_and_respects_exclusions():
    t = np.arange(100) / 10
    value = np.where((t >= 4) & (t < 6), 0.9, 0.2)
    track = Track("clip", t, value, np.zeros(100), 10.0)

    window = best_window(track, 1.5, margin=0.5)
    assert 4.0 <= window.start and window.start + 1.5 <= 6.0 + 1e-9
    assert window.score > 0.85

    other = best_window(track, 1.5, margin=0.5, exclude=[(4.0, 6.0)])
    assert other.start + 1.5 <= 4.0 + 1e-9 or other.start >= 6.0 - 1e-9


def test_best_window_handles_short_clips():
    t = np.arange(12) / 10
    track = Track("short", t, np.ones(12), np.zeros(12), 1.2)

    assert best_window(track, 1.0, margin=0.5) is not None  # margin is given up
    assert best_window(track, 2.0, margin=0.5) is None      # clip is simply too short


def test_scored_edit_puts_motion_on_loud_slots_and_skips_the_bad_clip():
    scores = {
        "calm_a": fake_scores(motion=0.0),
        "calm_b": fake_scores(motion=0.02),
        "moving": fake_scores(motion=0.3),
        "fast": fake_scores(motion=0.6),
        "blurry": fake_scores(sharpness=2.0, motion=0.3),
    }
    slots = make_slots(fake_beats(count=8), FPS, beats_per_cut=2)  # 4 slots, 5 clips
    edl = build_edl("scored", scores, slots, FPS, SETTINGS)
    segments = edl["segments"]

    assert len(segments) == len(slots) == 4
    assert {s["clip"] for s in segments if s["strength"] > 0.8} == {"fast", "moving"}
    assert {s["clip"] for s in segments if s["strength"] < 0.5} == {"calm_a", "calm_b"}
    # "blurry" moves as much as "moving" but is left out: 5 clips for 4 slots


def test_segments_fit_inside_their_clips():
    scores = {f"clip{i}": fake_scores(duration=3.0 + i, motion=0.1 * i) for i in range(4)}
    slots = make_slots(fake_beats(), FPS, beats_per_cut=2, max_duration=12)
    for mode in ("scored", "random"):
        edl = build_edl(mode, scores, slots, FPS, SETTINGS)
        assert [s["frames"] for s in edl["segments"]] == [s.frames for s in slots]
        for seg in edl["segments"]:
            assert seg["start"] >= 0
            assert seg["start"] + seg["frames"] / FPS <= scores[seg["clip"]]["duration"] + 1e-6


def test_no_clip_twice_in_a_row():
    # 5 clips for 8 slots, so clips have to appear more than once. Both
    # windows of a clip have the same motion, so without the repair step they
    # would end up in neighbouring slots.
    scores = {f"clip{i}": fake_scores(sharpness=40 + 5 * i, motion=0.1 * i) for i in range(5)}
    slots = make_slots(fake_beats(count=16), FPS, beats_per_cut=2)
    assert len(slots) == 8
    for mode in ("scored", "random"):
        clips = [s["clip"] for s in build_edl(mode, scores, slots, FPS, SETTINGS)["segments"]]
        assert len(set(clips)) < len(clips)
        assert all(a != b for a, b in zip(clips, clips[1:])), (mode, clips)


def test_random_baseline_is_reproducible():
    scores = {f"clip{i}": fake_scores() for i in range(6)}
    slots = make_slots(fake_beats(), FPS, max_duration=15)
    first = build_edl("random", scores, slots, FPS, SETTINGS, seed=1)
    again = build_edl("random", scores, slots, FPS, SETTINGS, seed=1)
    other = build_edl("random", scores, slots, FPS, SETTINGS, seed=2)

    assert first == again
    assert first["segments"] != other["segments"]


# ------------------------------------------------------------ story mode

import itertools

from beatcut.beats import choose_beats_per_cut, song_mood
from beatcut.selection import _monotone_assignment, clip_order, usable_range


def test_monotone_assignment_matches_brute_force():
    rng = np.random.default_rng(3)
    for _ in range(30):
        n_slots, n_clips = int(rng.integers(1, 5)), int(rng.integers(4, 8))
        fit = rng.normal(size=(n_slots, n_clips))
        fit[rng.random(fit.shape) < 0.15] = -np.inf  # some clips too short for some slots
        best = -np.inf
        for combo in itertools.combinations(range(n_clips), n_slots):
            total = sum(fit[i, j] for i, j in enumerate(combo))
            best = max(best, total)
        path = _monotone_assignment(fit)
        if not np.isfinite(best):
            assert path == []
        else:
            assert path == sorted(set(path)) and len(path) == n_slots
            assert sum(fit[i, j] for i, j in enumerate(path)) == pytest.approx(best)


def test_usable_range_cuts_tilts_but_not_pans():
    t = np.arange(100) / 10
    dy = np.zeros(100)
    dy[85:] = -0.6  # camera tilted down in the last 1.5 s
    dy[:8] = 0.5    # and lifted at the start
    clip = {"t": t, "flow_dy": dy, "duration": 10.0}
    low, high = usable_range(clip)
    assert 0.9 <= low <= 1.2 and 8.0 <= high <= 8.4

    calm = {"t": t, "flow_dy": np.full(100, 0.05), "duration": 10.0}  # slow deliberate tilt
    assert usable_range(calm) == (0.5, 9.5)


def test_clip_order_uses_recording_time_and_falls_back_to_names():
    scores = {"D1_b": {"created": 300.0}, "D1_a": {"created": 100.0},
              "D1_c": {"created": np.nan}, "D2_a": {"created": 50.0}}
    assert clip_order(scores) == ["D2_a", "D1_a", "D1_b", "D1_c"]
    unknown = {name: {"created": np.nan} for name in ("D2_x", "D1_y", "D1_x")}
    assert clip_order(unknown) == ["D1_x", "D1_y", "D2_x"]


def test_mood_override_and_shot_length():
    beats = {"tempo": 120.0, "valence": 0.9, "beat_times": np.arange(0, 60, 0.5)}
    assert song_mood(beats) == pytest.approx(0.6 * 0.9 + 0.4 * 50 / 70)
    assert song_mood(beats, "sad") == 0.1 and song_mood(beats, "0.25") == 0.25
    with pytest.raises(ValueError):
        song_mood(beats, "melancholic")
    # at 120 BPM a sad mood wants about 6 s (12 beats -> 8 or 16), a happy one about 3 s
    assert choose_beats_per_cut(beats, 0.0, (6.0, 3.0)) * 0.5 > choose_beats_per_cut(beats, 1.0, (6.0, 3.0)) * 0.5
    assert choose_beats_per_cut(beats, 1.0, (6.0, 3.0)) in (4, 8)


def test_story_edit_follows_order_and_mood():
    scores = {}
    for i in range(8):
        s = fake_scores(duration=12.0, motion=0.05 + 0.1 * (i % 2))  # odd clips move more
        s["created"] = float(1000 - i)  # recorded in reverse name order
        s["flow_dy"] = np.zeros(len(s["t"]))
        s["flow_dx"] = np.full(len(s["t"]), 0.1 if i % 2 else -0.1)
        s["brightness"] = np.full(len(s["t"]), 0.3 + 0.05 * i)
        s["warmth"] = np.zeros(len(s["t"]))
        s["colorful"] = np.full(len(s["t"]), 0.3)
        s["horizon"] = np.full(len(s["t"]), 0.4)
        s["layout"] = np.zeros((len(s["t"]), 32))
        scores[f"clip{i}"] = s
    settings = dict(SETTINGS, story_weights={"quality": 1.0, "motion": 0.7, "look": 0.7,
                                             "timeline": 1.5},
                    trim={"window": 3.0, "vertical": 0.2})
    slots = make_slots(fake_beats(count=40), FPS, beats_per_cut=4, max_duration=12)
    for mood in (0.1, 0.9):
        edl = build_edl("story", scores, slots, FPS, settings, mood=mood)
        clips = [s["clip"] for s in edl["segments"]]
        created = [scores[c]["created"] for c in clips]
        assert created == sorted(created) and len(set(clips)) == len(clips)
        assert [s["frames"] for s in edl["segments"]] == [s.frames for s in slots]


def test_sections_split_at_drives_but_not_at_night():
    from beatcut.selection import chapters, trip_positions

    # day 21: Zion, drive, Bryce in the evening; day 22: Bryce in the morning,
    # drive, Page in the evening
    times = [(21, 9, 0), (21, 10, 30), (21, 18, 0), (22, 8, 0), (22, 9, 0), (22, 17, 30)]
    names = [f"DJI_202611{d}{h:02d}{m:02d}00_{i:04d}_D" for i, (d, h, m) in enumerate(times)]
    scores = {n: {"created": np.nan} for n in names}
    assert chapters(names, scores) == [0, 0, 1, 1, 1, 2]
    assert chapters(names, scores, split_at_night=True) == [0, 0, 1, 2, 2, 3]
    assert chapters(names, scores, gap_hours=9.0) == [0, 0, 0, 0, 0, 0]
    # every section gets a third of the song, however many clips it has
    sections = trip_positions(names, scores, "sections")
    assert sections[1] < 1 / 3 < sections[2] < sections[4] < 2 / 3 < sections[5]
    assert trip_positions(names, scores, "clips")[2] == pytest.approx(2.5 / 6)

    # without times in the names: the recording times inside the files, read in
    # this computer's time zone; d is a day later than c, so only the night splits
    order = ["a", "b", "c", "d"]
    created = {"a": 0.0, "b": 3600.0, "c": 5 * 3600.0, "d": 30 * 3600.0}
    scores = {k: {"created": v} for k, v in created.items()}
    assert chapters(order, scores) == [0, 0, 1, 1]
    assert chapters(order, scores, split_at_night=True) == [0, 0, 1, 2]


def test_cut_cost_rewards_motion_that_carries_on():
    from beatcut.matchcuts import cut_cost, describe

    right, left, still = np.array([-0.3, 0.0]), np.array([0.3, 0.0]), np.array([0.0, 0.001])
    assert cut_cost(right, right) == pytest.approx(0.0)
    assert cut_cost(still, still) < 0.05
    assert cut_cost(right, still) == pytest.approx(0.3 / 0.35, rel=0.01)
    assert cut_cost(right, left) == pytest.approx(0.6 / 0.35, rel=0.01)
    assert cut_cost(right, 0.5 * right) < cut_cost(right, still) < cut_cost(right, left)
    assert [describe(v) for v in (right, left, still)] == ["pan right", "pan left", "still"]


def test_assignment_with_cut_penalties_matches_brute_force():
    rng = np.random.default_rng(5)
    for _ in range(30):
        n_slots, n_clips = int(rng.integers(2, 5)), int(rng.integers(4, 8))
        fit = rng.normal(size=(n_slots, n_clips))
        fit[rng.random(fit.shape) < 0.1] = -np.inf
        cuts = rng.uniform(0, 2, size=(n_slots, n_clips, n_clips))  # cuts[i, k, j]

        def total(path):
            value = sum(fit[i, j] for i, j in enumerate(path))
            return value - sum(cuts[i, path[i - 1], path[i]] for i in range(1, len(path)))

        best = max((total(c) for c in itertools.combinations(range(n_clips), n_slots)),
                   default=-np.inf)
        path = _monotone_assignment(fit, lambda i: cuts[i])
        if not np.isfinite(best):
            assert path == []
        else:
            assert path == sorted(set(path)) and total(path) == pytest.approx(best)


def _sky_scene(horizon_row, slope=0.0, seed=1, size=(320, 180)):
    """Smooth bluish sky above textured red rock, the skyline at `horizon_row`."""
    import cv2

    w, h = size
    r = np.random.default_rng(seed)
    rock = sum(cv2.resize(r.random((h // c + 2, w // c + 2)).astype(np.float32), (w, h)) * k
               for c, k in ((24, 1.0), (6, 0.8), (2, 0.6)))
    rock = (rock - rock.min()) / (rock.max() - rock.min())
    rock = np.stack([rock * c * 200 + 20 for c in (0.45, 0.55, 0.85)], axis=2)
    yy, xx = np.mgrid[0:h, 0:w]
    sky = np.stack([np.full((h, w), c, np.float32) - 0.3 * yy for c in (225, 185, 150)], axis=2)
    image = np.where((yy < horizon_row + slope * (xx - w / 2))[..., None], sky, rock)
    return np.clip(image, 0, 255).astype(np.uint8), rock.astype(np.uint8)


def test_horizon_height_and_tilt():
    from beatcut.horizon import detect_horizon

    for row, slope in ((70, 0.0), (70, 0.1), (120, -0.05), (40, 0.0)):
        image, _ = _sky_scene(row, slope)
        height, tilt, confidence = detect_horizon(image)
        assert height == pytest.approx(row / 180, abs=0.03)
        assert tilt == pytest.approx(np.degrees(np.arctan(slope)), abs=0.7)
        assert confidence > 0.9
    _, canyon = _sky_scene(70)  # rock everywhere: no sky, no horizon
    assert np.isnan(detect_horizon(canyon)[0])


def test_composition_cost():
    from beatcut.matchcuts import composition_cost

    a, b = np.zeros(32), np.ones(32)
    assert composition_cost(a, a, 0.4, 0.4) == pytest.approx(0.0)
    assert composition_cost(a, a, 0.4, 0.65) == pytest.approx(0.5)   # horizon jumps a quarter
    assert composition_cost(a, a, 0.4, np.nan) == pytest.approx(0.35)  # sky on one side only
    assert composition_cost(a, b, np.nan, np.nan) == pytest.approx(1.0)  # sketches only
    many = composition_cost(np.zeros((3, 1, 32)), np.zeros((1, 4, 32)),
                            np.array([[0.4], [0.5], [np.nan]]), np.full((1, 4), 0.4))
    assert many.shape == (3, 4)


def test_places_set_by_hand():
    from datetime import datetime

    from beatcut.selection import sections, trip_positions

    # a long break inside Zion and the drive to Bryce look the same (both ~1 h 50)
    stamps = ["20261121145826", "20261121164959", "20261122125909", "20261122145130",
              "20261123123453", "20261123151955"]
    names = [f"DJI_{t}_{i:04d}_D" for i, t in enumerate(stamps)]
    scores = {n: {"created": datetime.strptime(t, "%Y%m%d%H%M%S").timestamp()}
              for n, t in zip(names, stamps)}
    assert sections(names, scores, {"chapter_gap_hours": 1.5})[0] == [0, 1, 1, 2, 2, 3]

    places = [{"from": "2026-11-20 00:00", "name": "Zion"},
              {"from": "2026-11-23 14:00", "name": "Page"},   # order in the list does not matter
              {"from": "2026-11-22 14:00", "name": "Bryce"},
              {"from": "2026-11-26 09:00", "name": "Monument Valley"}]  # no clips: dropped
    labels, place_names = sections(names, scores, {"places": places})
    assert labels == [0, 0, 0, 1, 1, 2] and place_names == ["Zion", "Bryce", "Page"]
    positions = trip_positions(names, scores, "sections", labels)
    assert positions[2] < 1 / 3 < positions[3] < positions[4] < 2 / 3 < positions[5]
    with pytest.raises(ValueError):
        sections(names, scores, {"places": [{"from": "22.11.2026", "name": "Bryce"}]})


def test_same_view_twice_in_a_row_is_penalised():
    from beatcut.selection import _cut_penalties

    # three clips at the cut: 0 and 1 look alike, 2 looks different
    layouts = np.zeros((2, 3, 32))
    layouts[:, 2] = 1.5
    ends = {"motion_in": np.zeros((2, 3, 2)), "motion_out": np.zeros((2, 3, 2)),
            "layout_in": layouts, "layout_out": layouts,
            "horizon_in": np.full((2, 3), 0.4), "horizon_out": np.full((2, 3), 0.4)}
    minute = 60.0
    near = _cut_penalties(ends, 0.5, 0.4, 1.0, np.array([0.0, 2 * minute, 4 * minute]))(1)
    far = _cut_penalties(ends, 0.5, 0.4, 1.0, np.array([0.0, 300 * minute, 600 * minute]))(1)
    assert near[0, 1] > far[0, 1] + 0.5          # same view, two minutes apart: jump cut
    assert near[0, 2] == pytest.approx(far[0, 2])  # different view: no repeat penalty
    assert far[0, 1] < far[0, 2]                   # hours apart, a similar view is a match cut


def test_short_first_and_last_shot_join_their_neighbours():
    beats = fake_beats(first=0.25, period=0.5, count=60)  # the song starts just before a beat
    slots = make_slots(beats, FPS, beats_per_cut=4)
    lengths = [s.frames for s in slots]
    assert min(lengths) >= 0.5 * np.median(lengths)
    assert sum(lengths) == round(beats["duration"] * FPS)


def test_usable_range_cuts_a_wobbly_start_but_not_a_steady_pan():
    # measured on a real clip: the camera rises to the view for a second, then
    # the gimbal swings left and right while the stick is extended, then settles
    t = np.arange(120) / 10
    dx = np.full(120, 0.02)
    dx[13:27] = [-0.13, -0.24, -0.32, -0.29, -0.11, 0.08, 0.20, 0.23, 0.19, 0.15, 0.11,
                 0.08, 0.04, 0.01]
    dy = np.full(120, 0.02)
    dy[:11] = [0.11, 0.11, 0.13, 0.17, 0.22, 0.19, 0.22, 0.23, 0.25, 0.20, 0.15]
    clip = {"t": t, "flow_dx": dx, "flow_dy": dy, "duration": 12.0}
    low, high = usable_range(clip, margin=0.3, window=3.5)
    assert 2.2 <= low <= 2.6 and high == pytest.approx(11.7)

    # still at first, then a fast pan to the end: a pan is steady, so it stays
    dx = np.where(t < 5, 0.0, -0.45)
    pan = {"t": t, "flow_dx": dx, "flow_dy": np.zeros(120), "duration": 12.0}
    assert usable_range(pan, margin=0.3, window=3.5) == (0.3, pytest.approx(11.7))


def test_same_view_is_found_anywhere_in_the_shots():
    from beatcut.selection import _cut_penalties

    # clip 0 opens on the view and ends on the railing; clip 1 opens on the same
    # view again. At the cut itself they look different, yet it is a repeat.
    view, railing = np.zeros(32), np.full(32, 1.5)
    ends = {"motion_in": np.zeros((2, 2, 2)), "motion_out": np.zeros((2, 2, 2)),
            "horizon_in": np.full((2, 2), 0.4), "horizon_out": np.full((2, 2), 0.4),
            "horizon_mid": np.full((2, 2), 0.4)}
    ends["layout_in"] = np.stack([np.stack([view, view])] * 2)
    ends["layout_mid"] = ends["layout_in"].copy()
    ends["layout_out"] = np.stack([np.stack([railing, view])] * 2)
    times = np.array([0.0, 10 * 60.0])   # ten minutes apart
    with_mid = _cut_penalties(ends, 0.0, 0.0, 1.0, times)(1)
    only_cut = _cut_penalties({k: v for k, v in ends.items() if not k.endswith("mid")},
                              0.0, 0.0, 1.0, times)(1)
    assert only_cut[0, 1] == pytest.approx(0.0)
    assert with_mid[0, 1] > 0.5


def test_story_shots_avoid_tilts_and_skip_list():
    from beatcut.beats import Slot
    from beatcut.selection import _story_fit, is_skipped

    # sharpest from 3.5 s to 6.5 s, but the camera drops to the ground from 6 s on
    s = fake_scores(duration=12.0)
    s["sharpness"][35:65] = 200.0
    s["flow_dx"], s["flow_dy"] = np.zeros(120), np.zeros(120)
    s["flow_dy"][60:70] = 0.3
    for key in ("brightness", "warmth", "colorful"):
        s[key] = np.full(120, 0.5)
    s["horizon"], s["layout"] = np.full(120, 0.4), np.zeros((120, 32))
    slots = [Slot(0, 0.0, 90, 0.5)]   # one 3 s shot
    base = {"quality": 1.0, "motion": 0.0, "look": 0.0, "timeline": 0.0}
    settings = dict(SETTINGS, trim={"window": 1.0}, story_weights=base)
    _, plain, _ = _story_fit(slots, FPS, ["a"], {"a": s}, 0.5, settings)
    settings["story_weights"] = dict(base, steady_end=0.5, tilt=0.3)
    _, steady, _ = _story_fit(slots, FPS, ["a"], {"a": s}, 0.5, settings)
    assert plain[0, 0] + 3.0 > 6.0          # without: the shot runs into the tilt
    assert steady[0, 0] + 3.0 <= 6.05       # with: it ends before the camera drops

    skip = ["DJI_20261121094423_0013_D.MP4", "DJI_202611221*"]
    assert is_skipped("DJI_20261121094423_0013_D", skip)
    assert is_skipped("dji_20261122120000_0099_d", skip)
    assert not is_skipped("DJI_20261123120000_0100_D", skip)


def test_clip_ends_where_the_sky_leaves_the_frame():
    # 15 s at the Horseshoe Bend overlook: sky in view until 13.4 s, then the
    # camera swings down onto the rock; the mean flow hardly shows it
    t = np.arange(150) / 10
    horizon = np.where(t < 13.4, 0.1, np.nan)
    clip = {"t": t, "flow_dx": np.full(150, 0.03), "flow_dy": np.full(150, 0.04),
            "horizon": horizon, "duration": 15.0}
    low, high = usable_range(clip, margin=0.3, window=3.5)
    assert low == pytest.approx(0.3) and 12.9 <= high <= 13.3
    # a canyon without sky throughout keeps its end
    clip["horizon"] = np.full(150, np.nan)
    assert usable_range(clip, margin=0.3, window=3.5)[1] == pytest.approx(14.7)
    # a single bump while walking does not cut the end
    clip["flow_dy"] = np.full(150, 0.02)
    clip["flow_dy"][140] = 0.14
    assert usable_range(clip, margin=0.3, window=3.5)[1] == pytest.approx(14.7)


def test_story_shot_keeps_the_view():
    from beatcut.beats import Slot
    from beatcut.selection import _story_fit

    # sharpest from 4 s on, but the sky is gone from 7 s: a 3 s shot should
    # end before the view is lost instead of opening on it and ending on rock
    s = fake_scores(duration=12.0)
    s["sharpness"][40:] = 200.0
    s["flow_dx"], s["flow_dy"] = np.zeros(120), np.zeros(120)
    for key in ("brightness", "warmth", "colorful"):
        s[key] = np.full(120, 0.5)
    s["horizon"], s["layout"] = np.where(np.arange(120) < 70, 0.1, np.nan), np.zeros((120, 32))
    slots = [Slot(0, 0.0, 90, 0.5)]
    base = {"quality": 1.0, "motion": 0.0, "look": 0.0, "timeline": 0.0}
    settings = dict(SETTINGS, trim={"window": 1.0}, story_weights=base)
    _, plain, _ = _story_fit(slots, FPS, ["a"], {"a": s}, 0.5, settings)
    settings["story_weights"] = dict(base, keep_view=1.0)
    _, kept, _ = _story_fit(slots, FPS, ["a"], {"a": s}, 0.5, settings)
    assert 4.0 <= plain[0, 0] < 6.5 and plain[0, 0] + 3.0 > 7.0
    assert kept[0, 0] + 3.0 <= 7.05 or kept[0, 0] >= 7.0


def test_evaluation_measures_any_edit_the_same_way():
    from beatcut.evaluation import evaluate_edl, table

    scores = {}
    for i, dx in enumerate((0.3, -0.3, -0.3)):
        s = fake_scores(duration=6.0)
        s["created"] = 1000.0 + 3600 * i
        s["flow_dx"], s["flow_dy"] = np.full(60, dx), np.zeros(60)
        s["horizon"], s["layout"] = np.full(60, 0.4), np.full((60, 32), float(i))
        scores[f"c{i}"] = s
    segments = [{"clip": c, "start": 1.0, "frames": 90, "strength": v}
                for c, v in (("c2", 0.2), ("c0", 0.5), ("c1", 0.9))]
    result = evaluate_edl({"fps": 30, "segments": segments}, scores, {})
    assert result["shots"] == 3 and result["order"] == pytest.approx(0.5)
    assert result["motion"] == pytest.approx(0.6 / 0.35, rel=0.01)  # both cuts reverse the pan
    assert result["repeats"] == 0 and result["tilted"] == 0
    assert "c2" not in table([("x", result)]) and "order" in table([("x", result)])
