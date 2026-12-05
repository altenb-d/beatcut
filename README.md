# beatcut

Turns a semester's worth of travel clips and a song you pick into one film.
The clips stay in the order they were filmed, so the film tells the trip from
start to end. The music decides which moments make it in, how long each shot
lasts and what the footage should feel like: a sad song gets calm, darker,
longer shots; a happy one brighter, moving, shorter ones. Cuts land on the beat.

Same footage, two songs, two different films:

```
python -m beatcut run --song music/happy.mp3
python -m beatcut run --song music/sad.mp3
```

## Status

| Part | Module | State |
| --- | --- | --- |
| Beat grid, key and mood of the song | `beats.py` | works |
| Motion (optical flow, pan direction) | `motion.py` | works; camera vs. scene separation is a TODO |
| Quality and look (sharpness, exposure, brightness, warmth, colorfulness) | `quality.py` | works |
| Story mode: recording order, music-driven choice, clip-end trimming | `selection.py` | works |
| Match cuts: the pan carries on, horizon and layout match across a cut | `matchcuts.py` | works |
| Horizon detection (height, tilt) and composition sketch | `horizon.py` | works |
| Rendering at 720p | `render.py` | works; cuts are hard cuts |
| Generated transitions between shots | - | planned (from the city-walk code, on a GPU) |
| Clustering of similar shots | `clustering.py` | stub, not implemented |

## Setup on Windows

1. Install Python 3.11 or newer from python.org (tick "Add python.exe to PATH").
2. Install ffmpeg: open PowerShell and run `winget install --id Gyan.FFmpeg`,
   then close and reopen PowerShell.
3. In the beatcut folder:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS or Linux: `brew install ffmpeg`, then `source .venv/bin/activate`
instead of the second line.

No GPU is needed. Tested with Python 3.9, 3.11 and 3.13.

## Try it without footage

```
python -m beatcut demo-data
python -m beatcut --config demo/config.yaml run --song demo/happy.wav
python -m beatcut --config demo/config.yaml run --song demo/sad.wav
```

The demo has nine short synthetic clips with known properties (fast pan, slow
pan, static, blurry, dark, a pan that ends with the camera tilted down ...)
recorded on different days, a happy song (C major, 128 BPM) and a sad one
(A minor, 72 BPM). Its config asks for longer shots than the default because
the demo clips are 10 s long. The happy film uses all nine clips with 3.8 s shots and
takes the fast half of `07_calm_then_fast`; the sad film uses six clips with
6.7 s shots, leaves out the fastest pan and takes the calm half of the same
clip. Both keep the recording order and cut the tilt off the end of `09`.

## Your own footage

1. Create `config.local.yaml` next to `config.yaml`:

   ```yaml
   paths:
     originals: D:/semester/4k       # the clips as they came off the camera
     proxies: D:/semester/proxies    # will be created
     song: D:/music/song.mp3
   ```

2. `python -m beatcut proxies` makes 720p copies without audio. They keep the
   recording time, which the story needs. (Proxies made with a plain ffmpeg
   command lose it; then either remake them, or keep `originals` pointing at
   the originals so the times are read from there.)
3. `python -m beatcut analyze` measures every clip (about real time or faster).
4. `python -m beatcut order` lists the clips in recording order. Check it
   before editing. Clips without a recording time are placed by file name, so
   if the times are lost, give the files a day prefix such as `D03_DJI_0001.MP4`.
   File names must be unique: the camera restarts its numbering after the card
   is formatted.
5. `python -m beatcut run --song D:/music/happy.mp3` writes
   `out/edit_story_happy.mp4`. Run it again with another song for another film.

Every section of the trip gets the same share of the song, so a place where
you filmed twice as much does not get twice the screen time. A new section
starts after a pause of more than 2 hours on the same day, usually a drive to
the next park. A night alone does not start one, because on a road trip you
often reach the next place in the evening and carry on there the next
morning: Bryce in the evening and Bryce the next morning stay one section,
Bryce in the morning and Page in the afternoon become two. Times come from
DJI file names (`DJI_20261121165950_0077_D.MP4`, the camera's local time).
`order` shows the sections; `selection.chapter_gap_hours`,
`selection.split_at_night` and `selection.balance: clips` change the rule.

Times alone cannot tell a long break inside a park from a drive of the same
length. When `order` shows sections that do not match your route, name the
places yourself in `config.local.yaml`, with the time you arrived (camera
clock, as in the file names):

```yaml
selection:
  places:
    - {from: "2026-11-20 00:00", name: Zion}
    - {from: "2026-11-22 14:00", name: Bryce}
    - {from: "2026-11-23 14:00", name: Page}
```

Every clip then belongs to the last place that started before it, and
`order` and `edit` show the names.

Clips you never want in a film (shot from the car, a hand in the frame)
go into `selection.skip`, by file name, with `*` and `?` allowed. `order`
marks them, `edit` leaves them out; nothing is deleted:

```yaml
selection:
  skip: [DJI_20261120153012_0004_D, DJI_20261124*]
```

The mood is detected from the song (major or minor key, tempo). To choose it
yourself, add `--mood sad` (or `calm`, `neutral`, `happy`, `energetic`, or a
number from 0 = sad to 1 = happy). `beats.max_duration` in the config limits
the film length (default 60 s; `null` = the whole song).

## Commands

| Command | What it does |
| --- | --- |
| `proxies` | 720p copies of the originals, same file names, no audio, recording time kept |
| `analyze` | one score file per proxy in `scores/`; redoes outdated ones (`--force` redoes all) |
| `order` | clips in recording order with their dates, grouped by section |
| `beats --song X` | tempo, key, mood and the cut grid, written to `out/beats_<song>.json` |
| `edit --song X` | chooses a stretch of a clip for every shot, writes `out/edl_story_<song>.json` |
| `render [edl]` | renders an EDL (default: the newest) with the song it was cut to |
| `run --song X` | `analyze` + `edit` + `render` |
| `evaluate [edl ...]` | the same quality numbers for every edit, as a table and `out/evaluation.csv` |
| `demo-data` | synthetic clips and songs for testing |

`edit` and `run` also take `--mode scored` (best footage in any order),
`--mode random` (random clips, the baseline for evaluation) and
`--no-match-cuts` (story mode without match cuts, for comparison). `edit`
prints the mean "motion break at cuts" of the result, from 0 (every pan
carries on) to 2 (every pan reverses).

## Evaluation

`python -m beatcut evaluate` measures every `out/edl_*.json` with the same
numbers, whatever mode made it, and writes `out/evaluation.csv`: the share
of cuts that go forward in recording time, the sections covered, the mean
motion break and composition change at the cuts, the same view twice in a
row, shots that open or end in a tilt, sharpness, and how shot motion
follows the song's loudness. For a fair comparison cut the same song from
the same point (`--start`):

```
python -m beatcut edit --song song.mp3 --start 0
python -m beatcut edit --song song.mp3 --start 0 --mode random
python -m beatcut edit --song song.mp3 --start 0 --no-match-cuts
python -m beatcut evaluate
```

## How a film is built

1. **The song.** librosa finds the beats and the average pitch content; the
   best fitting of the 24 Krumhansl-Kessler key profiles says major or minor.
   Mood = 0.6 x how major it sounds + 0.4 x tempo (70 BPM calm .. 140 lively).
   The mood sets the shot length (about 4 s sad .. 2 s happy, rounded to a
   power of two beats so cuts stay on bar lines; `beats.shot_range`). Each shot gets the loudness of the
   song during it.
2. **The clips.** Ten times a second: sharpness (Laplacian variance),
   exposure, optical-flow motion and direction (Farneback), brightness, warmth
   (red minus blue) and colorfulness. The recording time comes from the
   `creation_time` tag inside the file.
3. **Trimming.** Starting and stopping a recording comes with moving the
   camera into place: raising it, extending the stick, tilting up from the
   ground or a railing, a wobble until the gimbal settles. Within 3.5 s of
   either end of a clip, everything up to the last such moment is cut off:
   vertical motion above a threshold, or motion that jerks (changes a lot
   within 0.3 s). A pan, however fast, moves steadily and stays. Near the
   end, a clip also ends where the sky leaves the frame for good (the camera
   swinging down to stop recording, which a wide lens hides from the flow). Shots also
   prefer not to open in the middle of a tilt (`story_weights.steady_start`).
4. **Choosing.** For every shot and clip, the best stretch of the clip is
   scored by quality, by how well its motion fits the loudness and mood
   (sad = calm), by how well its look fits the mood (sad = darker, colder,
   grayer), and by whether the clip sits at about the same point of the trip
   as the shot sits in the song (each section counts as an equal part of the trip).
   Every cut also costs something when the movement breaks: a pan to the right
   followed by another pan to the right reads as one long pan and costs
   nothing, a still shot after a pan costs about 1, a pan to the left after
   one to the right about 2 (`matchcuts.cut_cost`, on the mean optical flow of
   the last and first half second). And when the frames are built differently:
   the horizon jumps, or bright and dark areas sit in other places
   (`matchcuts.composition_cost`). The horizon is the lower edge of the sky,
   found as smooth, fairly bright pixels connected to the top of the frame,
   with a robust line through it for height and tilt. In a canyon without
   sky the detector reports nothing instead of guessing, and an 8 x 4 sketch
   of the brightness layout is compared instead.
   Two clips filmed within about 20 minutes of each other that look alike
   at their start, middle or end are the same view twice; cutting between
   them reads as a jump cut, so that costs extra (`story_weights.repeat`,
   `selection.repeat_minutes`). Shots also lose points when they end in a
   tilt (`steady_end`), tilt a lot anywhere (`tilt`), or open on a view
   with sky and end without any (`keep_view`). A dynamic program then picks one clip per
   shot, in recording order and without repeats, with the highest total.
5. **Rendering.** Each shot is encoded to an exact number of frames as a raw
   H.264 stream, the streams are joined byte by byte and muxed at a fixed
   frame rate, so every cut stays within half a frame of its beat. `render`
   counts the frames afterwards and warns if any got lost.

## File formats

**Score file** `scores/<clip>.npz`, one entry per sample: `t`, `sharpness`,
`exposure`, `brightness`, `clipped`, `motion`, `flow_dx`, `flow_dy`, `warmth`,
`colorful`, `horizon` and `tilt` (NaN without sky), `layout` (32 values per
sample), plus the scalars `duration`, `src_fps`,
`sample_fps`, `src_width`, `src_height`, `created` and `version`. Units are
documented at the top of `analysis.py`.

**EDL** `out/edl_story_<song>.json`: the mood, the song and one entry per shot
with `clip`, `start` (seconds into the clip), `frames`, `strength` (loudness),
`motion`, `brightness` and `created`. Anything that writes this format can be
rendered, which is how generated transitions can be added later.

## Known limitations

- Hard cuts only; generated transitions need a GPU (Apple, NVIDIA or Kaggle).
- Key detection can confuse a major key with its relative minor (C major and
  A minor share all notes); use `--mood` when it guesses wrong.
- Motion is the mean flow of the whole frame, so camera and scene motion are mixed.
- The horizon detector needs a smooth sky along most of the top edge. Under
  heavy clouds with texture, or with snow or sand as bright as the sky, it
  can misjudge; on a jagged ridge the height is fine but the tilt is noisy.
- Sharpness measures detail, not focus: a crisp shot of fog or sky scores low.
- The beat tracker can lock onto the off-beat. Adjust `beat_offset` or `shift`.
- A shot needs a clip at least as long as the shot plus the trimmed ends; with
  many short clips a sad song (long shots) may end early, and `order` plus the
  warning in `edit` tell you so.

## Tests

```
python -m pytest
```

About 30 seconds, needs ffmpeg. `tests/test_selection.py` covers the beat
grid, the mood, the trimming and the story assignment (checked against brute
force); `tests/test_pipeline.py` runs everything on the demo data and checks
the scores, the detected keys, the recording order, the trimming, the effect
of the mood and that every rendered video cuts on exactly the right frames.
