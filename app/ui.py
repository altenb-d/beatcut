"""A local web app for the music-driven edit: choose a folder of footage and a song, direct, and generate.

The page lives in app/web. This server reads folders and songs, starts one generation at a time in the
background, and reports its progress. Every step runs through pipeline.py, which calls the scripts in src/.

Nothing a session makes is kept: films, uploaded songs and thumbnails live in a temporary folder that holds
only the latest take and is deleted when the app quits. A film is kept only by downloading it. What does stay,
in outputs/app/library, is each clip's analysis, so the same footage is not studied twice.

Usage: .venv/bin/python app/ui.py   then open http://127.0.0.1:7860
"""
import atexit
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).parent))
import pipeline as pl

WEB = Path(__file__).parent / "web"
SESSION_PREFIX = "walk-conducted-by-music-"
# A session that ended without cleaning up (a crash or a forced quit) leaves its folder behind; clear those first.
for leftover in Path(tempfile.gettempdir()).glob(f"{SESSION_PREFIX}*"):
    shutil.rmtree(leftover, ignore_errors=True)
SESSION = Path(tempfile.mkdtemp(prefix=SESSION_PREFIX))
atexit.register(shutil.rmtree, SESSION, ignore_errors=True)  # for exits that skip the server's own shutdown
pl.RUNS = SESSION / "runs"
SONGS, THUMBS = SESSION / "songs", SESSION / "thumbs"
for folder in (pl.RUNS, SONGS, THUMBS):
    folder.mkdir(parents=True, exist_ok=True)
DEMO_FOOTAGE = pl.ROOT / "data" / "demo"
ZOOMS = {"few": 1.05, "some": 0.9, "lots": 0.6}  # energy above which a bar start zooms; above 1, only sudden shifts do
SHOT_SECONDS = (3.0, 1.2)  # seconds per place in calm and energetic music at the middle pace
BLENDS = {"plain": "Crossfade", "generated": "Painted", "banded": "Banded", "depth": "Depth"}
PEAKS = 720

@asynccontextmanager
async def lifespan(_):
    yield
    # Uvicorn re-raises the quit signal after shutting down, which skips atexit, so clean up here.
    pl.stop()
    shutil.rmtree(SESSION, ignore_errors=True)


app = FastAPI(lifespan=lifespan)
job = {"state": "idle"}
shown = {"run": None}  # the take on screen, kept until a newer one is finished
lock = threading.Lock()
stop_requested = threading.Event()


class Stopped(Exception):
    pass


# Footage

def thumbnail(source, duration):
    """A frame from about a third of the way into a clip, cached by the file's identity."""
    key = hashlib.sha1(pl._signature(source, 0).encode()).hexdigest()[:16]
    out = THUMBS / f"{key}.jpg"
    if not out.exists():
        subprocess.run([pl.FFMPEG, "-v", "error", "-y", "-ss", f"{duration * 0.35:.2f}", "-i", str(source), "-frames:v", "1",
                        "-vf", "scale=640:-2", "-q:v", "4", str(out)], capture_output=True)
    return f"/thumbs/{out.name}" if out.exists() else None


@app.get("/api/folder")
def folder(path: str):
    try:
        clips = pl.find_clips(path)
    except pl.PipelineError:
        raise HTTPException(404, "That folder could not be found.")
    found = []
    for name, source in clips.items():
        duration = pl.probe(source)["duration"]
        found.append({"name": name, "minutes": round(duration / 60, 1), "thumb": thumbnail(source, duration),
                      "ready": pl.analyzed(name, source)})
    return {"path": str(Path(path).expanduser()), "home": str(Path.home()), "clips": found,
            "places": len({c["name"].split("-")[0] for c in found})}


@app.get("/api/folder/default")
def default_folder():
    return folder(str(DEMO_FOOTAGE)) if DEMO_FOOTAGE.exists() else {"path": None}


@app.post("/api/browse")
def browse():
    """The macOS folder picker, so footage is read where it is instead of uploaded."""
    script = 'POSIX path of (choose folder with prompt "Choose a folder of walking footage")'
    done = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
    return {"path": done.stdout.strip() if done.returncode == 0 and done.stdout.strip() else None}


# Music

def song_path(song_id):
    if song_id == "default":
        return pl.DEFAULT_SONG
    found = [p for p in SONGS.glob(f"{song_id}.*") if p.suffix != ".json"]
    if not found:
        raise HTTPException(404, "That song is no longer available. Choose it again.")
    return found[0]


def song_info(song_id, title, subtitle):
    """Length and a loudness outline for drawing the waveform."""
    raw = subprocess.run([pl.FFMPEG, "-v", "error", "-i", str(song_path(song_id)), "-ac", "1", "-ar", "4000",
                          "-f", "f32le", "-"], capture_output=True).stdout
    samples = np.frombuffer(raw, np.float32)
    if len(samples) < 4000:
        raise HTTPException(400, "That file could not be read as audio.")
    loudness = np.array([np.sqrt(np.mean(chunk ** 2)) for chunk in np.array_split(samples, PEAKS)])
    loudness = np.clip(loudness / max(np.percentile(loudness, 98), 1e-6), 0, 1)
    return {"id": song_id, "title": title, "subtitle": subtitle, "duration": round(len(samples) / 4000, 2),
            "peaks": [round(float(v), 3) for v in loudness]}


@app.get("/api/song/default")
def default_song():
    return song_info("default", "In the Hall of the Mountain King", "Grieg · Musopen Symphony Orchestra · public domain")


@app.post("/api/song")
async def upload_song(file: UploadFile):
    data = await file.read()
    song_id = hashlib.sha1(data).hexdigest()[:16]
    suffix = Path(file.filename or "song").suffix.lower() or ".audio"
    (SONGS / f"{song_id}{suffix}").write_bytes(data)
    title = Path(file.filename or "Untitled").stem.replace("_", " ")
    (SONGS / f"{song_id}.json").write_text(json.dumps({"title": title}))
    return song_info(song_id, title, "Your song")


@app.get("/api/song/{song_id}/audio")
def song_audio(song_id: str):
    return FileResponse(song_path(song_id))


# Generating

class Request(BaseModel):
    folder: str
    song: str
    start: float
    length: float
    transitions: str = "plain"
    experimental: str = "off"
    pace: float = 3
    zooms: str = "some"
    mood_weight: float = 1.2


STAGE_TITLES = {"footage": "Studying the footage", "music": "Listening to the music", "shots": "Choosing every shot",
                "render": "Rendering the film"}


def stage_of(line):
    if line.startswith(("Preparing", "Analyzing", "Measuring")):
        return "footage"
    if line.startswith("Reading"):
        return "music"
    if line.startswith("Choosing"):
        return "shots"
    return "render"


def follow(step, log):
    """Run one pipeline step, logging every line and moving the stage along; hand back the step's result."""
    while True:
        if stop_requested.is_set():
            pl.stop()
            raise Stopped()
        try:
            line = next(step)
        except StopIteration as done:
            return done.value
        log.write(line + "\n")
        log.flush()
        if line.startswith("--- "):
            detail = line[4:]
            stage = stage_of(detail)
            title = STAGE_TITLES[stage]
            if stage == "render":
                title = "Painting the transitions" if "painted" in detail else title
                # The pipeline's line only repeats the title, unless it warns of the model download.
                detail = "The first painted film downloads the model, about 2.4 GB" if "downloading" in detail else ""
            job.update(stage=stage, title=title, detail=detail)


def work(request, run):
    log = (run / "log.txt").open("w")
    try:
        clips = pl.find_clips(request.folder)
        follow(pl.prepare(clips, 0), log)
        usable = follow(pl.analyze(list(clips)), log)
        factor = 2 ** ((3 - request.pace) / 2)  # pace 3 is the project's default; each step changes shot length by about 1.4x
        follow(pl.plan(run, usable, song_path(request.song), request.start, request.length, request.mood_weight,
                       SHOT_SECONDS[0] * factor, SHOT_SECONDS[1] * factor, ZOOMS[request.zooms]), log)
        pl.music_figure(run)
        music = json.loads((run / "music.json").read_text())
        kinds = [m["kind"] for m in music["transitions"]]
        shots = json.loads((run / "plan.json").read_text())["shots"]
        blend = request.experimental if request.experimental != "off" else request.transitions
        job["meta"] = {"seconds": round(music["duration"], 1), "changes": len(kinds), "zooms": kinds.count("zoom"),
                       "transitions": BLENDS[blend], "places": len({s["city"].split("-")[0] for s in shots})}
        video, _ = follow(pl.render(run, blend, 0, False), log)
        # A still from the opening seconds, shown on the screen until the film plays.
        subprocess.run([pl.FFMPEG, "-v", "error", "-y", "-ss", "1.5", "-i", str(video), "-frames:v", "1", "-q:v", "3",
                        str(run / "poster.jpg")], capture_output=True)
        job.update(state="done", video=f"/runs/{run.name}/{video.name}", poster=f"/runs/{run.name}/poster.jpg")
        shown["run"] = run.name
        clear_runs()
    except Stopped:
        job.update(state="stopped")
    except pl.NotEnoughFootage:
        job.update(state="error", title=f"Not enough walking footage for {request.length or 'this much'} seconds of music",
                   detail="Try a shorter length, a calmer pace, a different part of the song, or add more clips.")
    except pl.PipelineError as error:
        job.update(state="stopped" if stop_requested.is_set() else "error", title="Something stopped the run",
                   detail=str(error))
    except Exception:
        log.write(traceback.format_exc())
        job.update(state="error", title="Something went wrong",
                   detail=f"The log is in {run / 'log.txt'} until the next take")
    finally:
        log.close()
        job["finished"] = time.time()


def clear_runs():
    """Delete every take but the one on screen."""
    for folder in pl.RUNS.iterdir():
        if folder.name != shown["run"]:
            shutil.rmtree(folder, ignore_errors=True)


@app.post("/api/generate")
def generate(request: Request):
    with lock:
        if job.get("state") == "running":
            raise HTTPException(409, "A film is already being made.")
        try:
            clips = pl.find_clips(request.folder)
        except pl.PipelineError:
            raise HTTPException(400, "Choose a folder of footage first.")
        if len({name.split("-")[0] for name in clips}) < 2:
            raise HTTPException(400, "Every cut moves to a new place, so the folder needs clips from at least two places.")
        song_path(request.song)
        clear_runs()
        run = pl.new_run()
        stop_requested.clear()
        job.clear()
        job.update(state="running", run=run.name, started=time.time(), stage="footage", title="Getting ready", detail="",
                   painted=request.experimental == "off" and request.transitions == "generated")
        threading.Thread(target=work, args=(request, run), daemon=True).start()
    return status()


@app.get("/api/job")
def status():
    view = {k: v for k, v in job.items() if k not in ("started", "finished")}
    if "started" in job:
        view["elapsed"] = round(job.get("finished", time.time()) - job["started"], 1)
    return view


@app.post("/api/stop")
def stop():
    if job.get("state") == "running":
        stop_requested.set()
        pl.stop()
    return status()


@app.get("/")
def index():
    return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-store"})


app.mount("/static", StaticFiles(directory=WEB), name="static")
app.mount("/runs", StaticFiles(directory=pl.RUNS), name="runs")
app.mount("/thumbs", StaticFiles(directory=THUMBS), name="thumbs")

if __name__ == "__main__":
    print("Open http://127.0.0.1:7860", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=7860, log_level="warning")
