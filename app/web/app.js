// A Walk Conducted by Music: the composer on the left, the film on the right.

const $ = (selector) => document.querySelector(selector);
const state = {
  folder: null, song: null, start: 0, length: 12,
  transitions: "plain", zooms: "some", experimental: "off", pace: 3, mood: 1.2,
  polling: null, takes: 0, ticker: null,
};
const MIN_LENGTH = 4;
const SHOT_SECONDS = [3.0, 1.2];
const HINTS = {
  transitions: { plain: "A soft crossfade between places. Quick to render.",
                 generated: "SD-Turbo repaints each crossfade into a single street. Takes a few minutes." },
  zooms: { few: "Only where the music suddenly shifts.", some: "At sudden shifts and the strongest downbeats.",
           lots: "On most loud downbeats." },
  experimental: { off: "", banded: "Fine detail, then shapes, then light change from one street to the next.",
                  depth: "The far end of the street changes first, the near end last." },
};

// Small things

async function api(path, options = {}) {
  const response = await fetch(path, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.detail || response.statusText);
  return body;
}

let toastTimer;
function toast(message) {
  const el = $("#toast");
  el.textContent = message;
  el.classList.add("on");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove("on"), 3600);
}

const clock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

// Footage

async function loadFolder(path) {
  if (!path) return;
  $("#folderPath").value = path;
  $("#tiles").innerHTML = Array.from({ length: 3 }, () => '<div class="tile skeleton"></div>').join("");
  $("#footageNote").textContent = "Reading the folder…";
  $("#footageNote").className = "note";
  try {
    showFolder(await api(`/api/folder?path=${encodeURIComponent(path)}`));
  } catch (error) {
    state.folder = null;
    $("#tiles").innerHTML = "";
    $("#footageNote").textContent = error.message;
    $("#footageNote").className = "note warn";
  }
}

// The path box shows a shortened path that keeps the folder's own name, and the full path while it is edited.
function shortPath(path) {
  const home = state.home && path.startsWith(state.home) ? "~" + path.slice(state.home.length) : path;
  const parts = home.split("/");
  return parts.length > 4 ? [parts[0], "…", ...parts.slice(-3)].join("/") : home;
}

function showFolder(folder) {
  state.folder = folder;
  state.home = folder.home;
  $("#folderPath").value = shortPath(folder.path);
  const clips = folder.clips;
  const shown = clips.length > 8 ? clips.slice(0, 7) : clips;
  $("#tiles").innerHTML = shown.map((clip, i) => `
    <figure class="tile" style="animation-delay:${i * 45}ms" title="${clip.name} · ${clip.minutes} min">
      ${clip.thumb ? `<img src="${clip.thumb}" alt="">` : ""}
      ${clip.ready ? "" : '<span class="new">new</span>'}
      <figcaption class="name">${clip.name.replace(/[-_]/g, " ")}</figcaption>
    </figure>`).join("") + (clips.length > 8 ? `<div class="tile more">+${clips.length - 7}</div>` : "");

  const note = $("#footageNote");
  const minutes = clips.reduce((sum, c) => sum + c.minutes, 0);
  const fresh = clips.filter((c) => !c.ready).length;
  note.className = "note";
  if (!clips.length) {
    note.textContent = "No videos in this folder.";
    note.className = "note warn";
  } else if (folder.places < 2) {
    note.textContent = "Every cut moves to a new place, so add clips from at least one more place.";
    note.className = "note warn";
  } else {
    note.innerHTML = `<strong>${plural(clips.length, "clip")}</strong> · ${minutes.toFixed(minutes < 10 ? 1 : 0)} min · `
      + `${plural(folder.places, "place")}`
      + (fresh ? ` · ${fresh} new, studied once on the first film (about a minute each)` : " · ready");
  }
  setPoster(clips.map((c) => c.thumb).filter(Boolean));
}

function setPoster(thumbs) {
  const poster = $("#poster");
  if (!thumbs.length) { poster.innerHTML = ""; return; }
  // Two across for up to four clips, three across beyond, so pictures repeat only when there are one to three clips.
  const columns = thumbs.length <= 4 ? 2 : 3;
  const cells = Array.from({ length: columns * 2 }, (_, i) => thumbs[i % thumbs.length]);
  poster.style.setProperty("--cols", columns);
  poster.innerHTML = cells.map((src) => `<img src="${src}" alt="">`).join("");
  poster.querySelectorAll("img").forEach((img, i) => {
    img.onload = () => {
      setTimeout(() => img.classList.add("loaded"), i * 90);
      if (i === 0 && $("#screen").dataset.state !== "done") paintAmbient(img);
    };
  });
}

$("#browse").addEventListener("click", async () => {
  const { path } = await api("/api/browse", { method: "POST" });
  if (path) loadFolder(path);
});
$("#folderPath").addEventListener("keydown", (e) => { if (e.key === "Enter") e.target.blur(); });
$("#folderPath").addEventListener("focus", (e) => { if (state.folder) e.target.value = state.folder.path; e.target.select(); });
$("#folderPath").addEventListener("blur", (e) => {
  const typed = e.target.value.trim();
  if (state.folder && typed === state.folder.path) e.target.value = shortPath(typed);
  else if (typed) loadFolder(typed);
});

// Music

function showSong(song) {
  state.song = song;
  state.start = 0;
  state.length = Math.min(12, song.duration);
  $("#songTitle").textContent = song.title;
  $("#songSub").textContent = `${song.subtitle} · ${clock(song.duration)}`;
  $("#audio").src = `/api/song/${song.id}/audio`;
  stopPreview();
  drawWave();
}

async function uploadSong(file) {
  if (!file) return;
  $("#songTitle").textContent = file.name;
  $("#songSub").textContent = "Reading…";
  const form = new FormData();
  form.append("file", file);
  try {
    showSong(await api("/api/song", { method: "POST", body: form }));
  } catch (error) {
    toast(error.message);
    if (state.song) showSong(state.song);
  }
}

$("#songFile").addEventListener("change", (e) => uploadSong(e.target.files[0]));
const songCard = $("#song");
["dragenter", "dragover"].forEach((type) => songCard.addEventListener(type, (e) => {
  e.preventDefault();
  songCard.classList.add("dragover");
}));
["dragleave", "drop"].forEach((type) => songCard.addEventListener(type, () => songCard.classList.remove("dragover")));
songCard.addEventListener("drop", (e) => { e.preventDefault(); uploadSong(e.dataTransfer.files[0]); });

function drawWave() {
  const canvas = $("#waveCanvas");
  const song = state.song;
  if (!song) return;
  const ratio = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  canvas.width = w * ratio;
  canvas.height = h * ratio;
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);
  const step = 3, bars = Math.floor(w / step);
  const a = state.start / song.duration, b = (state.start + state.length) / song.duration;
  for (let i = 0; i < bars; i++) {
    const from = Math.floor((i / bars) * song.peaks.length), to = Math.max(from + 1, Math.floor(((i + 1) / bars) * song.peaks.length));
    const level = Math.max(...song.peaks.slice(from, to));
    const height = Math.max(1.5, level * (h - 6));
    const at = (i + 0.5) / bars;
    ctx.fillStyle = at >= a && at <= b ? "rgba(246, 236, 220, 0.92)" : "rgba(255, 255, 255, 0.16)";
    ctx.beginPath();
    ctx.roundRect(i * step, (h - height) / 2, 1.8, height, 1);
    ctx.fill();
  }
  const sel = $("#sel");
  sel.style.left = `${a * 100}%`;
  sel.style.width = `${(b - a) * 100}%`;
  $("#selRange").textContent = `${clock(state.start)} – ${clock(state.start + state.length)}`;
  $("#selLength").textContent = `${Math.round(state.length)} s`;
}

// Choosing the part of the song: drag on empty waveform to draw, drag the selection to move it, drag an edge to resize.
(() => {
  const wave = $("#wave");
  let drag = null;
  const timeAt = (e) => {
    const box = wave.getBoundingClientRect();
    return Math.min(Math.max((e.clientX - box.left) / box.width, 0), 1) * state.song.duration;
  };
  wave.addEventListener("pointerdown", (e) => {
    if (!state.song) return;
    wave.setPointerCapture(e.pointerId);
    const t = timeAt(e);
    const edge = e.target.dataset.edge;
    if (edge) drag = { mode: edge };
    else if (t >= state.start && t <= state.start + state.length) drag = { mode: "move", offset: t - state.start };
    else drag = { mode: "draw", anchor: t, moved: false };
  });
  wave.addEventListener("pointermove", (e) => {
    if (!drag) return;
    const t = timeAt(e), d = state.song.duration;
    if (drag.mode === "move") {
      state.start = Math.min(Math.max(t - drag.offset, 0), d - state.length);
    } else if (drag.mode === "l") {
      const end = state.start + state.length;
      state.start = Math.min(Math.max(t, 0), end - MIN_LENGTH);
      state.length = end - state.start;
    } else if (drag.mode === "r") {
      state.length = Math.min(Math.max(t - state.start, MIN_LENGTH), d - state.start);
    } else {
      drag.moved = true;
      const lo = Math.min(drag.anchor, t), hi = Math.max(drag.anchor, t);
      state.start = Math.max(0, Math.min(lo, d - MIN_LENGTH));
      state.length = Math.min(Math.max(hi - lo, MIN_LENGTH), d - state.start);
    }
    drawWave();
  });
  const end = () => {
    if (drag && drag.mode === "draw" && !drag.moved) {
      // A click moves the selection there, keeping its length.
      state.start = Math.min(Math.max(drag.anchor - state.length / 2, 0), state.song.duration - state.length);
      drawWave();
    }
    if (drag && !$("#audio").paused) startPreview();
    drag = null;
  };
  wave.addEventListener("pointerup", end);
  wave.addEventListener("pointercancel", end);
})();

$("#whole").addEventListener("click", () => {
  if (!state.song) return;
  state.start = 0;
  state.length = state.song.duration;
  drawWave();
});

// Listening to the selected part
const audio = $("#audio");
let previewFrame;
function startPreview() {
  audio.currentTime = state.start;
  audio.play();
  $("#play").classList.add("playing");
  $("#playhead").classList.add("on");
  cancelAnimationFrame(previewFrame);
  const follow = () => {
    if (audio.currentTime >= state.start + state.length) { stopPreview(); return; }
    $("#playhead").style.left = `${(audio.currentTime / state.song.duration) * 100}%`;
    previewFrame = requestAnimationFrame(follow);
  };
  follow();
}
function stopPreview() {
  audio.pause();
  cancelAnimationFrame(previewFrame);
  $("#play").classList.remove("playing");
  $("#playhead").classList.remove("on");
}
$("#play").addEventListener("click", () => (audio.paused ? startPreview() : stopPreview()));
audio.addEventListener("ended", stopPreview);

// Direction

document.querySelectorAll(".seg").forEach((group) => {
  group.addEventListener("click", (e) => {
    const button = e.target.closest("button");
    if (!button) return;
    group.querySelectorAll("button").forEach((b) => b.classList.toggle("on", b === button));
    state[group.dataset.name] = button.dataset.value;
    showHints();
  });
});

function showHints() {
  $("#transitionsHint").textContent = state.experimental !== "off"
    ? "Replaced by the experimental transition under Advanced." : HINTS.transitions[state.transitions];
  $("#zoomsHint").textContent = HINTS.zooms[state.zooms];
  $("#experimentalHint").textContent = HINTS.experimental[state.experimental];
}

function bindRange(id, key, describe) {
  const input = $(`#${id}`);
  const update = () => {
    state[key] = parseFloat(input.value);
    input.style.setProperty("--p", `${((input.value - input.min) / (input.max - input.min)) * 100}%`);
    describe(state[key]);
  };
  input.addEventListener("input", update);
  update();
}
bindRange("pace", "pace", (pace) => {
  const factor = 2 ** ((3 - pace) / 2);
  $("#paceValue").textContent = `${(SHOT_SECONDS[1] * factor).toFixed(1)}–${(SHOT_SECONDS[0] * factor).toFixed(1)} s a shot`;
});
bindRange("mood", "mood", (weight) => { $("#moodValue").textContent = weight.toFixed(1); });
showHints();

// The stage

function setScreen(mode) {
  $("#screen").dataset.state = mode;
  const bar = $("#barStatus");
  bar.className = `bar-status ${mode === "empty" ? "" : mode}`;
}

let lastStage = null;
function showProgress(job) {
  setScreen("running");
  $("#caption").classList.remove("on");
  const title = $("#stageTitle");
  if (job.title !== title.textContent) {
    title.classList.add("swap");
    setTimeout(() => { title.textContent = job.title; title.classList.remove("swap"); }, 250);
  }
  $("#stageDetail").textContent = job.detail || "";
  const order = ["footage", "music", "shots", "render"];
  const now = order.indexOf(job.stage);
  document.querySelectorAll("#steps li").forEach((li, i) => {
    li.className = i < now ? "done" : i === now ? "now" : "";
  });
  lastStage = job.stage;
  startTicker(job.elapsed || 0);
  const go = $("#go");
  go.classList.add("running");
  go.querySelector(".go-label").textContent = "Stop";
}

function startTicker(elapsed) {
  const base = Date.now() - elapsed * 1000;
  clearInterval(state.ticker);
  const tick = () => {
    const seconds = (Date.now() - base) / 1000;
    $("#elapsed").textContent = clock(seconds);
    $("#barStatus .bar-text").textContent = `${$("#stageTitle").textContent} · ${clock(seconds)}`;
  };
  tick();
  state.ticker = setInterval(tick, 500);
}

function finish(job) {
  clearInterval(state.ticker);
  clearInterval(state.polling);
  state.polling = null;
  const go = $("#go");
  go.classList.remove("running");
  go.querySelector(".go-label").textContent = "Generate";

  if (job.state === "done") {
    state.takes += 1;
    const video = $("#video");
    video.poster = job.poster || "";
    video.src = job.video;
    video.load();
    setScreen("done");
    const m = job.meta || {};
    $("#meta").innerHTML = `<span class="title">Take ${state.takes}</span>`
      + `<span><b>${m.seconds} s</b></span><span>${plural(m.changes, "change")}</span>`
      + `<span>${plural(m.zooms, "zoom")}</span><span>${plural(m.places, "place")}</span>`
      + `<span>${m.transitions}</span><span>made in ${clock(job.elapsed)}</span>`;
    $("#download").href = job.video;
    $("#download").download = `walk-${job.run}.mp4`;
    $("#caption").classList.add("on");
    $("#barStatus .bar-text").textContent = "Film ready";
    video.play().catch(() => {});
  } else if (job.state === "error") {
    setScreen("error");
    $("#errorTitle").textContent = job.title;
    $("#errorDetail").textContent = job.detail;
    $("#barStatus .bar-text").textContent = "Couldn't make this one";
  } else {
    setScreen($("#video").getAttribute("src") ? "done" : "empty");
    $("#barStatus .bar-text").textContent = "Stopped";
    if ($("#video").getAttribute("src")) $("#caption").classList.add("on");
  }
}

function poll() {
  clearInterval(state.polling);
  state.polling = setInterval(async () => {
    try {
      const job = await api("/api/job");
      if (job.state === "running") showProgress(job);
      else finish(job);
    } catch { /* the server may be busy; try again on the next tick */ }
  }, 700);
}

async function generate() {
  if ($("#go").classList.contains("running")) {
    await api("/api/stop", { method: "POST" });
    return;
  }
  if (!state.folder || !state.folder.clips.length) { toast("Choose a folder of footage first."); return; }
  if (!state.song) { toast("Choose a song first."); return; }
  stopPreview();
  $("#video").pause();
  const whole = state.start === 0 && state.length >= state.song.duration - 0.05;
  try {
    const job = await api("/api/generate", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        folder: state.folder.path, song: state.song.id,
        start: Math.round(state.start * 100) / 100, length: whole ? 0 : Math.round(state.length * 100) / 100,
        transitions: state.transitions, experimental: state.experimental,
        pace: state.pace, zooms: state.zooms, mood_weight: state.mood,
      }),
    });
    $("#stageTitle").textContent = job.title;
    showProgress(job);
    poll();
  } catch (error) {
    toast(error.message);
  }
}
$("#go").addEventListener("click", generate);
document.addEventListener("keydown", (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key === "Enter") { e.preventDefault(); generate(); }
});

// Ambient light: the stage glows with the colors of whatever is on screen.

const ambient = $("#ambient");
const glow = ambient.getContext("2d");
ambient.width = 48;
ambient.height = 27;
function paintAmbient(source) {
  try {
    glow.drawImage(source, 0, 0, ambient.width, ambient.height);
    ambient.classList.add("on");
  } catch { /* the frame is not ready yet */ }
}
(() => {
  const video = $("#video");
  let last = 0;
  const loop = (time) => {
    if (!video.paused && !video.ended && time - last > 120) {
      paintAmbient(video);
      last = time;
    }
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
  video.addEventListener("loadeddata", () => paintAmbient(video));
})();

// Start

window.addEventListener("resize", drawWave);
(async () => {
  try {
    const [folder, song] = await Promise.all([api("/api/folder/default"), api("/api/song/default")]);
    if (folder.path) showFolder(folder);
    showSong(song);
  } catch (error) {
    toast(error.message);
  }
  const job = await api("/api/job").catch(() => ({}));
  if (job.state === "running") { showProgress(job); poll(); }
  else if (job.state === "done") finish(job);
})();
