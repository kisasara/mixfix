/* MixFix Local Studio — Synchronized Web Audio A/B & 4-Stem Live Mixer */

let currentJobId = null;
let currentPreset = "balanced";
let systemPresets = {};
let systemPresetMeta = {};
let pollTimer = null;

// Web Audio Engine (zero-gap A/B + real-time 4-stem mixer)
let audioCtx = null;
let buffers = { original: null, fixed: null, vocals: null, drums: null, bass: null, other: null };
let sources = {};
let gains = {};
let playMode = "fixed"; // "original" | "fixed" | "stems"
let isPlaying = false;
let startTime = 0;
let pauseOffset = 0;
let duration = 0;
let rafId = null;

const stemVolumes = { vocals: 1.0, drums: 1.0, bass: 1.0, other: 1.0 };

const $ = (id) => document.getElementById(id);

async function initSystem() {
  const res = await fetch("/api/system");
  const data = await res.json();
  systemPresets = data.presets || {};
  systemPresetMeta = data.preset_meta || {};

  $("hwBadge").textContent = `Compute: ${data.hardware}`;
  $("hwBadge").classList.add("ok");

  if (data.ai_separator_installed) {
    const apolloText = data.apollo_installed ? " + Apollo GAN" : "";
    $("sepBadge").textContent = `AI GPU: 2-Pass BS-RoFormer + De-Reverb${apolloText}`;
    $("sepBadge").classList.add("ok");
    if ($("fallbackWarn")) $("fallbackWarn").classList.add("hidden");
  } else {
    $("sepBadge").textContent = "Basic CPU Mode (AI Separator not installed)";
    if ($("fallbackWarn")) $("fallbackWarn").classList.remove("hidden");
  }
}

function getConfigFromUI() {
  return {
    preset: currentPreset,
    vocal_clarity: Number($("vocalClarity").value) / 100,
    drum_punch: Number($("drumPunch").value) / 100,
    mud_cleanup: Number($("mudCleanup").value) / 100,
    de_harsh: Number($("deHarsh").value) / 100,
    de_blur: Number($("deBlur").value) / 100,
    stereo_width: Number($("stereoWidth").value) / 100,
    target_lufs: Number($("targetLufs").value),
    neural_restore: $("neuralRestore") ? $("neuralRestore").checked : true,
    separator_backend: "auto",
  };
}

function updateSliderLabels() {
  $("valVocal").textContent = `${$("vocalClarity").value}%`;
  $("valDrum").textContent = `${$("drumPunch").value}%`;
  $("valMud").textContent = `${$("mudCleanup").value}%`;
  $("valHarsh").textContent = `${$("deHarsh").value}%`;
  $("valBlur").textContent = `${$("deBlur").value}%`;
  $("valWidth").textContent = `${$("stereoWidth").value}%`;
  $("valLufs").textContent = `${Number($("targetLufs").value).toFixed(1)} LUFS`;
}

function selectPreset(name) {
  currentPreset = name;
  document.querySelectorAll(".pill").forEach((b) => {
    b.classList.toggle("active", b.dataset.preset === name);
  });
  const meta = systemPresetMeta[name];
  if (meta && $("presetDesc")) {
    $("presetDesc").textContent = meta.desc;
  }
  const p = systemPresets[name];
  if (p) {
    $("vocalClarity").value = Math.round(p.vocal_clarity * 100);
    $("drumPunch").value = Math.round(p.drum_punch * 100);
    $("mudCleanup").value = Math.round(p.mud_cleanup * 100);
    $("deHarsh").value = Math.round((p.de_harsh ?? 0.25) * 100);
    $("deBlur").value = Math.round((p.de_blur ?? 0.15) * 100);
    $("stereoWidth").value = Math.round(p.stereo_width * 100);
    $("targetLufs").value = p.target_lufs;
    updateSliderLabels();
  }
}

async function uploadFile(file) {
  stopPlayback();
  $("trackName").textContent = file.name;
  $("stageLabel").textContent = "Uploading to local engine...";
  $("progressFill").style.width = "5%";

  const cfg = getConfigFromUI();
  const fd = new FormData();
  fd.append("file", file);
  Object.entries(cfg).forEach(([k, v]) => fd.append(k, String(v)));

  const res = await fetch("/api/jobs", { method: "POST", body: fd });
  const job = await res.json();
  currentJobId = job.job_id;
  startPolling(job.job_id);
}

async function runDemo() {
  stopPlayback();
  $("trackName").textContent = "synthetic_bad_mix.flac";
  $("stageLabel").textContent = "Generating synthetic bad mix...";
  $("progressFill").style.width = "8%";

  const res = await fetch("/api/demo", { method: "POST" });
  const job = await res.json();
  currentJobId = job.job_id;
  startPolling(job.job_id);
}

async function remixCached() {
  if (!currentJobId) return;
  stopPlayback();
  $("stageLabel").textContent = "Re-running DSP with new settings...";
  $("progressFill").style.width = "60%";

  const res = await fetch(`/api/jobs/${currentJobId}/remix`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(getConfigFromUI()),
  });
  const job = await res.json();
  startPolling(job.job_id);
}

function startPolling(jobId) {
  if (pollTimer) clearInterval(pollTimer);
  pollTimer = setInterval(async () => {
    const res = await fetch(`/api/jobs/${jobId}`);
    const job = await res.json();
    $("progressFill").style.width = `${job.progress}%`;

    if (job.status === "error") {
      clearInterval(pollTimer);
      $("stageLabel").textContent = `Error: ${job.error}`;
      return;
    }

    if (job.status === "done") {
      clearInterval(pollTimer);
      $("stageLabel").textContent = `Ready · ${job.report.separator_used} · ${job.report.duration_sec}s`;
      $("remixBtn").disabled = false;
      renderMetrics(job.report);
      setupDownloads(job.audio, job.filename);
      await loadAudioBuffers(job.audio);
    } else {
      $("stageLabel").textContent = `Processing: ${job.stage} (${job.progress}%)`;
    }
  }, 400);
}

function renderMetrics(r) {
  $("mLufs").textContent = `${r.before.lufs} → ${r.after.lufs}`;
  $("mMud").textContent = `${r.before.mud_ratio_db} → ${r.after.mud_ratio_db} dB`;
  $("mWidth").textContent = `${r.before.stereo_width} → ${r.after.stereo_width}`;
  const vbBefore = r.stems_before.vocal_to_backing_db;
  const vbAfter = r.stems_after.vocal_to_backing_db;
  $("mVocal").textContent =
    vbBefore != null && vbAfter != null ? `${vbBefore} → ${vbAfter} dB` : "N/A";
  $("mPeak").textContent = `${r.after.true_peak_db} dBTP`;

  const ul = $("actionsLog");
  ul.innerHTML = "";
  (r.applied_actions || []).forEach((a) => {
    const li = document.createElement("li");
    li.textContent = a;
    ul.appendChild(li);
  });
}

function setupDownloads() {
  $("dlFlac").disabled = false;
  $("dlWav").disabled = false;
  if ($("exportStatus")) $("exportStatus").classList.add("hidden");
}

async function exportTrack(fmt) {
  if (!currentJobId) return;
  const btn = fmt === "flac" ? $("dlFlac") : $("dlWav");
  const origText = btn.textContent;
  btn.disabled = true;
  btn.textContent = "Saving...";
  try {
    const res = await fetch(`/api/jobs/${currentJobId}/export/${fmt}`, { method: "POST" });
    if (!res.ok) throw new Error("Export failed");
    const data = await res.json();
    if ($("exportStatus")) {
      $("exportStatus").textContent = `✓ Saved to: ${data.saved_path}`;
      $("exportStatus").classList.remove("hidden");
    }
    btn.textContent = `✓ Saved ${fmt.toUpperCase()}!`;
    setTimeout(() => {
      btn.textContent = origText;
      btn.disabled = false;
    }, 2200);
  } catch (err) {
    btn.textContent = "Export Error";
    setTimeout(() => {
      btn.textContent = origText;
      btn.disabled = false;
    }, 2000);
  }
}

async function fetchDecode(url) {
  const res = await fetch(`${url}?t=${Date.now()}`);
  const arr = await res.arrayBuffer();
  return audioCtx.decodeAudioData(arr);
}

async function loadAudioBuffers(audio) {
  if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  $("playBtn").disabled = true;
  $("playBtn").textContent = "Loading audio...";

  const [orig, fixed, vocals, drums, bass, other] = await Promise.all([
    fetchDecode(audio.original_matched),
    fetchDecode(audio.fixed_wav),
    fetchDecode(audio.stems.vocals),
    fetchDecode(audio.stems.drums),
    fetchDecode(audio.stems.bass),
    fetchDecode(audio.stems.other),
  ]);

  buffers = { original: orig, fixed, vocals, drums, bass, other };
  duration = fixed.duration;
  pauseOffset = 0;
  $("playBtn").disabled = false;
  $("playBtn").textContent = "▶ Play";
  updateTimecode(0);
  drawWaveform(0);
}

function applyModeGains() {
  if (!audioCtx || !gains.original) return;
  const now = audioCtx.currentTime;
  const smooth = 0.025;
  gains.original.gain.setTargetAtTime(playMode === "original" ? 1 : 0, now, smooth);
  gains.fixed.gain.setTargetAtTime(playMode === "fixed" ? 1 : 0, now, smooth);
  for (const s of ["vocals", "drums", "bass", "other"]) {
    gains[s].gain.setTargetAtTime(playMode === "stems" ? stemVolumes[s] : 0, now, smooth);
  }
}

function startPlayback(offsetSec = pauseOffset) {
  if (!buffers.fixed) return;
  if (audioCtx.state === "suspended") audioCtx.resume();
  stopSourcesOnly();

  const keys = ["original", "fixed", "vocals", "drums", "bass", "other"];
  sources = {};
  gains = {};

  for (const k of keys) {
    const src = audioCtx.createBufferSource();
    src.buffer = buffers[k];
    const g = audioCtx.createGain();
    src.connect(g);
    g.connect(audioCtx.destination);
    sources[k] = src;
    gains[k] = g;
  }

  applyModeGains();
  startTime = audioCtx.currentTime - offsetSec;
  for (const k of keys) {
    sources[k].start(0, offsetSec);
  }

  sources.fixed.onended = () => {
    if (isPlaying && audioCtx.currentTime - startTime >= duration - 0.05) {
      stopPlayback();
    }
  };

  isPlaying = true;
  $("playBtn").textContent = "⏸ Pause";
  tickWaveform();
}

function stopSourcesOnly() {
  Object.values(sources).forEach((s) => {
    try { s.stop(); } catch {}
  });
  sources = {};
  if (rafId) cancelAnimationFrame(rafId);
}

function pausePlayback() {
  if (!isPlaying) return;
  pauseOffset = Math.min(duration, audioCtx.currentTime - startTime);
  stopSourcesOnly();
  isPlaying = false;
  $("playBtn").textContent = "▶ Play";
}

function stopPlayback() {
  stopSourcesOnly();
  isPlaying = false;
  pauseOffset = 0;
  $("playBtn").textContent = "▶ Play";
  if (duration > 0) {
    updateTimecode(0);
    drawWaveform(0);
  }
}

function fmtTime(sec) {
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${String(s).padStart(2, "0")}`;
}

function updateTimecode(pos) {
  $("timecode").textContent = `${fmtTime(pos)} / ${fmtTime(duration)}`;
}

function tickWaveform() {
  if (!isPlaying) return;
  const pos = Math.min(duration, audioCtx.currentTime - startTime);
  updateTimecode(pos);
  drawWaveform(pos / Math.max(duration, 0.001));
  rafId = requestAnimationFrame(tickWaveform);
}

function drawWaveform(progressRatio) {
  const canvas = $("waveCanvas");
  const ctx = canvas.getContext("2d");
  const w = (canvas.width = canvas.clientWidth * window.devicePixelRatio);
  const h = (canvas.height = canvas.clientHeight * window.devicePixelRatio);
  ctx.clearRect(0, 0, w, h);

  const buf = playMode === "original" ? buffers.original : buffers.fixed;
  if (!buf) return;

  const data = buf.getChannelData(0);
  const bars = 140;
  const step = Math.max(1, Math.floor(data.length / bars));
  const barW = w / bars;
  const mid = h / 2;

  for (let i = 0; i < bars; i++) {
    let maxVal = 0;
    const start = i * step;
    for (let j = 0; j < step; j += 8) {
      const v = Math.abs(data[start + j] || 0);
      if (v > maxVal) maxVal = v;
    }
    const barH = Math.max(3, maxVal * h * 0.88);
    const played = i / bars <= progressRatio;
    ctx.fillStyle = played
      ? playMode === "original" ? "#f59e0b" : "#10b981"
      : "#334155";
    ctx.fillRect(i * barW + 1, mid - barH / 2, Math.max(2, barW - 2), barH);
  }
}

// Event Wiring
$("browseBtn").addEventListener("click", (e) => {
  e.stopPropagation();
  $("fileInput").click();
});
$("dropzone").addEventListener("click", () => $("fileInput").click());
$("fileInput").addEventListener("change", (e) => {
  if (e.target.files[0]) uploadFile(e.target.files[0]);
});
$("dropzone").addEventListener("dragover", (e) => {
  e.preventDefault();
  $("dropzone").classList.add("dragover");
});
$("dropzone").addEventListener("dragleave", () => $("dropzone").classList.remove("dragover"));
$("dropzone").addEventListener("drop", (e) => {
  e.preventDefault();
  $("dropzone").classList.remove("dragover");
  if (e.dataTransfer.files[0]) uploadFile(e.dataTransfer.files[0]);
});

$("demoBtn").addEventListener("click", (e) => {
  e.stopPropagation();
  runDemo();
});
$("remixBtn").addEventListener("click", remixCached);

document.querySelectorAll(".pill").forEach((btn) => {
  btn.addEventListener("click", () => selectPreset(btn.dataset.preset));
});

["vocalClarity", "drumPunch", "mudCleanup", "deHarsh", "deBlur", "stereoWidth", "targetLufs"].forEach((id) => {
  $(id).addEventListener("input", () => {
    currentPreset = "custom";
    document.querySelectorAll(".pill").forEach((b) => b.classList.remove("active"));
    if ($("presetDesc")) $("presetDesc").textContent = "Custom manual settings";
    updateSliderLabels();
  });
});

document.querySelectorAll(".mode-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    playMode = btn.dataset.mode;
    document.querySelectorAll(".mode-btn").forEach((b) => b.classList.toggle("active", b === btn));
    applyModeGains();
    drawWaveform(isPlaying ? (audioCtx.currentTime - startTime) / Math.max(duration, 0.001) : pauseOffset / Math.max(duration, 0.001));
  });
});

$("playBtn").addEventListener("click", () => {
  if (isPlaying) pausePlayback();
  else startPlayback(pauseOffset);
});

$("waveCanvas").addEventListener("click", (e) => {
  if (!duration) return;
  const rect = e.target.getBoundingClientRect();
  const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
  pauseOffset = ratio * duration;
  updateTimecode(pauseOffset);
  drawWaveform(ratio);
  if (isPlaying) startPlayback(pauseOffset);
});

document.querySelectorAll(".stem-fader").forEach((el) => {
  el.addEventListener("input", () => {
    const stem = el.dataset.stem;
    stemVolumes[stem] = Number(el.value) / 100;
    el.parentElement.querySelector(".stem-val").textContent = `${el.value}%`;
    if (playMode !== "stems") {
      playMode = "stems";
      document.querySelectorAll(".mode-btn").forEach((b) => b.classList.toggle("active", b.dataset.mode === "stems"));
    }
    applyModeGains();
  });
});

$("resetStemsBtn").addEventListener("click", () => {
  document.querySelectorAll(".stem-fader").forEach((el) => {
    el.value = 100;
    stemVolumes[el.dataset.stem] = 1.0;
    el.parentElement.querySelector(".stem-val").textContent = "100%";
  });
  applyModeGains();
});

$("dlFlac").addEventListener("click", () => exportTrack("flac"));
$("dlWav").addEventListener("click", () => exportTrack("wav"));

updateSliderLabels();
initSystem();
