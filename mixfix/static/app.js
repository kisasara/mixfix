/* MixFix Local Studio — Synchronized Web Audio A/B, Blind Test, Playback Volume & 6-Stem Live Mixer */

const STEMS = ["vocals", "drums", "bass", "guitar", "piano", "other"];

let currentJobId = null;
let currentPreset = "balanced";
let systemPresets = {};
let systemPresetMeta = {};
let pendingRefFile = null;
let pollTimer = null;

// Web Audio Engine
let audioCtx = null;
let masterGain = null;
let playbackVolume = 0.8;
let buffers = { original: null, fixed: null, vocals: null, drums: null, bass: null, guitar: null, piano: null, other: null };
let sources = {};
let gains = {};
let playMode = "fixed"; // "original" | "fixed" | "stems"
let isPlaying = false;
let startTime = 0;
let pauseOffset = 0;
let duration = 0;
let rafId = null;

// Blind A/B Test state
let blindActive = false;
let blindSwapped = false; // if true, button A plays fixed and button B plays original

const stemVolumes = { vocals: 1.0, drums: 1.0, bass: 1.0, guitar: 1.0, piano: 1.0, other: 1.0 };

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
    $("sepBadge").textContent = `AI GPU: 6-Stem BS-RoFormer + De-Reverb${apolloText}`;
    $("sepBadge").classList.add("ok");
    if ($("fallbackWarn")) $("fallbackWarn").classList.add("hidden");
    if (!data.apollo_installed && $("installApolloBtn")) {
      $("installApolloBtn").classList.remove("hidden");
    }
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
    reference_profile: pendingRefFile ? "custom_file" : $("refProfile").value,
    reference_strength: Number($("refStrength").value) / 100,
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
  $("valRefStrength").textContent = `${$("refStrength").value}%`;
  $("valPlayVol").textContent = `${$("playbackVol").value}%`;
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
  exitBlindMode();
  $("trackName").textContent = file.name;
  $("stageLabel").textContent = "Uploading to local engine...";
  $("progressFill").style.width = "5%";

  const cfg = getConfigFromUI();
  const fd = new FormData();
  fd.append("file", file);
  if (pendingRefFile) fd.append("reference_file", pendingRefFile);
  Object.entries(cfg).forEach(([k, v]) => fd.append(k, String(v)));

  const res = await fetch("/api/jobs", { method: "POST", body: fd });
  const job = await res.json();
  currentJobId = job.job_id;
  startPolling(job.job_id);
}

async function runDemo() {
  stopPlayback();
  exitBlindMode();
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
  exitBlindMode();
  $("stageLabel").textContent = "Re-running DSP & Reference Match (~2s)...";
  $("progressFill").style.width = "60%";

  if (pendingRefFile) {
    const fd = new FormData();
    fd.append("reference_file", pendingRefFile);
    await fetch(`/api/jobs/${currentJobId}/reference`, { method: "POST", body: fd });
  }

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
      $("blindBtn").disabled = false;
      renderMetrics(job.report);
      setupDownloads();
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

function hasCustomStemMix() {
  return STEMS.some((s) => Math.abs(stemVolumes[s] - 1.0) > 0.01);
}

function setupDownloads() {
  $("dlFlac").disabled = false;
  $("dlWav").disabled = false;
  updateExportButtonLabels();
  if ($("exportStatus")) $("exportStatus").classList.add("hidden");
}

function updateExportButtonLabels() {
  if (!currentJobId) return;
  if (hasCustomStemMix()) {
    $("dlFlac").textContent = "⬇ Save Custom 6-Stem FLAC";
    $("dlWav").textContent = "⬇ Save Custom 6-Stem WAV";
  } else {
    $("dlFlac").textContent = "⬇ Save 24-bit FLAC to Downloads";
    $("dlWav").textContent = "⬇ Save WAV to Downloads";
  }
}

async function exportTrack(fmt) {
  if (!currentJobId) return;
  const btn = fmt === "flac" ? $("dlFlac") : $("dlWav");
  const origText = btn.textContent;
  btn.disabled = true;
  btn.textContent = "Saving...";
  try {
    const body = hasCustomStemMix()
      ? { stem_gains: { ...stemVolumes }, open_folder: true }
      : { open_folder: true };
    const res = await fetch(`/api/jobs/${currentJobId}/export/${fmt}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!res.ok) throw new Error("Export failed");
    const data = await res.json();
    if ($("exportStatus")) {
      const tag = data.custom_stem_mix ? " (with your custom 6-stem mix!)" : "";
      $("exportStatus").textContent = `✓ Saved to: ${data.saved_path}${tag}`;
      $("exportStatus").classList.remove("hidden");
    }
    btn.textContent = `✓ Saved ${fmt.toUpperCase()}!`;
    setTimeout(() => {
      updateExportButtonLabels();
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
  if (!audioCtx) {
    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    masterGain = audioCtx.createGain();
    masterGain.gain.value = playbackVolume;
    masterGain.connect(audioCtx.destination);
  }
  $("playBtn").disabled = true;
  $("playBtn").textContent = "Loading audio...";

  const [orig, fixed, ...stemBufs] = await Promise.all([
    fetchDecode(audio.original_matched),
    fetchDecode(audio.fixed_wav),
    ...STEMS.map((s) => fetchDecode(audio.stems[s])),
  ]);

  buffers = { original: orig, fixed };
  STEMS.forEach((s, idx) => {
    buffers[s] = stemBufs[idx];
  });

  duration = fixed.duration;
  pauseOffset = 0;
  $("playBtn").disabled = false;
  $("playBtn").textContent = "▶ Play";
  updateTimecode(0);
  drawWaveform(0);
}

function getEffectiveChannel() {
  if (!blindActive || playMode === "stems") return playMode;
  if (blindSwapped) {
    return playMode === "original" ? "fixed" : "original";
  }
  return playMode;
}

function applyModeGains() {
  if (!audioCtx || !gains.original) return;
  const now = audioCtx.currentTime;
  const smooth = 0.025;
  const eff = getEffectiveChannel();
  gains.original.gain.setTargetAtTime(eff === "original" ? 1 : 0, now, smooth);
  gains.fixed.gain.setTargetAtTime(eff === "fixed" ? 1 : 0, now, smooth);
  for (const s of STEMS) {
    gains[s].gain.setTargetAtTime(eff === "stems" ? stemVolumes[s] : 0, now, smooth);
  }
}

function startPlayback(offsetSec = pauseOffset) {
  if (!buffers.fixed) return;
  if (audioCtx.state === "suspended") audioCtx.resume();
  stopSourcesOnly();

  const keys = ["original", "fixed", ...STEMS];
  sources = {};
  gains = {};

  for (const k of keys) {
    const src = audioCtx.createBufferSource();
    src.buffer = buffers[k];
    const g = audioCtx.createGain();
    src.connect(g);
    g.connect(masterGain);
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

function startBlindMode() {
  blindActive = true;
  blindSwapped = Math.random() < 0.5;
  $("btnModeOrig").textContent = "Mix X";
  $("btnModeFixed").textContent = "Mix Y";
  $("blindBtn").textContent = "🎲 Shuffled!";
  $("revealBtn").classList.remove("hidden");
  $("playerHint").innerHTML =
    "<strong>Blind Test Active:</strong> Switch between <strong>Mix X</strong> and <strong>Mix Y</strong>, decide which sounds better, then click <strong>Reveal</strong>!";
  if (playMode === "stems") playMode = "original";
  applyModeGains();
}

function exitBlindMode(revealText = null) {
  blindActive = false;
  blindSwapped = false;
  $("btnModeOrig").textContent = "A · Original";
  $("btnModeFixed").textContent = "B · Fixed Master";
  $("blindBtn").textContent = "🎲 Blind A/B";
  $("revealBtn").classList.add("hidden");
  $("playerHint").innerHTML =
    revealText ||
    "Switch between <strong>A</strong> and <strong>B</strong> while playing — loudness is matched for an honest comparison.";
  applyModeGains();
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

  const eff = getEffectiveChannel();
  const buf = eff === "original" ? buffers.original : buffers.fixed;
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
    const activeColor = blindActive ? "#6366f1" : eff === "original" ? "#f59e0b" : "#10b981";
    ctx.fillStyle = played ? activeColor : "#334155";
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

$("refBrowseBtn").addEventListener("click", () => $("refFileInput").click());
$("refFileInput").addEventListener("change", (e) => {
  if (e.target.files[0]) {
    pendingRefFile = e.target.files[0];
    $("refFileName").textContent = `🎯 ${pendingRefFile.name}`;
  }
});
$("refProfile").addEventListener("change", () => {
  pendingRefFile = null;
  $("refFileName").textContent = "No custom reference";
});

$("demoBtn").addEventListener("click", (e) => {
  e.stopPropagation();
  runDemo();
});
$("remixBtn").addEventListener("click", remixCached);

$("installApolloBtn").addEventListener("click", async () => {
  const btn = $("installApolloBtn");
  btn.disabled = true;
  btn.textContent = "Installing Apollo AI...";
  try {
    const res = await fetch("/api/setup/apollo", { method: "POST" });
    const data = await res.json();
    if (data.ok) {
      btn.classList.add("hidden");
      initSystem();
    } else {
      btn.textContent = "Apollo install failed";
      btn.disabled = false;
    }
  } catch {
    btn.textContent = "Apollo install failed";
    btn.disabled = false;
  }
});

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

$("refStrength").addEventListener("input", updateSliderLabels);

$("playbackVol").addEventListener("input", () => {
  playbackVolume = Number($("playbackVol").value) / 100;
  $("valPlayVol").textContent = `${$("playbackVol").value}%`;
  $("volIcon").textContent = playbackVolume === 0 ? "🔇" : playbackVolume < 0.5 ? "🔉" : "🔊";
  if (masterGain && audioCtx) {
    masterGain.gain.setTargetAtTime(playbackVolume, audioCtx.currentTime, 0.015);
  }
});

document.querySelectorAll(".mode-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    playMode = btn.dataset.mode;
    document.querySelectorAll(".mode-btn").forEach((b) => b.classList.toggle("active", b === btn));
    applyModeGains();
    drawWaveform(isPlaying ? (audioCtx.currentTime - startTime) / Math.max(duration, 0.001) : pauseOffset / Math.max(duration, 0.001));
  });
});

$("blindBtn").addEventListener("click", () => {
  if (blindActive) startBlindMode();
  else startBlindMode();
});

$("revealBtn").addEventListener("click", () => {
  const xWas = blindSwapped ? "Fixed Master" : "Original";
  const yWas = blindSwapped ? "Original" : "Fixed Master";
  exitBlindMode(
    `<strong>Revealed:</strong> <strong>Mix X</strong> was <em>${xWas}</em> · <strong>Mix Y</strong> was <em>${yWas}</em>.`
  );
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
    updateExportButtonLabels();
    applyModeGains();
  });
});

$("resetStemsBtn").addEventListener("click", () => {
  document.querySelectorAll(".stem-fader").forEach((el) => {
    el.value = 100;
    stemVolumes[el.dataset.stem] = 1.0;
    el.parentElement.querySelector(".stem-val").textContent = "100%";
  });
  updateExportButtonLabels();
  applyModeGains();
});

$("dlFlac").addEventListener("click", () => exportTrack("flac"));
$("dlWav").addEventListener("click", () => exportTrack("wav"));

updateSliderLabels();
initSystem();
