"""End-to-end audio loading, stem separation, auto-mixing, and export pipeline."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import soundfile as sf

from .dsp import analyze_audio, analyze_stems, auto_mix_stems, match_loudness_for_ab
from .models import MixConfig, MixReport, resolve_config
from .reference import STUDIO_PROFILES, compute_ltas_db
from .restorer import restore_stems_neural, run_apollo_restore
from .separator import STEM_NAMES, detect_hardware, separate_stems

ProgressCallback = Callable[[str, int], None]


def load_audio_file(path: Path) -> Tuple[np.ndarray, int]:
    """Load FLAC, WAV, OGG, AIFF via soundfile (with ffmpeg fallback for MP3/M4A)."""
    try:
        data, sr = sf.read(str(path), always_2d=True, dtype="float32")
    except Exception:
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            raise RuntimeError(
                f"Cannot read {path.name} with soundfile and `ffmpeg` is not installed. "
                "Please upload FLAC/WAV or install ffmpeg."
            )
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_wav = Path(tmp.name)
        try:
            subprocess.run(
                [ffmpeg_bin, "-y", "-i", str(path), "-ac", "2", "-ar", "44100", str(tmp_wav)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            data, sr = sf.read(str(tmp_wav), always_2d=True, dtype="float32")
        finally:
            tmp_wav.unlink(missing_ok=True)

    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]
    return data.astype(np.float32), int(sr)


def save_flac(path: Path, audio: np.ndarray, sr: int) -> None:
    """Save 24-bit lossless FLAC."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(audio, -1.0, 1.0), sr, format="FLAC", subtype="PCM_24")


def save_wav(path: Path, audio: np.ndarray, sr: int) -> None:
    """Save 16-bit WAV for fast browser Web Audio playback."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(audio, -1.0, 1.0), sr, format="WAV", subtype="PCM_16")


def process_audio_file(
    input_path: Path,
    output_dir: Path,
    config: MixConfig,
    progress_cb: Optional[ProgressCallback] = None,
    cached_raw_stems: Optional[Dict[str, np.ndarray]] = None,
    cached_separator_name: Optional[str] = None,
    reference_path: Optional[Path] = None,
) -> Tuple[MixReport, Dict[str, np.ndarray], str]:
    """Run full pipeline: Load -> 6-Stem Separate -> GPU Neural Restore -> Auto-Mix + Reference Match -> Export."""
    cfg = resolve_config(config)
    output_dir.mkdir(parents=True, exist_ok=True)
    stems_dir = output_dir / "stems"
    stems_dir.mkdir(parents=True, exist_ok=True)

    def _emit(stage: str, pct: int) -> None:
        if progress_cb:
            progress_cb(stage, pct)

    _emit("loading", 10)
    original, sr = load_audio_file(input_path)
    duration_sec = round(len(original) / sr, 2)

    before_metrics = analyze_audio(original, sr)

    if cached_raw_stems is not None:
        raw_stems = cached_raw_stems
        sep_used = cached_separator_name or "cached"
        _emit("separating", 50)
    else:
        _emit("separating", 22)
        raw_stems, sep_used = separate_stems(original, sr, backend=cfg.separator_backend)
        _emit("separating", 55)

    stems_before = analyze_stems(raw_stems, sr)

    # Resolve reference tonal curve (custom uploaded reference song OR built-in studio profile)
    ref_curve = None
    ref_label = None
    if reference_path is not None and reference_path.exists():
        ref_audio, ref_sr = load_audio_file(reference_path)
        ref_curve = compute_ltas_db(ref_audio, ref_sr)
        ref_label = reference_path.name
    elif cfg.reference_profile in STUDIO_PROFILES:
        prof = STUDIO_PROFILES[cfg.reference_profile]
        ref_curve = prof["curve_db"]  # type: ignore[assignment]
        ref_label = str(prof["label"])

    # Optional Stage 1.5: GPU Neural De-Reverb / Un-Blur on separated stems
    neural_actions = []
    working_stems = raw_stems
    if cfg.neural_restore and cached_raw_stems is None:
        _emit("neural_restore", 64)
        working_stems, neural_actions = restore_stems_neural(
            raw_stems, sr, de_blur=cfg.de_blur, enabled=cfg.neural_restore
        )

    _emit("mixing", 75)
    fixed_master, processed_stems, dsp_actions = auto_mix_stems(
        working_stems,
        sr,
        cfg,
        reference_curve_db=ref_curve,
        reference_label=ref_label,
    )

    # Optional Stage 2.5: Apollo GAN neural super-resolution on final master (if installed)
    apollo_actions = []
    if cfg.neural_restore:
        restored_master, apollo_label = run_apollo_restore(fixed_master, sr)
        if apollo_label:
            fixed_master = restored_master
            apollo_actions.append(apollo_label)

    actions = neural_actions + dsp_actions + apollo_actions

    _emit("mastering", 85)
    after_metrics = analyze_audio(fixed_master, sr)
    stems_after = analyze_stems(processed_stems, sr)

    # Save lossless 24-bit FLAC master + browser-ready WAVs
    save_flac(output_dir / "fixed_master.flac", fixed_master, sr)
    save_wav(output_dir / "fixed_master.wav", fixed_master, sr)

    # Save loudness-matched original so A/B listening is completely honest
    orig_matched = match_loudness_for_ab(original, after_metrics.lufs, sr)
    save_wav(output_dir / "original_matched.wav", orig_matched, sr)
    save_wav(output_dir / "original_raw.wav", original, sr)

    # Save processed 4 stems for real-time Web Audio API mixer sliders
    for name in STEM_NAMES:
        save_wav(stems_dir / f"{name}.wav", processed_stems[name], sr)

    report = MixReport(
        sample_rate=sr,
        duration_sec=duration_sec,
        separator_used=sep_used,
        hardware_device=detect_hardware(),
        before=before_metrics,
        after=after_metrics,
        stems_before=stems_before,
        stems_after=stems_after,
        applied_actions=actions,
    )

    (output_dir / "report.json").write_text(
        json.dumps(report.model_dump(), indent=2), encoding="utf-8"
    )
    _emit("done", 100)

    return report, raw_stems, sep_used
