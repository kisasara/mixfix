"""Stem separation backends (BS-RoFormer via audio-separator + fast local DSP fallback)."""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import soundfile as sf
from scipy import ndimage, signal

logger = logging.getLogger(__name__)

STEM_NAMES = ("vocals", "drums", "bass", "guitar", "piano", "other")


def detect_hardware() -> str:
    """Detect best available local compute device."""
    try:
        import torch

        if torch.cuda.is_available():
            return f"CUDA ({torch.cuda.get_device_name(0)})"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "Apple Silicon (MPS)"
    except ImportError:
        pass

    try:
        import onnxruntime as ort

        providers = ort.get_available_providers()
        if "CUDAExecutionProvider" in providers:
            return "ONNX CUDA"
        if "DmlExecutionProvider" in providers:
            return "ONNX DirectML (AMD/Intel/NVIDIA)"
        if "CoreMLExecutionProvider" in providers:
            return "ONNX CoreML (Apple)"
    except ImportError:
        pass

    return "CPU"


def has_audio_separator() -> bool:
    """Check if the optional `audio-separator` (BS-RoFormer/Demucs) package is installed."""
    try:
        import audio_separator  # noqa: F401

        return True
    except ImportError:
        return False


def _ensure_stereo(audio: np.ndarray) -> np.ndarray:
    """Ensure shape is (samples, 2) float32."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=-1)
    elif arr.shape[1] == 1:
        arr = np.repeat(arr, 2, axis=1)
    elif arr.shape[1] > 2:
        arr = arr[:, :2]
    return arr


def _read_aligned_stereo(path: Path, n_samples: int) -> np.ndarray:
    data, _ = sf.read(str(path), always_2d=True, dtype="float32")
    data = _ensure_stereo(data)
    if len(data) != n_samples:
        fixed = np.zeros((n_samples, 2), dtype=np.float32)
        take = min(n_samples, len(data))
        fixed[:take] = data[:take]
        data = fixed
    return data


def _separate_with_audio_separator(
    audio: np.ndarray,
    sr: int,
    vocal_model: str = "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
    inst_model: str = "htdemucs_6s.yaml",
) -> Tuple[Dict[str, np.ndarray], str]:
    """Run 2-pass SOTA 6-stem GPU separation using `audio-separator`:

    Pass 1: BS-RoFormer (12.97 dB SDR) -> ultra-clean Vocals + Instrumental
    Pass 2: HTDemucs 6-Stem on Instrumental -> Drums + Bass + Guitar + Piano + Other

    Downloads model weights once to `~/.mixfix/models` on first run.
    Override via MIXFIX_VOCAL_MODEL / MIXFIX_INST_MODEL env vars.
    """
    from audio_separator.separator import Separator

    model_dir = Path.home() / ".mixfix" / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    n_samples = audio.shape[0]

    chosen_vox = os.environ.get("MIXFIX_VOCAL_MODEL", vocal_model)
    chosen_inst = os.environ.get("MIXFIX_INST_MODEL", inst_model)

    with tempfile.TemporaryDirectory(prefix="mixfix_sep_") as tmpdir:
        tmp_path = Path(tmpdir)
        in_wav = tmp_path / "input.wav"
        sf.write(str(in_wav), audio, sr, subtype="FLOAT")

        # Pass 1: BS-RoFormer vocal isolation
        sep1 = Separator(
            model_file_dir=str(model_dir),
            output_dir=str(tmp_path),
            output_format="WAV",
        )
        sep1.load_model(model_filename=chosen_vox)
        pass1_files = sep1.separate(str(in_wav))

        vox_path = None
        inst_path = None
        for fname in pass1_files:
            fpath = tmp_path / fname if not os.path.isabs(fname) else Path(fname)
            lower = fpath.name.lower()
            if "vocal" in lower:
                vox_path = fpath
            elif "instrumental" in lower or "other" in lower:
                inst_path = fpath

        stems: Dict[str, np.ndarray] = {}
        if vox_path is not None:
            stems["vocals"] = _read_aligned_stereo(vox_path, n_samples)

        # Pass 2: Split clean instrumental into drums, bass, guitar, piano, other with HTDemucs 6s
        inst_source = inst_path if inst_path is not None else in_wav
        sep2_dir = tmp_path / "pass2"
        sep2_dir.mkdir(exist_ok=True)
        sep2 = Separator(
            model_file_dir=str(model_dir),
            output_dir=str(sep2_dir),
            output_format="WAV",
        )
        sep2.load_model(model_filename=chosen_inst)
        pass2_files = sep2.separate(str(inst_source))

        for fname in pass2_files:
            fpath = sep2_dir / fname if not os.path.isabs(fname) else Path(fname)
            lower = fpath.name.lower()
            if "drum" in lower:
                stems["drums"] = _read_aligned_stereo(fpath, n_samples)
            elif "bass" in lower:
                stems["bass"] = _read_aligned_stereo(fpath, n_samples)
            elif "guitar" in lower:
                stems["guitar"] = _read_aligned_stereo(fpath, n_samples)
            elif "piano" in lower:
                stems["piano"] = _read_aligned_stereo(fpath, n_samples)
            elif "other" in lower:
                stems["other"] = _read_aligned_stereo(fpath, n_samples)
            elif "vocal" in lower and "vocals" not in stems:
                stems["vocals"] = _read_aligned_stereo(fpath, n_samples)

        for name in STEM_NAMES:
            if name not in stems:
                stems[name] = np.zeros((n_samples, 2), dtype=np.float32)

        return stems, f"6-Stem GPU ({chosen_vox} + {chosen_inst})"


def _sos_filter(audio: np.ndarray, sos: np.ndarray) -> np.ndarray:
    """Zero-phase stereo SOS filter."""
    return signal.sosfiltfilt(sos, audio, axis=0).astype(np.float32)


def _hpss_mask(mono: np.ndarray, sr: int) -> Tuple[np.ndarray, np.ndarray]:
    """Fast median-filter Harmonic-Percussive Source Separation (HPSS) in STFT domain."""
    nperseg = 2048
    noverlap = 1536
    _, _, Zxx = signal.stft(mono, fs=sr, nperseg=nperseg, noverlap=noverlap)
    mag = np.abs(Zxx)

    harm = signal.medfilt2d(mag, kernel_size=(1, 17))
    perc = signal.medfilt2d(mag, kernel_size=(17, 1))

    eps = 1e-8
    denom = harm**2 + perc**2 + eps
    m_harm = (harm**2) / denom
    m_perc = (perc**2) / denom

    _, y_harm = signal.istft(Zxx * m_harm, fs=sr, nperseg=nperseg, noverlap=noverlap)
    _, y_perc = signal.istft(Zxx * m_perc, fs=sr, nperseg=nperseg, noverlap=noverlap)

    n = len(mono)
    return y_harm[:n].astype(np.float32), y_perc[:n].astype(np.float32)


def _separate_instrumental_dsp(audio: np.ndarray, sr: int) -> Dict[str, np.ndarray]:
    """Split an instrumental track into bass, drums, guitar, piano, and other via crossover + HPSS."""
    audio = _ensure_stereo(audio)
    nyq = sr * 0.5

    sos_bass = signal.butter(4, min(150.0 / nyq, 0.99), btype="lowpass", output="sos")
    low_band = _sos_filter(audio, sos_bass)
    rest = audio - low_band

    drum_ch = []
    harm_ch = []
    for ch in range(2):
        h, p = _hpss_mask(rest[:, ch], sr)
        harm_ch.append(h)
        drum_ch.append(p)
    drums_hi = np.stack(drum_ch, axis=-1)
    harm_all = np.stack(harm_ch, axis=-1)

    low_h_l, low_p_l = _hpss_mask(low_band[:, 0], sr)
    low_h_r, low_p_r = _hpss_mask(low_band[:, 1], sr)
    bass = np.stack([low_h_l, low_h_r], axis=-1)
    kick = np.stack([low_p_l, low_p_r], axis=-1)
    drums = drums_hi + kick

    # Approximate guitar (mid-upper 500-4500 Hz side-weighted) & piano (200-2000 Hz) with exact reconstruction
    sos_gtr = signal.butter(3, [min(600.0 / nyq, 0.94), min(4500.0 / nyq, 0.98)], btype="bandpass", output="sos")
    guitar = (_sos_filter(harm_all, sos_gtr) * 0.45).astype(np.float32)
    rem = harm_all - guitar
    sos_pno = signal.butter(3, [min(180.0 / nyq, 0.94), min(2200.0 / nyq, 0.98)], btype="bandpass", output="sos")
    piano = (_sos_filter(rem, sos_pno) * 0.45).astype(np.float32)
    other = (rem - piano).astype(np.float32)

    return {
        "drums": drums.astype(np.float32),
        "bass": bass.astype(np.float32),
        "guitar": guitar,
        "piano": piano,
        "other": other,
    }


def separate_with_dsp_fallback(audio: np.ndarray, sr: int) -> Tuple[Dict[str, np.ndarray], str]:
    """Fast, zero-download 6-stem DSP separator (Mid-Side + Bandpass + HPSS)."""
    audio = _ensure_stereo(audio)
    nyq = sr * 0.5

    mid = 0.5 * (audio[:, 0] + audio[:, 1])
    side = 0.5 * (audio[:, 0] - audio[:, 1])

    sos_vox = signal.butter(
        4,
        [min(180.0 / nyq, 0.95), min(6500.0 / nyq, 0.98)],
        btype="bandpass",
        output="sos",
    )
    mid_vox_band = signal.sosfiltfilt(sos_vox, mid).astype(np.float32)
    vox_harm, _ = _hpss_mask(mid_vox_band, sr)

    mid_env = np.sqrt(
        ndimage.uniform_filter1d(mid_vox_band**2, size=max(1, int(sr * 0.04))) + 1e-10
    )
    side_env = np.sqrt(
        ndimage.uniform_filter1d(side**2, size=max(1, int(sr * 0.04))) + 1e-10
    )
    center_ratio = np.clip(mid_env / (mid_env + side_env + 1e-8), 0.0, 1.0)
    vocal_mask = np.clip((center_ratio - 0.35) / 0.55, 0.0, 1.0).astype(np.float32)
    vox_mono = vox_harm * vocal_mask
    vocals = np.stack([vox_mono, vox_mono], axis=-1)

    instrumental = audio - vocals
    inst_stems = _separate_instrumental_dsp(instrumental, sr)

    stems = {
        "vocals": vocals.astype(np.float32),
        "drums": inst_stems["drums"],
        "bass": inst_stems["bass"],
        "guitar": inst_stems["guitar"],
        "piano": inst_stems["piano"],
        "other": inst_stems["other"],
    }
    return stems, "dsp_fallback (6-Stem Mid-Side + HPSS)"


def separate_stems(
    audio: np.ndarray,
    sr: int,
    backend: str = "auto",
) -> Tuple[Dict[str, np.ndarray], str]:
    """Separate a stereo mix into 6 stems: vocals, drums, bass, guitar, piano, other."""
    audio = _ensure_stereo(audio)

    if backend == "bs_roformer":
        if not has_audio_separator():
            raise RuntimeError(
                "audio-separator is not installed. Run `pip install audio-separator[gpu]` "
                "or `pip install audio-separator[cpu]` to enable BS-RoFormer / HTDemucs."
            )
        return _separate_with_audio_separator(audio, sr)

    if backend == "auto" and has_audio_separator():
        try:
            return _separate_with_audio_separator(audio, sr)
        except Exception as exc:
            logger.warning("AI separator failed (%s); falling back to DSP separator.", exc)

    return separate_with_dsp_fallback(audio, sr)
