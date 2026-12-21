"""Reference-Track Spectral Tone Matching (studio profiles + custom reference songs).

Measures the 24-band smoothed Long-Term Average Spectrum (LTAS) of a mix and gently
matches it toward either a built-in studio tonal profile or a user-provided reference track
using a smooth, linear-phase FIR EQ filter (capped to +/-4.5 dB for zero artifacts).
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from scipy import signal

EPS = 1e-9

# 24 perceptual center frequencies from 40 Hz to 16 kHz (approx 1/3 octave spacing)
BAND_CENTERS_HZ = np.array(
    [
        40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500,
        630, 800, 1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000,
        6300, 8000, 10000, 12500, 16000,
    ],
    dtype=np.float64,
)

# Built-in commercial studio tonal profiles (relative dB per band, zero-mean normalized).
# Calibrated around a natural pink-noise-like studio tilt (~ -3 dB/octave) with genre nuances.
STUDIO_PROFILES: Dict[str, Dict[str, object]] = {
    "hifi_studio": {
        "label": "Hi-Fi Studio",
        "desc": "Balanced, open modern studio master with tight sub-bass and smooth airy highs",
        "curve_db": np.array(
            [
                3.0, 3.5, 3.8, 3.5, 2.8, 2.0, 1.2, 0.2, -0.5, -1.0, -1.2, -1.0,
                -0.8, -0.6, -0.5, -0.5, -0.4, -0.3, -0.2, -0.3, -0.5, -0.8,
                -1.0, -1.2, -1.5, -2.0, -3.0,
            ],
            dtype=np.float64,
        ),
    },
    "warm_audiophile": {
        "label": "Warm Audiophile",
        "desc": "Rich warm low-end and relaxed upper-mids — zero ear fatigue for bright anime tracks",
        "curve_db": np.array(
            [
                4.0, 4.5, 4.5, 4.0, 3.2, 2.5, 1.8, 0.8, 0.0, -0.6, -0.8, -0.7,
                -0.5, -0.4, -0.5, -0.7, -1.0, -1.3, -1.6, -2.0, -2.5, -2.8,
                -3.0, -3.2, -3.5, -4.0, -4.8,
            ],
            dtype=np.float64,
        ),
    },
    "clean_jpop": {
        "label": "Clean J-Pop / Anisong",
        "desc": "Punchy, clear modern Japanese studio curve — crisp vocals, controlled 4-7 kHz fizz",
        "curve_db": np.array(
            [
                3.2, 3.8, 4.0, 3.6, 2.6, 1.6, 0.6, -0.4, -1.0, -1.4, -1.4, -1.0,
                -0.6, -0.3, 0.0, 0.2, 0.3, 0.3, 0.0, -0.6, -1.2, -1.5,
                -1.6, -1.4, -1.2, -1.6, -2.5,
            ],
            dtype=np.float64,
        ),
    },
}


def compute_ltas_db(audio: np.ndarray, sr: int) -> np.ndarray:
    """Compute smoothed 27-band Long-Term Average Spectrum (relative dB, zero-mean)."""
    mono = 0.5 * (audio[:, 0] + audio[:, 1]) if audio.ndim == 2 else audio
    nperseg = 4096
    freqs, psd = signal.welch(mono.astype(np.float64), fs=sr, nperseg=min(nperseg, len(mono)))
    mag = np.sqrt(np.maximum(psd, EPS))

    band_db = np.zeros(len(BAND_CENTERS_HZ), dtype=np.float64)
    for i, fc in enumerate(BAND_CENTERS_HZ):
        lo = fc / (2.0 ** (1.0 / 6.0))
        hi = fc * (2.0 ** (1.0 / 6.0))
        mask = (freqs >= lo) & (freqs <= hi)
        if np.any(mask):
            band_db[i] = 20.0 * np.log10(np.mean(mag[mask]) + EPS)
        else:
            band_db[i] = -60.0

    # Zero-mean normalize so we compare tonal shape independently of overall loudness
    valid = band_db > -55.0
    if np.any(valid):
        band_db = band_db - np.mean(band_db[valid])
    return band_db


def apply_reference_match(
    audio: np.ndarray,
    sr: int,
    target_curve_db: np.ndarray,
    strength: float = 0.65,
    max_delta_db: float = 4.5,
) -> Tuple[np.ndarray, float]:
    """Match `audio` smoothly toward `target_curve_db` via a linear-phase FIR EQ filter.

    Returns:
        (matched_audio, avg_abs_correction_db)
    """
    if strength <= 0.02 or len(audio) < 4096:
        return audio, 0.0

    current_db = compute_ltas_db(audio, sr)
    delta_db = (target_curve_db - current_db) * float(np.clip(strength, 0.0, 1.0))

    # Smooth delta across adjacent bands (3-tap moving average) so the EQ curve is musical
    kernel = np.array([0.25, 0.50, 0.25], dtype=np.float64)
    delta_db = np.convolve(delta_db, kernel, mode="same")
    delta_db = np.clip(delta_db, -max_delta_db, max_delta_db)

    nyq = sr * 0.5
    # Build monotonically increasing frequency grid from 0 to nyq
    valid_mask = BAND_CENTERS_HZ < (nyq * 0.96)
    f_pts = BAND_CENTERS_HZ[valid_mask]
    g_pts = 10.0 ** (delta_db[valid_mask] / 20.0)

    freq_grid = np.concatenate([[0.0], f_pts, [nyq]])
    gain_grid = np.concatenate([[1.0], g_pts, [g_pts[-1]]])

    # 513-tap odd-length linear-phase FIR filter (zero phase distortion!)
    numtaps = 513
    fir = signal.firwin2(numtaps, freq_grid, gain_grid, fs=sr)

    out_l = signal.fftconvolve(audio[:, 0].astype(np.float64), fir, mode="same")
    out_r = signal.fftconvolve(audio[:, 1].astype(np.float64), fir, mode="same")
    matched = np.stack([out_l, out_r], axis=-1).astype(np.float32)

    avg_corr = float(np.mean(np.abs(delta_db[valid_mask])))
    return matched, round(avg_corr, 2)


def get_reference_profiles_meta() -> List[Dict[str, str]]:
    """Return UI metadata for built-in studio reference profiles."""
    items = [{"id": "none", "label": "Off (Preset Only)", "desc": "Use MixFix preset controls without reference matching"}]
    for key, val in STUDIO_PROFILES.items():
        items.append({"id": key, "label": str(val["label"]), "desc": str(val["desc"])})
    return items
