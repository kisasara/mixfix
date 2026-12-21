"""Studio DSP Auto-Mixing Engine for MixFix.

Addresses 6 core mix problems on separated stems:
1. Buried vocals -> LUFS vocal-to-backing balancing + presence EQ + dynamic sidechain ducking (1.5-4 kHz)
2. Weak drums    -> Transient-preserving compression + parallel drum smash + thump/snap EQ
3. 200-500Hz mud -> High-pass filtering + adaptive 200-500 Hz spectral mud cut + sub-80 Hz mono summing
4. Narrow stereo -> Mid-Side (M/S) widening on upper frequencies (>300 Hz) of instruments with phase safety
5. Harsh/noisy   -> Dynamic vocal de-esser (5-9 kHz) + 3.5-8 kHz guitar/cymbal fizz taming + warm sub-bass anchor
6. Blurry wash   -> Sustain-tightening transient expansion so smeared dense instruments separate cleanly
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pedalboard as pb
import pyloudnorm as pyln
from scipy import ndimage, signal

from .models import AudioMetrics, MixConfig, StemMetrics, resolve_config

EPS = 1e-9


def _ensure_stereo(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=-1)
    elif arr.shape[1] == 1:
        arr = np.repeat(arr, 2, axis=1)
    elif arr.shape[1] > 2:
        arr = arr[:, :2]
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _run_pedalboard(board: pb.Pedalboard, audio: np.ndarray, sr: int) -> np.ndarray:
    """Run a Pedalboard effect chain on (samples, 2) float32 array."""
    out = board(audio.T.copy(), sr)
    return out.T.astype(np.float32)


def _db_to_lin(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def _lin_to_db(val: float) -> float:
    return float(20.0 * np.log10(max(val, EPS)))


def measure_lufs(audio: np.ndarray, sr: int) -> float:
    """Measure integrated LUFS; gracefully handles short (<0.4s) or silent clips."""
    audio = _ensure_stereo(audio)
    rms = float(np.sqrt(np.mean(audio**2)))
    if rms < 1e-6:
        return -70.0

    min_samples = int(sr * 0.45)
    if len(audio) < min_samples:
        padded = np.pad(audio, ((0, min_samples - len(audio)), (0, 0)))
    else:
        padded = audio

    meter = pyln.Meter(sr)
    try:
        lufs = float(meter.integrated_loudness(padded.astype(np.float64)))
        if not np.isfinite(lufs):
            return max(-70.0, _lin_to_db(rms) - 0.691)
        return lufs
    except Exception:
        return max(-70.0, _lin_to_db(rms) - 0.691)


def measure_true_peak_db(audio: np.ndarray) -> float:
    """Estimate true peak (dBTP) using 4x polyphase oversampling."""
    audio = _ensure_stereo(audio)
    if len(audio) == 0:
        return -70.0
    try:
        up = signal.resample_poly(audio, 4, 1, axis=0)
        peak = float(np.max(np.abs(up)))
    except Exception:
        peak = float(np.max(np.abs(audio)))
    return _lin_to_db(peak)


def _band_rms(audio: np.ndarray, sr: int, low_hz: float, high_hz: float) -> float:
    nyq = sr * 0.5
    lo = np.clip(low_hz / nyq, 1e-4, 0.98)
    hi = np.clip(high_hz / nyq, lo + 1e-4, 0.99)
    sos = signal.butter(4, [lo, hi], btype="bandpass", output="sos")
    filtered = signal.sosfiltfilt(sos, audio, axis=0)
    return float(np.sqrt(np.mean(filtered**2) + EPS))


def analyze_audio(audio: np.ndarray, sr: int) -> AudioMetrics:
    """Compute objective mix quality metrics."""
    audio = _ensure_stereo(audio)
    lufs = measure_lufs(audio, sr)
    true_peak_db = measure_true_peak_db(audio)

    full_rms = float(np.sqrt(np.mean(audio**2) + EPS))
    mud_rms = _band_rms(audio, sr, 200.0, 500.0)
    pres_rms = _band_rms(audio, sr, 1500.0, 5000.0)
    harsh_rms = _band_rms(audio, sr, 3500.0, 8000.0)

    mud_ratio_db = _lin_to_db(mud_rms / full_rms)
    presence_ratio_db = _lin_to_db(pres_rms / full_rms)
    harsh_ratio_db = _lin_to_db(harsh_rms / full_rms)

    left, right = audio[:, 0], audio[:, 1]
    mid = 0.5 * (left + right)
    side = 0.5 * (left - right)
    mid_rms = float(np.sqrt(np.mean(mid**2) + EPS))
    side_rms = float(np.sqrt(np.mean(side**2) + EPS))
    stereo_width = float(np.clip(side_rms / (mid_rms + EPS), 0.0, 2.0))

    denom = float(np.sqrt(np.sum(left**2) * np.sum(right**2)) + EPS)
    stereo_corr = float(np.clip(np.sum(left * right) / denom, -1.0, 1.0))

    peak = float(np.max(np.abs(audio)) + EPS)
    crest_factor_db = _lin_to_db(peak / full_rms)

    return AudioMetrics(
        lufs=round(lufs, 2),
        true_peak_db=round(true_peak_db, 2),
        mud_ratio_db=round(mud_ratio_db, 2),
        presence_ratio_db=round(presence_ratio_db, 2),
        harsh_ratio_db=round(harsh_ratio_db, 2),
        stereo_width=round(stereo_width, 3),
        stereo_correlation=round(stereo_corr, 3),
        crest_factor_db=round(crest_factor_db, 2),
    )


def analyze_stems(stems: Dict[str, np.ndarray], sr: int) -> StemMetrics:
    """Measure vocal-to-backing balance and drum crest factor across 4 or 6 stems."""
    vocals = _ensure_stereo(stems["vocals"])
    backing = (
        _ensure_stereo(stems["drums"])
        + _ensure_stereo(stems["bass"])
        + _ensure_stereo(stems.get("guitar", np.zeros_like(vocals)))
        + _ensure_stereo(stems.get("piano", np.zeros_like(vocals)))
        + _ensure_stereo(stems["other"])
    )
    drums = _ensure_stereo(stems["drums"])

    v_lufs = measure_lufs(vocals, sr)
    b_lufs = measure_lufs(backing, sr)
    v_to_b = round(v_lufs - b_lufs, 2) if v_lufs > -60.0 and b_lufs > -60.0 else None

    d_rms = float(np.sqrt(np.mean(drums**2) + EPS))
    d_peak = float(np.max(np.abs(drums)) + EPS)
    drum_crest = round(_lin_to_db(d_peak / d_rms), 2) if d_rms > 1e-5 else None

    return StemMetrics(
        vocal_lufs=round(v_lufs, 2) if v_lufs > -65.0 else None,
        backing_lufs=round(b_lufs, 2) if b_lufs > -65.0 else None,
        vocal_to_backing_db=v_to_b,
        drum_crest_db=drum_crest,
    )


def _envelope_follower(mono: np.ndarray, sr: int, attack_ms: float = 12.0, release_ms: float = 140.0) -> np.ndarray:
    """Fast vectorized RMS envelope approximation for sidechain ducking & transient shaping."""
    win = max(1, int(sr * (attack_ms / 1000.0)))
    rel = max(1, int(sr * (release_ms / 1000.0)))
    sq = mono.astype(np.float64) ** 2
    fast = np.sqrt(ndimage.uniform_filter1d(sq, size=win) + EPS)
    smooth = ndimage.uniform_filter1d(fast, size=rel)
    return np.maximum(fast, smooth).astype(np.float32)


def _dynamic_vocal_ducking(
    other: np.ndarray,
    vocals: np.ndarray,
    sr: int,
    max_duck_db: float,
) -> np.ndarray:
    """Carve 1.4-4.2 kHz out of `other` stem dynamically whenever vocals are active."""
    if max_duck_db <= 0.1:
        return other

    vox_mono = 0.5 * (vocals[:, 0] + vocals[:, 1])
    vox_rms = float(np.sqrt(np.mean(vox_mono**2)))
    if vox_rms < 1e-5:
        return other

    nyq = sr * 0.5
    sos_pres = signal.butter(
        3,
        [min(1400.0 / nyq, 0.95), min(4200.0 / nyq, 0.98)],
        btype="bandpass",
        output="sos",
    )
    other_pres = signal.sosfiltfilt(sos_pres, other, axis=0).astype(np.float32)
    other_rest = other - other_pres

    env = _envelope_follower(vox_mono, sr, attack_ms=10.0, release_ms=130.0)
    active = env[env > vox_rms * 0.25]
    ref_level = float(np.percentile(active, 80)) if len(active) > 10 else vox_rms * 1.5
    activity = np.clip(env / (ref_level + EPS), 0.0, 1.0)

    duck_db = -max_duck_db * activity
    duck_gain = (10.0 ** (duck_db / 20.0)).astype(np.float32)[:, None]

    return (other_rest + other_pres * duck_gain).astype(np.float32)


def _dynamic_de_harsh(
    audio: np.ndarray,
    sr: int,
    strength: float,
    low_hz: float = 3500.0,
    high_hz: float = 8200.0,
    max_cut_db: float = 3.2,
) -> np.ndarray:
    """Gentle dynamic de-harshing / de-essing: takes the edge off piercing spikes while keeping instruments vivid."""
    if strength <= 0.05:
        return audio
    full_rms = float(np.sqrt(np.mean(audio**2) + EPS))
    if full_rms < 1e-5:
        return audio

    nyq = sr * 0.5
    sos_band = signal.butter(
        3,
        [min(low_hz / nyq, 0.94), min(high_hz / nyq, 0.98)],
        btype="bandpass",
        output="sos",
    )
    harsh_band = signal.sosfiltfilt(sos_band, audio, axis=0).astype(np.float32)
    rest = audio - harsh_band

    band_mono = 0.5 * (harsh_band[:, 0] + harsh_band[:, 1])
    full_mono = 0.5 * (audio[:, 0] + audio[:, 1])
    band_env = _envelope_follower(band_mono, sr, attack_ms=6.0, release_ms=65.0)
    full_env = _envelope_follower(full_mono, sr, attack_ms=15.0, release_ms=90.0)

    ratio = band_env / (full_env + 1e-5)
    excess = np.clip((ratio - 0.24) / 0.45, 0.0, 1.0)

    cut_db = -(0.6 * strength + (max_cut_db - 0.6) * strength * excess)
    gain = (10.0 ** (cut_db / 20.0)).astype(np.float32)[:, None]
    return (rest + harsh_band * gain).astype(np.float32)


def _de_blur_sustain(audio: np.ndarray, sr: int, strength: float) -> np.ndarray:
    """Subtle transient/sustain polish that tightens reverb wash without choppy pumping."""
    if strength <= 0.05:
        return audio
    rms = float(np.sqrt(np.mean(audio**2) + EPS))
    if rms < 1e-5:
        return audio

    mono = 0.5 * (audio[:, 0] + audio[:, 1])
    fast_env = _envelope_follower(mono, sr, attack_ms=6.0, release_ms=35.0)
    slow_env = _envelope_follower(mono, sr, attack_ms=40.0, release_ms=220.0)

    attack_ratio = np.clip((fast_env - slow_env) / (slow_env + 1e-4), 0.0, 1.0)
    sustain_ratio = np.clip((slow_env - fast_env) / (slow_env + 1e-4), 0.0, 1.0)

    # Gentle, musical bounds (+1.0 dB attack crispness, -1.2 dB sustain tighten)
    gain_db = (1.0 * strength * attack_ratio) - (1.2 * strength * sustain_ratio)
    gain = (10.0 ** (gain_db / 20.0)).astype(np.float32)[:, None]
    return (audio * gain).astype(np.float32)


def _mono_below_freq(audio: np.ndarray, sr: int, cutoff_hz: float = 80.0) -> np.ndarray:
    """Sum frequencies below `cutoff_hz` to pure mono for tight, centered low end."""
    nyq = sr * 0.5
    sos_lo = signal.butter(4, min(cutoff_hz / nyq, 0.95), btype="lowpass", output="sos")
    low = signal.sosfiltfilt(sos_lo, audio, axis=0).astype(np.float32)
    high = audio - low

    low_mono = 0.5 * (low[:, 0] + low[:, 1])
    low_centered = np.stack([low_mono, low_mono], axis=-1)
    return (low_centered + high).astype(np.float32)


def _widen_stereo_mid_side(
    audio: np.ndarray,
    sr: int,
    width_amount: float,
    crossover_hz: float = 300.0,
) -> np.ndarray:
    """Widen stereo image above `crossover_hz` via Mid-Side processing + subtle decorrelation if mono."""
    if width_amount <= 0.01:
        return audio

    nyq = sr * 0.5
    sos_lo = signal.butter(4, min(crossover_hz / nyq, 0.95), btype="lowpass", output="sos")
    low = signal.sosfiltfilt(sos_lo, audio, axis=0).astype(np.float32)
    high = audio - low

    mid = 0.5 * (high[:, 0] + high[:, 1])
    side = 0.5 * (high[:, 0] - high[:, 1])

    mid_rms = float(np.sqrt(np.mean(mid**2) + EPS))
    side_rms = float(np.sqrt(np.mean(side**2) + EPS))
    current_ratio = side_rms / (mid_rms + EPS)

    if current_ratio < 0.08 and mid_rms > 1e-5:
        delay_samples = max(1, int(sr * 0.008))
        delayed = np.zeros_like(mid)
        delayed[delay_samples:] = mid[:-delay_samples]
        synthetic_side = 0.30 * width_amount * (mid - delayed)
        side = side + synthetic_side

    target_side_gain = 1.0 + 0.75 * width_amount
    if current_ratio > 0.08:
        max_safe_gain = min(target_side_gain, 0.80 / current_ratio)
        side_gain = max(1.0, max_safe_gain)
    else:
        side_gain = 1.0 + 0.5 * width_amount

    new_side = side * side_gain
    out_l = mid + new_side
    out_r = mid - new_side
    high_wide = np.stack([out_l, out_r], axis=-1)

    return (low + high_wide).astype(np.float32)


def _enhance_drum_punch(drums: np.ndarray, sr: int, punch: float, de_harsh: float = 0.0) -> np.ndarray:
    """Enhance drum impact via transient-friendly compression + parallel smash + punch EQ."""
    if punch <= 0.01 and de_harsh <= 0.05:
        return drums

    rms = float(np.sqrt(np.mean(drums**2)))
    if rms < 1e-5:
        return drums

    snap_boost = 1.5 * punch * max(0.0, 1.0 - de_harsh * 1.1)

    main_board = pb.Pedalboard(
        [
            pb.HighpassFilter(cutoff_frequency_hz=30.0),
            pb.PeakFilter(cutoff_frequency_hz=72.0, gain_db=1.8 * punch, q=1.0),
            pb.PeakFilter(cutoff_frequency_hz=300.0, gain_db=-1.6 * punch, q=0.9),
            pb.PeakFilter(cutoff_frequency_hz=3600.0, gain_db=snap_boost, q=1.2),
            pb.Compressor(
                threshold_db=-16.0,
                ratio=2.2 + 1.0 * punch,
                attack_ms=28.0,
                release_ms=70.0,
            ),
        ]
    )
    main_drums = _run_pedalboard(main_board, drums, sr)

    smash_board = pb.Pedalboard(
        [
            pb.Compressor(
                threshold_db=-24.0,
                ratio=6.0,
                attack_ms=10.0,
                release_ms=85.0,
            ),
            pb.Gain(gain_db=3.0),
        ]
    )
    smashed = _run_pedalboard(smash_board, drums, sr)
    blend = 0.20 * punch

    mono = 0.5 * (main_drums[:, 0] + main_drums[:, 1])
    fast_env = _envelope_follower(mono, sr, attack_ms=4.0, release_ms=28.0)
    slow_env = _envelope_follower(mono, sr, attack_ms=25.0, release_ms=140.0)
    transient_mask = np.clip((fast_env - slow_env) / (slow_env + 1e-4), 0.0, 1.2)
    transient_gain = (1.0 + 0.25 * punch * transient_mask)[:, None].astype(np.float32)

    out = (main_drums * (1.0 - blend) + smashed * blend) * transient_gain
    if de_harsh > 0.2:
        out = _dynamic_de_harsh(out, sr, de_harsh * 0.75, low_hz=4800.0, high_hz=10000.0, max_cut_db=3.0)
    return out.astype(np.float32)


def _adaptive_mud_cut_db(audio: np.ndarray, sr: int, strength: float, ref_ratio_db: float = -7.0) -> float:
    """Compute a musical cut in 200-500 Hz only when spectral mud is genuinely excessive."""
    full_rms = float(np.sqrt(np.mean(audio**2) + EPS))
    if full_rms < 1e-5:
        return 0.0
    mud_rms = _band_rms(audio, sr, 200.0, 500.0)
    mud_ratio_db = _lin_to_db(mud_rms / full_rms)
    excess = max(0.0, mud_ratio_db - ref_ratio_db)
    # Musical studio cap: -3.2 dB max so instruments stay rich & full, never hollow
    cut = (0.6 + excess * 0.55) * strength
    return float(np.clip(cut, 0.0, 3.2))


def auto_mix_stems(
    stems: Dict[str, np.ndarray],
    sr: int,
    config: MixConfig,
    reference_curve_db: Optional[np.ndarray] = None,
    reference_label: Optional[str] = None,
) -> Tuple[np.ndarray, Dict[str, np.ndarray], List[str]]:
    """Run the complete 6-stem auto-mix & mastering pipeline with studio-grade tolerances."""
    from .reference import apply_reference_match

    cfg = resolve_config(config)
    actions: List[str] = []

    vocals = _ensure_stereo(stems["vocals"])
    drums = _ensure_stereo(stems["drums"])
    bass = _ensure_stereo(stems["bass"])
    guitar = _ensure_stereo(stems.get("guitar", np.zeros_like(vocals)))
    piano = _ensure_stereo(stems.get("piano", np.zeros_like(vocals)))
    other = _ensure_stereo(stems["other"])

    # ------------------------------------------------------------------
    # 1. INSTRUMENT & BASS POLISH (6-stem: guitar, piano, other, bass)
    # ------------------------------------------------------------------
    other_mud_cut = _adaptive_mud_cut_db(other, sr, cfg.mud_cleanup, ref_ratio_db=-7.5)
    guitar_mud_cut = _adaptive_mud_cut_db(guitar, sr, cfg.mud_cleanup, ref_ratio_db=-7.0)
    piano_mud_cut = _adaptive_mud_cut_db(piano, sr, cfg.mud_cleanup * 0.65, ref_ratio_db=-7.0)
    bass_mud_cut = _adaptive_mud_cut_db(bass, sr, cfg.mud_cleanup, ref_ratio_db=-6.0)
    vox_mud_cut = _adaptive_mud_cut_db(vocals, sr, cfg.mud_cleanup * 0.6, ref_ratio_db=-7.0)

    other_air_db = 1.4 * (1.0 - 0.8 * cfg.de_harsh) - 0.8 * cfg.de_harsh
    other_board = pb.Pedalboard(
        [
            pb.HighpassFilter(cutoff_frequency_hz=85.0),
            pb.PeakFilter(cutoff_frequency_hz=310.0, gain_db=-other_mud_cut, q=0.75),
            pb.HighShelfFilter(cutoff_frequency_hz=11000.0, gain_db=other_air_db),
            pb.Compressor(threshold_db=-18.0, ratio=1.8, attack_ms=20.0, release_ms=110.0),
        ]
    )
    other = _run_pedalboard(other_board, other, sr)

    # Guitar stem: clean mud, keep punch, tame harsh distorted fizz (3.5-7.5 kHz)
    if float(np.sqrt(np.mean(guitar**2))) > 1e-5:
        guitar_board = pb.Pedalboard(
            [
                pb.HighpassFilter(cutoff_frequency_hz=95.0),
                pb.PeakFilter(cutoff_frequency_hz=300.0, gain_db=-guitar_mud_cut, q=0.8),
                pb.Compressor(threshold_db=-18.0, ratio=2.0, attack_ms=18.0, release_ms=95.0),
            ]
        )
        guitar = _run_pedalboard(guitar_board, guitar, sr)

    # Piano stem: preserve sparkle & warmth (never dull piano highs!)
    if float(np.sqrt(np.mean(piano**2))) > 1e-5:
        piano_board = pb.Pedalboard(
            [
                pb.HighpassFilter(cutoff_frequency_hz=65.0),
                pb.PeakFilter(cutoff_frequency_hz=280.0, gain_db=-piano_mud_cut, q=0.75),
                pb.HighShelfFilter(cutoff_frequency_hz=9000.0, gain_db=0.8),
                pb.Compressor(threshold_db=-19.0, ratio=1.6, attack_ms=25.0, release_ms=120.0),
            ]
        )
        piano = _run_pedalboard(piano_board, piano, sr)

    sub_warmth_db = 1.6 * max(0.3, cfg.de_harsh)
    bass_board = pb.Pedalboard(
        [
            pb.HighpassFilter(cutoff_frequency_hz=28.0),
            pb.PeakFilter(cutoff_frequency_hz=65.0, gain_db=sub_warmth_db, q=0.9),
            pb.PeakFilter(cutoff_frequency_hz=290.0, gain_db=-bass_mud_cut, q=0.9),
            pb.Compressor(threshold_db=-18.0, ratio=2.6, attack_ms=18.0, release_ms=100.0),
        ]
    )
    bass = _run_pedalboard(bass_board, bass, sr)
    if cfg.mud_cleanup > 0.1:
        bass = _mono_below_freq(bass, sr, cutoff_hz=90.0)
        actions.append("Cleaned low-mid mud and tightened bass center")

    # ------------------------------------------------------------------
    # 2. DE-HARSH (GUITAR & SYNTH FIZZ TAME) & DE-BLUR (GENTLE SEPARATION)
    # ------------------------------------------------------------------
    if cfg.de_harsh > 0.15:
        other = _dynamic_de_harsh(other, sr, cfg.de_harsh, low_hz=3400.0, high_hz=8200.0, max_cut_db=3.2)
        guitar = _dynamic_de_harsh(guitar, sr, cfg.de_harsh, low_hz=3200.0, high_hz=7600.0, max_cut_db=3.8)
        actions.append("Tamed harsh guitar/synth fizz without dulling piano or vocals")

    if cfg.de_blur > 0.15:
        other = _de_blur_sustain(other, sr, cfg.de_blur)
        guitar = _de_blur_sustain(guitar, sr, cfg.de_blur * 0.85)
        drums = _de_blur_sustain(drums, sr, cfg.de_blur * 0.5)
        actions.append("Tightened smeared instrument wash for clearer separation")

    # ------------------------------------------------------------------
    # 3. DRUM PUNCH (Transient + Parallel Compression)
    # ------------------------------------------------------------------
    drums = _enhance_drum_punch(drums, sr, cfg.drum_punch, de_harsh=cfg.de_harsh)
    if cfg.drum_punch > 0.1:
        actions.append("Enhanced drum punch and kick/snare impact")

    # ------------------------------------------------------------------
    # 4. VOCAL CLARITY, DE-ESSING, NATURAL BALANCE & SUBTLE DUCKING
    # ------------------------------------------------------------------
    vox_pres_db = 1.8 * cfg.vocal_clarity * (1.0 - 0.5 * cfg.de_harsh)
    vox_air_db = 1.2 * cfg.vocal_clarity * (1.0 - 0.85 * cfg.de_harsh)
    vox_body_db = 0.9 * cfg.de_harsh

    vox_board = pb.Pedalboard(
        [
            pb.HighpassFilter(cutoff_frequency_hz=85.0),
            pb.PeakFilter(cutoff_frequency_hz=180.0, gain_db=vox_body_db, q=1.0),
            pb.PeakFilter(cutoff_frequency_hz=280.0, gain_db=-vox_mud_cut, q=0.9),
            pb.PeakFilter(cutoff_frequency_hz=3000.0, gain_db=vox_pres_db, q=1.1),
            pb.HighShelfFilter(cutoff_frequency_hz=10500.0, gain_db=vox_air_db),
            pb.Compressor(
                threshold_db=-18.0,
                ratio=2.5,
                attack_ms=12.0,
                release_ms=85.0,
            ),
        ]
    )
    vocals = _run_pedalboard(vox_board, vocals, sr)

    if cfg.de_harsh > 0.2:
        vocals = _dynamic_de_harsh(vocals, sr, cfg.de_harsh * 0.85, low_hz=5500.0, high_hz=9500.0, max_cut_db=3.5)

    backing_pre = drums + bass + guitar + piano + other
    v_lufs = measure_lufs(vocals, sr)
    b_lufs = measure_lufs(backing_pre, sr)
    if v_lufs > -55.0 and b_lufs > -55.0 and cfg.vocal_clarity > 0.05:
        target_ratio = -4.0 + 3.0 * cfg.vocal_clarity
        current_ratio = v_lufs - b_lufs
        if current_ratio < target_ratio:
            boost_db = float(np.clip(target_ratio - current_ratio, 0.0, 3.5))
            vocals = (vocals * _db_to_lin(boost_db)).astype(np.float32)
            actions.append(f"Naturally balanced vocals (+{boost_db:.1f} dB)")

    duck_db = min(2.6, 2.0 * cfg.vocal_clarity + 0.6 * cfg.de_blur)
    other = _dynamic_vocal_ducking(other, vocals, sr, max_duck_db=duck_db)
    guitar = _dynamic_vocal_ducking(guitar, vocals, sr, max_duck_db=duck_db * 0.9)
    piano = _dynamic_vocal_ducking(piano, vocals, sr, max_duck_db=duck_db * 0.5)
    if duck_db > 0.4:
        actions.append("Carved subtle vocal pocket out of guitars, piano & synths")

    # ------------------------------------------------------------------
    # 5. 3D STEREO IMAGING (Guitars & synths wide, piano balanced, vocal/bass center)
    # ------------------------------------------------------------------
    if cfg.stereo_width > 0.05:
        guitar = _widen_stereo_mid_side(guitar, sr, min(1.0, cfg.stereo_width * 1.1), crossover_hz=250.0)
        other = _widen_stereo_mid_side(other, sr, cfg.stereo_width, crossover_hz=300.0)
        piano = _widen_stereo_mid_side(piano, sr, cfg.stereo_width * 0.55, crossover_hz=350.0)
        drums = _widen_stereo_mid_side(drums, sr, cfg.stereo_width * 0.30, crossover_hz=1200.0)
        actions.append("Separated instruments into a wider 3D soundstage with centered vocals & bass")

    # ------------------------------------------------------------------
    # 6. SUM, REFERENCE TONE MATCH & MASTER BUS
    # ------------------------------------------------------------------
    processed_stems = {
        "vocals": vocals,
        "drums": drums,
        "bass": bass,
        "guitar": guitar,
        "piano": piano,
        "other": other,
    }
    mix = vocals + drums + bass + guitar + piano + other

    if cfg.mud_cleanup > 0.1:
        mix = _mono_below_freq(mix, sr, cutoff_hz=80.0)

    # Optional Reference-Track Tone Matching (built-in studio profile or custom reference song)
    if reference_curve_db is not None and cfg.reference_strength > 0.05:
        mix, avg_corr = apply_reference_match(
            mix, sr, target_curve_db=reference_curve_db, strength=cfg.reference_strength
        )
        label = reference_label or cfg.reference_profile
        actions.append(f"Matched tonal balance to reference: {label} (avg {avg_corr:.1f} dB smooth EQ)")

    master_mud_cut = _adaptive_mud_cut_db(mix, sr, cfg.mud_cleanup * 0.3, ref_ratio_db=-7.0)
    master_board = pb.Pedalboard(
        [
            pb.HighpassFilter(cutoff_frequency_hz=26.0),
            pb.PeakFilter(cutoff_frequency_hz=310.0, gain_db=-master_mud_cut, q=0.85),
            pb.Compressor(threshold_db=-12.0, ratio=1.6, attack_ms=30.0, release_ms=130.0),
        ]
    )
    mix = _run_pedalboard(master_board, mix, sr)

    current_lufs = measure_lufs(mix, sr)
    if current_lufs > -60.0:
        gain_needed = float(np.clip(cfg.target_lufs - current_lufs, -36.0, 18.0))
        lin_gain = _db_to_lin(gain_needed)
        mix = (mix * lin_gain).astype(np.float32)
        for k in processed_stems:
            processed_stems[k] = (processed_stems[k] * lin_gain).astype(np.float32)

    limiter = pb.Pedalboard([pb.Limiter(threshold_db=-1.2, release_ms=80.0)])
    mix = _run_pedalboard(limiter, mix, sr)

    post_lufs = measure_lufs(mix, sr)
    if post_lufs > -60.0 and abs(post_lufs - cfg.target_lufs) > 0.2:
        post_trim = _db_to_lin(float(np.clip(cfg.target_lufs - post_lufs, -18.0, 6.0)))
        mix = (mix * post_trim).astype(np.float32)
        for k in processed_stems:
            processed_stems[k] = (processed_stems[k] * post_trim).astype(np.float32)

    tp_db = measure_true_peak_db(mix)
    if tp_db > -1.0:
        trim = _db_to_lin(-1.05 - tp_db)
        mix = (mix * trim).astype(np.float32)
        for k in processed_stems:
            processed_stems[k] = (processed_stems[k] * trim).astype(np.float32)

    actions.append(f"Mastered cleanly to {cfg.target_lufs:.1f} LUFS with zero clipping")

    return mix, processed_stems, actions


def render_custom_stem_mix(
    stems: Dict[str, np.ndarray],
    sr: int,
    stem_gains: Dict[str, float],
) -> np.ndarray:
    """Sum processed stems with user's custom mixer fader gains and apply -1.0 dBTP safety limiting."""
    total: Optional[np.ndarray] = None
    for name, arr in stems.items():
        gain = float(np.clip(stem_gains.get(name, 1.0), 0.0, 2.5))
        scaled = (_ensure_stereo(arr) * gain).astype(np.float32)
        total = scaled if total is None else (total + scaled)

    if total is None:
        return np.zeros((sr, 2), dtype=np.float32)

    tp_db = measure_true_peak_db(total)
    if tp_db > -1.0:
        limiter = pb.Pedalboard([pb.Limiter(threshold_db=-1.1, release_ms=70.0)])
        total = _run_pedalboard(limiter, total, sr)
        tp_after = measure_true_peak_db(total)
        if tp_after > -1.0:
            total = (total * _db_to_lin(-1.05 - tp_after)).astype(np.float32)

    return total.astype(np.float32)


def match_loudness_for_ab(original: np.ndarray, target_lufs: float, sr: int) -> np.ndarray:
    """Create a loudness-matched copy of the original track for honest A/B listening."""
    orig = _ensure_stereo(original)
    orig_lufs = measure_lufs(orig, sr)
    if orig_lufs <= -60.0:
        return orig
    gain_db = float(np.clip(target_lufs - orig_lufs, -36.0, 18.0))
    matched = (orig * _db_to_lin(gain_db)).astype(np.float32)
    if float(np.max(np.abs(matched))) > 0.94:
        limiter = pb.Pedalboard([pb.Limiter(threshold_db=-0.8, release_ms=60.0)])
        matched = _run_pedalboard(limiter, matched, sr)
    return matched
