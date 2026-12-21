"""Data models and presets for MixFix."""

from __future__ import annotations

from typing import Dict, Literal, Optional
from pydantic import BaseModel, Field


PresetName = Literal[
    "balanced",
    "anime_unblur",
    "anime_vocal",
    "vocal_forward",
    "punchy_club",
    "warm_clean",
    "suno_clean",
    "live_rescue",
    "custom",
]


class MixConfig(BaseModel):
    """User-controllable parameters for the auto-mixing engine."""

    preset: PresetName = "balanced"
    vocal_clarity: float = Field(
        0.70, ge=0.0, le=1.0, description="Vocal LUFS lift, presence EQ, and sidechain ducking strength"
    )
    drum_punch: float = Field(
        0.65, ge=0.0, le=1.0, description="Parallel drum compression and transient punch"
    )
    mud_cleanup: float = Field(
        0.75, ge=0.0, le=1.0, description="200-500 Hz spectral mud reduction & sub-80 Hz mono summing"
    )
    stereo_width: float = Field(
        0.65, ge=0.0, le=1.0, description="Mid-Side stereo widening on upper-frequency instruments (>300 Hz)"
    )
    de_harsh: float = Field(
        0.25, ge=0.0, le=1.0, description="Tame piercing 3.5-8 kHz guitar/cymbal fizz & vocal sibilance"
    )
    de_blur: float = Field(
        0.15, ge=0.0, le=1.0, description="Tighten smeared sustain/reverb wash so dense instruments separate"
    )
    target_lufs: float = Field(
        -14.0, ge=-20.0, le=-8.0, description="Integrated loudness target in LUFS"
    )
    neural_restore: bool = Field(
        True, description="Run GPU neural de-reverb/un-blur & optional Apollo restoration when available"
    )
    reference_profile: Literal["none", "hifi_studio", "warm_audiophile", "clean_jpop", "custom_file"] = "none"
    reference_strength: float = Field(
        0.65, ge=0.0, le=1.0, description="How strongly to match spectral tonal balance to the reference"
    )
    separator_backend: Literal["auto", "bs_roformer", "dsp_fallback"] = "auto"


PRESETS: Dict[str, Dict[str, float]] = {
    "balanced": {
        "vocal_clarity": 0.70,
        "drum_punch": 0.65,
        "mud_cleanup": 0.75,
        "stereo_width": 0.65,
        "de_harsh": 0.25,
        "de_blur": 0.15,
        "target_lufs": -14.0,
    },
    "anime_unblur": {
        "vocal_clarity": 0.80,
        "drum_punch": 0.75,
        "mud_cleanup": 0.65,
        "stereo_width": 0.75,
        "de_harsh": 0.85,
        "de_blur": 0.80,
        "target_lufs": -14.0,
    },
    "anime_vocal": {
        "vocal_clarity": 0.90,
        "drum_punch": 0.55,
        "mud_cleanup": 0.60,
        "stereo_width": 0.65,
        "de_harsh": 0.70,
        "de_blur": 0.55,
        "target_lufs": -14.0,
    },
    "vocal_forward": {
        "vocal_clarity": 0.95,
        "drum_punch": 0.55,
        "mud_cleanup": 0.80,
        "stereo_width": 0.60,
        "de_harsh": 0.35,
        "de_blur": 0.25,
        "target_lufs": -14.0,
    },
    "punchy_club": {
        "vocal_clarity": 0.65,
        "drum_punch": 0.95,
        "mud_cleanup": 0.85,
        "stereo_width": 0.80,
        "de_harsh": 0.30,
        "de_blur": 0.40,
        "target_lufs": -11.5,
    },
    "warm_clean": {
        "vocal_clarity": 0.55,
        "drum_punch": 0.45,
        "mud_cleanup": 0.65,
        "stereo_width": 0.50,
        "de_harsh": 0.65,
        "de_blur": 0.20,
        "target_lufs": -14.5,
    },
    "suno_clean": {
        "vocal_clarity": 0.75,
        "drum_punch": 0.65,
        "mud_cleanup": 0.85,
        "stereo_width": 0.60,
        "de_harsh": 0.90,
        "de_blur": 0.50,
        "target_lufs": -14.0,
    },
    "live_rescue": {
        "vocal_clarity": 0.85,
        "drum_punch": 0.70,
        "mud_cleanup": 0.90,
        "stereo_width": 0.55,
        "de_harsh": 0.55,
        "de_blur": 0.90,
        "target_lufs": -14.0,
    },
}

PRESET_META: Dict[str, Dict[str, str]] = {
    "balanced": {
        "label": "Balanced Fix",
        "desc": "All-around cleanup for muddy, unbalanced mixes",
    },
    "anime_unblur": {
        "label": "Anime Un-Blur",
        "desc": "De-clutters noisy wall-of-sound J-Rock/anisong, cuts 3.5–8 kHz fizz & restores separation",
    },
    "anime_vocal": {
        "label": "Anime Vocal Shine",
        "desc": "Lifts vocals out of dense strings/guitars while de-essing bright high-pitched voices",
    },
    "vocal_forward": {
        "label": "Vocal Forward",
        "desc": "Strong vocal lift & instrument ducking for covers and vocal-led tracks",
    },
    "punchy_club": {
        "label": "Punchy Club",
        "desc": "Heavy drum transient punch, tight mono sub-bass, louder -11.5 LUFS master",
    },
    "warm_clean": {
        "label": "Warm & Clean",
        "desc": "Relaxed, ear-friendly tone with smooth highs and warm low-end",
    },
    "suno_clean": {
        "label": "AI Song Cleaner",
        "desc": "Targets Suno/Udio metallic shimmer (5–8 kHz), low-mid mud, and phase smear",
    },
    "live_rescue": {
        "label": "Live / Room Rescue",
        "desc": "Aggressive sustain tightening & mud cleanup for boomy phone/rehearsal recordings",
    },
}


def resolve_config(config: MixConfig) -> MixConfig:
    """Apply preset defaults unless preset is 'custom'."""
    if config.preset != "custom" and config.preset in PRESETS:
        values = PRESETS[config.preset]
        return config.model_copy(update=values)
    return config


class AudioMetrics(BaseModel):
    """Objective audio quality measurements for before/after comparison."""

    lufs: float
    true_peak_db: float
    mud_ratio_db: float  # 200-500 Hz energy relative to full-band RMS (dB)
    presence_ratio_db: float  # 1.5-5 kHz energy relative to full-band RMS (dB)
    harsh_ratio_db: float  # 3.5-8 kHz energy relative to full-band RMS (dB)
    stereo_width: float  # 0.0 (pure mono) to 1.0+ (wide stereo)
    stereo_correlation: float  # -1.0 (out of phase) to +1.0 (mono)
    crest_factor_db: float  # Peak-to-RMS ratio (higher = punchier dynamics)


class StemMetrics(BaseModel):
    """Relative stem loudness diagnostics."""

    vocal_lufs: Optional[float] = None
    backing_lufs: Optional[float] = None
    vocal_to_backing_db: Optional[float] = None
    drum_crest_db: Optional[float] = None


class MixReport(BaseModel):
    """Complete analysis report comparing original vs fixed mix."""

    sample_rate: int
    duration_sec: float
    separator_used: str
    hardware_device: str
    before: AudioMetrics
    after: AudioMetrics
    stems_before: StemMetrics
    stems_after: StemMetrics
    applied_actions: list[str]
