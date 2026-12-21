"""Automated tests verifying all 4 bad-mix fixes, FLAC round-trip, and safety bounds."""

from pathlib import Path

import numpy as np
import soundfile as sf

from mixfix.dsp import analyze_audio, analyze_stems, auto_mix_stems
from mixfix.models import MixConfig
from mixfix.pipeline import process_audio_file
from mixfix.synthetic import create_bad_mix, generate_synthetic_stems, write_demo_bad_mix_flac


def test_auto_mix_fixes_all_four_flaws_on_stems():
    sr = 44100
    clean_stems = generate_synthetic_stems(duration_sec=6.0, sr=sr)
    bad_mix, bad_stems = create_bad_mix(clean_stems, sr=sr)

    before = analyze_audio(bad_mix, sr)
    stems_before = analyze_stems(bad_stems, sr)

    cfg = MixConfig(
        preset="custom",
        vocal_clarity=0.85,
        drum_punch=0.80,
        mud_cleanup=0.85,
        stereo_width=0.80,
        target_lufs=-14.0,
    )
    fixed_master, processed_stems, actions = auto_mix_stems(bad_stems, sr, cfg)

    after = analyze_audio(fixed_master, sr)
    stems_after = analyze_stems(processed_stems, sr)

    # 1. Vocals should be significantly clearer / louder relative to backing
    assert stems_before.vocal_to_backing_db is not None
    assert stems_after.vocal_to_backing_db is not None
    assert stems_after.vocal_to_backing_db > stems_before.vocal_to_backing_db + 2.0

    # 2. 200-500 Hz mud energy ratio should drop musically without hollowing instruments
    assert after.mud_ratio_db < before.mud_ratio_db - 0.5

    # 3. Stereo width should expand from collapsed mono while staying phase-safe
    assert after.stereo_width > before.stereo_width + 0.05
    assert after.stereo_correlation > 0.2  # phase-safe, no out-of-phase artifacts

    # 4. Loudness normalized near -14 LUFS and strictly no clipping (true peak <= -1.0 dBTP)
    assert -15.5 <= after.lufs <= -12.5
    assert after.true_peak_db <= -0.95

    # Action log should document the applied fixes
    assert len(actions) >= 4


def test_end_to_end_flac_pipeline(tmp_path: Path):
    in_flac = write_demo_bad_mix_flac(tmp_path / "bad_mix.flac", duration_sec=4.0)
    out_dir = tmp_path / "out"

    stages = []
    report, raw_stems, sep_used = process_audio_file(
        input_path=in_flac,
        output_dir=out_dir,
        config=MixConfig(preset="balanced", separator_backend="dsp_fallback"),
        progress_cb=lambda stage, pct: stages.append((stage, pct)),
    )

    assert (out_dir / "fixed_master.flac").exists()
    assert (out_dir / "fixed_master.wav").exists()
    assert (out_dir / "original_matched.wav").exists()
    assert (out_dir / "report.json").exists()
    for stem in ("vocals", "drums", "bass", "other"):
        assert (out_dir / "stems" / f"{stem}.wav").exists()

    # Verify lossless FLAC readability & shape
    fixed_data, sr = sf.read(str(out_dir / "fixed_master.flac"), always_2d=True)
    assert sr == 44100
    assert fixed_data.shape[1] == 2
    assert np.isfinite(fixed_data).all()
    assert report.after.true_peak_db <= -0.95
    assert stages[-1] == ("done", 100)

    # Verify cached-stem fast remix works without re-running separation
    report2, _, _ = process_audio_file(
        input_path=in_flac,
        output_dir=out_dir,
        config=MixConfig(preset="vocal_forward"),
        cached_raw_stems=raw_stems,
        cached_separator_name=sep_used,
    )
    assert report2.after.true_peak_db <= -0.95


def test_anime_unblur_tames_noisy_harsh_mix():
    """Simulate a noisy, harsh, piercing anime wall-of-sound mix (heavy 4-7 kHz fizz) and verify anime_unblur fixes it."""
    from scipy import signal

    sr = 44100
    stems = generate_synthetic_stems(duration_sec=5.0, sr=sr)
    rng = np.random.default_rng(7)
    n = len(stems["other"])

    # Inject harsh 4-7.5 kHz guitar/cymbal fizz noise into `other` and `drums`
    fizz = rng.standard_normal((n, 2)).astype(np.float32) * 0.25
    sos_fizz = signal.butter(3, [4000.0 / (sr * 0.5), 7500.0 / (sr * 0.5)], btype="bandpass", output="sos")
    fizz_band = signal.sosfiltfilt(sos_fizz, fizz, axis=0).astype(np.float32)

    noisy_stems = {
        "vocals": stems["vocals"] * 0.55,
        "drums": stems["drums"] + fizz_band * 0.6,
        "bass": stems["bass"] * 0.6,
        "other": stems["other"] + fizz_band * 1.4,
    }
    noisy_mix = sum(noisy_stems.values())
    before = analyze_audio(noisy_mix, sr)

    fixed_master, _, actions = auto_mix_stems(noisy_stems, sr, MixConfig(preset="anime_unblur"))
    after = analyze_audio(fixed_master, sr)

    # Harsh 3.5-8 kHz energy ratio should drop noticeably without hollowing instruments
    assert after.harsh_ratio_db < before.harsh_ratio_db - 0.4
    assert after.true_peak_db <= -0.95
    assert any("harsh" in a.lower() for a in actions)
    assert any("separation" in a.lower() for a in actions)

