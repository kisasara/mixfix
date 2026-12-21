"""GPU Neural Audio Restoration (Neural De-Reverb / Un-Blur + optional Apollo Super-Resolution)."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

from .separator import has_audio_separator

logger = logging.getLogger(__name__)

# SOTA Mel-Band RoFormer neural de-reverb model in audio-separator's registry
DEFAULT_DEREVERB_MODEL = "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt"


def find_apollo_dir() -> Optional[Path]:
    """Check if JusperLee/Apollo is cloned locally for GAN audio super-resolution."""
    candidates = [
        Path(os.environ["APOLLO_DIR"]) if "APOLLO_DIR" in os.environ else None,
        Path.home() / ".mixfix" / "Apollo",
        Path.cwd() / "Apollo",
    ]
    for path in candidates:
        if path and (path / "inference.py").exists():
            return path
    return None


def _run_dereverb_stem(
    audio: np.ndarray,
    sr: int,
    wet_dry_blend: float,
    model_filename: str = DEFAULT_DEREVERB_MODEL,
) -> Optional[np.ndarray]:
    """Run neural de-reverb on a single stereo stem via `audio-separator` (GPU accelerated).

    Returns a dry-blended stereo float32 array, or None if unavailable/failed.
    """
    if not has_audio_separator() or wet_dry_blend <= 0.05:
        return None

    from audio_separator.separator import Separator

    model_dir = Path.home() / ".mixfix" / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    chosen_model = os.environ.get("MIXFIX_DEREVERB_MODEL", model_filename)

    n_samples = len(audio)
    with tempfile.TemporaryDirectory(prefix="mixfix_dereverb_") as tmpdir:
        tmp_path = Path(tmpdir)
        in_wav = tmp_path / "stem.wav"
        sf.write(str(in_wav), audio, sr, subtype="FLOAT")

        sep = Separator(
            model_file_dir=str(model_dir),
            output_dir=str(tmp_path),
            output_format="WAV",
        )
        sep.load_model(model_filename=chosen_model)
        out_files = sep.separate(str(in_wav))

        dry_path = None
        for fname in out_files:
            fpath = tmp_path / fname if not os.path.isabs(fname) else Path(fname)
            lower = fpath.name.lower()
            if "noreverb" in lower or "dry" in lower or "no_reverb" in lower:
                dry_path = fpath
                break

        if dry_path is None:
            return None

        dry, _ = sf.read(str(dry_path), always_2d=True, dtype="float32")
        if dry.shape[1] == 1:
            dry = np.repeat(dry, 2, axis=1)
        if len(dry) != n_samples:
            fixed = np.zeros((n_samples, 2), dtype=np.float32)
            take = min(n_samples, len(dry))
            fixed[:take] = dry[:take]
            dry = fixed

        # Blend neural dry stem with original so we remove blurry wash without sounding robotic
        blend = float(np.clip(wet_dry_blend, 0.0, 0.85))
        return ((1.0 - blend) * audio + blend * dry).astype(np.float32)


def run_apollo_restore(audio: np.ndarray, sr: int) -> Tuple[np.ndarray, Optional[str]]:
    """Run JusperLee/Apollo GAN music restoration on GPU if installed locally."""
    apollo_dir = find_apollo_dir()
    if apollo_dir is None:
        return audio, None

    n_samples = len(audio)
    with tempfile.TemporaryDirectory(prefix="mixfix_apollo_") as tmpdir:
        tmp_path = Path(tmpdir)
        in_wav = tmp_path / "in.wav"
        out_wav = tmp_path / "out.wav"
        sf.write(str(in_wav), audio, sr, subtype="PCM_24")

        try:
            subprocess.run(
                [
                    sys.executable,
                    str(apollo_dir / "inference.py"),
                    f"--in_wav={in_wav}",
                    f"--out_wav={out_wav}",
                ],
                cwd=str(apollo_dir),
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            if out_wav.exists():
                restored, _ = sf.read(str(out_wav), always_2d=True, dtype="float32")
                if restored.shape[1] == 1:
                    restored = np.repeat(restored, 2, axis=1)
                if len(restored) != n_samples:
                    fixed = np.zeros((n_samples, 2), dtype=np.float32)
                    take = min(n_samples, len(restored))
                    fixed[:take] = restored[:take]
                    restored = fixed
                return restored.astype(np.float32), "Apollo GAN neural restoration (GPU)"
        except Exception as exc:
            logger.warning("Apollo restoration skipped due to error: %s", exc)

    return audio, None


def install_apollo() -> Tuple[bool, str]:
    """Download JusperLee/Apollo source and Hugging Face checkpoint into ~/.mixfix/Apollo (no git needed)."""
    import io
    import urllib.request
    import zipfile

    target = Path.home() / ".mixfix" / "Apollo"
    target.parent.mkdir(parents=True, exist_ok=True)

    try:
        if not (target / "inference.py").exists():
            url = "https://github.com/JusperLee/Apollo/archive/refs/heads/main.zip"
            with urllib.request.urlopen(url, timeout=60) as resp:
                data = resp.read()
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                zf.extractall(target.parent)
            extracted = target.parent / "Apollo-main"
            if extracted.exists():
                if target.exists():
                    import shutil

                    shutil.rmtree(target, ignore_errors=True)
                extracted.rename(target)

        # Install huggingface_hub if missing so Apollo can fetch its checkpoint on first run
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "huggingface_hub", "omegaconf"],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return True, f"Installed Apollo to {target}"
    except Exception as exc:
        return False, f"Failed to install Apollo: {exc}"


def restore_stems_neural(
    stems: Dict[str, np.ndarray],
    sr: int,
    de_blur: float,
    enabled: bool = True,
) -> Tuple[Dict[str, np.ndarray], List[str]]:
    """Apply GPU neural de-reverb / un-blurring to vocals, guitar & instruments when available."""
    if not enabled or de_blur <= 0.15 or not has_audio_separator():
        return stems, []

    out = dict(stems)
    actions: List[str] = []

    try:
        clean_vox = _run_dereverb_stem(out["vocals"], sr, wet_dry_blend=min(0.65, de_blur * 0.80))
        if clean_vox is not None:
            out["vocals"] = clean_vox
            actions.append("Neural De-Reverb (GPU): cleaned vocal wash")

        if "guitar" in out and float(np.sqrt(np.mean(out["guitar"] ** 2))) > 1e-5:
            clean_gtr = _run_dereverb_stem(out["guitar"], sr, wet_dry_blend=min(0.55, de_blur * 0.65))
            if clean_gtr is not None:
                out["guitar"] = clean_gtr
                actions.append("Neural De-Blur (GPU): tightened smeared guitar wash")

        clean_other = _run_dereverb_stem(out["other"], sr, wet_dry_blend=min(0.55, de_blur * 0.65))
        if clean_other is not None:
            out["other"] = clean_other
            actions.append("Neural De-Blur (GPU): stripped smeared synth/string reverb")
    except Exception as exc:
        logger.warning("Neural de-reverb skipped (%s)", exc)

    return out, actions
