# MixFix — Local GPU AI Stem-Based Mix Restorer

Fixes poorly mixed, noisy, or blurry tracks (including dense J-Rock / anime OP-ED "wall of sound" mixes) **100% locally on your own GPU/CPU** — zero cloud costs, lossless 24-bit FLAC support.

## Full GPU Neural + Studio DSP Pipeline
When installed with GPU support, MixFix runs a 4-stage local pipeline:
1. **GPU Pass 1 — BS-RoFormer Vocal Split** (`model_bs_roformer_ep_317_sdr_12.9755.ckpt`): Isolates ultra-clean vocals from the instrumental.
2. **GPU Pass 2 — HTDemucs FT Instrument Split** (`htdemucs_ft.yaml`): Separates the clean instrumental into `drums`, `bass`, and `other` with zero vocal bleed.
3. **GPU Pass 3 — Mel-Band RoFormer Neural De-Reverb / Un-Blur** (`dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt`): Strips smeared reverb/wash out of vocals & instruments (controlled by `De-Blur`).
4. **Optional GPU Pass 4 — Apollo GAN Super-Resolution** ([JusperLee/Apollo](https://github.com/JusperLee/Apollo)): Reconstructs crisp waveforms and un-smears compressed/distorted audio (auto-detected if cloned to `~/.mixfix/Apollo` or `APOLLO_DIR`).
5. **Deterministic Studio DSP Auto-Mix & Master**: LUFS vocal balancing, Trackspacer-style dynamic sidechain ducking, drum parallel compression + transient punch, 200–500 Hz mud cleanup, dynamic 3.5–8 kHz de-harshing & vocal de-essing, Mid-Side stereo widening, and `-14 LUFS` / `-1 dBTP` mastering.

## Easiest Way to Run

1. Click the green **Code → Download ZIP** button on GitHub and unzip the folder.
2. Launch MixFix:
   - **Windows 11 (Smart App Control safe)**: Open the unzipped folder, type `cmd` in the address bar, press Enter, and run:
     ```cmd
     python run.py
     ```
   - **Windows (without Smart App Control)**: double-click **`start_windows.bat`**
   - **macOS / Linux**: double-click **`start_mac_linux.command`**
3. On first launch, it automatically sets up the environment, detects your GPU (NVIDIA CUDA / Apple Silicon / DirectML), installs the AI stem separator, and opens the **MixFix Desktop Studio window**.

---

## Manual Setup (Developers)

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install "audio-separator[gpu]"   # or "audio-separator[cpu]" for Mac/DirectML
python -m mixfix serve --window
```

### Optional: Enable Apollo GAN Super-Resolution (`waifu2x` for audio)
```bash
git clone https://github.com/JusperLee/Apollo.git ~/.mixfix/Apollo
```
MixFix automatically detects `~/.mixfix/Apollo` (or `APOLLO_DIR`) and runs it when **Neural Restore** is enabled.

### Batch CLI Mode
```bash
python -m mixfix process path/to/anime_song.flac -o ./fixed_out --preset anime_unblur
```

## Available Presets
- `anime_unblur` — De-clutters noisy wall-of-sound J-Rock/anisong, cuts 3.5–8 kHz fizz & tightens smeared wash
- `anime_vocal` — Lifts vocals out of dense strings/guitars while de-essing bright voices
- `balanced` — General cleanup for muddy, unbalanced mixes
- `vocal_forward` — Strong vocal lift & instrument ducking
- `punchy_club` — Heavy drum punch, mono sub-bass, `-11.5 LUFS`
- `warm_clean` — Relaxed, smooth highs, warm low-end
- `suno_clean` — Targets Suno/Udio metallic shimmer (5–8 kHz) & mud
- `live_rescue` — Aggressive reverb tightening & mud cleanup for phone/live recordings

## Run Automated Tests
```bash
pytest -v
```
