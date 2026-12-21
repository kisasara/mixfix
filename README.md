# MixFix — Local GPU AI Stem-Based Mix Restorer

Fixes poorly mixed, noisy, or blurry tracks (including dense J-Rock / anime OP-ED "wall of sound" mixes) **100% locally on your own GPU/CPU** — zero cloud costs, lossless 24-bit FLAC support.

## Full GPU Neural + Studio DSP Pipeline (v0.2)
When installed with GPU support, MixFix runs a 5-stage local pipeline:
1. **GPU Pass 1 — BS-RoFormer Vocal Split** (`model_bs_roformer_ep_317_sdr_12.9755.ckpt`): Isolates ultra-clean vocals from the instrumental.
2. **GPU Pass 2 — HTDemucs 6-Stem Instrument Split** (`htdemucs_6s.yaml`): Separates the instrumental into **`drums`**, **`bass`**, **`guitar`**, **`piano`**, and **`other`** so harsh guitars can be tamed without dulling piano or strings.
3. **GPU Pass 3 — Mel-Band RoFormer Neural De-Reverb / Un-Blur** (`dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt`): Strips smeared reverb/wash out of vocals, guitars & synths.
4. **Optional GPU Pass 4 — 1-Click Apollo GAN Super-Resolution** ([JusperLee/Apollo](https://github.com/JusperLee/Apollo)): Click **⬇ Enable Apollo AI** in the top bar (no Git needed) to reconstruct crisp waveforms.
5. **Reference-Track Tone Matching + Studio DSP**: Match your track's tonal balance to built-in studio curves (*Clean J-Pop/Anisong*, *Hi-Fi Studio*, *Warm Audiophile*) or **any reference song you upload**, then fine-tune with the **Live 6-Stem Mixer**, **Blind A/B Test**, **Playback Volume**, and **lossless 24-bit FLAC export**.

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
