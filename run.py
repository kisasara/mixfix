"""Zero-config cross-platform Python launcher for MixFix.

Works on Windows 11 even with Smart App Control enabled (since python.exe is signed
and Smart App Control blocks unsigned .bat/.exe files downloaded from the web).

Usage:
    python run.py
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_DIR = ROOT / ".venv"
IS_WIN = os.name == "nt"
VENV_PY = VENV_DIR / ("Scripts/python.exe" if IS_WIN else "bin/python")
MARKER = VENV_DIR / ".mixfix_installed"


def run(cmd: list[str]) -> None:
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def main() -> None:
    print("============================================")
    print("  MixFix — Local AI Mix Restorer")
    print("============================================\n")

    if sys.version_info < (3, 10):
        print(f"[ERROR] Python 3.10+ is required (found {sys.version.split()[0]}).")
        sys.exit(1)

    if not VENV_PY.exists():
        print("[1/3] Creating local Python environment (first run only)...")
        run([sys.executable, "-m", "venv", str(VENV_DIR)])

    if not MARKER.exists():
        print("[2/3] Installing MixFix dependencies (first run only, ~1-2 min)...")
        run([str(VENV_PY), "-m", "pip", "install", "--upgrade", "pip"])
        run([str(VENV_PY), "-m", "pip", "install", "-r", "requirements.txt"])
        subprocess.run([str(VENV_PY), "-m", "pip", "install", "pywebview"], cwd=str(ROOT))

        has_nvidia = shutil.which("nvidia-smi") is not None
        if has_nvidia:
            print("[NVIDIA GPU Detected] Installing GPU AI Stem Separator (BS-RoFormer + HTDemucs)...")
            run([str(VENV_PY), "-m", "pip", "install", "audio-separator[gpu]"])
        else:
            print("[CPU / DirectML / Apple Silicon] Installing AI Stem Separator...")
            run([str(VENV_PY), "-m", "pip", "install", "audio-separator[cpu]"])

        MARKER.write_text("done\n", encoding="utf-8")

    print("[3/3] Launching MixFix Studio...")
    run([str(VENV_PY), "-m", "mixfix", "serve", "--window"])


if __name__ == "__main__":
    main()
