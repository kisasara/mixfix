"""Zero-config cross-platform Python launcher for MixFix.

Works on Windows 11 even with Smart App Control enabled (since python.exe is signed
and Smart App Control blocks unsigned .bat/.exe files downloaded from the web).

Usage:
    python run.py   (or: py run.py)
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_DIR = ROOT / ".venv"
IS_WIN = os.name == "nt"
VENV_PY = VENV_DIR / ("Scripts/python.exe" if IS_WIN else "bin/python")
MARKER = VENV_DIR / ".mixfix_installed"


def run(cmd: list[str], check: bool = True) -> int:
    print(f"> {' '.join(cmd)}")
    res = subprocess.run(cmd, cwd=str(ROOT), check=check)
    return res.returncode


def main() -> None:
    print("============================================")
    print("  MixFix — Local AI Mix Restorer")
    print(f"  Python {sys.version.split()[0]} ({sys.executable})")
    print("============================================\n")

    if sys.version_info < (3, 10):
        raise RuntimeError(f"Python 3.10+ is required (found {sys.version.split()[0]}).")

    if not VENV_PY.exists():
        print("[1/3] Creating local Python environment (first run only)...")
        run([sys.executable, "-m", "venv", str(VENV_DIR)])

    if not MARKER.exists():
        print("[2/3] Installing MixFix core dependencies (first run only, ~1-2 min)...")
        run([str(VENV_PY), "-m", "pip", "install", "--upgrade", "pip"], check=False)
        run([str(VENV_PY), "-m", "pip", "install", "-r", "requirements.txt"])

        print("\n[Optional] Installing native desktop window (pywebview)...")
        run([str(VENV_PY), "-m", "pip", "install", "pywebview"], check=False)

        has_nvidia = shutil.which("nvidia-smi") is not None
        if has_nvidia:
            print("\n[NVIDIA GPU Detected] Installing GPU AI Stem Separator (BS-RoFormer + HTDemucs)...")
            rc = run([str(VENV_PY), "-m", "pip", "install", "audio-separator[gpu]"], check=False)
            if rc != 0:
                print("[WARN] audio-separator[gpu] failed; trying audio-separator[cpu]...")
                run([str(VENV_PY), "-m", "pip", "install", "audio-separator[cpu]"], check=False)
        else:
            print("\n[CPU / DirectML / Apple Silicon] Installing AI Stem Separator...")
            run([str(VENV_PY), "-m", "pip", "install", "audio-separator[cpu]"], check=False)

        MARKER.write_text("done\n", encoding="utf-8")

    print("\n[3/3] Launching MixFix Studio...")
    run([str(VENV_PY), "-m", "mixfix", "serve", "--window"])


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped by user.")
    except Exception:
        print("\n[ERROR] MixFix failed to start:\n")
        traceback.print_exc()
        input("\nPress Enter to close this window...")
        sys.exit(1)
