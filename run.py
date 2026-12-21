"""Zero-config cross-platform Python launcher for MixFix.

- Works on Windows 11 even with Smart App Control enabled (runs via signed python.exe).
- Automatically provisions a Python 3.12 virtual environment if your system Python is 3.13+
  (PyTorch, ONNX Runtime GPU, and BS-RoFormer/audio-separator require Python 3.10–3.12).
- Automatically installs CUDA PyTorch + GPU AI stem separation when an NVIDIA GPU is detected.

Usage:
    python run.py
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
MARKER = VENV_DIR / ".mixfix_installed_v2"
APOLLO_MARKER = VENV_DIR / ".mixfix_apollo_v1"


def run(cmd: list[str], check: bool = True) -> int:
    print(f"> {' '.join(cmd)}")
    res = subprocess.run(cmd, cwd=str(ROOT), check=check)
    return res.returncode


def get_python_minor(py_exe: Path) -> tuple[int, int] | None:
    try:
        out = subprocess.check_output(
            [str(py_exe), "-c", "import sys; print(sys.version_info[0], sys.version_info[1])"],
            text=True,
        ).strip()
        major, minor = out.split()
        return int(major), int(minor)
    except Exception:
        return None


def find_or_bootstrap_py312_venv() -> None:
    """Ensure `.venv` uses Python 3.10–3.12 so PyTorch GPU & audio-separator install cleanly."""
    if VENV_PY.exists():
        ver = get_python_minor(VENV_PY)
        if ver and (3, 10) <= ver <= (3, 12):
            return
        print(f"[INFO] Existing .venv uses Python {ver} (AI GPU models need 3.10–3.12). Recreating .venv...")
        shutil.rmtree(VENV_DIR, ignore_errors=True)

    # 1. Current Python is already 3.10–3.12
    if (3, 10) <= sys.version_info[:2] <= (3, 12):
        print("[1/3] Creating local Python environment...")
        run([sys.executable, "-m", "venv", str(VENV_DIR)])
        return

    print(
        f"[INFO] System Python is {sys.version.split()[0]}, which is too new for PyTorch GPU & BS-RoFormer.\n"
        "       Setting up an isolated Python 3.12 environment (your system Python won't be changed)..."
    )

    # 2. Try Windows `py -3.12` / `py -3.11` launcher if already installed
    if IS_WIN and shutil.which("py"):
        for ver_flag in ("-3.12", "-3.11"):
            if subprocess.run(["py", ver_flag, "--version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
                print(f"[1/3] Found Python {ver_flag[1:]} via `py` launcher! Creating .venv...")
                run(["py", ver_flag, "-m", "venv", str(VENV_DIR)])
                return

    # 3. Try `uv` (auto-downloads portable Python 3.12 in seconds with zero manual install!)
    uv_bin = shutil.which("uv")
    if not uv_bin:
        print("[1/3] Installing `uv` helper to auto-download portable Python 3.12...")
        run([sys.executable, "-m", "pip", "install", "--user", "uv"], check=False)
        uv_bin = shutil.which("uv")

    if uv_bin:
        print("[1/3] Creating isolated Python 3.12 environment via uv...")
        run([uv_bin, "venv", "--python", "3.12", "--seed", str(VENV_DIR)])
        return

    # 4. Fallback via `python -m uv`
    if subprocess.run([sys.executable, "-m", "uv", "--version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
        print("[1/3] Creating isolated Python 3.12 environment via `python -m uv`...")
        run([sys.executable, "-m", "uv", "venv", "--python", "3.12", "--seed", str(VENV_DIR)])
        return

    raise RuntimeError(
        "Could not auto-install Python 3.12. Please install Python 3.12 once from:\n"
        "  https://www.python.org/downloads/release/python-31210/\n"
        "or run in PowerShell:\n"
        "  winget install Python.Python.3.12\n"
        "Then re-run `python run.py`."
    )


def main() -> None:
    print("============================================")
    print("  MixFix — Local AI Mix Restorer")
    print(f"  Host Python {sys.version.split()[0]}")
    print("============================================\n")

    find_or_bootstrap_py312_venv()

    if not MARKER.exists():
        print("[2/3] Installing MixFix + AI GPU models (first run only, ~2-3 min)...")
        run([str(VENV_PY), "-m", "pip", "install", "--upgrade", "pip"], check=False)
        run([str(VENV_PY), "-m", "pip", "install", "-r", "requirements.txt"])
        run([str(VENV_PY), "-m", "pip", "install", "pywebview"], check=False)

        has_nvidia = shutil.which("nvidia-smi") is not None
        if has_nvidia:
            print("\n[NVIDIA GPU Detected] Installing PyTorch CUDA + GPU AI Stem Separator (BS-RoFormer + HTDemucs)...")
            run(
                [
                    str(VENV_PY),
                    "-m",
                    "pip",
                    "install",
                    "torch",
                    "torchvision",
                    "torchaudio",
                    "--index-url",
                    "https://download.pytorch.org/whl/cu124",
                ],
                check=False,
            )
            rc = run([str(VENV_PY), "-m", "pip", "install", "audio-separator[gpu]"], check=False)
            if rc != 0:
                print("[WARN] audio-separator[gpu] failed; trying audio-separator[cpu]...")
                run([str(VENV_PY), "-m", "pip", "install", "audio-separator[cpu]"], check=False)
        else:
            print("\n[CPU / DirectML / Apple Silicon] Installing AI Stem Separator...")
            run([str(VENV_PY), "-m", "pip", "install", "audio-separator[cpu]"], check=False)

        MARKER.write_text("done\n", encoding="utf-8")

    if not APOLLO_MARKER.exists() and shutil.which("nvidia-smi") is not None:
        print("\n[Apollo GAN] Setting up Apollo neural audio restorer (default ON for GPU)...")
        run(
            [
                str(VENV_PY),
                "-c",
                "from mixfix.restorer import install_apollo; ok, msg = install_apollo(); print(msg)",
            ],
            check=False,
        )
        APOLLO_MARKER.write_text("done\n", encoding="utf-8")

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
