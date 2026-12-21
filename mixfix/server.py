"""Local FastAPI server for MixFix (runs 100% on user's machine)."""

from __future__ import annotations

import shutil
import tempfile
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import numpy as np
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from .models import PRESET_META, PRESETS, MixConfig, MixReport
from .pipeline import process_audio_file
from .restorer import find_apollo_dir
from .separator import detect_hardware, has_audio_separator
from .synthetic import write_demo_bad_mix_flac

import sys

STATIC_DIR = (
    Path(getattr(sys, "_MEIPASS")) / "mixfix" / "static"
    if hasattr(sys, "_MEIPASS")
    else Path(__file__).parent / "static"
)
JOBS_ROOT = Path(tempfile.gettempdir()) / "mixfix_jobs"
JOBS_ROOT.mkdir(parents=True, exist_ok=True)


@dataclass
class JobState:
    job_id: str
    filename: str
    input_path: Path
    output_dir: Path
    config: MixConfig
    status: str = "queued"  # queued | processing | done | error
    stage: str = "queued"
    progress: int = 0
    error: Optional[str] = None
    report: Optional[MixReport] = None
    cached_raw_stems: Optional[Dict[str, np.ndarray]] = field(default=None, repr=False)
    cached_separator_name: Optional[str] = None


_JOBS: Dict[str, JobState] = {}
_JOBS_LOCK = threading.Lock()

app = FastAPI(title="MixFix Local Studio", version="0.1.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _run_job(job_id: str, use_cached_stems: bool = False) -> None:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if not job:
            return
        job.status = "processing"
        job.stage = "loading"
        job.progress = 5
        job.error = None

    def on_progress(stage: str, pct: int) -> None:
        with _JOBS_LOCK:
            if job_id in _JOBS:
                _JOBS[job_id].stage = stage
                _JOBS[job_id].progress = pct

    try:
        report, raw_stems, sep_name = process_audio_file(
            input_path=job.input_path,
            output_dir=job.output_dir,
            config=job.config,
            progress_cb=on_progress,
            cached_raw_stems=job.cached_raw_stems if use_cached_stems else None,
            cached_separator_name=job.cached_separator_name if use_cached_stems else None,
        )
        with _JOBS_LOCK:
            job.report = report
            job.cached_raw_stems = raw_stems
            job.cached_separator_name = sep_name
            job.status = "done"
            job.stage = "done"
            job.progress = 100
    except Exception as exc:
        with _JOBS_LOCK:
            job.status = "error"
            job.stage = "error"
            job.error = str(exc)


def _serialize_job(job: JobState) -> dict:
    base = f"/api/jobs/{job.job_id}/audio"
    audio_urls = None
    if job.status == "done":
        audio_urls = {
            "original_matched": f"{base}/original_matched.wav",
            "original_raw": f"{base}/original_raw.wav",
            "fixed_wav": f"{base}/fixed_master.wav",
            "fixed_flac": f"{base}/fixed_master.flac",
            "stems": {
                "vocals": f"{base}/stems/vocals.wav",
                "drums": f"{base}/stems/drums.wav",
                "bass": f"{base}/stems/bass.wav",
                "other": f"{base}/stems/other.wav",
            },
        }
    return {
        "job_id": job.job_id,
        "filename": job.filename,
        "status": job.status,
        "stage": job.stage,
        "progress": job.progress,
        "error": job.error,
        "config": job.config.model_dump(),
        "report": job.report.model_dump() if job.report else None,
        "audio": audio_urls,
    }


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/api/system")
def system_info() -> dict:
    return {
        "hardware": detect_hardware(),
        "ai_separator_installed": has_audio_separator(),
        "apollo_installed": find_apollo_dir() is not None,
        "presets": PRESETS,
        "preset_meta": PRESET_META,
    }


@app.post("/api/jobs")
async def create_job(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    preset: str = Form("balanced"),
    vocal_clarity: float = Form(0.70),
    drum_punch: float = Form(0.65),
    mud_cleanup: float = Form(0.75),
    stereo_width: float = Form(0.65),
    de_harsh: float = Form(0.25),
    de_blur: float = Form(0.15),
    target_lufs: float = Form(-14.0),
    neural_restore: bool = Form(True),
    separator_backend: str = Form("auto"),
) -> dict:
    job_id = uuid.uuid4().hex[:10]
    job_dir = JOBS_ROOT / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    safe_name = Path(file.filename or "upload.flac").name
    input_path = job_dir / f"input_{safe_name}"
    with input_path.open("wb") as dst:
        shutil.copyfileobj(file.file, dst)

    cfg = MixConfig(
        preset=preset,  # type: ignore[arg-type]
        vocal_clarity=vocal_clarity,
        drum_punch=drum_punch,
        mud_cleanup=mud_cleanup,
        stereo_width=stereo_width,
        de_harsh=de_harsh,
        de_blur=de_blur,
        target_lufs=target_lufs,
        neural_restore=neural_restore,
        separator_backend=separator_backend,  # type: ignore[arg-type]
    )
    job = JobState(
        job_id=job_id,
        filename=safe_name,
        input_path=input_path,
        output_dir=job_dir / "out",
        config=cfg,
    )
    with _JOBS_LOCK:
        _JOBS[job_id] = job

    background_tasks.add_task(_run_job, job_id, False)
    return _serialize_job(job)


@app.post("/api/demo")
def create_demo_job(background_tasks: BackgroundTasks) -> dict:
    """Generate a synthetic bad-mix FLAC on the fly and process it for instant testing."""
    job_id = uuid.uuid4().hex[:10]
    job_dir = JOBS_ROOT / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    demo_flac = write_demo_bad_mix_flac(job_dir / "synthetic_bad_mix.flac", duration_sec=8.0)
    cfg = MixConfig(preset="balanced")
    job = JobState(
        job_id=job_id,
        filename="synthetic_bad_mix.flac",
        input_path=demo_flac,
        output_dir=job_dir / "out",
        config=cfg,
    )
    with _JOBS_LOCK:
        _JOBS[job_id] = job

    background_tasks.add_task(_run_job, job_id, False)
    return _serialize_job(job)


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return _serialize_job(job)


@app.post("/api/jobs/{job_id}/remix")
def remix_job(job_id: str, config: MixConfig, background_tasks: BackgroundTasks) -> dict:
    """Re-run only the fast DSP stage using cached separated stems (~1-2s)."""
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        if job.cached_raw_stems is None:
            raise HTTPException(status_code=409, detail="Stems are not ready yet")
        job.config = config
        job.status = "processing"
        job.stage = "mixing"
        job.progress = 60

    background_tasks.add_task(_run_job, job_id, True)
    return _serialize_job(job)


@app.get("/api/jobs/{job_id}/audio/{rel_path:path}")
def serve_job_audio(job_id: str, rel_path: str) -> FileResponse:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        out_dir = job.output_dir.resolve()

    target = (out_dir / rel_path).resolve()
    if not str(target).startswith(str(out_dir)) or not target.exists():
        raise HTTPException(status_code=404, detail="Audio file not found")

    media_type = "audio/flac" if target.suffix == ".flac" else "audio/wav"
    return FileResponse(path=str(target), media_type=media_type, filename=target.name)


@app.post("/api/jobs/{job_id}/export/{fmt}")
def export_to_downloads(job_id: str, fmt: str, open_folder: bool = True) -> dict:
    """Save the fixed master directly to the user's Downloads folder (works reliably inside PyWebView)."""
    import os
    import subprocess

    if fmt not in ("flac", "wav"):
        raise HTTPException(status_code=400, detail="Format must be 'flac' or 'wav'")

    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if not job or job.status != "done":
            raise HTTPException(status_code=404, detail="Completed job not found")
        src = job.output_dir / f"fixed_master.{fmt}"
        orig_stem = Path(job.filename).stem

    if not src.exists():
        raise HTTPException(status_code=404, detail="Output file not found")

    downloads = Path.home() / "Downloads"
    downloads.mkdir(parents=True, exist_ok=True)

    dst = downloads / f"{orig_stem}_mixfix.{fmt}"
    counter = 1
    while dst.exists():
        dst = downloads / f"{orig_stem}_mixfix ({counter}).{fmt}"
        counter += 1

    shutil.copy2(str(src), str(dst))

    if open_folder:
        try:
            if os.name == "nt":
                subprocess.Popen(["explorer", "/select,", str(dst)])
            elif sys.platform == "darwin":
                subprocess.Popen(["open", "-R", str(dst)])
        except Exception:
            pass

    return {"saved_path": str(dst), "filename": dst.name}
