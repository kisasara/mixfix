"""End-to-end FastAPI server tests (system info, demo job, remix, FLAC download)."""

import time

from fastapi.testclient import TestClient

from mixfix.server import app


def test_server_demo_and_remix_flow():
    client = TestClient(app)

    # 1. Index & system info
    r_idx = client.get("/")
    assert r_idx.status_code == 200
    assert "MixFix" in r_idx.text

    r_sys = client.get("/api/system")
    assert r_sys.status_code == 200
    sys_data = r_sys.json()
    assert "hardware" in sys_data
    assert "presets" in sys_data

    # 2. Trigger synthetic bad-mix demo job
    r_demo = client.post("/api/demo")
    assert r_demo.status_code == 200
    job_id = r_demo.json()["job_id"]

    # Wait for background task (TestClient runs BackgroundTasks synchronously before returning)
    r_job = client.get(f"/api/jobs/{job_id}")
    assert r_job.status_code == 200
    job = r_job.json()
    assert job["status"] == "done"
    assert job["report"]["after"]["true_peak_db"] <= -0.95

    # 3. Verify lossless FLAC & all 6 stem WAV downloads
    r_flac = client.get(job["audio"]["fixed_flac"])
    assert r_flac.status_code == 200
    assert r_flac.content[:4] == b"fLaC"

    for stem_name in ("vocals", "drums", "bass", "guitar", "piano", "other"):
        r_stem = client.get(job["audio"]["stems"][stem_name])
        assert r_stem.status_code == 200
        assert r_stem.content[:4] == b"RIFF"

    # 4. Fast cached-stem remix with Anime Un-Blur + Clean J-Pop Reference Profile
    r_remix = client.post(
        f"/api/jobs/{job_id}/remix",
        json={
            "preset": "anime_unblur",
            "reference_profile": "clean_jpop",
            "reference_strength": 0.75,
            "separator_backend": "dsp_fallback",
        },
    )
    assert r_remix.status_code == 200
    r_job2 = client.get(f"/api/jobs/{job_id}")
    job2 = r_job2.json()
    assert job2["status"] == "done"
    assert any("reference" in a.lower() for a in job2["report"]["applied_actions"])

    # 5. Export custom 6-stem mix directly to Downloads (without popping Explorer in CI)
    r_exp = client.post(
        f"/api/jobs/{job_id}/export/flac",
        json={
            "stem_gains": {
                "vocals": 1.15,
                "drums": 1.1,
                "bass": 1.0,
                "guitar": 0.85,
                "piano": 1.05,
                "other": 0.9,
            },
            "open_folder": False,
        },
    )
    assert r_exp.status_code == 200
    exp_data = r_exp.json()
    assert exp_data["custom_stem_mix"] is True
    assert exp_data["filename"].endswith(".flac")
