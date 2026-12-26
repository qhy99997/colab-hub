from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import bootstrap_sfx
import sfx_client
import sfx_job_runner


def test_relax_setup_py_pins_protects_colab_packages_and_unpins_others() -> None:
    sample_pyproject = """
[project]
name = "stable-audio-tools"
requires-python = ">=3.10,<3.11"
dependencies = [
    "torch==2.7.1",
    "torchaudio==2.7.1",
    "numpy==1.26.4",
    "PyWavelets==1.4.1",
    "sentencepiece==0.1.99",
    "setuptools<81",
    "einops==0.7.0",
]
"""
    patched = bootstrap_sfx.relax_packaging_metadata(sample_pyproject)
    assert 'requires-python = ">=3.10"' in patched
    assert '# skipped by colab-sfx bootstrap: "torch==2.7.1",' in patched
    assert '# skipped by colab-sfx bootstrap: "torchaudio==2.7.1",' in patched
    assert '# skipped by colab-sfx bootstrap: "numpy==1.26.4",' in patched
    assert '# skipped by colab-sfx bootstrap: "setuptools<81",' in patched
    assert '"PyWavelets",' in patched
    assert '"sentencepiece",' in patched
    assert '"einops",' in patched


def test_starter_manifest_parses_cleanly() -> None:
    starter = Path(__file__).resolve().parent.parent / "manifests" / "rpg_combat_starter.json"
    batch_name, model_id, jobs = sfx_job_runner.load_batch_manifest(starter)
    assert batch_name == "rpg_combat_starter"
    assert model_id == "stabilityai/stable-audio-open-small"
    assert len(jobs) >= 6
    assert all(j.steps == 8 and j.sampler_type == "pingpong" and j.cfg_scale == 1.0 for j in jobs)


def test_manifest_validation_rejects_invalid_duration_and_duplicate_ids(tmp_path: Path) -> None:
    bad_dur = tmp_path / "bad_dur.json"
    bad_dur.write_text(
        json.dumps({"model": "stabilityai/stable-audio-open-small", "jobs": [{"id": "a", "prompt": "hit", "seconds_total": 15.0}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="outside"):
        sfx_job_runner.load_batch_manifest(bad_dur)

    dup = tmp_path / "dup.json"
    dup.write_text(
        json.dumps([{"id": "dup_hit", "prompt": "a"}, {"id": "dup_hit", "prompt": "b"}]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate"):
        sfx_job_runner.load_batch_manifest(dup)


def test_raw_slice_samples_and_variant_filenames() -> None:
    assert sfx_job_runner.build_variant_filename("slash", 1, 1) == "slash.wav"
    assert sfx_job_runner.build_variant_filename("slash", 2, 3) == "slash_v02.wav"
    # 11s full tensor, 2s target + 1s buffer -> 3s = 132300 samples at 44100 Hz
    assert sfx_job_runner.compute_raw_slice_samples(485100, 44100, 2.0, 1.0) == 132300
    # Never exceeds full tensor length
    assert sfx_job_runner.compute_raw_slice_samples(485100, 44100, 11.0, 2.0) == 485100


def test_cli_init_manifest_and_process_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    manifest_out = tmp_path / "my_jobs.json"
    rc = sfx_client.main(["init-manifest", "--out", str(manifest_out)])
    assert rc == 0
    init_res = json.loads(capsys.readouterr().out)
    assert init_res["ok"] is True
    assert manifest_out.is_file()

    # Create synthetic raw audio matching a starter job ID
    sr = 44100
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "godot_wav"
    raw_dir.mkdir()
    lead = np.zeros(int(sr * 0.3), dtype=np.float32)
    t = np.arange(int(sr * 0.2), dtype=np.float32) / float(sr)
    burst = (0.4 * np.sin(2.0 * math.pi * 660.0 * t)).astype(np.float32)
    tail = np.zeros(int(sr * 1.5), dtype=np.float32)
    stereo = np.stack([np.concatenate([lead, burst, tail])] * 2, axis=1)
    sf.write(str(raw_dir / "greatsword_auto_slash_v01.wav"), stereo, sr, subtype="FLOAT")

    rc2 = sfx_client.main([
        "process",
        "--in-dir", str(raw_dir),
        "--out-dir", str(out_dir),
        "--manifest", str(manifest_out),
    ])
    assert rc2 == 0
    proc_res = json.loads(capsys.readouterr().out)
    assert proc_res["ok"] is True
    assert proc_res["processed_count"] == 1
    clip = proc_res["clips"][0]
    assert clip["output_sample_rate"] == 48000
    assert clip["output_channels"] == 1
    assert clip["subtype"] == "PCM_16"
    assert clip["matched_job_id"] == "greatsword_auto_slash"
    assert (out_dir / "greatsword_auto_slash_v01.wav").is_file()
    assert (out_dir / "process_report.json").is_file()
