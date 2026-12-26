from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf

import audio_processor as ap


def _sine_burst(sr: int, duration_sec: float, freq_hz: float = 440.0, amp: float = 0.5) -> np.ndarray:
    n = int(round(sr * duration_sec))
    t = np.arange(n, dtype=np.float32) / float(sr)
    return (amp * np.sin(2.0 * math.pi * freq_hz * t)).astype(np.float32)


def _write_wav(path: Path, data: np.ndarray, sr: int, subtype: str = "FLOAT") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), data, sr, subtype=subtype)


def test_trim_leading_and_trailing_silence_zero_latency_and_clean_fade(tmp_path: Path) -> None:
    sr = 44100
    lead = np.zeros(int(sr * 0.40), dtype=np.float32)
    burst = _sine_burst(sr, 0.25, freq_hz=880.0, amp=0.3)
    tail = np.zeros(int(sr * 2.50), dtype=np.float32)
    mono = np.concatenate([lead, burst, tail])
    stereo = np.stack([mono, mono], axis=1)

    in_wav = tmp_path / "raw_hit.wav"
    out_wav = tmp_path / "out_hit.wav"
    _write_wav(in_wav, stereo, sr)

    cfg = ap.ProcessConfig(profile="sfx_3d", sample_rate=48000, target_peak_db=-1.0)
    rec = ap.process_file(in_wav, out_wav, cfg)

    assert rec["output_sample_rate"] == 48000
    assert rec["output_channels"] == 1
    assert rec["subtype"] == "PCM_16"
    assert 390.0 <= rec["trimmed_leading_ms"] <= 401.0
    assert rec["trimmed_trailing_ms"] >= 2400.0
    assert 0.25 <= rec["output_duration_sec"] <= 0.35

    info = sf.info(str(out_wav))
    assert info.samplerate == 48000
    assert info.channels == 1
    assert info.subtype == "PCM_16"

    out_data, out_sr = sf.read(str(out_wav), dtype="float32", always_2d=True)
    assert out_sr == 48000
    # Verify instant attack onset <= 5ms from start of file
    onset_idx = int(np.flatnonzero(np.abs(out_data[:, 0]) > 0.1)[0])
    onset_ms = onset_idx * 1000.0 / out_sr
    assert onset_ms <= 5.5
    # Verify clean fade-out lands near zero at tail (no trailing click)
    assert abs(float(out_data[-1, 0])) < 0.01
    # Verify peak normalized near -1.0 dBFS without clipping
    peak = float(np.max(np.abs(out_data)))
    peak_db = 20.0 * math.log10(peak)
    assert -1.2 <= peak_db <= -0.85
    assert peak <= 1.0


def test_preserves_internal_pause_for_double_hit_sfx(tmp_path: Path) -> None:
    sr = 44100
    lead = np.zeros(int(sr * 0.20), dtype=np.float32)
    hit1 = _sine_burst(sr, 0.10, freq_hz=600.0, amp=0.5)
    gap = np.zeros(int(sr * 0.18), dtype=np.float32)
    hit2 = _sine_burst(sr, 0.10, freq_hz=900.0, amp=0.4)
    tail = np.zeros(int(sr * 1.50), dtype=np.float32)
    sig = np.concatenate([lead, hit1, gap, hit2, tail])[:, None]

    in_wav = tmp_path / "double_hit.wav"
    out_wav = tmp_path / "double_hit_out.wav"
    _write_wav(in_wav, sig, sr)

    rec = ap.process_file(in_wav, out_wav, ap.ProcessConfig(profile="sfx_3d", keep_sample_rate=True))
    assert rec["output_sample_rate"] == 44100
    # Total active span is 0.10 + 0.18 + 0.10 = 0.38s (+ ~0.043s pads -> ~0.42s)
    assert 0.37 <= rec["output_duration_sec"] <= 0.48


def test_keep_sample_rate_and_sfx_2d_preserves_stereo(tmp_path: Path) -> None:
    sr = 44100
    left = _sine_burst(sr, 0.15, freq_hz=500.0, amp=0.4)
    right = _sine_burst(sr, 0.15, freq_hz=750.0, amp=0.3)
    stereo = np.stack([left, right], axis=1)

    in_wav = tmp_path / "ui_click.wav"
    out_wav = tmp_path / "ui_click_out.wav"
    _write_wav(in_wav, stereo, sr)

    cfg = ap.ProcessConfig(profile="sfx_2d", keep_sample_rate=True)
    rec = ap.process_file(in_wav, out_wav, cfg)

    assert rec["output_sample_rate"] == 44100
    assert rec["output_channels"] == 2
    info = sf.info(str(out_wav))
    assert info.samplerate == 44100
    assert info.channels == 2
    assert info.subtype == "PCM_16"


def test_mono_phase_cancellation_qc_flag(tmp_path: Path) -> None:
    sr = 48000
    tone = _sine_burst(sr, 0.2, freq_hz=440.0, amp=0.5)
    inverted_stereo = np.stack([tone, -tone], axis=1)

    in_wav = tmp_path / "antiphase.wav"
    out_wav = tmp_path / "antiphase_out.wav"
    _write_wav(in_wav, inverted_stereo, sr)

    rec = ap.process_file(in_wav, out_wav, ap.ProcessConfig(profile="sfx_3d", sample_rate=48000))
    assert "mono_phase_cancellation" in rec["qc_flags"]


def test_dc_offset_and_sub_rumble_cleanup(tmp_path: Path) -> None:
    sr = 48000
    n = int(sr * 0.5)
    t = np.arange(n, dtype=np.float32) / float(sr)
    # 0.25 DC offset + 8 Hz sub-rumble + 600 Hz real audio
    sig = (0.25 + 0.15 * np.sin(2.0 * math.pi * 8.0 * t) + 0.4 * np.sin(2.0 * math.pi * 600.0 * t))[:, None]

    in_wav = tmp_path / "dc_rumble.wav"
    out_wav = tmp_path / "dc_rumble_out.wav"
    _write_wav(in_wav, sig.astype(np.float32), sr)

    ap.process_file(in_wav, out_wav, ap.ProcessConfig(profile="sfx_3d", sample_rate=48000, highpass_hz=25.0))
    out_data, _ = sf.read(str(out_wav), dtype="float32", always_2d=True)
    # DC offset should be removed close to 0
    assert abs(float(np.mean(out_data))) < 0.01


def test_max_duration_cap_and_empty_audio_guard(tmp_path: Path) -> None:
    sr = 44100
    long_tone = _sine_burst(sr, 3.0, freq_hz=400.0, amp=0.4)[:, None]
    in_long = tmp_path / "long.wav"
    out_long = tmp_path / "long_out.wav"
    _write_wav(in_long, long_tone, sr)

    rec_long = ap.process_file(in_long, out_long, ap.ProcessConfig(max_duration_sec=1.0, sample_rate=48000))
    assert "capped_to_max_duration" in rec_long["qc_flags"]
    assert 0.98 <= rec_long["output_duration_sec"] <= 1.02

    # Silent clip should not crash or emit NaNs
    silent = np.zeros((int(sr * 0.5), 2), dtype=np.float32)
    in_silent = tmp_path / "silent.wav"
    out_silent = tmp_path / "silent_out.wav"
    _write_wav(in_silent, silent, sr)

    rec_silent = ap.process_file(in_silent, out_silent, ap.ProcessConfig(sample_rate=48000))
    assert "empty_or_too_quiet" in rec_silent["qc_flags"]
    out_data, _ = sf.read(str(out_silent), dtype="float32", always_2d=True)
    assert np.all(np.isfinite(out_data))


def test_manifest_variant_matching_overrides(tmp_path: Path) -> None:
    sr = 44100
    in_dir = tmp_path / "raw"
    out_dir = tmp_path / "out"
    tone = _sine_burst(sr, 1.2, freq_hz=520.0, amp=0.35)
    stereo = np.stack([tone, tone * 0.8], axis=1)

    _write_wav(in_dir / "greatsword_auto_slash_v01.wav", stereo, sr)
    _write_wav(in_dir / "ui_button_click_v02.wav", stereo, sr)

    manifest = {
        "batch_name": "test_batch",
        "jobs": [
            {"id": "greatsword_auto_slash", "prompt": "slash", "profile": "sfx_3d", "max_duration_sec": 0.6},
            {"id": "ui_button_click", "prompt": "click", "profile": "sfx_2d", "max_duration_sec": 0.35},
        ],
    }
    manifest_path = tmp_path / "jobs.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    report = ap.process_directory(in_dir, out_dir, ap.ProcessConfig(sample_rate=48000), manifest_path=manifest_path)
    assert report["ok"] is True
    assert report["processed_count"] == 2
    assert (out_dir / "process_report.json").is_file()

    by_name = {Path(c["output_file"]).name: c for c in report["clips"]}
    slash = by_name["greatsword_auto_slash_v01.wav"]
    click = by_name["ui_button_click_v02.wav"]

    assert slash["matched_job_id"] == "greatsword_auto_slash"
    assert slash["output_channels"] == 1
    assert slash["output_duration_sec"] <= 0.62

    assert click["matched_job_id"] == "ui_button_click"
    assert click["output_channels"] == 2
    assert click["output_duration_sec"] <= 0.37
