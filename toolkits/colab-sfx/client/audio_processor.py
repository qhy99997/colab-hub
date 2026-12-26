"""
Pure-Python deterministic audio post-processor for Godot 4 short one-shot SFX.

Pipeline per clip:
  1. Decode WAV/FLAC/OGG natively via soundfile (optional ffmpeg fallback for MP3/M4A if installed)
  2. Remove DC offset + optional 25 Hz zero-phase Butterworth high-pass filter
  3. Trim leading and trailing silence via hybrid RMS + peak onset/offset detection
     (preserves internal pauses for multi-hit clips; adds anti-click pre/post pads + raised-cosine fades)
  4. Optional max-duration cap with smooth fade-out
  5. Channel conversion: sfx_3d -> Mono (with phase-cancellation QC check), sfx_2d -> keep Stereo
  6. Polyphase resampling via scipy.signal.resample_poly (default 48000 Hz, or --keep-sample-rate)
  7. Peak normalization to target ceiling (default -1.0 dBFS, zero clipping)
  8. Export 16-bit PCM WAV (subtype="PCM_16") + structured QC report
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy import signal

NATIVE_EXTENSIONS = {".wav", ".flac", ".ogg", ".aiff", ".aif"}
FFMPEG_EXTENSIONS = {".mp3", ".m4a", ".aac", ".opus", ".wma"}
SUPPORTED_EXTENSIONS = NATIVE_EXTENSIONS | FFMPEG_EXTENSIONS

VARIANT_SUFFIX_RE = re.compile(r"^(?P<base>.+?)_v(?P<num>\d+)$")


@dataclass(frozen=True)
class ProcessConfig:
    profile: str = "sfx_3d"  # "sfx_3d" (Mono) or "sfx_2d" (keep Stereo)
    channels: int | None = None  # Explicit override: 1 or 2; None derives from profile
    sample_rate: int = 48000
    keep_sample_rate: bool = False
    target_peak_db: float = -1.0
    highpass_hz: float = 25.0
    start_rel_db: float = -38.0
    end_rel_db: float = -45.0
    abs_floor_db: float = -58.0
    empty_threshold_db: float = -50.0
    pre_pad_ms: float = 3.0
    post_pad_ms: float = 40.0
    fade_in_ms: float = 2.0
    fade_out_ms: float = 20.0
    max_duration_sec: float | None = None
    no_trim: bool = False


def _db_to_linear(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def _linear_to_db(val: float) -> float:
    return float(20.0 * math.log10(max(val, 1e-12)))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_audio(path: Path) -> tuple[np.ndarray, int]:
    """Read an audio file into float32 array with shape (num_samples, num_channels)."""
    ext = path.suffix.lower()
    if ext in NATIVE_EXTENSIONS:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return np.asarray(data, dtype=np.float32), int(sr)

    # Try native soundfile first in case libsndfile build includes mp3/opus support
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return np.asarray(data, dtype=np.float32), int(sr)
    except Exception:
        pass

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError(
            f"Cannot decode {path.name!r} ({ext}): WAV/FLAC/OGG work natively without ffmpeg, "
            "but MP3/M4A decoding requires ffmpeg on PATH."
        )

    with tempfile.TemporaryDirectory(prefix="colab_sfx_decode_") as tmp_dir:
        tmp_wav = Path(tmp_dir) / "decoded.wav"
        subprocess.run(
            [ffmpeg_bin, "-v", "error", "-y", "-i", str(path), "-f", "wav", "-acodec", "pcm_f32le", str(tmp_wav)],
            check=True,
        )
        data, sr = sf.read(str(tmp_wav), dtype="float32", always_2d=True)
        return np.asarray(data, dtype=np.float32), int(sr)


def remove_dc_and_rumble(data: np.ndarray, sample_rate: int, highpass_hz: float) -> np.ndarray:
    """Remove per-channel DC offset and apply optional zero-phase Butterworth high-pass filter."""
    if data.size == 0:
        return data
    out = data - np.mean(data, axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
    nyquist = sample_rate * 0.5
    if highpass_hz > 0.0 and highpass_hz < nyquist * 0.9 and out.shape[0] > 32:
        sos = signal.butter(2, highpass_hz / nyquist, btype="highpass", output="sos")
        out = signal.sosfiltfilt(sos, out, axis=0).astype(np.float32)
    return out


def _apply_raised_cosine_fades(data: np.ndarray, sample_rate: int, fade_in_ms: float, fade_out_ms: float) -> np.ndarray:
    n = data.shape[0]
    if n < 2:
        return data
    out = data.copy()

    fade_in_n = min(int(round(fade_in_ms * sample_rate / 1000.0)), n // 4)
    if fade_in_n >= 2:
        t = np.linspace(0.0, math.pi, fade_in_n, dtype=np.float32)
        env = (0.5 - 0.5 * np.cos(t))[:, None]
        out[:fade_in_n] *= env

    fade_out_n = min(int(round(fade_out_ms * sample_rate / 1000.0)), n // 2)
    if fade_out_n >= 2:
        t = np.linspace(0.0, math.pi, fade_out_n, dtype=np.float32)
        env = (0.5 + 0.5 * np.cos(t))[:, None]
        out[n - fade_out_n :] *= env

    return out


def trim_silence(
    data: np.ndarray,
    sample_rate: int,
    cfg: ProcessConfig,
) -> tuple[np.ndarray, dict[str, Any], list[str]]:
    """
    Trim leading and trailing silence using a hybrid frame-RMS + sample-peak detector.
    Scans backward from the end for trailing silence so internal pauses in multi-hit SFX remain intact.
    """
    n = data.shape[0]
    flags: list[str] = []
    if n == 0:
        flags.append("empty_or_too_quiet")
        return data, {"trimmed_leading_ms": 0.0, "trimmed_trailing_ms": 0.0, "capped": False}, flags

    abs_mono = np.max(np.abs(data), axis=1)
    peak = float(np.max(abs_mono))
    peak_db = _linear_to_db(peak)

    if peak_db < cfg.empty_threshold_db:
        flags.append("empty_or_too_quiet")
        return data, {"trimmed_leading_ms": 0.0, "trimmed_trailing_ms": 0.0, "capped": False}, flags

    if cfg.no_trim:
        start_idx = 0
        end_idx = n
    else:
        win = max(8, min(n, int(round(0.010 * sample_rate))))  # 10 ms RMS window
        hop = max(1, int(round(0.001 * sample_rate)))          # 1 ms hop

        # Compute short-window RMS via cumulative sum for O(N) performance
        sq = np.mean(data.astype(np.float64) ** 2, axis=1)
        csum = np.concatenate(([0.0], np.cumsum(sq)))
        frame_starts = np.arange(0, max(1, n - win + 1), hop)
        frame_ends = np.minimum(frame_starts + win, n)
        frame_lens = np.maximum(1, frame_ends - frame_starts)
        frame_rms = np.sqrt(np.maximum(0.0, (csum[frame_ends] - csum[frame_starts]) / frame_lens))

        start_thresh_db = max(peak_db + cfg.start_rel_db, cfg.abs_floor_db)
        end_thresh_db = max(peak_db + cfg.end_rel_db, cfg.abs_floor_db - 4.0)
        start_thresh = _db_to_linear(start_thresh_db)
        end_thresh = _db_to_linear(end_thresh_db)

        # Leading onset: require sustained RMS frame first, then refine to exact sample crossing
        active_start_frames = np.flatnonzero(frame_rms >= start_thresh * 0.5)
        if active_start_frames.size > 0:
            first_frame = int(active_start_frames[0])
            search_lo = max(0, int(frame_starts[first_frame]) - win)
            search_hi = min(n, int(frame_ends[first_frame]) + win)
            sample_hits = np.flatnonzero(abs_mono[search_lo:search_hi] >= start_thresh)
            raw_start = search_lo + int(sample_hits[0]) if sample_hits.size > 0 else int(frame_starts[first_frame])
        else:
            sample_hits = np.flatnonzero(abs_mono >= start_thresh)
            raw_start = int(sample_hits[0]) if sample_hits.size > 0 else 0

        # Trailing offset: scan backward from the end to preserve internal silences
        active_end_frames = np.flatnonzero(frame_rms >= end_thresh * 0.5)
        if active_end_frames.size > 0:
            last_frame = int(active_end_frames[-1])
            search_lo = max(raw_start, int(frame_starts[last_frame]) - win)
            search_hi = min(n, int(frame_ends[last_frame]) + win)
            sample_hits = np.flatnonzero(abs_mono[search_lo:search_hi] >= end_thresh)
            raw_end = (search_lo + int(sample_hits[-1]) + 1) if sample_hits.size > 0 else int(frame_ends[last_frame])
        else:
            sample_hits = np.flatnonzero(abs_mono >= end_thresh)
            raw_end = (int(sample_hits[-1]) + 1) if sample_hits.size > 0 else n

        pre_pad = int(round(cfg.pre_pad_ms * sample_rate / 1000.0))
        post_pad = int(round(cfg.post_pad_ms * sample_rate / 1000.0))
        start_idx = max(0, raw_start - pre_pad)
        end_idx = min(n, max(start_idx + 1, raw_end + post_pad))

    capped = False
    if cfg.max_duration_sec is not None and cfg.max_duration_sec > 0.0:
        max_samples = max(1, int(round(cfg.max_duration_sec * sample_rate)))
        if (end_idx - start_idx) > max_samples:
            end_idx = start_idx + max_samples
            capped = True
            flags.append("capped_to_max_duration")

    trimmed = data[start_idx:end_idx]
    trimmed_leading_ms = round(start_idx * 1000.0 / sample_rate, 2)
    trimmed_trailing_ms = round((n - end_idx) * 1000.0 / sample_rate, 2)
    if trimmed_leading_ms > 500.0:
        flags.append("trimmed_excessive_leading")

    effective_fade_out_ms = max(cfg.fade_out_ms, 30.0) if capped else cfg.fade_out_ms
    trimmed = _apply_raised_cosine_fades(trimmed, sample_rate, cfg.fade_in_ms, effective_fade_out_ms)

    meta = {
        "trimmed_leading_ms": trimmed_leading_ms,
        "trimmed_trailing_ms": trimmed_trailing_ms,
        "capped": capped,
    }
    return trimmed, meta, flags


def convert_channels(data: np.ndarray, profile: str, explicit_channels: int | None) -> tuple[np.ndarray, list[str]]:
    flags: list[str] = []
    cur_ch = data.shape[1]
    if explicit_channels is not None:
        target_ch = explicit_channels
    elif profile == "sfx_3d":
        target_ch = 1
    elif profile == "sfx_2d":
        target_ch = cur_ch
    else:
        raise ValueError(f"Unsupported profile {profile!r}: expected 'sfx_3d' or 'sfx_2d'.")

    if target_ch == cur_ch:
        return data, flags

    if target_ch == 1:
        mono = np.mean(data, axis=1, keepdims=True, dtype=np.float64).astype(np.float32)
        ch_rms = np.sqrt(np.mean(data.astype(np.float64) ** 2, axis=0))
        max_ch_rms = float(np.max(ch_rms)) if ch_rms.size else 0.0
        mono_rms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2))) if mono.size else 0.0
        if max_ch_rms > 1e-6 and mono_rms < 0.5 * max_ch_rms:
            flags.append("mono_phase_cancellation")
        return mono, flags

    if target_ch == 2 and cur_ch == 1:
        return np.repeat(data, 2, axis=1), flags

    raise ValueError(f"Cannot convert {cur_ch} channels to {target_ch} channels.")


def resample_audio(data: np.ndarray, src_sr: int, dst_sr: int) -> tuple[np.ndarray, int]:
    if src_sr == dst_sr or data.shape[0] == 0:
        return data, src_sr
    g = math.gcd(dst_sr, src_sr)
    up = dst_sr // g
    down = src_sr // g
    resampled = signal.resample_poly(data, up, down, axis=0).astype(np.float32)
    return resampled, dst_sr


def normalize_peak(data: np.ndarray, target_peak_db: float, skip_if_empty: bool) -> tuple[np.ndarray, float]:
    if data.size == 0:
        return data, -120.0
    peak = float(np.max(np.abs(data)))
    if skip_if_empty or peak <= 1e-9:
        return np.clip(data, -1.0, 1.0), round(_linear_to_db(peak), 2)
    target_lin = min(1.0, _db_to_linear(target_peak_db))
    gain = target_lin / peak
    out = np.clip(data * gain, -1.0, 1.0).astype(np.float32)
    final_peak = float(np.max(np.abs(out)))
    return out, round(_linear_to_db(final_peak), 2)


def process_file(in_path: Path, out_path: Path, cfg: ProcessConfig) -> dict[str, Any]:
    """Run full DSP cleanup and Godot PCM_16 WAV export on a single audio file."""
    raw, src_sr = read_audio(in_path)
    src_channels = int(raw.shape[1])
    src_duration = round(raw.shape[0] / float(src_sr), 4) if src_sr > 0 else 0.0
    orig_peak = float(np.max(np.abs(raw))) if raw.size else 0.0
    orig_peak_db = round(_linear_to_db(orig_peak), 2)

    flags: list[str] = []
    cleaned = remove_dc_and_rumble(raw, src_sr, cfg.highpass_hz)
    trimmed, trim_meta, trim_flags = trim_silence(cleaned, src_sr, cfg)
    flags.extend(trim_flags)

    ch_converted, ch_flags = convert_channels(trimmed, cfg.profile, cfg.channels)
    flags.extend(ch_flags)

    target_sr = src_sr if cfg.keep_sample_rate else cfg.sample_rate
    resampled, final_sr = resample_audio(ch_converted, src_sr, target_sr)

    is_empty = "empty_or_too_quiet" in flags
    normalized, final_peak_db = normalize_peak(resampled, cfg.target_peak_db, skip_if_empty=is_empty)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), normalized, final_sr, subtype="PCM_16")

    final_duration = round(normalized.shape[0] / float(final_sr), 4) if final_sr > 0 else 0.0
    return {
        "input_file": str(in_path),
        "output_file": str(out_path),
        "profile": cfg.profile,
        "input_sample_rate": src_sr,
        "output_sample_rate": final_sr,
        "input_channels": src_channels,
        "output_channels": int(normalized.shape[1]),
        "subtype": "PCM_16",
        "input_duration_sec": src_duration,
        "output_duration_sec": final_duration,
        "trimmed_leading_ms": trim_meta["trimmed_leading_ms"],
        "trimmed_trailing_ms": trim_meta["trimmed_trailing_ms"],
        "input_peak_dbfs": orig_peak_db,
        "output_peak_dbfs": final_peak_db,
        "size_bytes": out_path.stat().st_size,
        "sha256": _sha256_file(out_path),
        "qc_flags": flags,
    }


def load_manifest_overrides(manifest_path: Path | None) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """
    Load per-file and per-job-id overrides from either:
      - an input job manifest (`sfx_jobs.json` with `jobs: [...]`)
      - a Colab raw output manifest (`<batch>_raw_manifest.json` with `clips: [...]`)
    Returns (by_filename, by_job_id).
    """
    if manifest_path is None:
        return {}, {}
    payload = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    by_filename: dict[str, dict[str, Any]] = {}
    by_job_id: dict[str, dict[str, Any]] = {}

    if isinstance(payload, list):
        entries = payload
    elif isinstance(payload, dict):
        if "clips" in payload and isinstance(payload["clips"], list):
            for clip in payload["clips"]:
                if isinstance(clip, dict):
                    fname = str(clip.get("filename", "")).strip()
                    jid = str(clip.get("job_id", "")).strip()
                    if fname:
                        by_filename[fname] = clip
                    if jid and jid not in by_job_id:
                        by_job_id[jid] = clip
        entries = payload.get("jobs", []) if isinstance(payload.get("jobs"), list) else []
    else:
        entries = []

    for job in entries:
        if isinstance(job, dict) and job.get("id"):
            by_job_id[str(job["id"])] = job

    return by_filename, by_job_id


def resolve_clip_config(
    in_path: Path,
    base_cfg: ProcessConfig,
    by_filename: dict[str, dict[str, Any]],
    by_job_id: dict[str, dict[str, Any]],
    force_profile: bool = False,
) -> tuple[ProcessConfig, str | None]:
    """Match a clip file to manifest metadata by exact filename or `<job_id>_vNN` stem."""
    override = by_filename.get(in_path.name)
    matched_id: str | None = None
    if override is not None:
        matched_id = str(override.get("job_id") or override.get("id") or in_path.stem)
    else:
        stem = in_path.stem
        if stem in by_job_id:
            override = by_job_id[stem]
            matched_id = stem
        else:
            m = VARIANT_SUFFIX_RE.match(stem)
            if m and m.group("base") in by_job_id:
                override = by_job_id[m.group("base")]
                matched_id = m.group("base")

    if not override:
        return base_cfg, None

    cfg_dict = asdict(base_cfg)
    if not force_profile and override.get("profile") in ("sfx_3d", "sfx_2d"):
        cfg_dict["profile"] = str(override["profile"])
    if override.get("max_duration_sec") is not None and base_cfg.max_duration_sec is None:
        cfg_dict["max_duration_sec"] = float(override["max_duration_sec"])
    if override.get("target_peak_db") is not None:
        cfg_dict["target_peak_db"] = float(override["target_peak_db"])

    return ProcessConfig(**cfg_dict), matched_id


def process_directory(
    in_dir: Path,
    out_dir: Path,
    base_cfg: ProcessConfig,
    manifest_path: Path | None = None,
    recursive: bool = False,
    force_profile: bool = False,
) -> dict[str, Any]:
    """Batch-process all supported audio files in a directory into Godot-spec PCM_16 WAVs."""
    if not in_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {in_dir}")

    by_filename, by_job_id = load_manifest_overrides(manifest_path)
    iterator = in_dir.rglob("*") if recursive else in_dir.iterdir()
    audio_files = sorted(p for p in iterator if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS)

    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    flagged_count = 0

    for src in audio_files:
        rel = src.relative_to(in_dir)
        dst = (out_dir / rel).with_suffix(".wav")
        clip_cfg, matched_id = resolve_clip_config(
            src,
            base_cfg,
            by_filename=by_filename,
            by_job_id=by_job_id,
            force_profile=force_profile,
        )
        rec = process_file(src, dst, clip_cfg)
        if matched_id:
            rec["matched_job_id"] = matched_id
        if rec["qc_flags"]:
            flagged_count += 1
        results.append(rec)

    report = {
        "ok": True,
        "in_dir": str(in_dir),
        "out_dir": str(out_dir),
        "manifest": str(manifest_path) if manifest_path else None,
        "processed_count": len(results),
        "flagged_count": flagged_count,
        "defaults": asdict(base_cfg),
        "clips": results,
    }
    report_path = out_dir / "process_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    report["report_path"] = str(report_path)
    return report
