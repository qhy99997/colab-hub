"""
Google Colab batch text-to-SFX runner for stable-audio-open-small / stable-audio-open-1.0.

Subcommands:
  doctor  Check GPU/CPU hardware, stable-audio-tools importability, disk space, and HF auth status.
  batch   Generate multi-variant raw WAV files from a JSON job manifest and write a raw manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import math
import os
import re
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_MODEL = "stabilityai/stable-audio-open-small"

MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "stabilityai/stable-audio-open-small": {
        "steps": 8,
        "cfg_scale": 1.0,
        "sampler_type": "pingpong",
        "max_seconds": 11.0,
        "uses_seconds_start": False,
    },
    "stabilityai/stable-audio-open-1.0": {
        "steps": 50,
        "cfg_scale": 7.0,
        "sampler_type": "dpmpp-3m-sde",
        "max_seconds": 47.0,
        "uses_seconds_start": True,
    },
}

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]{0,95}$")


@dataclass(frozen=True)
class SfxJobSpec:
    id: str
    prompt: str
    seconds_total: float
    variants: int
    seed: int
    steps: int
    cfg_scale: float
    sampler_type: str
    profile: str
    max_duration_sec: float | None
    target_peak_db: float | None
    negative_prompt: str | None


def get_model_preset(model_id: str) -> dict[str, Any]:
    if model_id in MODEL_PRESETS:
        return dict(MODEL_PRESETS[model_id])
    # Fallback heuristic for custom fine-tunes / mirrors
    if "small" in model_id.lower():
        return dict(MODEL_PRESETS[DEFAULT_MODEL])
    return dict(MODEL_PRESETS["stabilityai/stable-audio-open-1.0"])


def load_batch_manifest(manifest_path: Path, model_override: str | None = None) -> tuple[str, str, list[SfxJobSpec]]:
    """Parse and validate a batch manifest JSON file into normalized SfxJobSpec entries."""
    raw = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if isinstance(raw, list):
        batch_name = manifest_path.stem
        model_id = model_override or DEFAULT_MODEL
        default_variants = 3
        default_seconds = 3.0
        default_profile = "sfx_3d"
        raw_jobs = raw
    elif isinstance(raw, dict):
        batch_name = str(raw.get("batch_name") or manifest_path.stem)
        model_id = model_override or str(raw.get("model") or DEFAULT_MODEL)
        default_variants = int(raw.get("default_variants", 3))
        default_seconds = float(raw.get("default_seconds_total", 3.0))
        default_profile = str(raw.get("default_profile", "sfx_3d"))
        raw_jobs = raw.get("jobs", [])
    else:
        raise ValueError("Manifest JSON must be an object with a 'jobs' list or a JSON array of jobs.")

    if not isinstance(raw_jobs, list) or not raw_jobs:
        raise ValueError("Manifest contains no jobs.")

    preset = get_model_preset(model_id)
    max_seconds = float(preset["max_seconds"])
    seen_ids: set[str] = set()
    jobs: list[SfxJobSpec] = []

    for idx, entry in enumerate(raw_jobs):
        if not isinstance(entry, dict):
            raise ValueError(f"Job at index {idx} must be a JSON object.")
        job_id = str(entry.get("id", "")).strip()
        if not SAFE_ID_RE.match(job_id):
            raise ValueError(f"Invalid job id {job_id!r}: must match {SAFE_ID_RE.pattern}")
        if job_id in seen_ids:
            raise ValueError(f"Duplicate job id in manifest: {job_id!r}")
        seen_ids.add(job_id)

        prompt = str(entry.get("prompt", "")).strip()
        if not prompt:
            raise ValueError(f"Job {job_id!r} has an empty prompt.")

        seconds_total = float(entry.get("seconds_total", default_seconds))
        if seconds_total <= 0.0 or seconds_total > max_seconds:
            raise ValueError(
                f"Job {job_id!r} seconds_total={seconds_total} is outside (0, {max_seconds}] for model {model_id}."
            )

        variants = int(entry.get("variants", default_variants))
        if variants < 1 or variants > 32:
            raise ValueError(f"Job {job_id!r} variants={variants} must be in [1, 32].")

        seed = int(entry.get("seed", 1000 + idx * 100))
        steps = int(entry.get("steps", preset["steps"]))
        cfg_scale = float(entry.get("cfg_scale", preset["cfg_scale"]))
        sampler_type = str(entry.get("sampler_type", preset["sampler_type"]))
        profile = str(entry.get("profile", default_profile))
        if profile not in ("sfx_3d", "sfx_2d"):
            raise ValueError(f"Job {job_id!r} profile={profile!r} must be 'sfx_3d' or 'sfx_2d'.")

        max_duration_raw = entry.get("max_duration_sec")
        max_duration_sec = float(max_duration_raw) if max_duration_raw is not None else None
        target_peak_raw = entry.get("target_peak_db")
        target_peak_db = float(target_peak_raw) if target_peak_raw is not None else None
        negative_prompt = str(entry["negative_prompt"]).strip() if entry.get("negative_prompt") else None

        jobs.append(
            SfxJobSpec(
                id=job_id,
                prompt=prompt,
                seconds_total=seconds_total,
                variants=variants,
                seed=seed,
                steps=steps,
                cfg_scale=cfg_scale,
                sampler_type=sampler_type,
                profile=profile,
                max_duration_sec=max_duration_sec,
                target_peak_db=target_peak_db,
                negative_prompt=negative_prompt,
            )
        )

    return batch_name, model_id, jobs


def build_variant_filename(job_id: str, variant_index: int, total_variants: int) -> str:
    if total_variants <= 1:
        return f"{job_id}.wav"
    return f"{job_id}_v{variant_index:02d}.wav"


def compute_raw_slice_samples(
    total_samples: int,
    sample_rate: int,
    seconds_total: float,
    tail_pad_sec: float,
) -> int:
    """Slice away unused tail padding produced by fixed-window diffusion models while keeping a decay buffer."""
    if tail_pad_sec < 0:
        return total_samples
    target_samples = int(math.ceil((seconds_total + tail_pad_sec) * sample_rate))
    return max(1, min(total_samples, target_samples))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _detect_hf_token(token_file: Path | None = None) -> tuple[bool, str]:
    if token_file and token_file.is_file():
        token_val = token_file.read_text(encoding="utf-8-sig").strip()
        if token_val:
            os.environ["HF_TOKEN"] = token_val
            return True, "token_file"
    if os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"):
        return True, "env"
    cache_token = Path.home() / ".cache" / "huggingface" / "token"
    if cache_token.is_file() and cache_token.stat().st_size > 0:
        return True, "cache_file"
    return False, "missing"


def cmd_doctor(args: argparse.Namespace) -> dict[str, Any]:
    disk = shutil.disk_usage("/content" if Path("/content").exists() else ".")
    hf_ok, hf_source = _detect_hf_token(args.hf_token_file)

    packages: dict[str, str | None] = {}
    for mod_name in ("torch", "torchaudio", "numpy", "einops", "soundfile", "huggingface_hub", "stable_audio_tools"):
        if importlib.util.find_spec(mod_name) is None:
            packages[mod_name] = None
        else:
            try:
                mod = importlib.import_module(mod_name)
                packages[mod_name] = getattr(mod, "__version__", "installed")
            except Exception as exc:  # pragma: no cover
                packages[mod_name] = f"import_error: {type(exc).__name__}: {exc}"

    gpu_info: dict[str, Any] = {"cuda_available": False, "device_name": None, "vram_total_gb": None, "vram_free_gb": None}
    if packages.get("torch") and not str(packages["torch"]).startswith("import_error"):
        import torch  # type: ignore

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            free_b, total_b = torch.cuda.mem_get_info(0)
            gpu_info = {
                "cuda_available": True,
                "device_name": props.name,
                "vram_total_gb": round(total_b / (1024**3), 2),
                "vram_free_gb": round(free_b / (1024**3), 2),
            }

    deps_ok = all(
        packages.get(k) and not str(packages[k]).startswith("import_error")
        for k in ("torch", "einops", "soundfile", "huggingface_hub", "stable_audio_tools")
    )
    return {
        "ok": bool(deps_ok and hf_ok),
        "deps_ready": bool(deps_ok),
        "hf_auth_ready": hf_ok,
        "hf_auth_source": hf_source,
        "python": sys.version.split()[0],
        "cpu_count": os.cpu_count(),
        "disk_free_gb": round(disk.free / (1024**3), 2),
        "gpu": gpu_info,
        "packages": packages,
        "supported_models": list(MODEL_PRESETS.keys()),
    }


def cmd_batch(args: argparse.Namespace) -> dict[str, Any]:
    batch_name, model_id, jobs = load_batch_manifest(args.manifest, model_override=args.model)
    if args.only:
        allowed = {item.strip() for item in args.only.split(",") if item.strip()}
        jobs = [j for j in jobs if j.id in allowed]
        if not jobs:
            raise ValueError(f"No jobs matched --only={args.only!r}")

    hf_ok, _ = _detect_hf_token(args.hf_token_file)
    if not hf_ok:
        raise RuntimeError(
            "Hugging Face token not found. Accept the license for "
            f"{model_id} and set HF_TOKEN (or pass --hf-token-file) before running batch."
        )

    import numpy as np  # type: ignore
    import soundfile as sf  # type: ignore
    import torch  # type: ignore
    from einops import rearrange  # type: ignore
    from stable_audio_tools import get_pretrained_model  # type: ignore
    from stable_audio_tools.inference.generation import generate_diffusion_cond  # type: ignore

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    t_load = time.perf_counter()
    model, model_config = get_pretrained_model(model_id)
    sample_rate = int(model_config["sample_rate"])
    sample_size = int(model_config["sample_size"])
    model = model.to(device)
    if args.dtype == "fp16" and device == "cuda":
        model = model.half()
    elif args.dtype == "bf16" and device == "cuda":
        model = model.to(dtype=torch.bfloat16)
    model.eval()
    load_elapsed = round(time.perf_counter() - t_load, 2)

    out_dir = args.out_dir or (Path("/content/colab-sfx/output") / batch_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    preset = get_model_preset(model_id)

    items: list[dict[str, Any]] = []
    for job in jobs:
        for variant_idx in range(1, job.variants + 1):
            filename = build_variant_filename(job.id, variant_idx, job.variants)
            out_path = out_dir / filename
            seed = job.seed + (variant_idx - 1)

            if out_path.is_file() and not args.overwrite:
                info = sf.info(str(out_path))
                items.append({
                    "job_id": job.id,
                    "variant": variant_idx,
                    "seed": seed,
                    "prompt": job.prompt,
                    "seconds_total": job.seconds_total,
                    "profile": job.profile,
                    "max_duration_sec": job.max_duration_sec,
                    "target_peak_db": job.target_peak_db,
                    "filename": filename,
                    "remote_path": str(out_path).lstrip("/"),
                    "sample_rate": int(info.samplerate),
                    "channels": int(info.channels),
                    "duration_sec": round(info.frames / float(info.samplerate), 4),
                    "sha256": _sha256_file(out_path),
                    "elapsed_sec": 0.0,
                    "skipped": True,
                })
                continue

            t0 = time.perf_counter()
            torch.manual_seed(seed)
            if device == "cuda":
                torch.cuda.manual_seed_all(seed)

            cond_entry: dict[str, Any] = {
                "prompt": job.prompt,
                "seconds_total": job.seconds_total,
            }
            if preset.get("uses_seconds_start"):
                cond_entry["seconds_start"] = 0

            gen_kwargs: dict[str, Any] = {
                "steps": job.steps,
                "cfg_scale": job.cfg_scale,
                "conditioning": [cond_entry],
                "sample_size": sample_size,
                "sampler_type": job.sampler_type,
                "device": device,
                "seed": seed,
            }
            if job.negative_prompt and job.cfg_scale > 1.0:
                neg_entry = dict(cond_entry)
                neg_entry["prompt"] = job.negative_prompt
                gen_kwargs["negative_conditioning"] = [neg_entry]

            with torch.inference_mode():
                output = generate_diffusion_cond(model, **gen_kwargs)

            audio = rearrange(output, "b d n -> d (b n)").to(torch.float32).cpu().numpy()
            if not args.no_slice_raw:
                keep_n = compute_raw_slice_samples(audio.shape[-1], sample_rate, job.seconds_total, args.tail_pad_sec)
                audio = audio[:, :keep_n]

            peak = float(np.max(np.abs(audio))) if audio.size else 0.0
            if peak > 1.0:
                audio = audio / peak
                peak = 1.0
            peak_dbfs = round(20.0 * math.log10(max(peak, 1e-12)), 2)

            # Save 32-bit float WAV so local DSP performs all trimming/resampling/quantization cleanly once.
            sf.write(str(out_path), audio.T, sample_rate, subtype="FLOAT")
            elapsed = round(time.perf_counter() - t0, 3)

            items.append({
                "job_id": job.id,
                "variant": variant_idx,
                "seed": seed,
                "prompt": job.prompt,
                "seconds_total": job.seconds_total,
                "profile": job.profile,
                "max_duration_sec": job.max_duration_sec,
                "target_peak_db": job.target_peak_db,
                "filename": filename,
                "remote_path": str(out_path).lstrip("/"),
                "sample_rate": sample_rate,
                "channels": int(audio.shape[0]),
                "duration_sec": round(audio.shape[1] / float(sample_rate), 4),
                "peak_dbfs": peak_dbfs,
                "sha256": _sha256_file(out_path),
                "elapsed_sec": elapsed,
                "skipped": False,
            })

    manifest_out = out_dir / f"{batch_name}_raw_manifest.json"
    result = {
        "ok": True,
        "batch_name": batch_name,
        "model": model_id,
        "device": device,
        "dtype": args.dtype,
        "model_load_sec": load_elapsed,
        "out_dir": str(out_dir),
        "raw_manifest_remote": str(manifest_out).lstrip("/"),
        "clip_count": len(items),
        "clips": items,
    }
    manifest_out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Colab SFX runner for stable-audio-open-small.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Check runtime GPU/CPU, packages, and HF auth status.")
    p_doc.add_argument("--hf-token-file", type=Path, default=None, help="Optional path to a file containing HF token.")

    p_batch = sub.add_parser("batch", help="Generate raw SFX WAV variants from a JSON manifest.")
    p_batch.add_argument("--manifest", type=Path, required=True, help="Path to sfx_jobs.json.")
    p_batch.add_argument("--out-dir", type=Path, default=None, help="Remote output directory for raw WAVs.")
    p_batch.add_argument("--model", type=str, default=None, help="Override Hugging Face model repo ID.")
    p_batch.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p_batch.add_argument("--dtype", choices=("fp32", "fp16", "bf16"), default="fp32")
    p_batch.add_argument("--tail-pad-sec", type=float, default=1.0, help="Extra decay buffer kept past seconds_total.")
    p_batch.add_argument("--no-slice-raw", action="store_true", help="Keep full model window without coarse slicing.")
    p_batch.add_argument("--overwrite", action="store_true", help="Regenerate existing output files.")
    p_batch.add_argument("--only", type=str, default=None, help="Comma-separated job IDs to run.")
    p_batch.add_argument("--hf-token-file", type=Path, default=None, help="Optional path to a file containing HF token.")

    args = parser.parse_args(argv)
    if args.command == "doctor":
        out = cmd_doctor(args)
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0 if out["ok"] else 1
    if args.command == "batch":
        out = cmd_batch(args)
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
