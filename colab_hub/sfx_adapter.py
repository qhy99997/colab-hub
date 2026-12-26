"""Adapter integrating bundled toolkits/colab-sfx into colab-hub."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from . import transport


def compute_sync_digest(sfx_root: Path) -> str:
    h = hashlib.sha256()
    d = sfx_root / "colab"
    if d.is_dir():
        for f in sorted(d.iterdir()):
            if f.is_file() and f.suffix == ".py":
                h.update(f"colab/{f.name}:".encode("utf-8"))
                h.update(f.read_bytes())
    return h.hexdigest()[:16]


def sync_scripts(colab_url: str, token: str, sfx_root: Path, remote_root: str = "content/colab-sfx") -> dict[str, Any]:
    d = sfx_root / "colab"
    if not d.is_dir():
        raise FileNotFoundError(f"colab-sfx directory missing: {d}")
    uploaded: list[str] = []
    for f in sorted(d.iterdir()):
        if f.is_file() and f.suffix == ".py":
            remote = f"{remote_root.strip('/')}/colab/{f.name}"
            transport.upload_file(colab_url, token, f, remote)
            uploaded.append(remote)
    return {"ok": True, "count": len(uploaded), "files": uploaded}


def resolve_hf_token(params: dict[str, Any], transient_hf_token: str | None = None) -> str | None:
    """Resolve HF token from explicit token file (fail-fast if invalid), transient caller env, daemon env, or local HF cache."""
    tf = params.get("hf_token_file")
    if tf is not None and str(tf).strip():
        p = Path(str(tf))
        if not p.is_file():
            raise FileNotFoundError(f"Explicit hf_token_file not found: {p}")
        val = p.read_text(encoding="utf-8-sig").strip()
        if not val:
            raise ValueError(f"Explicit hf_token_file is empty: {p}")
        return val

    if transient_hf_token and transient_hf_token.strip():
        return transient_hf_token.strip()

    env_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if env_tok and env_tok.strip():
        return env_tok.strip()

    local_cache = Path.home() / ".cache" / "huggingface" / "token"
    if local_cache.is_file():
        val = local_cache.read_text(encoding="utf-8-sig").strip()
        if val:
            return val
    return None


SFX_REMOTE_VENV_DIR = "/content/colab-sfx/.venv"
SFX_REMOTE_PYTHON = f"{SFX_REMOTE_VENV_DIR}/bin/python"


def prepare_and_upload_manifest(
    colab_url: str,
    token: str,
    job_id: str,
    params: dict[str, Any],
    *,
    transient_hf_token: str | None = None,
    remote_python: str = SFX_REMOTE_PYTHON,
) -> tuple[list[str], str, list[str], list[str]]:
    """
    Upload SFX manifest JSON preserving its filename stem so `batch_name` always matches `sfx_job_runner.py`.
    Returns: (cmd_argv, remote_raw_manifest_rel_path, chmod_600_abs_paths, cleanup_abs_paths).
    """
    manifest_local = Path(str(params["manifest_path"]))
    if not manifest_local.is_file():
        raise FileNotFoundError(f"SFX manifest file not found: {manifest_local}")

    raw_data = json.loads(manifest_local.read_text(encoding="utf-8-sig"))
    batch_name = (
        str(raw_data.get("batch_name") or manifest_local.stem)
        if isinstance(raw_data, dict)
        else manifest_local.stem
    )

    # Preserve `manifest_local.name` inside a job-scoped directory so `manifest_path.stem` matches `manifest_local.stem`!
    remote_manifest_in = f"content/colab-sfx/jobs/{job_id}/{manifest_local.name}"
    transport.upload_file(colab_url, token, manifest_local, remote_manifest_in)

    remote_out_dir = f"/content/colab-sfx/output/{job_id}"
    cmd: list[str] = [
        remote_python,
        "/content/colab-sfx/colab/sfx_job_runner.py",
        "batch",
        "--manifest",
        f"/{remote_manifest_in}",
        "--out-dir",
        remote_out_dir,
    ]
    if params.get("model"):
        cmd.extend(["--model", str(params["model"])])
    if params.get("only"):
        cmd.extend(["--only", str(params["only"])])

    chmod_600_files: list[str] = []
    cleanup_files: list[str] = []
    hf_token = resolve_hf_token(params, transient_hf_token=transient_hf_token)
    if hf_token:
        remote_hf = f"content/colab-sfx/jobs/{job_id}/.hf_token"
        transport.put_text(colab_url, token, hf_token, remote_hf)
        abs_hf = f"/{remote_hf}"
        cmd.extend(["--hf-token-file", abs_hf])
        chmod_600_files.append(abs_hf)
        cleanup_files.append(abs_hf)

    remote_raw_manifest = f"content/colab-sfx/output/{job_id}/{batch_name}_raw_manifest.json"
    return cmd, remote_raw_manifest, chmod_600_files, cleanup_files


def download_and_optional_process(
    colab_url: str,
    token: str,
    sfx_root: Path,
    remote_raw_manifest: str,
    raw_dir: Path,
    out_dir: Path | None = None,
    profile: str = "sfx_3d",
    sample_rate: int = 48000,
    keep_sample_rate: bool = False,
    force_profile: bool = False,
) -> dict[str, Any]:
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    local_manifest = raw_dir / Path(remote_raw_manifest).name
    transport.download_file(colab_url, token, remote_raw_manifest, local_manifest)
    manifest = json.loads(local_manifest.read_text(encoding="utf-8-sig"))

    downloaded: list[str] = []
    for clip in manifest.get("clips", []):
        rpath = clip.get("remote_path")
        if not rpath:
            continue
        dst = raw_dir / Path(rpath).name
        transport.download_file(colab_url, token, rpath, dst)
        downloaded.append(str(dst))

    result: dict[str, Any] = {
        "raw_manifest": str(local_manifest),
        "downloaded_count": len(downloaded),
        "raw_files": downloaded,
    }

    if out_dir is not None:
        sfx_cli = sfx_root / "client" / "sfx_client.py"
        if not sfx_cli.is_file():
            raise FileNotFoundError(
                f"colab-sfx local processor CLI missing (expected {sfx_cli})."
            )
        win_venv_py = sfx_root / ".venv" / "Scripts" / "python.exe"
        posix_venv_py = sfx_root / ".venv" / "bin" / "python"
        if win_venv_py.is_file():
            sfx_py = win_venv_py
        elif posix_venv_py.is_file():
            sfx_py = posix_venv_py
        else:
            sfx_py = Path(sys.executable)

        proc_cmd = [
            str(sfx_py),
            str(sfx_cli),
            "process",
            "--in-dir",
            str(raw_dir),
            "--out-dir",
            str(out_dir),
            "--manifest",
            str(local_manifest),
            "--profile",
            profile,
        ]
        if keep_sample_rate:
            proc_cmd.append("--keep-sample-rate")
        else:
            proc_cmd.extend(["--sample-rate", str(sample_rate)])
        if force_profile:
            proc_cmd.append("--force-profile")

        sub_env = os.environ.copy()
        sub_env["PYTHONUTF8"] = "1"
        sub_env["PYTHONIOENCODING"] = "utf-8"
        cp = subprocess.run(
            proc_cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=sub_env,
            timeout=300,
        )
        if cp.returncode != 0:
            raise RuntimeError(f"Local sfx_client process failed ({cp.returncode}): {cp.stderr or cp.stdout}")
        result["process"] = transport.extract_json_object(cp.stdout)
        result["out_dir"] = str(out_dir)

    return result
