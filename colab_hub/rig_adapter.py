"""Adapter integrating bundled toolkits/colab-rig into colab-hub."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from . import transport

RIG_REMOTE_ROOT = "content/colab-rig"
RIG_REMOTE_VENV_DIR = "/content/colab-rig/.venv"
RIG_REMOTE_PYTHON = f"{RIG_REMOTE_VENV_DIR}/bin/python"

VALID_ENGINES = frozenset({"skintokens"})
VALID_MODES = frozenset({"full", "skin_only"})
VALID_SKELETON_CLS = frozenset({"auto", "articulation", "vroid", "mixamo"})
SUPPORTED_MESH_EXTS = frozenset({".glb", ".fbx", ".obj"})
SAFE_PREFIX_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]{0,95}$")


def sanitize_prefix(prefix: str) -> str:
    """Validate and return a safe filename prefix (rejects path traversal and separators)."""
    val = str(prefix or "").strip()
    if not val or "/" in val or "\\" in val or ".." in val or not SAFE_PREFIX_RE.match(val):
        raise ValueError(
            f"Invalid rig prefix {prefix!r}: must match {SAFE_PREFIX_RE.pattern} with no path separators."
        )
    return val


def parse_seeds_param(raw: Any) -> list[int]:
    """Parse `seeds` from a list of ints or comma-separated string."""
    if isinstance(raw, list):
        vals = [int(x) for x in raw]
    elif isinstance(raw, str):
        vals = [int(part.strip()) for part in raw.split(",") if part.strip()]
    else:
        raise ValueError(f"Unsupported seeds parameter: {raw!r}")
    out: list[int] = []
    seen: set[int] = set()
    for v in vals:
        if v not in seen:
            seen.add(v)
            out.append(v)
    if not out:
        raise ValueError("`seeds` cannot be empty.")
    return out


def compute_sync_digest(rig_root: Path) -> str:
    """Compute a deterministic digest of all `toolkits/colab-rig/colab/*.py` scripts."""
    h = hashlib.sha256()
    d = Path(rig_root) / "colab"
    if d.is_dir():
        for f in sorted(d.iterdir()):
            if f.is_file() and f.suffix == ".py":
                h.update(f"colab/{f.name}:".encode("utf-8"))
                h.update(f.read_bytes())
    return h.hexdigest()[:16]


def sync_scripts(
    colab_url: str,
    token: str,
    rig_root: Path,
    remote_root: str = RIG_REMOTE_ROOT,
) -> dict[str, Any]:
    """Upload all `colab/*.py` runner/bootstrap/shim scripts to the Colab runtime."""
    d = Path(rig_root) / "colab"
    if not d.is_dir():
        raise FileNotFoundError(f"colab-rig directory missing: {d}")
    uploaded: list[str] = []
    for f in sorted(d.iterdir()):
        if f.is_file() and f.suffix == ".py":
            remote = f"{remote_root.strip('/')}/colab/{f.name}"
            transport.upload_file(colab_url, token, f, remote)
            uploaded.append(remote)
    return {"ok": True, "count": len(uploaded), "files": uploaded}


def validate_rig_params(params: dict[str, Any]) -> dict[str, Any]:
    """Validate rig job parameters early before occupying a GPU queue slot."""
    raw_input = params.get("input_path") or params.get("input")
    if not raw_input:
        raise ValueError("`input_path` (or `input`) is required for rig jobs.")
    in_path = Path(str(raw_input))
    if not in_path.is_file():
        raise FileNotFoundError(f"Input mesh not found: {in_path}")
    if in_path.suffix.lower() not in SUPPORTED_MESH_EXTS:
        raise ValueError(
            f"Unsupported input mesh extension {in_path.suffix!r}; allowed: {sorted(SUPPORTED_MESH_EXTS)}"
        )

    if not params.get("out_dir"):
        raise ValueError("`out_dir` is required for rig jobs.")

    prefix = sanitize_prefix(str(params.get("prefix") or in_path.stem))

    engine = str(params.get("engine") or "skintokens").strip().lower()
    if engine not in VALID_ENGINES:
        raise ValueError(f"Unsupported engine {engine!r}; allowed: {sorted(VALID_ENGINES)}")

    mode = str(params.get("mode") or "full").strip().lower()
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; allowed: {sorted(VALID_MODES)}")

    skeleton_cls = str(params.get("skeleton_cls") or "auto").strip().lower()
    if skeleton_cls not in VALID_SKELETON_CLS:
        raise ValueError(f"Unsupported skeleton_cls {skeleton_cls!r}; allowed: {sorted(VALID_SKELETON_CLS)}")

    max_inf = int(params.get("max_influences", 4))
    if max_inf < 1 or max_inf > 16:
        raise ValueError(f"`max_influences` must be between 1 and 16, got {max_inf}")

    normalized = dict(params)
    normalized["input_path"] = str(in_path)
    normalized["prefix"] = prefix
    normalized["engine"] = engine
    normalized["mode"] = mode
    normalized["skeleton_cls"] = skeleton_cls
    normalized["max_influences"] = max_inf
    if normalized.get("seeds") is not None:
        normalized["seeds"] = parse_seeds_param(normalized["seeds"])
    return normalized


def prepare_and_upload_rig_job(
    colab_url: str,
    token: str,
    job_id: str,
    params: dict[str, Any],
    *,
    remote_python: str = RIG_REMOTE_PYTHON,
) -> tuple[list[str], str, list[str]]:
    """
    Upload the input mesh into a job-isolated directory (auto-chunking >25 MB via
    `transport.upload_file_chunked`) and assemble the `rig_job_runner.py run` argv.

    Returns: `(cmd_argv, remote_manifest_rel_path, reassemble_abs_paths)`.
    """
    norm = validate_rig_params(params)
    in_local = Path(norm["input_path"])
    prefix = norm["prefix"]

    remote_input_rel = f"{RIG_REMOTE_ROOT}/jobs/{job_id}/{in_local.name}"
    up_res = transport.upload_file_chunked(colab_url, token, in_local, remote_input_rel)
    reassemble_paths: list[str] = []
    if up_res.get("chunked"):
        reassemble_paths.append(f"/{remote_input_rel}")

    remote_out_rel = f"{RIG_REMOTE_ROOT}/output/{job_id}"
    remote_out_abs = f"/{remote_out_rel}"

    cmd: list[str] = [
        remote_python,
        f"/{RIG_REMOTE_ROOT}/colab/rig_job_runner.py",
        "run",
        "--input",
        f"/{remote_input_rel}",
        "--out-dir",
        remote_out_abs,
        "--prefix",
        prefix,
        "--engine",
        norm["engine"],
        "--mode",
        norm["mode"],
        "--skeleton-cls",
        norm["skeleton_cls"],
        "--max-influences",
        str(norm["max_influences"]),
    ]

    if norm.get("preserve_textures", True):
        cmd.append("--preserve-textures")
    else:
        cmd.append("--no-preserve-textures")

    if norm.get("voxel_postprocess", True):
        cmd.append("--voxel-postprocess")
    else:
        cmd.append("--no-voxel-postprocess")

    if norm.get("seed") is not None:
        cmd.extend(["--seed", str(int(norm["seed"]))])
    if norm.get("seeds"):
        cmd.extend(["--seeds", ",".join(str(int(s)) for s in norm["seeds"])])
    if norm.get("num_beams") is not None:
        cmd.extend(["--num-beams", str(int(norm["num_beams"]))])
    if norm.get("top_k") is not None:
        cmd.extend(["--top-k", str(int(norm["top_k"]))])
    if norm.get("top_p") is not None:
        cmd.extend(["--top-p", str(float(norm["top_p"]))])
    if norm.get("temperature") is not None:
        cmd.extend(["--temperature", str(float(norm["temperature"]))])
    if norm.get("repetition_penalty") is not None:
        cmd.extend(["--repetition-penalty", str(float(norm["repetition_penalty"]))])
    if norm.get("export_fbx"):
        cmd.append("--export-fbx")
    if norm.get("no_flash_attn"):
        cmd.append("--no-flash-attn")

    remote_manifest_rel = f"{remote_out_rel}/{prefix}_rig_manifest.json"
    return cmd, remote_manifest_rel, reassemble_paths


def download_rig_outputs(
    colab_url: str,
    token: str,
    remote_manifest: str,
    out_dir: Path,
) -> dict[str, Any]:
    """Download `<prefix>_rig_manifest.json`, `<prefix>_rigged.glb`, optional FBX, and candidates via 8 MB Range chunks."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    local_manifest = out_dir / Path(remote_manifest).name
    transport.download_file(colab_url, token, remote_manifest, local_manifest)
    manifest = json.loads(local_manifest.read_text(encoding="utf-8-sig"))

    downloaded_files: list[str] = [str(local_manifest)]
    downloaded_remote: set[str] = {remote_manifest.lstrip("/")}

    def _pull_optional(remote_path: str | None) -> str | None:
        if not remote_path:
            return None
        rel = str(remote_path).lstrip("/")
        dst = out_dir / Path(rel).name
        if rel not in downloaded_remote:
            transport.download_file(colab_url, token, rel, dst)
            downloaded_remote.add(rel)
            downloaded_files.append(str(dst))
        return str(dst)

    local_glb = _pull_optional(manifest.get("output_glb_remote") or manifest.get("output_glb"))
    local_fbx = _pull_optional(manifest.get("output_fbx_remote") or manifest.get("output_fbx"))

    local_candidates: list[dict[str, Any]] = []
    for cand in manifest.get("candidates") or []:
        c_glb = _pull_optional(cand.get("output_glb_remote") or cand.get("output_glb"))
        c_fbx = _pull_optional(cand.get("output_fbx_remote") or cand.get("output_fbx"))
        local_candidates.append(
            {
                "index": cand.get("index"),
                "seed": cand.get("seed"),
                "rigged_glb": c_glb,
                "skeleton_fbx": c_fbx,
                "joint_count": cand.get("joint_count"),
            }
        )

    result: dict[str, Any] = {
        "manifest": str(local_manifest),
        "rigged_glb": local_glb,
        "skeleton_fbx": local_fbx,
        "downloaded_files": downloaded_files,
        "engine": manifest.get("engine"),
        "mode": manifest.get("mode"),
        "skeleton_cls": manifest.get("skeleton_cls"),
        "attention_backend": manifest.get("attention_backend"),
        "joint_count": manifest.get("joint_count"),
        "bone_names": manifest.get("bone_names"),
        "has_textures": manifest.get("has_textures"),
        "integrity": manifest.get("integrity"),
        "warnings": manifest.get("warnings") or [],
    }
    if local_candidates:
        result["candidates"] = local_candidates
    return result
