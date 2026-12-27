"""Idempotent Google Colab environment bootstrapper for colab-rig (SkinTokens / TokenRig).

Installs dependencies inside an isolated Python 3.11 virtual environment (`/content/colab-rig/.venv`)
so `bpy>=4.2`, `transformers>=4.57`, and `diffusers>=0.35` never conflict with ComfyUI or colab-sfx.
Never installs `spconv`, `torch_scatter`, `torch_cluster`, or `pyrender`, and never triggers
source compilation of `flash-attn` (prebuilt binary wheels only, with automatic SDPA fallback).

Usage:
  /content/colab-rig/.venv/bin/python /content/colab-rig/colab/bootstrap_rig.py [--check-only]
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import sdpa_shim  # noqa: E402

SKINTOKENS_REPO = "https://github.com/VAST-AI-Research/SkinTokens.git"
VERIFIED_SKINTOKENS_COMMIT = "273b691d35989d71cd17ff2895fdc735097b92d1"

DEFAULT_REPO_DIR = Path("/content/SkinTokens")
DEFAULT_VENV_DIR = Path("/content/colab-rig/.venv")
DEFAULT_BACKEND_MARKER = Path("/content/colab-rig/attention_backend.json")

HF_MODEL_REPO = "VAST-AI/SkinTokens"
REQUIRED_MODEL_FILES: tuple[str, ...] = (
    "experiments/articulation_xl_quantization_256_token_4/grpo_1400.ckpt",
    "experiments/skin_vae_2_10_32768/last.ckpt",
)

LLM_CONFIG_REPO = "Qwen/Qwen3-0.6B"
LLM_CONFIG_SUBDIR = "models/Qwen3-0.6B"
LLM_IGNORE_PATTERNS: tuple[str, ...] = ("*.bin", "*.safetensors", "*.pt", "*.pth", "*.gguf")

# Explicitly excluded native extension packages (not needed by SkinTokens and prone to ABI failure).
FORBIDDEN_NATIVE_PACKAGES: tuple[str, ...] = (
    "spconv",
    "torch_scatter",
    "torch_cluster",
    "pyrender",
)

# Runtime dependencies required by SkinTokens inference (`src/*` and `bpy_server.py`).
CORE_REQUIREMENTS: tuple[str, ...] = (
    "transformers>=4.57.0,<5.0.0",
    "diffusers>=0.35.0,<0.37.0",
    "python-box",
    "einops",
    "omegaconf",
    "lightning",
    "addict",
    "fast-simplification",
    "bpy>=4.2",
    "trimesh",
    "open3d",
    "huggingface_hub",
    "numpy>=1.26.0",
    "scipy",
    "requests",
    "bottle",
    "tornado",
    "tqdm",
)

REQUIRED_IMPORT_MODULES: tuple[str, ...] = (
    "torch",
    "transformers",
    "diffusers",
    "einops",
    "omegaconf",
    "lightning",
    "bpy",
    "trimesh",
    "open3d",
    "huggingface_hub",
    "numpy",
    "scipy",
    "bottle",
    "tornado",
    "requests",
)

PYTORCH_CUDA_INDEX_MAP: dict[str, str] = {
    "cu128": "https://download.pytorch.org/whl/cu128",
    "cu126": "https://download.pytorch.org/whl/cu126",
    "cu124": "https://download.pytorch.org/whl/cu124",
    "cu121": "https://download.pytorch.org/whl/cu121",
}


def detect_cuda_wheel_tag() -> str:
    """Detect best PyTorch CUDA wheel index tag from `nvidia-smi` (defaults to `cu124`)."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return "cu124"
    try:
        out = subprocess.check_output([smi], text=True, stderr=subprocess.STDOUT, timeout=10)
        m = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", out)
        if m:
            major, minor = int(m.group(1)), int(m.group(2))
            if (major, minor) >= (12, 8):
                return "cu128"
            if (major, minor) >= (12, 6):
                return "cu126"
            if (major, minor) >= (12, 4):
                return "cu124"
            if (major, minor) >= (12, 1):
                return "cu121"
    except Exception:
        pass
    return "cu124"


def _find_uv_binary() -> str | None:
    found = shutil.which("uv")
    if found:
        return found
    for candidate in (Path.home() / ".local" / "bin" / "uv", Path("/usr/local/bin/uv")):
        if candidate.is_file():
            return str(candidate)
    return None


def build_pip_install_cmd(
    packages: list[str],
    *,
    python_exe: str | None = None,
    uv_bin: str | None = None,
    extra_args: list[str] | None = None,
) -> list[str]:
    """Build a `uv pip install` or `python -m pip install` command."""
    py = python_exe or sys.executable
    extra = list(extra_args or [])
    if uv_bin:
        return [uv_bin, "pip", "install", "--python", py, *extra, *packages]
    return [py, "-m", "pip", "install", "-q", *extra, *packages]


def build_flash_attn_wheel_cmd(
    *,
    python_exe: str | None = None,
    uv_bin: str | None = None,
) -> list[str]:
    """Build a binary-only flash-attn wheel install command that forbids source compilation."""
    py = python_exe or sys.executable
    if uv_bin:
        return [uv_bin, "pip", "install", "--python", py, "--only-binary=flash-attn", "flash-attn"]
    return [py, "-m", "pip", "install", "-q", "--only-binary=flash-attn", "--no-build-isolation", "flash-attn"]


def _git_head_sha(repo_dir: Path) -> str | None:
    if not (repo_dir / ".git").exists():
        return None
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=10,
        ).strip()
    except Exception:
        return None


def check_weights_status(repo_dir: Path) -> dict[str, Any]:
    """Verify presence and non-zero size of required checkpoints and Qwen3-0.6B config."""
    checkpoints: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    for rel in REQUIRED_MODEL_FILES:
        p = repo_dir / rel
        ok = p.is_file() and p.stat().st_size > 0
        checkpoints[rel] = {
            "path": str(p),
            "exists": ok,
            "size_mb": round(p.stat().st_size / (1024 * 1024), 2) if ok else 0.0,
        }
        if not ok:
            missing.append(rel)

    llm_cfg = repo_dir / LLM_CONFIG_SUBDIR / "config.json"
    llm_ok = llm_cfg.is_file() and llm_cfg.stat().st_size > 0
    if not llm_ok:
        missing.append(f"{LLM_CONFIG_SUBDIR}/config.json")

    return {
        "ready": len(missing) == 0,
        "checkpoints": checkpoints,
        "llm_config_ready": llm_ok,
        "llm_config_path": str(llm_cfg),
        "missing": missing,
    }


def check_environment(
    repo_dir: Path = DEFAULT_REPO_DIR,
    backend_marker: Path = DEFAULT_BACKEND_MARKER,
) -> dict[str, Any]:
    """Inspect runtime hardware, isolated Python packages, SkinTokens checkout, and cached weights."""
    packages: dict[str, str | None] = {}
    for mod_name in REQUIRED_IMPORT_MODULES:
        spec = importlib.util.find_spec(mod_name)
        if spec is None:
            packages[mod_name] = None
            continue
        try:
            mod = importlib.import_module(mod_name)
            packages[mod_name] = getattr(mod, "__version__", "installed")
        except Exception as exc:  # pragma: no cover - defensive on broken Colab envs
            packages[mod_name] = f"import_error: {type(exc).__name__}: {exc}"

    gpu_info: dict[str, Any] = {
        "cuda_available": False,
        "device_name": None,
        "vram_total_gb": None,
        "vram_free_gb": None,
        "cuda_version": None,
    }
    if packages.get("torch") and not str(packages["torch"]).startswith("import_error"):
        try:
            import torch  # type: ignore

            gpu_info["cuda_version"] = getattr(torch.version, "cuda", None)
            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                free_b, total_b = torch.cuda.mem_get_info(0)
                gpu_info.update(
                    {
                        "cuda_available": True,
                        "device_name": props.name,
                        "vram_total_gb": round(total_b / (1024**3), 2),
                        "vram_free_gb": round(free_b / (1024**3), 2),
                    }
                )
        except Exception:
            pass

    real_fa, fa_backend = sdpa_shim.is_real_flash_attn_available()
    if real_fa and fa_backend and sdpa_shim.is_transformers_flash_attn_2_ready():
        attn_backend = fa_backend
    else:
        attn_backend = "sdpa_shim"

    marker_data: dict[str, Any] | None = None
    if backend_marker.is_file():
        try:
            marker_data = json.loads(backend_marker.read_text(encoding="utf-8-sig"))
        except Exception:
            marker_data = None

    deps_missing = [
        pkg
        for pkg in REQUIRED_IMPORT_MODULES
        if not packages.get(pkg) or str(packages[pkg]).startswith("import_error")
    ]
    deps_ready = len(deps_missing) == 0

    head_sha = _git_head_sha(repo_dir)
    repo_ready = (repo_dir / "src" / "model" / "tokenrig.py").is_file() and (repo_dir / "bpy_server.py").is_file()
    weights = check_weights_status(repo_dir)

    return {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "repo_dir": str(repo_dir),
        "repo_ready": repo_ready,
        "repo_commit": head_sha,
        "verified_commit": VERIFIED_SKINTOKENS_COMMIT,
        "commit_matches_verified": (head_sha == VERIFIED_SKINTOKENS_COMMIT) if head_sha else False,
        "gpu": gpu_info,
        "attention_backend": attn_backend,
        "flash_attn_installed": bool(real_fa),
        "attention_marker": marker_data,
        "packages": packages,
        "missing_packages": deps_missing,
        "deps_ready": deps_ready,
        "weights": weights,
        "weights_ready": weights["ready"],
        "ready": bool(deps_ready and repo_ready and weights["ready"]),
    }


def _run(cmd: list[str], cwd: Path | None = None, timeout: int | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        check=True,
        text=True,
        timeout=timeout,
    )


def ensure_skintokens_repo(
    repo_dir: Path,
    *,
    commit: str = VERIFIED_SKINTOKENS_COMMIT,
    pin_verified: bool = True,
) -> list[str]:
    """Idempotently clone `VAST-AI-Research/SkinTokens` and check out the pinned commit."""
    actions: list[str] = []
    if not (repo_dir / ".git").exists():
        repo_dir.parent.mkdir(parents=True, exist_ok=True)
        _run(["git", "clone", SKINTOKENS_REPO, str(repo_dir)])
        actions.append(f"cloned_skintokens:{repo_dir}")

    if pin_verified and commit:
        cur = _git_head_sha(repo_dir)
        if cur != commit:
            try:
                _run(["git", "-C", str(repo_dir), "checkout", "--quiet", commit])
            except subprocess.CalledProcessError:
                _run(["git", "-C", str(repo_dir), "fetch", "--quiet", "origin", commit])
                _run(["git", "-C", str(repo_dir), "checkout", "--quiet", commit])
            actions.append(f"checked_out_commit:{commit[:12]}")
    return actions


def install_python_dependencies(
    *,
    python_exe: str | None = None,
    skip_flash_attn: bool = False,
    backend_marker: Path = DEFAULT_BACKEND_MARKER,
) -> list[str]:
    """Install PyTorch (if missing), core SkinTokens runtime deps, and prebuilt flash-attn or SDPA marker."""
    actions: list[str] = []
    py = python_exe or sys.executable
    uv_bin = _find_uv_binary()

    # 1. Install PyTorch inside isolated venv if missing
    if importlib.util.find_spec("torch") is None:
        cuda_tag = detect_cuda_wheel_tag()
        index_url = PYTORCH_CUDA_INDEX_MAP.get(cuda_tag, PYTORCH_CUDA_INDEX_MAP["cu124"])
        torch_cmd = build_pip_install_cmd(
            ["torch", "torchvision", "torchaudio"],
            python_exe=py,
            uv_bin=uv_bin,
            extra_args=["--index-url", index_url],
        )
        _run(torch_cmd)
        actions.append(f"installed_torch:{cuda_tag}")

    # 2. Install SkinTokens pure-Python + wheel runtime deps (never spconv/torch_scatter/torch_cluster/pyrender)
    reqs = [r for r in CORE_REQUIREMENTS if not any(r.lower().startswith(f) for f in FORBIDDEN_NATIVE_PACKAGES)]
    deps_cmd = build_pip_install_cmd(reqs, python_exe=py, uv_bin=uv_bin)
    _run(deps_cmd)
    actions.append("installed_core_rig_deps")

    # 3. Try prebuilt flash-attn wheel ONLY (never compile from source on Colab); otherwise mark SDPA shim
    real_fa, fa_backend = sdpa_shim.is_real_flash_attn_available()
    backend_marker.parent.mkdir(parents=True, exist_ok=True)
    if skip_flash_attn:
        marker_payload = {
            "backend": "sdpa_shim",
            "shimmed": True,
            "reason": "skip_flash_attn_flag",
        }
        backend_marker.write_text(json.dumps(marker_payload, indent=2), encoding="utf-8")
        actions.append("marked_sdpa_shim:skip_flag")
    elif real_fa and fa_backend:
        marker_payload = {
            "backend": fa_backend,
            "shimmed": False,
            "reason": "already_installed",
        }
        backend_marker.write_text(json.dumps(marker_payload, indent=2), encoding="utf-8")
        actions.append(f"kept_existing_flash_attn:{fa_backend}")
    else:
        fa_cmd = build_flash_attn_wheel_cmd(python_exe=py, uv_bin=uv_bin)
        try:
            subprocess.run(fa_cmd, check=True, capture_output=True, text=True, timeout=120)
            marker_payload = {
                "backend": "flash_attention_2",
                "shimmed": False,
                "reason": "installed_prebuilt_wheel",
            }
            backend_marker.write_text(json.dumps(marker_payload, indent=2), encoding="utf-8")
            actions.append("installed_prebuilt_flash_attn_wheel")
        except Exception as exc:
            err_detail = str(getattr(exc, "stderr", "") or exc)[:300]
            marker_payload = {
                "backend": "sdpa_shim",
                "shimmed": True,
                "reason": "no_matching_prebuilt_wheel",
                "detail": err_detail,
            }
            backend_marker.write_text(json.dumps(marker_payload, indent=2), encoding="utf-8")
            actions.append("fallback_sdpa_shim:no_prebuilt_wheel")

    return actions


def download_weights(repo_dir: Path) -> list[str]:
    """Download public MIT SkinTokens checkpoints and Qwen3-0.6B config-only files (no HF token required)."""
    from huggingface_hub import hf_hub_download, snapshot_download  # type: ignore

    actions: list[str] = []
    repo_dir.mkdir(parents=True, exist_ok=True)

    for rel in REQUIRED_MODEL_FILES:
        dst = repo_dir / rel
        if dst.is_file() and dst.stat().st_size > 0:
            continue
        hf_hub_download(
            repo_id=HF_MODEL_REPO,
            filename=rel,
            local_dir=str(repo_dir),
        )
        actions.append(f"downloaded_model:{rel}")

    llm_dir = repo_dir / LLM_CONFIG_SUBDIR
    if not (llm_dir / "config.json").is_file():
        snapshot_download(
            repo_id=LLM_CONFIG_REPO,
            local_dir=str(llm_dir),
            ignore_patterns=list(LLM_IGNORE_PATTERNS),
        )
        actions.append(f"downloaded_llm_config:{LLM_CONFIG_REPO}")

    return actions


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Bootstrap isolated Colab Python 3.11 environment for SkinTokens (TokenRig)."
    )
    parser.add_argument("--check-only", action="store_true", help="Inspect readiness and output JSON without modifying files.")
    parser.add_argument("--repo-dir", type=Path, default=DEFAULT_REPO_DIR, help="Local SkinTokens clone directory.")
    parser.add_argument("--commit", type=str, default=VERIFIED_SKINTOKENS_COMMIT, help="Pinned SkinTokens git commit SHA.")
    parser.add_argument("--no-pin", action="store_true", help="Do not force checkout to verified commit.")
    parser.add_argument("--skip-flash-attn", action="store_true", help="Skip prebuilt flash-attn wheel probe and use SDPA shim.")
    parser.add_argument("--skip-weights", action="store_true", help="Skip downloading Hugging Face checkpoints.")
    parser.add_argument("--backend-marker", type=Path, default=DEFAULT_BACKEND_MARKER, help="Path for attention backend marker JSON.")
    args = parser.parse_args(argv)

    before = check_environment(repo_dir=args.repo_dir, backend_marker=args.backend_marker)
    actions: list[str] = []

    if not args.check_only:
        if not before["repo_ready"] or (not args.no_pin and not before["commit_matches_verified"]):
            actions.extend(
                ensure_skintokens_repo(
                    args.repo_dir,
                    commit=args.commit,
                    pin_verified=not args.no_pin,
                )
            )
        if not before["deps_ready"]:
            actions.extend(
                install_python_dependencies(
                    skip_flash_attn=args.skip_flash_attn,
                    backend_marker=args.backend_marker,
                )
            )
        if not args.skip_weights and not before["weights_ready"]:
            actions.extend(download_weights(args.repo_dir))

    if actions:
        recheck = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--check-only",
                "--repo-dir",
                str(args.repo_dir),
                "--backend-marker",
                str(args.backend_marker),
            ],
            capture_output=True,
            text=True,
        )
        try:
            after = json.loads(recheck.stdout)["environment"]
        except Exception:
            after = check_environment(repo_dir=args.repo_dir, backend_marker=args.backend_marker)
    else:
        after = before

    payload = {
        "ok": bool(after["ready"]),
        "check_only": bool(args.check_only),
        "actions": actions,
        "environment": after,
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0 if after["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
