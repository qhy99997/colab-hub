"""
Idempotent Google Colab environment bootstrapper for colab-sfx (stable-audio-tools).

Run on an isolated Colab GPU (T4/L4) or CPU runtime (never on an active ComfyUI 3D runtime):
  python3 /content/colab-sfx/colab/bootstrap_sfx.py [--check-only] [--repo-dir /content/stable-audio-tools]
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

STABLE_AUDIO_TOOLS_REPO = "https://github.com/Stability-AI/stable-audio-tools.git"
DEFAULT_REPO_DIR = Path("/content/stable-audio-tools")

# Packages that Google Colab already ships with CUDA/Python-matched builds; never downgrade/overwrite them.
PROTECTED_COLAB_PACKAGES = {
    "torch",
    "torchaudio",
    "torchvision",
    "numpy",
    "scipy",
    "pandas",
    "pillow",
    "pyyaml",
    "tqdm",
    "setuptools",
    "importlib-resources",
    "importlib_resources",
}


def has_hf_auth() -> tuple[bool, str]:
    """Detect whether Hugging Face credentials exist without ever revealing secret values."""
    if os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"):
        return True, "env"
    token_path = Path.home() / ".cache" / "huggingface" / "token"
    if token_path.is_file() and token_path.stat().st_size > 0:
        return True, "cache_file"
    return False, "missing"


def check_environment() -> dict[str, Any]:
    """Inspect runtime hardware and Python package readiness."""
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "sox_installed": shutil.which("sox") is not None,
        "cuda_available": False,
        "gpu_name": None,
        "gpu_vram_gb": None,
        "packages": {},
    }

    hf_ok, hf_source = has_hf_auth()
    info["hf_auth_ready"] = hf_ok
    info["hf_auth_source"] = hf_source

    for mod_name in (
        "torch",
        "torchaudio",
        "numpy",
        "einops",
        "soundfile",
        "huggingface_hub",
        "safetensors",
        "pytorch_lightning",
        "stable_audio_tools",
    ):
        spec = importlib.util.find_spec(mod_name)
        if spec is None:
            info["packages"][mod_name] = None
            continue
        try:
            mod = importlib.import_module(mod_name)
            info["packages"][mod_name] = getattr(mod, "__version__", "installed")
        except Exception as exc:  # pragma: no cover - defensive on broken Colab envs
            info["packages"][mod_name] = f"import_error: {type(exc).__name__}: {exc}"

    if info["packages"].get("torch") and not str(info["packages"]["torch"]).startswith("import_error"):
        import torch  # type: ignore

        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["gpu_vram_gb"] = round(props.total_memory / (1024**3), 2)

    required_ok = all(
        info["packages"].get(pkg) and not str(info["packages"][pkg]).startswith("import_error")
        for pkg in ("torch", "torchaudio", "einops", "soundfile", "huggingface_hub", "pytorch_lightning", "stable_audio_tools")
    )
    info["ready"] = bool(required_ok)
    return info


def relax_packaging_metadata(text: str) -> str:
    """
    Loosen strict `==` version pins and Python upper-bound caps (`requires-python`) in
    stable-audio-tools `pyproject.toml` or `setup.py`, and skip protected Colab packages
    so pip installs cleanly on modern Colab Python 3.11–3.13 + CUDA PyTorch stacks.
    """
    relaxed_lines: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()

        # Relax upper-bound Python cap such as requires-python = ">=3.10,<3.11"
        if re.match(r"^requires-python\s*=", stripped) or re.match(r"^python_requires\s*=", stripped):
            indent = line[: len(line) - len(line.lstrip())]
            key = stripped.split("=", 1)[0].strip()
            suffix = "," if stripped.endswith(",") else ""
            relaxed_lines.append(f'{indent}{key} = ">=3.10"{suffix}')
            continue

        pkg_match = re.match(
            r"""^['"]([A-Za-z0-9_\-]+)(?:\[[^\]]+\])?\s*(?:==|>=|<=|~=|!=|<|>)?""",
            stripped,
        )
        if pkg_match and pkg_match.group(1).lower() in PROTECTED_COLAB_PACKAGES and (
            stripped.endswith(",") or stripped.endswith("'") or stripped.endswith('"')
        ):
            indent = line[: len(line) - len(line.lstrip())]
            relaxed_lines.append(f"{indent}# skipped by colab-sfx bootstrap: {stripped}")
            continue

        # Convert strict `pkg==x.y.z` into unpinned `pkg` to avoid solver/wheel failures on Python 3.12/3.13
        line_no_pin = re.sub(r"([A-Za-z0-9_\-]+(?:\[[^\]]+\])?)==[0-9A-Za-z\.\-\+]+", r"\1", line)
        relaxed_lines.append(line_no_pin)
    return "\n".join(relaxed_lines) + ("\n" if text.endswith("\n") else "")


# Backward-compatible alias
relax_setup_py_pins = relax_packaging_metadata


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def install_dependencies(repo_dir: Path, skip_apt: bool = False) -> list[str]:
    actions: list[str] = []

    if not skip_apt and shutil.which("sox") is None and shutil.which("apt-get") is not None:
        _run(["apt-get", "update", "-qq"])
        _run(["apt-get", "install", "-y", "-qq", "sox", "libsox-dev", "libsox-fmt-all"])
        actions.append("installed_sox_via_apt")

    _run([
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "einops",
        "soundfile",
        "safetensors",
        "huggingface_hub",
        "pytorch-lightning",
    ])
    actions.append("installed_core_python_deps")

    if importlib.util.find_spec("stable_audio_tools") is None:
        if not repo_dir.exists():
            _run(["git", "clone", "--depth", "1", STABLE_AUDIO_TOOLS_REPO, str(repo_dir)])
            actions.append(f"cloned_stable_audio_tools:{repo_dir}")

        for meta_name in ("pyproject.toml", "setup.py"):
            meta_file = repo_dir / meta_name
            if meta_file.is_file():
                original = meta_file.read_text(encoding="utf-8")
                patched = relax_packaging_metadata(original)
                if patched != original:
                    meta_file.write_text(patched, encoding="utf-8")
                    actions.append(f"relaxed_{meta_name}_pins")

        _run([sys.executable, "-m", "pip", "install", "-q", "--no-build-isolation", "-e", str(repo_dir)])
        actions.append("installed_stable_audio_tools_editable")

    return actions


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bootstrap Google Colab runtime for stable-audio-open-small SFX.")
    parser.add_argument("--check-only", action="store_true", help="Inspect runtime readiness without installing.")
    parser.add_argument("--repo-dir", type=Path, default=DEFAULT_REPO_DIR, help="Clone path for stable-audio-tools.")
    parser.add_argument("--skip-apt", action="store_true", help="Skip apt-get install of sox.")
    args = parser.parse_args(argv)

    before = check_environment()
    actions: list[str] = []
    if not args.check_only and not before["ready"]:
        actions = install_dependencies(args.repo_dir, skip_apt=args.skip_apt)

    after = (
        json.loads(
            subprocess.check_output(
                [sys.executable, str(Path(__file__).resolve()), "--check-only"],
                text=True,
            )
        )["environment"]
        if actions
        else before
    )
    payload = {
        "ok": after["ready"],
        "check_only": args.check_only,
        "actions": actions,
        "environment": after,
        "next_hint": (
            None
            if after["hf_auth_ready"]
            else "Set HF_TOKEN (read token with accepted stabilityai/stable-audio-open-small license) before running batch."
        ),
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0 if after["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
