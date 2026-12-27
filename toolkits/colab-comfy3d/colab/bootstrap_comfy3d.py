"""
Idempotent bootstrap script for running native ComfyUI 3D pipelines on a Google Colab GPU runtime
(tested on NVIDIA L4 24GB, Python 3.13, PyTorch 2.14+cu130, ComfyUI 0.50+).

Supported model packs (all ungated via Comfy-Org on Hugging Face):
  - core:       TRELLIS.2 INT8 ConvRot + BF16 Shape/Texture VAEs + DINOv3-L + BiRefNet-v2 (~9.1 GB)
  - ultratex:   UltraTex FLUX.2-Klein 9B INT8 + Distill/Albedo/MetRough LoRAs + FP32 VAE + Empty Prompt (~12.7 GB)
  - refine:     Direct3D-v3 1.1 (512 & 1024 INT8 ConvRot) + DINOv3-H (~4.8 GB)
  - refine1536: Direct3D-v3 1.1 1536 INT8 ConvRot (+1.6 GB)
  - multiview:  Pixal3D MultiView INT8 ConvRot + DINOv3-L NAF (~6.8 GB; shares TRELLIS.2 VAEs)
  - pixal3d:    Pixal3D Single-Image INT8 ConvRot + DINOv3-L NAF (~6.8 GB; shares TRELLIS.2 VAEs)
  - all:        core + ultratex + refine + refine1536 + multiview + pixal3d (~40.7 GB)

Usage inside Colab:
    python3 bootstrap_comfy3d.py --packs core,ultratex,refine,multiview --port 8188
    python3 bootstrap_comfy3d.py --packs all --check-only
"""

from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

COMFY_DIR = Path("/content/ComfyUI")
VERIFIED_COMFY_COMMIT = "908b255d84823bcd8449ce149bdd1ef3706a6490"
HF_CACHE_DIR = Path("/tmp/hf_comfy3d")
LOG_FILE = Path("/tmp/comfyui.log")

REQUIRED_PACKAGES = ("trimesh", "PIL", "huggingface_hub", "hf_transfer")

MODEL_PACKS: dict[str, list[tuple[str, str, str]]] = {
    "core": [
        ("Comfy-Org/TRELLIS.2", "diffusion_models/trellis_2_int8_convrot.safetensors", "diffusion_models"),
        ("Comfy-Org/TRELLIS.2", "vae/trellis_2_shape_vae_bf16.safetensors", "vae"),
        ("Comfy-Org/TRELLIS.2", "vae/trellis_2_texture_vae_bf16.safetensors", "vae"),
        ("Comfy-Org/TRELLIS.2", "clip_vision/dino_v3_vit_l.safetensors", "clip_vision"),
        ("Comfy-Org/BiRefNet-v2", "background_removal/birefnet_v2_dis5k_bf16.safetensors", "background_removal"),
    ],
    "ultratex": [
        ("Comfy-Org/UltraTex", "diffusion_models/flux-2-klein-base-9b_int8_convrot.safetensors", "diffusion_models"),
        ("Comfy-Org/UltraTex", "embeddings/flux-2-klein-9b_empty_prompt.safetensors", "embeddings"),
        ("Comfy-Org/UltraTex", "loras/flux-2-klein-9b_distill_lora_avg_rank_345_bf16.safetensors", "loras"),
        ("Comfy-Org/UltraTex", "loras/ultratex_flux2_klein_9b_albedo_lora_bf16.safetensors", "loras"),
        ("Comfy-Org/UltraTex", "loras/ultratex_flux2_klein_9b_metallic_roughness_lora_bf16.safetensors", "loras"),
        ("Comfy-Org/UltraTex", "vae/ultratex_flux2_vae_fp32.safetensors", "vae"),
    ],
    "refine": [
        ("Comfy-Org/Direct3D-v3", "clip_vision/dino_v3_vit_h_bf16.safetensors", "clip_vision"),
        ("Comfy-Org/Direct3D-v3", "diffusion_models/direct3d_v3_1.1_512_int8_convrot.safetensors", "diffusion_models"),
        ("Comfy-Org/Direct3D-v3", "diffusion_models/direct3d_v3_1.1_1024_int8_convrot.safetensors", "diffusion_models"),
    ],
    "refine1536": [
        ("Comfy-Org/Direct3D-v3", "diffusion_models/direct3d_v3_1.1_1536_int8_convrot.safetensors", "diffusion_models"),
    ],
    "multiview": [
        ("Comfy-Org/Pixal3D", "clip_vision/dino_v3_L_naf_fp32.safetensors", "clip_vision"),
        ("Comfy-Org/Pixal3D", "diffusion_models/pixal3d_multiview_int8_convrot.safetensors", "diffusion_models"),
    ],
    "pixal3d": [
        ("Comfy-Org/Pixal3D", "clip_vision/dino_v3_L_naf_fp32.safetensors", "clip_vision"),
        ("Comfy-Org/Pixal3D", "diffusion_models/pixal3d_int8_convrot.safetensors", "diffusion_models"),
    ],
}

ALL_PACK_ORDER = ["core", "ultratex", "refine", "refine1536", "multiview", "pixal3d"]


def expand_pack_names(pack_names: list[str]) -> list[str]:
    """Expand comma-split pack names; `'all'` includes `refine1536`."""
    expanded: list[str] = []
    for raw in pack_names:
        name = raw.strip().lower()
        if not name:
            continue
        if name == "all":
            expanded.extend(ALL_PACK_ORDER)
        elif name in MODEL_PACKS:
            expanded.append(name)
        else:
            raise ValueError(f"Unknown model pack '{name}'. Valid: {list(MODEL_PACKS.keys()) + ['all']}")
    return list(dict.fromkeys(expanded))


def required_packages_installed(packages: tuple[str, ...] = REQUIRED_PACKAGES) -> tuple[bool, list[str]]:
    missing = [pkg for pkg in packages if importlib.util.find_spec(pkg) is None]
    return (len(missing) == 0), missing


def check_models_status(pack_names: list[str], comfy_dir: Path = COMFY_DIR) -> dict[str, Any]:
    """Dry-run check of installed vs missing models for requested packs."""
    expanded = expand_pack_names(pack_names)
    models_root = comfy_dir / "models"
    packs_report: dict[str, dict[str, Any]] = {}
    all_missing: list[str] = []
    for pack in expanded:
        missing: list[str] = []
        present: list[str] = []
        for _repo, rel_path, subdir in MODEL_PACKS[pack]:
            fname = Path(rel_path).name
            dst = models_root / subdir / fname
            if dst.exists() and dst.stat().st_size > 1024:
                present.append(f"{subdir}/{fname}")
            else:
                missing.append(f"{subdir}/{fname}")
                all_missing.append(f"{subdir}/{fname}")
        packs_report[pack] = {
            "ready": len(missing) == 0,
            "present_count": len(present),
            "missing": missing,
        }
    return {
        "packs_requested": expanded,
        "all_ready": len(all_missing) == 0,
        "missing_total": len(all_missing),
        "packs": packs_report,
    }


def run(cmd: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    print(f"$ {cmd}", flush=True)
    proc = subprocess.run(cmd, shell=True, text=True, capture_output=True)
    if proc.returncode != 0:
        if proc.stdout:
            print(proc.stdout[-1500:], flush=True)
        if proc.stderr:
            print(proc.stderr[-1500:], file=sys.stderr, flush=True)
        if check:
            raise RuntimeError(f"Command failed (rc={proc.returncode}): {cmd}")
    return proc


def ensure_comfyui(skip_install: bool = False, pin_verified: bool = False) -> None:
    existed_before = COMFY_DIR.exists()
    if not existed_before:
        if pin_verified:
            run(f"git clone --filter=blob:none https://github.com/Comfy-Org/ComfyUI.git {COMFY_DIR}")
            run(f"git -C {COMFY_DIR} checkout {VERIFIED_COMFY_COMMIT}")
        else:
            run(f"git clone --depth 1 https://github.com/Comfy-Org/ComfyUI.git {COMFY_DIR}")
    if skip_install:
        return
    pkgs_ok, missing_pkgs = required_packages_installed()
    if existed_before and pkgs_ok:
        print("ComfyUI and required Python packages already installed; skipping pip/uv install.", flush=True)
        return
    if missing_pkgs:
        print(f"Installing ComfyUI requirements and missing packages: {missing_pkgs}", flush=True)
    run("pip install -q uv")
    run(
        f"cd {COMFY_DIR} && uv pip install --system --quiet "
        "-r requirements.txt hf_transfer huggingface_hub trimesh pillow"
    )


def download_models(pack_names: list[str], workers: int = 4) -> None:
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    from huggingface_hub import hf_hub_download

    expanded = expand_pack_names(pack_names)
    seen: set[tuple[str, str]] = set()
    items: list[tuple[str, str, str]] = []
    for pack in expanded:
        for repo, rel_path, subdir in MODEL_PACKS[pack]:
            if (repo, rel_path) not in seen:
                seen.add((repo, rel_path))
                items.append((repo, rel_path, subdir))

    models_root = COMFY_DIR / "models"
    HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    def fetch_one(item: tuple[str, str, str]) -> str:
        repo, rel_path, subdir = item
        target_dir = models_root / subdir
        target_dir.mkdir(parents=True, exist_ok=True)
        dst = target_dir / Path(rel_path).name
        if dst.exists() and dst.stat().st_size > 1024:
            return f"[SKIP] {dst.name}"
        t0 = time.time()
        local_path = hf_hub_download(repo_id=repo, filename=rel_path, local_dir=str(HF_CACHE_DIR))
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        dst.symlink_to(Path(local_path).resolve())
        size_gb = Path(local_path).stat().st_size / 1e9
        dt = max(time.time() - t0, 0.01)
        return f"[OK] {dst.name} ({size_gb:.2f} GB) in {dt:.1f}s ({size_gb * 1000 / dt:.0f} MB/s)"

    t_all = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for msg in ex.map(fetch_one, items):
            print(msg, flush=True)
    print(f"Models ready in {time.time() - t_all:.1f}s", flush=True)


def is_server_alive(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/system_stats", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def start_comfyui(port: int, restart: bool = False, extra_args: str = "") -> dict[str, Any]:
    if is_server_alive(port) and not restart:
        print(f"ComfyUI already running on 127.0.0.1:{port}", flush=True)
    else:
        run("pkill -f 'ComfyUI/main.py' || true", check=False)
        time.sleep(1)
        cmd = [
            sys.executable,
            str(COMFY_DIR / "main.py"),
            "--listen",
            "127.0.0.1",
            "--port",
            str(port),
            "--disable-auto-launch",
        ]
        if extra_args.strip():
            cmd.extend(extra_args.strip().split())
        with open(LOG_FILE, "w", encoding="utf-8") as logf:
            proc = subprocess.Popen(
                cmd,
                cwd=str(COMFY_DIR),
                stdout=logf,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        print(f"Spawned ComfyUI PID={proc.pid} on 127.0.0.1:{port}", flush=True)
        for sec in range(90):
            if is_server_alive(port):
                print(f"ComfyUI ready in {sec}s", flush=True)
                break
            time.sleep(1)
        else:
            tail = LOG_FILE.read_text(encoding="utf-8", errors="ignore")[-3000:]
            raise RuntimeError(f"ComfyUI failed to start within 90s.\n{tail}")

    with urllib.request.urlopen(f"http://127.0.0.1:{port}/system_stats", timeout=5) as r:
        return json.loads(r.read().decode("utf-8"))


def start_ui_tunnel(port: int) -> str | None:
    """Optionally open a temporary Cloudflare quick tunnel for manual ComfyUI UI inspection."""
    import re

    cf_bin = Path("/tmp/cloudflared")
    if not cf_bin.exists():
        run(
            "curl -sSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 "
            f"-o {cf_bin} && chmod +x {cf_bin}"
        )
    run("pkill -f 'cloudflared tunnel' || true", check=False)
    tlog = Path("/tmp/cloudflared.log")
    with open(tlog, "w", encoding="utf-8") as f:
        subprocess.Popen(
            [str(cf_bin), "tunnel", "--url", f"http://127.0.0.1:{port}"],
            stdout=f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    for _ in range(30):
        txt = tlog.read_text(encoding="utf-8", errors="ignore")
        m = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", txt)
        if m:
            return m.group(0)
        time.sleep(1)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Bootstrap native ComfyUI 3D stack on Colab GPU.")
    parser.add_argument(
        "--packs",
        default="core,ultratex,refine",
        help="Comma-separated model packs: core,ultratex,refine,refine1536,multiview,pixal3d,all",
    )
    parser.add_argument("--port", type=int, default=8188)
    parser.add_argument("--workers", type=int, default=4, help="Parallel HuggingFace download threads")
    parser.add_argument("--restart", action="store_true", help="Force restart ComfyUI server")
    parser.add_argument("--skip-install", action="store_true", help="Skip pip/uv dependency install")
    parser.add_argument("--check-only", action="store_true", help="Dry-run check of ComfyUI, packages, server, and missing models")
    parser.add_argument("--pin-verified", action="store_true", help=f"Pin ComfyUI to tested commit {VERIFIED_COMFY_COMMIT[:10]}")
    parser.add_argument("--extra-args", default="", help="Additional ComfyUI main.py CLI flags")
    parser.add_argument("--ui-tunnel", action="store_true", help="Open a temporary trycloudflare UI URL for manual node editing")
    args = parser.parse_args()

    pack_list = args.packs.split(",")
    if args.check_only:
        pkgs_ok, missing_pkgs = required_packages_installed()
        model_status = check_models_status(pack_list)
        alive = is_server_alive(args.port)
        report = {
            "ok": COMFY_DIR.exists() and pkgs_ok and model_status["all_ready"] and alive,
            "comfyui_present": COMFY_DIR.exists(),
            "comfyui_alive": alive,
            "port": args.port,
            "packages_ready": pkgs_ok,
            "missing_packages": missing_pkgs,
            **model_status,
        }
        print(json.dumps(report, indent=2), flush=True)
        return

    ensure_comfyui(skip_install=args.skip_install, pin_verified=args.pin_verified)
    download_models(pack_list, workers=args.workers)
    stats = start_comfyui(port=args.port, restart=args.restart, extra_args=args.extra_args)
    dev = stats.get("devices", [{}])[0]
    out: dict[str, Any] = {
        "ok": True,
        "comfyui_version": stats.get("system", {}).get("comfyui_version"),
        "device": dev.get("name"),
        "vram_gb": round(dev.get("vram_total", 0) / 1e9, 1),
        "port": args.port,
    }
    if args.ui_tunnel:
        out["ui_tunnel_url"] = start_ui_tunnel(args.port)
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
