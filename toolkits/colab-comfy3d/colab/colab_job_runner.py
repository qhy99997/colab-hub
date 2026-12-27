"""
Colab-side single-command job orchestrator for native ComfyUI 3D pipelines.
Deployed to /content/colab-comfy3d/colab/colab_job_runner.py on the Colab GPU runtime.

Subcommands:
  doctor      Check GPU/VRAM/RAM/Disk, ComfyUI health, installed model packs, and queue state (JSON).
  params      Print structured quality-tuning parameter registry JSON (self-discovery for agents).
  reassemble  Reassemble a chunked upload (`.chunks.json` + `.partNNN`) and verify SHA-256 integrity.
  run         Compose & execute one declarative 3D pipeline (or external `--workflow-json`), stitch a QA sheet,
              compute trimesh metrics, and write a structured JSON manifest.
  batch       Run a list of job specs from a JSON file sequentially on the warm GPU runtime.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

# Allow running directly as `python3 /content/colab-comfy3d/colab/colab_job_runner.py`
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import image_hygiene as ih  # noqa: E402
import workflow_composer as wc  # noqa: E402

COMFY_DIR = Path("/content/ComfyUI")
COMFY_INPUT = COMFY_DIR / "input"
COMFY_OUTPUT_3D = COMFY_DIR / "output" / "3d"
WORKFLOWS_DIR = _THIS_DIR.parent / "workflows"
COMFY_URL = "http://127.0.0.1:8188"


def get_gpu_vram_mib() -> tuple[int, int]:
    p = subprocess.run(
        "nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits",
        shell=True,
        text=True,
        capture_output=True,
    )
    if p.returncode != 0 or not p.stdout.strip():
        return 0, 0
    parts = [x.strip() for x in p.stdout.strip().splitlines()[0].split(",")]
    return int(parts[0]), int(parts[1])


def has_real_alpha(path: Path) -> bool:
    if path.suffix.lower() != ".png" or not path.exists():
        return False
    with Image.open(path) as im:
        if "A" not in im.getbands():
            return False
        lo, _hi = im.getchannel("A").getextrema()
        return lo < 250


def _resolve_alpha_flag(alpha_mode: str, file_path: Path | None) -> bool:
    norm = wc.normalize_alpha_mode(alpha_mode)
    if norm == "on":
        return True
    if norm == "off":
        return False
    return file_path is not None and has_real_alpha(file_path)


def cmd_doctor(comfy_url: str) -> dict[str, Any]:
    vram_used, vram_total = get_gpu_vram_mib()
    disk_root = Path("/content") if Path("/content").exists() else Path.cwd()
    disk = shutil.disk_usage(disk_root)
    models_root = COMFY_DIR / "models"
    packs_status: dict[str, dict[str, Any]] = {}
    for pack, files in wc.MODEL_PACK_FILES.items():
        missing = [
            f"{sub}/{fn}"
            for sub, fn in files
            if not (models_root / sub / fn).exists()
        ]
        packs_status[pack] = {"ready": len(missing) == 0, "missing": missing}

    server_ok = False
    comfy_version = None
    queue_running = 0
    queue_pending = 0
    try:
        with urllib.request.urlopen(f"{comfy_url}/system_stats", timeout=3) as r:
            stats = json.loads(r.read().decode("utf-8"))
            server_ok = True
            comfy_version = stats.get("system", {}).get("comfyui_version")
        with urllib.request.urlopen(f"{comfy_url}/queue", timeout=3) as r:
            q = json.loads(r.read().decode("utf-8"))
            queue_running = len(q.get("queue_running", []))
            queue_pending = len(q.get("queue_pending", []))
    except Exception:
        pass

    return {
        "ok": server_ok and packs_status["core"]["ready"],
        "comfyui_alive": server_ok,
        "comfyui_version": comfy_version,
        "queue_running": queue_running,
        "queue_pending": queue_pending,
        "vram_used_mib": vram_used,
        "vram_total_mib": vram_total,
        "disk_free_gb": round(disk.free / 1e9, 1),
        "packs": packs_status,
        "workflows_dir": str(WORKFLOWS_DIR),
        "available_workflows": sorted(p.stem for p in WORKFLOWS_DIR.glob("*.json")) if WORKFLOWS_DIR.exists() else [],
    }


def _resolve_chunk_path(remote_or_rel: str, manifest_dir: Path) -> Path:
    p = Path(remote_or_rel)
    if p.is_absolute() and p.exists():
        return p
    # Colab proxy remote paths are relative to `/` (e.g. `content/ComfyUI/input/foo.glb.part000`)
    abs_root = Path("/") / remote_or_rel.lstrip("/")
    if abs_root.exists():
        return abs_root
    # Fallback: resolve filename directly inside manifest directory (works locally on Windows/tests too)
    candidate = manifest_dir / p.name
    return candidate


def reassemble_chunks(manifest_path: Path, keep_parts: bool = False, out_path: Path | None = None) -> dict[str, Any]:
    """Reassemble `.partNNN` files described by a `.chunks.json` manifest and verify byte count + SHA-256."""
    meta = json.loads(manifest_path.read_text(encoding="utf-8"))
    parts_spec = meta.get("parts") or []
    if not parts_spec:
        raise ValueError(f"Chunk manifest has no parts: {manifest_path}")

    manifest_dir = manifest_path.parent
    part_paths = [_resolve_chunk_path(p, manifest_dir) for p in parts_spec]
    for pp in part_paths:
        if not pp.exists():
            raise FileNotFoundError(f"Missing upload chunk: {pp}")

    if out_path is not None:
        target = out_path
    else:
        target_remote = meta.get("target_remote") or manifest_path.name.removesuffix(".chunks.json")
        target_candidate = Path("/") / str(target_remote).lstrip("/")
        if target_candidate.parent.exists():
            target = target_candidate
        else:
            target = manifest_dir / Path(str(target_remote)).name

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_target = target.with_name(f"{target.name}.assembling")
    hasher = hashlib.sha256()
    total_written = 0
    with open(tmp_target, "wb") as out_f:
        for pp in part_paths:
            with open(pp, "rb") as in_f:
                while True:
                    buf = in_f.read(4 * 1024 * 1024)
                    if not buf:
                        break
                    out_f.write(buf)
                    hasher.update(buf)
                    total_written += len(buf)

    expected_bytes = meta.get("total_bytes")
    if expected_bytes is not None and total_written != int(expected_bytes):
        tmp_target.unlink(missing_ok=True)
        raise RuntimeError(f"Reassembled size mismatch: got {total_written} bytes, expected {expected_bytes}")

    expected_sha = meta.get("sha256")
    actual_sha = hasher.hexdigest()
    if expected_sha and actual_sha.lower() != str(expected_sha).lower():
        tmp_target.unlink(missing_ok=True)
        raise RuntimeError(f"Reassembled SHA-256 mismatch: got {actual_sha}, expected {expected_sha}")

    tmp_target.replace(target)
    if not keep_parts:
        for pp in part_paths:
            pp.unlink(missing_ok=True)
        manifest_path.unlink(missing_ok=True)

    return {
        "ok": True,
        "path": str(target),
        "bytes": total_written,
        "parts_count": len(part_paths),
        "sha256": actual_sha,
    }


def _auto_reassemble_if_needed(filename: str | None) -> None:
    if not filename:
        return
    target = COMFY_INPUT / filename
    chunk_manifest = COMFY_INPUT / f"{filename}.chunks.json"
    if not target.exists() and chunk_manifest.exists():
        reassemble_chunks(chunk_manifest, keep_parts=False, out_path=target)


def queue_and_wait(comfy_url: str, prompt: dict[str, Any], timeout_s: int = 600) -> tuple[dict[str, Any], float, int]:
    req = urllib.request.Request(
        f"{comfy_url}/prompt",
        data=json.dumps({"prompt": prompt}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            pid = json.loads(r.read().decode("utf-8"))["prompt_id"]
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"ComfyUI rejected prompt (HTTP {e.code}): {e.read().decode('utf-8', errors='ignore')}") from e

    peak_vram = 0
    while True:
        used, _ = get_gpu_vram_mib()
        if used > peak_vram:
            peak_vram = used
        with urllib.request.urlopen(f"{comfy_url}/history/{pid}", timeout=15) as r:
            hist = json.loads(r.read().decode("utf-8"))
        if pid in hist:
            entry = hist[pid]
            dt = time.time() - t0
            status = entry.get("status", {})
            if status.get("status_str") != "success":
                raise RuntimeError(f"ComfyUI execution failed: {json.dumps(status)[:2000]}")
            return entry, dt, peak_vram
        if time.time() - t0 > timeout_s:
            raise TimeoutError(f"ComfyUI job {pid} timed out after {timeout_s}s")
        time.sleep(0.5)


def _find_fg_bbox(rgb: Image.Image, bg_rgb: tuple[int, int, int] = (72, 72, 82), tol: int = 16) -> tuple[int, int, int, int]:
    """Detect foreground bounding box against neutral `#484852` preview background."""
    w, h = rgb.size
    px = rgb.load()
    min_x, min_y, max_x, max_y = w, h, -1, -1
    step = max(1, min(w, h) // 256)
    br, bg, bb = bg_rgb
    for y in range(0, h, step):
        for x in range(0, w, step):
            r, g, b = px[x, y]
            if abs(r - br) > tol or abs(g - bg) > tol or abs(b - bb) > tol:
                if x < min_x:
                    min_x = x
                if y < min_y:
                    min_y = y
                if x > max_x:
                    max_x = x
                if y > max_y:
                    max_y = y
    if max_x <= min_x or max_y <= min_y:
        return (0, 0, w, h)
    return (max(0, min_x - step), max(0, min_y - step), min(w, max_x + step), min(h, max_y + step))


def _crop_region_square(
    rgb: Image.Image,
    bbox: tuple[int, int, int, int],
    y_start_frac: float,
    y_end_frac: float,
    pad_frac: float = 0.14,
    tile_size: int = 512,
) -> Image.Image:
    """Extract a square zoomed panel covering `[y_start_frac, y_end_frac]` of the detected foreground bbox."""
    w, h = rgb.size
    bx0, by0, bx1, by1 = bbox
    bh = max(1, by1 - by0)
    cx = (bx0 + bx1) / 2.0
    ry0 = by0 + bh * y_start_frac
    ry1 = by0 + bh * y_end_frac
    cy = (ry0 + ry1) / 2.0
    span = max(ry1 - ry0, 1.0) * (1.0 + 2.0 * pad_frac)
    half = span / 2.0
    x0 = int(round(max(0.0, min(w - span, cx - half))))
    y0 = int(round(max(0.0, min(h - span, cy - half))))
    x1 = int(round(min(float(w), x0 + span)))
    y1 = int(round(min(float(h), y0 + span)))
    if x1 <= x0 or y1 <= y0:
        crop = rgb
    else:
        crop = rgb.crop((x0, y0, x1, y1))
    return crop.resize((tile_size, tile_size), Image.Resampling.LANCZOS)


def stitch_qa_sheet(
    side_paths: list[Path],
    iso_paths: list[Path],
    out_path: Path,
    preview_preset: str = "object_6view",
    closeup_paths: list[Path] | None = None,
    normal_paths: list[Path] | None = None,
) -> str | None:
    """
    Stitch labeled QA sheet (`object_6view` 6-panel or `character_sheet` 9-panel with aspect-adaptive
    full-body/bust closeups), plus optional 2 world-normal geometry inspection panels (`normal_paths`).
    """
    all_paths = [p for p in (side_paths + iso_paths) if p.exists()]
    if not all_paths:
        return None

    tile = 512
    panels: list[tuple[Image.Image, str]] = []
    base_labels = ["Front", "Right", "Back", "Left", "Iso-Front 40deg", "Iso-Back 40deg"]
    for idx, p in enumerate(all_paths):
        lbl = base_labels[idx] if idx < len(base_labels) else f"View {idx + 1}"
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            if rgb.size != (tile, tile):
                rgb = rgb.resize((tile, tile), Image.Resampling.LANCZOS)
            panels.append((rgb, lbl))

    if preview_preset == "character_sheet":
        valid_closeups = [p for p in (closeup_paths or []) if p.exists()]
        front_src = side_paths[0] if (side_paths and side_paths[0].exists()) else all_paths[0]
        three_quarter_src = valid_closeups[0] if valid_closeups else (side_paths[1] if len(side_paths) > 1 and side_paths[1].exists() else front_src)
        upper_src = valid_closeups[1] if len(valid_closeups) > 1 else front_src

        with Image.open(front_src) as im:
            f_rgb = im.convert("RGB")
            f_bbox = _find_fg_bbox(f_rgb)
            bw = max(1, f_bbox[2] - f_bbox[0])
            bh = max(1, f_bbox[3] - f_bbox[1])
            is_bust = (bh / bw) < 1.8

        if is_bust:
            # Bust / head-only framing: focus on facial features instead of cropping top-24% crown hair
            panels.append((_crop_region_square(f_rgb, f_bbox, 0.20, 0.82, pad_frac=0.12, tile_size=tile), "Bust Face Front"))
            with Image.open(three_quarter_src) as im:
                q_rgb = im.convert("RGB")
                q_bbox = _find_fg_bbox(q_rgb)
                panels.append((_crop_region_square(q_rgb, q_bbox, 0.20, 0.82, pad_frac=0.12, tile_size=tile), "Bust Face 3/4"))
            panels.append((_crop_region_square(f_rgb, f_bbox, 0.28, 0.68, pad_frac=0.08, tile_size=tile), "Eyes / Nose Detail"))
        else:
            panels.append((_crop_region_square(f_rgb, f_bbox, 0.0, 0.24, pad_frac=0.18, tile_size=tile), "Head/Face Front"))
            with Image.open(three_quarter_src) as im:
                q_rgb = im.convert("RGB")
                q_bbox = _find_fg_bbox(q_rgb)
                panels.append((_crop_region_square(q_rgb, q_bbox, 0.0, 0.24, pad_frac=0.18, tile_size=tile), "Head/Face 3/4"))
            with Image.open(upper_src) as im:
                u_rgb = im.convert("RGB")
                u_bbox = _find_fg_bbox(u_rgb)
                panels.append((_crop_region_square(u_rgb, u_bbox, 0.14, 0.56, pad_frac=0.12, tile_size=tile), "Upper Body / Hands"))

    valid_normals = [p for p in (normal_paths or []) if p.exists()]
    normal_labels = ["Normal Front", "Normal 3/4 (35deg)"]
    for idx, p in enumerate(valid_normals):
        lbl = normal_labels[idx] if idx < len(normal_labels) else f"Normal {idx + 1}"
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            if rgb.size != (tile, tile):
                rgb = rgb.resize((tile, tile), Image.Resampling.LANCZOS)
            panels.append((rgb, lbl))

    cols = 4 if len(panels) in (8, 11, 12) else (3 if len(panels) >= 6 else 2)
    rows = (len(panels) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile, rows * tile), (24, 24, 28))
    draw = ImageDraw.Draw(sheet)
    for idx, (panel_img, lbl) in enumerate(panels):
        x, y = (idx % cols) * tile, (idx // cols) * tile
        sheet.paste(panel_img, (x, y))
        box_w = max(175, len(lbl) * 8 + 26)
        draw.rectangle([x + 6, y + 6, x + box_w, y + 30], fill=(0, 0, 0))
        draw.text((x + 12, y + 11), lbl, fill=(240, 240, 240))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return str(out_path)


def inspect_glb_fast(glb_path: Path) -> dict[str, Any]:
    import trimesh

    sc = trimesh.load(str(glb_path), force="scene")
    geoms = list(sc.geometry.values())
    verts = sum(len(g.vertices) for g in geoms)
    faces = sum(len(g.faces) for g in geoms)
    watertight = all(bool(g.is_watertight) for g in geoms) if geoms else False
    ext = [round(float(v), 4) for v in sc.extents] if sc.extents is not None else [0.0, 0.0, 0.0]
    bounds_min = [round(float(v), 4) for v in sc.bounds[0]] if sc.bounds is not None else [0.0, 0.0, 0.0]
    bounds_max = [round(float(v), 4) for v in sc.bounds[1]] if sc.bounds is not None else [0.0, 0.0, 0.0]
    return {
        "vertices": verts,
        "faces": faces,
        "mesh_parts": len(geoms),
        "watertight": watertight,
        "extents_xyz": ext,
        "bounds_min": bounds_min,
        "bounds_max": bounds_max,
        "size_mb": round(glb_path.stat().st_size / 1e6, 2),
    }


def collect_outputs_by_role(
    history_entry: dict[str, Any],
    output_roles: dict[str, str],
    comfy_dir: Path = COMFY_DIR,
) -> dict[str, Any]:
    """
    Resolve ComfyUI history outputs explicitly by semantic `output_roles` node IDs rather than guessing `glb_files[-1]`.
    Falls back gracefully if an external `--workflow-json` omits `_meta.title` tags.
    """
    outputs = history_entry.get("outputs", {})

    def files_for_node(nid: str | None, key: str) -> list[Path]:
        if not nid or str(nid) not in outputs:
            return []
        out_block = outputs[str(nid)]
        return [
            comfy_dir / "output" / item.get("subfolder", "") / item["filename"]
            for item in out_block.get(key, [])
        ]

    all_glbs: list[Path] = []
    for _nid, out_block in outputs.items():
        for item in out_block.get("3d", []):
            all_glbs.append(comfy_dir / "output" / item.get("subfolder", "") / item["filename"])

    final_glbs = files_for_node(output_roles.get("save_glb_final"), "3d")
    primary_glb = final_glbs[-1] if final_glbs else (all_glbs[-1] if all_glbs else None)

    hp_glbs = files_for_node(output_roles.get("save_glb_highpoly"), "3d")
    highpoly_glb = hp_glbs[-1] if hp_glbs else None

    maps: dict[str, Path] = {}
    for map_key, role_name in (
        ("albedo", "save_map_albedo"),
        ("normal", "save_map_normal"),
        ("roughness", "save_map_roughness"),
        ("metallic", "save_map_metallic"),
        ("ao", "save_map_ao"),
    ):
        found = files_for_node(output_roles.get(role_name), "images")
        if found:
            maps[map_key] = found[-1]

    side_imgs = sorted(files_for_node(output_roles.get("save_preview_side"), "images"))
    iso_imgs = sorted(files_for_node(output_roles.get("save_preview_iso"), "images"))
    closeup_imgs = sorted(files_for_node(output_roles.get("save_preview_closeup"), "images"))
    normal_imgs = sorted(files_for_node(output_roles.get("save_preview_normal"), "images"))

    # Fallback preview discovery for untagged external workflows
    if not side_imgs and not iso_imgs:
        for _nid, out_block in outputs.items():
            for item in out_block.get("images", []):
                p = comfy_dir / "output" / item.get("subfolder", "") / item["filename"]
                if "_map_" in item["filename"]:
                    continue
                if "_iso_" in item["filename"]:
                    iso_imgs.append(p)
                elif "_closeup_" in item["filename"]:
                    closeup_imgs.append(p)
                elif "_normal_" in item["filename"]:
                    normal_imgs.append(p)
                else:
                    side_imgs.append(p)
        side_imgs.sort()
        iso_imgs.sort()
        closeup_imgs.sort()
        normal_imgs.sort()

    return {
        "primary_glb": primary_glb,
        "highpoly_glb": highpoly_glb,
        "all_glbs": all_glbs,
        "maps": maps,
        "side_imgs": side_imgs,
        "iso_imgs": iso_imgs,
        "closeup_imgs": closeup_imgs,
        "normal_imgs": normal_imgs,
    }


def _peek_hygiene_options(job: dict[str, Any]) -> tuple[str, int, float]:
    """Extract alpha hygiene settings respecting params_json < explicit job fields precedence."""
    base: dict[str, Any] = {}
    pj = job.get("params_json")
    if isinstance(pj, dict):
        base.update(pj)
    elif isinstance(pj, str) and pj.strip():
        p = Path(pj)
        if p.exists() and p.is_file():
            base.update(json.loads(p.read_text(encoding="utf-8")))
        else:
            base.update(json.loads(pj))

    def _pick(key: str, default: Any) -> Any:
        if key in job and job[key] is not None:
            return job[key]
        if key in base and base[key] is not None:
            return base[key]
        return default

    mode = wc.normalize_alpha_hygiene(_pick("alpha_hygiene", "auto"))
    threshold = int(_pick("alpha_threshold", 24))
    min_ratio = float(_pick("alpha_min_component_ratio", 0.015))
    return mode, threshold, min_ratio


def _sanitize_input_png_if_needed(
    filename: str | None,
    use_alpha: bool,
    hygiene_mode: str,
    alpha_threshold: int,
    min_component_ratio: float,
) -> tuple[str | None, dict[str, Any] | None]:
    if not filename or not use_alpha or hygiene_mode == "off":
        return filename, None
    src = COMFY_INPUT / filename
    if not src.exists() or src.suffix.lower() != ".png":
        return filename, None
    clean_name = f"{src.stem}_clean.png"
    dst = COMFY_INPUT / clean_name
    stats = ih.sanitize_transparent_png(
        src,
        dst,
        alpha_threshold=alpha_threshold,
        min_component_ratio=min_component_ratio,
        decontaminate=True,
    )
    return clean_name, stats


def prepare_job_workflow(args_dict: dict[str, Any]) -> tuple[wc.ComposedWorkflow, str, str, bool]:
    """
    Resolve split-2x2, auto-reassembly, per-view alpha detection, Alpha Hygiene cleaning,
    turnaround preflight inspection, and compose (or load external) workflow.
    Returns `(composed, prefix, preview_preset, alpha_bypass)`.
    """
    job = dict(args_dict)
    prefix = str(job.get("prefix") or "asset")

    # Auto-reassemble chunked uploads if needed before reading inputs
    _auto_reassemble_if_needed(job.get("image"))
    _auto_reassemble_if_needed(job.get("normal"))
    _auto_reassemble_if_needed(job.get("mesh"))
    _auto_reassemble_if_needed(job.get("normal_map"))
    _auto_reassemble_if_needed(job.get("ao_map"))

    # External ComfyUI workflow JSON pass-through
    workflow_json = job.get("workflow_json")
    if workflow_json:
        overrides = list(job.get("overrides") or job.get("override") or [])
        composed = wc.load_external_workflow(workflow_json, overrides=overrides, prefix=prefix)
        preview_preset = str(job.get("preview_preset") or "object_6view")
        return composed, prefix, preview_preset, False

    hygiene_mode, alpha_threshold, alpha_min_ratio = _peek_hygiene_options(job)
    hygiene_report: dict[str, Any] = {}
    input_warnings: list[str] = []

    # Optional server-side 2x2 turnaround grid auto-splitting
    if job.get("split_2x2"):
        img_name = job.get("image")
        if not img_name:
            raise ValueError("--split-2x2 requires --image <2x2_grid.png>.")
        src_img = COMFY_INPUT / img_name
        if not src_img.exists():
            raise FileNotFoundError(f"2x2 grid image not found in ComfyUI input: {src_img}")
        grid_order = wc.parse_grid_order(str(job.get("grid_order") or "front,right,back,left"))
        trim_px = int(job.get("trim_border") or 0)
        split_paths = wc.split_grid_2x2(src_img, COMFY_INPUT, prefix=f"{prefix}_view", grid_order=grid_order, trim_border_px=trim_px)
        existing_extra = job.get("extra_views") or {}
        if isinstance(existing_extra, str):
            existing_extra = json.loads(existing_extra) if existing_extra.strip() else {}
        merged_extra = dict(existing_extra)
        if "front" in split_paths:
            job["image"] = split_paths["front"].name
        for vname, vpath in split_paths.items():
            if vname != "front" and vname not in merged_extra:
                merged_extra[vname] = vpath.name
        job["extra_views"] = merged_extra
        if not job.get("geom") and not job.get("pipeline"):
            job["multiview"] = True

    # Resolve per-image RGBA alpha bypass
    alpha_mode = str(job.get("alpha") or "auto")
    img_name = job.get("image")
    normal_name = job.get("normal")
    primary_img_path = (COMFY_INPUT / img_name) if img_name else ((COMFY_INPUT / normal_name) if normal_name else None)
    use_alpha = _resolve_alpha_flag(alpha_mode, primary_img_path)
    job["alpha_bypass"] = use_alpha

    # Apply Alpha Hygiene to primary transparent PNG before ComfyUI ingestion
    if img_name and use_alpha and hygiene_mode != "off":
        clean_name, stats = _sanitize_input_png_if_needed(
            img_name, True, hygiene_mode, alpha_threshold, alpha_min_ratio
        )
        if clean_name and stats is not None:
            job["image"] = clean_name
            hygiene_report["front"] = stats
    elif not img_name and normal_name and use_alpha and hygiene_mode != "off":
        clean_name, stats = _sanitize_input_png_if_needed(
            normal_name, True, hygiene_mode, alpha_threshold, alpha_min_ratio
        )
        if clean_name and stats is not None:
            job["normal"] = clean_name
            hygiene_report["normal"] = stats

    extra_views = job.get("extra_views") or {}
    if isinstance(extra_views, str):
        extra_views = json.loads(extra_views) if extra_views.strip() else {}
    else:
        extra_views = dict(extra_views)
    for ev_name in extra_views.values():
        _auto_reassemble_if_needed(ev_name)

    extra_views_alpha: dict[str, bool] = {}
    for k, v in list(extra_views.items()):
        if not v:
            continue
        ev_alpha = _resolve_alpha_flag(alpha_mode, COMFY_INPUT / v)
        extra_views_alpha[k] = ev_alpha
        if ev_alpha and hygiene_mode != "off":
            clean_ev, ev_stats = _sanitize_input_png_if_needed(
                v, True, hygiene_mode, alpha_threshold, alpha_min_ratio
            )
            if clean_ev and ev_stats is not None:
                extra_views[k] = clean_ev
                hygiene_report[k] = ev_stats

    job["extra_views"] = extra_views
    job["extra_views_alpha"] = extra_views_alpha

    # Preflight turnaround inspection when multiple views are present
    if extra_views:
        inspect_map: dict[str, Path] = {}
        if job.get("image"):
            p_front = COMFY_INPUT / str(job["image"])
            if p_front.exists():
                inspect_map["front"] = p_front
        for k, v in extra_views.items():
            if v:
                pv = COMFY_INPUT / str(v)
                if pv.exists():
                    inspect_map[k] = pv
        if len(inspect_map) >= 2:
            insp = ih.inspect_turnaround_views(
                inspect_map,
                alpha_threshold=alpha_threshold,
                min_component_ratio=alpha_min_ratio,
            )
            hygiene_report["turnaround_inspection"] = insp
            input_warnings.extend(insp.get("warnings") or [])

    spec = wc.spec_from_dict(job)
    composed = wc.compose_workflow(spec)
    composed.hygiene_report = hygiene_report
    composed.input_warnings = input_warnings
    return composed, spec.prefix, spec.preview_preset, use_alpha


def run_single_job(args_dict: dict[str, Any], comfy_url: str) -> dict[str, Any]:
    composed, prefix, preview_preset, use_alpha = prepare_job_workflow(args_dict)
    entry, dt, peak_vram = queue_and_wait(comfy_url, composed.workflow, timeout_s=int(args_dict.get("timeout", 600)))

    collected = collect_outputs_by_role(entry, composed.output_roles, comfy_dir=COMFY_DIR)
    primary_glb: Path | None = collected["primary_glb"]
    highpoly_glb: Path | None = collected["highpoly_glb"]
    all_glbs: list[Path] = collected["all_glbs"]
    maps: dict[str, Path] = collected["maps"]

    qa_sheet_path = COMFY_OUTPUT_3D / f"{prefix}_qa_sheet.png"
    qa_sheet = stitch_qa_sheet(
        collected["side_imgs"],
        collected["iso_imgs"],
        qa_sheet_path,
        preview_preset=preview_preset,
        closeup_paths=collected["closeup_imgs"],
        normal_paths=collected["normal_imgs"],
    )

    mesh_metrics = inspect_glb_fast(primary_glb) if (primary_glb and primary_glb.exists()) else {}

    def rel_content(p: Path | None) -> str | None:
        if not p:
            return None
        return str(p).lstrip("/")

    eff = composed.effective_params
    manifest: dict[str, Any] = {
        "ok": True,
        "prefix": prefix,
        "tier": eff.get("tier"),
        "pipeline": eff.get("pipeline"),
        "geom": eff.get("geom"),
        "refine": eff.get("refine"),
        "tex": eff.get("tex"),
        "preset": eff.get("preset"),
        "preview_preset": preview_preset,
        "alpha_bypass": use_alpha,
        "input_image": eff.get("image"),
        "input_normal": eff.get("normal"),
        "input_mesh": eff.get("mesh"),
        "seed": eff.get("seed"),
        "target_faces": eff.get("faces"),
        "tex_size": eff.get("tex_size"),
        "elapsed_s": round(dt, 1),
        "peak_vram_mib": peak_vram,
        "primary_glb_remote": rel_content(primary_glb),
        "highpoly_glb_remote": rel_content(highpoly_glb),
        "all_glbs_remote": [rel_content(p) for p in all_glbs],
        "maps_remote": {k: rel_content(v) for k, v in maps.items()},
        "qa_sheet_remote": rel_content(Path(qa_sheet)) if qa_sheet else None,
        "preview_front_remote": rel_content(collected["side_imgs"][0]) if collected["side_imgs"] else None,
        "preview_oblique_remote": (
            rel_content(collected["iso_imgs"][0])
            if collected["iso_imgs"]
            else (rel_content(collected["side_imgs"][1]) if len(collected["side_imgs"]) > 1 else None)
        ),
        "output_roles": composed.output_roles,
        "required_packs": composed.required_packs,
        "effective_params": eff,
        "alpha_hygiene": composed.hygiene_report,
        "input_warnings": composed.input_warnings,
        "metrics": mesh_metrics,
    }
    manifest_path = COMFY_OUTPUT_3D / f"{prefix}_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest["manifest_remote"] = rel_content(manifest_path)
    return manifest


def _resolve_remote_output_path(remote_rel: str | None, comfy_dir: Path = COMFY_DIR) -> Path | None:
    if not remote_rel:
        return None
    p = Path(remote_rel)
    if p.is_absolute() and p.exists():
        return p
    abs_root = Path("/") / str(remote_rel).lstrip("/")
    if abs_root.exists():
        return abs_root
    # Strip leading `content/ComfyUI/` prefix when running locally against a temp comfy_dir
    rel_str = str(remote_rel).lstrip("/")
    marker = "ComfyUI/"
    if marker in rel_str:
        sub = rel_str.split(marker, 1)[1]
        cand = comfy_dir / sub
        if cand.exists():
            return cand
    cand2 = comfy_dir / rel_str
    return cand2 if cand2.exists() else None


def _extract_candidate_preview_pair(
    res: dict[str, Any],
    tile: int,
    comfy_dir: Path = COMFY_DIR,
) -> tuple[Image.Image, Image.Image] | None:
    """Load (front, oblique) preview images for a succeeded candidate, falling back to qa_sheet tiles."""
    front_p = _resolve_remote_output_path(res.get("preview_front_remote"), comfy_dir)
    oblique_p = _resolve_remote_output_path(res.get("preview_oblique_remote"), comfy_dir)

    front_im: Image.Image | None = None
    oblique_im: Image.Image | None = None

    if front_p is not None:
        with Image.open(front_p) as im:
            front_im = im.convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS)
    if oblique_p is not None:
        with Image.open(oblique_p) as im:
            oblique_im = im.convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS)

    if front_im is None or oblique_im is None:
        qa_p = _resolve_remote_output_path(res.get("qa_sheet_remote"), comfy_dir)
        if qa_p is not None:
            with Image.open(qa_p) as qa:
                rgb_qa = qa.convert("RGB")
                qw, qh = rgb_qa.size
                if front_im is None:
                    crop_f = rgb_qa.crop((0, 0, min(512, qw), min(512, qh)))
                    front_im = crop_f.resize((tile, tile), Image.Resampling.LANCZOS)
                if oblique_im is None:
                    # Prefer Iso-Front tile (col 1, row 1 in 3x2 or col 0, row 1 in 4x2) or Right tile
                    if qw >= 1024 and qh >= 1024:
                        crop_o = rgb_qa.crop((512, 512, min(1024, qw), min(1024, qh)))
                    elif qw >= 1024:
                        crop_o = rgb_qa.crop((512, 0, min(1024, qw), min(512, qh)))
                    else:
                        crop_o = rgb_qa
                    oblique_im = crop_o.resize((tile, tile), Image.Resampling.LANCZOS)

    if front_im is None and oblique_im is None:
        return None
    if front_im is None:
        front_im = oblique_im.copy()  # type: ignore[union-attr]
    if oblique_im is None:
        oblique_im = front_im.copy()
    return front_im, oblique_im


def stitch_compare_sheet(
    results: list[dict[str, Any]],
    out_path: Path,
    *,
    comfy_dir: Path = COMFY_DIR,
    tile: int = 512,
    diff_keys: list[str] | None = None,
) -> str | None:
    """
    Stitch a multi-candidate comparison grid (`compare_sheet.png`) combining each succeeded candidate's
    Front + Oblique previews with its candidate number, seed, and varying parameters.
    Tolerates partial batch failures gracefully; returns None only if no candidate produced preview images.
    """
    cards: list[tuple[int, dict[str, Any], Image.Image, Image.Image]] = []
    for idx, r in enumerate(results):
        if not r.get("ok"):
            continue
        pair = _extract_candidate_preview_pair(r, tile=tile, comfy_dir=comfy_dir)
        if pair is not None:
            cards.append((idx + 1, r, pair[0], pair[1]))

    if not cards:
        return None

    # Automatically detect keys that vary across succeeded candidates (excluding prefix/seed/image)
    if diff_keys is None:
        ignore = {"prefix", "seed", "image", "extra_views", "extra_views_alpha", "overrides"}
        key_values: dict[str, set[str]] = {}
        for _, r, _, _ in cards:
            eff = r.get("effective_params") or {}
            overrides_map = r.get("variant_overrides") or {}
            merged = {**eff, **overrides_map}
            for k, v in merged.items():
                if k in ignore:
                    continue
                key_values.setdefault(k, set()).add(json.dumps(v, sort_keys=True, ensure_ascii=False))
        diff_keys = sorted(k for k, vals in key_values.items() if len(vals) > 1)

    header_h = 36
    card_w = tile * 2
    card_h = tile + header_h
    pad = 8
    cols = 2 if len(cards) > 4 else 1
    rows = (len(cards) + cols - 1) // cols

    sheet_w = cols * card_w + (cols + 1) * pad
    sheet_h = rows * card_h + (rows + 1) * pad
    sheet = Image.new("RGB", (sheet_w, sheet_h), (20, 20, 24))
    draw = ImageDraw.Draw(sheet)

    for c_idx, (cand_num, r, front_im, oblique_im) in enumerate(cards):
        col = c_idx % cols
        row = c_idx // cols
        x0 = pad + col * (card_w + pad)
        y0 = pad + row * (card_h + pad)

        eff = r.get("effective_params") or {}
        seed_val = r.get("seed", eff.get("seed"))
        parts = [f"#{cand_num}", f"seed={seed_val}"]
        v_label = r.get("variant_label")
        if v_label:
            parts.append(str(v_label))
        for dk in diff_keys[:5]:
            val = (r.get("variant_overrides") or {}).get(dk, eff.get(dk))
            if val is not None:
                parts.append(f"{dk}={val}")
        elapsed = r.get("elapsed_s")
        if elapsed is not None:
            parts.append(f"{elapsed}s")
        header_txt = " | ".join(parts)

        draw.rectangle([x0, y0, x0 + card_w - 1, y0 + header_h - 1], fill=(12, 12, 16))
        draw.text((x0 + 10, y0 + 11), header_txt, fill=(242, 242, 245))
        sheet.paste(front_im, (x0, y0 + header_h))
        sheet.paste(oblique_im, (x0 + tile, y0 + header_h))
        draw.rectangle([x0 + 6, y0 + header_h + 6, x0 + 76, y0 + header_h + 26], fill=(0, 0, 0))
        draw.text((x0 + 12, y0 + header_h + 10), "Front", fill=(230, 230, 230))
        draw.rectangle([x0 + tile + 6, y0 + header_h + 6, x0 + tile + 96, y0 + header_h + 26], fill=(0, 0, 0))
        draw.text((x0 + tile + 12, y0 + header_h + 10), "Oblique", fill=(230, 230, 230))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, format="PNG")
    return str(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab ComfyUI 3D job runner")
    parser.add_argument("--comfy-url", default=COMFY_URL)
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", help="Inspect GPU, ComfyUI health, and installed model packs")

    p_params = sub.add_parser("params", help="Print structured parameter registry JSON (quality knobs & tuning hints)")
    p_params.add_argument(
        "--stage",
        choices=["pipeline", "preprocess", "geometry", "refine", "mesh", "texture", "output"],
        help="Optional stage filter",
    )

    p_reasm = sub.add_parser("reassemble", help="Reassemble a chunked upload (.chunks.json + .partNNN)")
    p_reasm.add_argument("--manifest", required=True, help="Path to .chunks.json file")
    p_reasm.add_argument("--keep-parts", action="store_true", help="Keep .partNNN files after reassembly")

    p_run = sub.add_parser("run", help="Run a single declarative 3D asset job (or external --workflow-json)")
    wc.add_composer_arguments(p_run, require_prefix=True)
    p_run.add_argument("--split-2x2", action="store_true", default=None, help="Auto-split a 2x2 turnaround --image into 4 views inside ComfyUI/input/")
    p_run.add_argument("--grid-order", default="front,right,back,left", help="Quadrant order TL,TR,BL,BR for --split-2x2")
    p_run.add_argument("--trim-border", type=int, default=0, help="Trim pixels from each quadrant edge during --split-2x2")
    p_run.add_argument("--timeout", type=int, default=600)

    p_batch = sub.add_parser("batch", help="Run multiple jobs from a JSON manifest file")
    p_batch.add_argument("--manifest", required=True, help="Path to JSON file containing a list of job dicts")
    p_batch.add_argument("--compare-out", default=None, help="Optional PNG output path for stitched multi-candidate compare_sheet.png")
    p_batch.add_argument("--summary-out", default=None, help="Optional JSON output path for batch_manifest.json")

    args = parser.parse_args()

    if args.cmd == "doctor":
        print(json.dumps(cmd_doctor(args.comfy_url), indent=2))
        return

    if args.cmd == "params":
        print(json.dumps({"params": wc.get_param_registry(args.stage)}, indent=2))
        return

    if args.cmd == "reassemble":
        res = reassemble_chunks(Path(args.manifest), keep_parts=args.keep_parts)
        print(json.dumps(res, indent=2))
        return

    if args.cmd == "run":
        spec = wc.namespace_to_spec_dict(args)
        spec["alpha"] = args.alpha
        spec["timeout"] = args.timeout
        if args.workflow_json:
            spec["workflow_json"] = args.workflow_json
        if args.split_2x2:
            spec["split_2x2"] = True
            spec["grid_order"] = args.grid_order
            spec["trim_border"] = args.trim_border
        res = run_single_job(spec, args.comfy_url)
        print(json.dumps(res, indent=2))
        return

    if args.cmd == "batch":
        jobs = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        results = []
        for idx, job in enumerate(jobs):
            job_copy = dict(job)
            variant_overrides = job_copy.pop("variant_overrides", None)
            variant_label = job_copy.pop("variant_label", None)
            variant_index = job_copy.pop("variant_index", idx + 1)
            try:
                res = run_single_job(job_copy, args.comfy_url)
                res["variant_index"] = variant_index
                if variant_label:
                    res["variant_label"] = variant_label
                if variant_overrides:
                    res["variant_overrides"] = variant_overrides
                results.append(res)
            except Exception as e:
                results.append({
                    "ok": False,
                    "index": idx,
                    "variant_index": variant_index,
                    "variant_label": variant_label,
                    "variant_overrides": variant_overrides,
                    "prefix": job_copy.get("prefix"),
                    "seed": job_copy.get("seed"),
                    "error": str(e),
                })

        compare_remote: str | None = None
        if args.compare_out:
            compare_path = Path(args.compare_out)
            stitched = stitch_compare_sheet(results, compare_path)
            if stitched:
                compare_remote = str(Path(stitched)).lstrip("/")

        succeeded = sum(1 for r in results if r.get("ok"))
        failed = sum(1 for r in results if not r.get("ok"))
        summary: dict[str, Any] = {
            "ok": all(r.get("ok") for r in results),
            "total": len(results),
            "succeeded": succeeded,
            "failed": failed,
            "compare_sheet_remote": compare_remote,
            "results": results,
        }
        if args.summary_out:
            sum_path = Path(args.summary_out)
            sum_path.parent.mkdir(parents=True, exist_ok=True)
            summary["batch_manifest_remote"] = str(sum_path).lstrip("/")
            sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
