"""
Local CLI & agent helper for the Colab ComfyUI 3D toolkit (toolkits/colab-comfy3d).

Subcommands:
  sync-runtime       Push colab scripts (including workflow_composer.py) and workflow JSONs to /content/colab-comfy3d/.
  params             Print the structured quality-tuning parameter registry JSON (self-discovery for agents).
  diagnose           Query the symptom->fix/pivot troubleshooting playbook (anti-loop decision tree).
  split-2x2          Split a local 2x2 turnaround image into 4 lossless PNG quadrant files.
  upload             Upload a file (auto-chunked >25 MB) or `--split-2x2` 4-view sheet to a Colab runtime via proxy HTTP.
  download           Download a single file from a Colab runtime via proxy HTTP.
  download-manifest  Download manifest, QA sheet, primary GLB, optional highpoly GLB, and exported PBR maps locally.
  qa-brief           Print a strict, parameter-aware visual QA prompt for a newly spawned independent QA subagent.
  build              Compose a ComfyUI API workflow JSON locally via `colab/workflow_composer.py`.
  run                Submit a composed (or external `--workflow-json`) workflow directly to a reachable ComfyUI endpoint.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import json
import ssl
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, TypeVar

ROOT_DIR = Path(__file__).resolve().parent.parent
COLAB_DIR = ROOT_DIR / "colab"
WORKFLOWS_DIR = ROOT_DIR / "workflows"

if str(COLAB_DIR) not in sys.path:
    sys.path.insert(0, str(COLAB_DIR))

import workflow_composer as wc  # noqa: E402

CHUNK_THRESHOLD_BYTES = 25 * 1024 * 1024  # 25 MB
CHUNK_SIZE_BYTES = 20 * 1024 * 1024       # 20 MB (well below 45 MB proxy JSON/base64 limit)
DOWNLOAD_CHUNK_BYTES = 8 * 1024 * 1024    # 8 MB (safely below Colab proxy ~12-15 MB stream cutoff)
TRANSIENT_HTTP_CODES = (429, 502, 503, 504)
_T = TypeVar("_T")

SLOT_QA_RUBRICS: dict[str, str] = {
    "character": (
        "Full character or bust: Evaluate facial anatomy, symmetry, eye/nose/lip sharpness, head-to-body proportions, "
        "clean limb/finger separation, costume layering depth, back/side consistency, and skin/cloth/metal PBR separation."
    ),
    "hair": (
        "Character hair / wig / headdress: Evaluate silhouette flow, strand clustering volume, hairline attachment edge, "
        "head interior clearance, and non-metallic sheen consistency across front/side/back/top views."
    ),
    "armor": (
        "Wearable armor / helmet / pauldron / shield: Evaluate clean inner clearance/cavity where applicable, plate layering, "
        "bevel crispness, symmetry across all views, absence of paper-thin holes, and metal/leather/cloth PBR separation."
    ),
    "weapon": (
        "Held weapon / tool / staff: Evaluate shaft or blade straightness across all side views, crisp profile thickness "
        "(no paddle bloat or corkscrew twist), intact tip/pommel, and unobstructed grip region."
    ),
    "monster": (
        "Creature / monster: Evaluate anatomical readability across all views, clean limb separation for rigging "
        "(no unintended arm/leg fusion), consistent back silhouette, and coherent organic/chitin/fur surface detail."
    ),
    "prop": (
        "Environment prop / statue / relic: Evaluate silhouette fidelity against concept, flat or stable grounding base, "
        "watertight volume without floating artifacts, and clean surface relief/material separation."
    ),
    "custom": (
        "Custom 3D asset: Evaluate silhouette accuracy against reference, topological cleanliness (no holes/blobs/seams), "
        "consistent front/side/back/top detail, and PBR material fidelity."
    ),
}

# Backward-compatible legacy slot aliases mapped to clean rubrics
SLOT_ALIASES: dict[str, str] = {
    "weapon_1h": "weapon",
    "weapon_2h": "weapon",
    "shield": "armor",
    "helmet_closed": "armor",
    "helmet_open": "armor",
    "pauldron": "armor",
    "armor_skin": "armor",
}


def has_real_png_alpha(path: Path) -> bool:
    """Detect whether a local PNG file has an alpha channel with transparent pixels."""
    if path.suffix.lower() != ".png" or not path.exists():
        return False
    try:
        from PIL import Image  # type: ignore

        with Image.open(path) as im:
            if "A" not in im.getbands():
                return False
            lo, _hi = im.getchannel("A").getextrema()
            return lo < 250
    except ImportError:
        pass
    data = path.read_bytes()
    if len(data) < 26 or data[:8] != b"\x89PNG\r\n\x1a\n":
        return False
    return data[25] in (4, 6)


def colab_ensure_dir(colab_url: str, token: str, remote_dir: str) -> None:
    """Ensure a nested directory exists on Colab via Jupyter Contents API (one level per PUT)."""
    parts = [p for p in remote_dir.strip("/").split("/") if p]
    cur = ""
    for part in parts:
        cur = f"{cur}/{part}" if cur else part
        url = f"{colab_url.rstrip('/')}/api/contents/{cur}"
        req = urllib.request.Request(
            url,
            data=json.dumps({"type": "directory"}).encode("utf-8"),
            method="PUT",
            headers={"X-Colab-Runtime-Proxy-Token": token, "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=30):
                pass
        except urllib.error.HTTPError as e:
            if e.code not in (409, 200, 201):
                raise


def _colab_put_bytes(colab_url: str, token: str, raw: bytes, remote_path: str) -> dict[str, Any]:
    remote = remote_path.lstrip("/")
    body = json.dumps({
        "type": "file",
        "format": "base64",
        "content": base64.b64encode(raw).decode("ascii"),
    }).encode("utf-8")
    url = f"{colab_url.rstrip('/')}/api/contents/{remote}"
    req = urllib.request.Request(
        url,
        data=body,
        method="PUT",
        headers={"X-Colab-Runtime-Proxy-Token": token, "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read().decode("utf-8"))


def colab_upload(
    colab_url: str,
    token: str,
    local_path: Path,
    remote_path: str,
    chunk_threshold: int = CHUNK_THRESHOLD_BYTES,
    chunk_size: int = CHUNK_SIZE_BYTES,
) -> dict[str, Any]:
    """
    Upload a local file to Colab via proxy HTTP.
    Files larger than `chunk_threshold` (default 25 MB) are automatically split into `chunk_size` (default 20 MB)
    `.partNNN` chunks plus `<remote>.chunks.json` manifest (auto-reassembled by `colab_job_runner.py`).
    """
    remote = remote_path.lstrip("/")
    parent = "/".join(remote.split("/")[:-1])
    if parent:
        colab_ensure_dir(colab_url, token, parent)
    raw = local_path.read_bytes()

    if len(raw) <= chunk_threshold:
        res = _colab_put_bytes(colab_url, token, raw, remote)
        return {
            "chunked": False,
            "name": res.get("name", Path(remote).name),
            "path": res.get("path", remote),
            "size": len(raw),
        }

    sha256 = hashlib.sha256(raw).hexdigest()
    parts_remote: list[str] = []
    idx = 0
    for offset in range(0, len(raw), chunk_size):
        chunk = raw[offset : offset + chunk_size]
        part_remote = f"{remote}.part{idx:03d}"
        _colab_put_bytes(colab_url, token, chunk, part_remote)
        parts_remote.append(part_remote)
        idx += 1

    manifest_remote = f"{remote}.chunks.json"
    manifest_payload = {
        "target_remote": remote,
        "total_bytes": len(raw),
        "sha256": sha256,
        "chunk_size": chunk_size,
        "parts": parts_remote,
    }
    _colab_put_bytes(colab_url, token, json.dumps(manifest_payload, indent=2).encode("utf-8"), manifest_remote)
    return {
        "chunked": True,
        "name": Path(remote).name,
        "path": remote,
        "size": len(raw),
        "sha256": sha256,
        "parts": parts_remote,
        "manifest_remote": manifest_remote,
        "reassemble_hint": f"python3 /content/colab-comfy3d/colab/colab_job_runner.py reassemble --manifest /{manifest_remote}",
    }


def _is_retryable_download_error(exc: BaseException) -> bool:
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in TRANSIENT_HTTP_CODES
    if isinstance(exc, (TimeoutError, http.client.IncompleteRead, http.client.RemoteDisconnected, ConnectionError)):
        return True
    if isinstance(exc, urllib.error.URLError):
        return not isinstance(exc.reason, ssl.SSLCertVerificationError)
    return False


def _retry_download_call(
    fn: Callable[[], _T],
    *,
    retries: int = 3,
    base_delay_s: float = 1.0,
    max_delay_s: float = 8.0,
) -> _T:
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as exc:
            if attempt >= retries or not _is_retryable_download_error(exc):
                raise
            delay = min(max_delay_s, base_delay_s * (2 ** attempt))
            attempt += 1
            time.sleep(delay)


def _parse_content_range(header_val: str | None) -> tuple[int, int, int] | None:
    if not header_val:
        return None
    s = header_val.strip()
    if not s.lower().startswith("bytes "):
        return None
    rest = s[6:].strip()
    if "/" not in rest:
        return None
    range_part, total_part = rest.split("/", 1)
    if total_part.strip() == "*" or "-" not in range_part:
        return None
    start_s, end_s = range_part.split("-", 1)
    try:
        start = int(start_s.strip())
        end = int(end_s.strip())
        total = int(total_part.strip())
    except ValueError:
        return None
    if start < 0 or end < start or total <= 0 or end >= total:
        return None
    return start, end, total


def _fetch_download_chunk(
    url: str,
    token: str,
    *,
    timeout: int,
    range_header: str | None = None,
) -> tuple[int, bytes, str | None]:
    headers = {"X-Colab-Runtime-Proxy-Token": token}
    if range_header:
        headers["Range"] = range_header

    def _do_req() -> tuple[int, bytes, str | None]:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = int(getattr(resp, "status", 200))
            hdrs = getattr(resp, "headers", None)
            content_range = hdrs.get("Content-Range") if hdrs else None
            content_len_raw = hdrs.get("Content-Length") if hdrs else None
            data = resp.read()
            if status == 206:
                parsed = _parse_content_range(content_range)
                if parsed is not None:
                    expected = parsed[1] - parsed[0] + 1
                    if len(data) != expected:
                        raise http.client.IncompleteRead(data, expected - len(data))
            elif content_len_raw is not None:
                try:
                    expected = int(content_len_raw)
                except ValueError:
                    expected = -1
                if expected >= 0 and len(data) != expected:
                    raise http.client.IncompleteRead(data, expected - len(data))
            return status, data, content_range

    return _retry_download_call(_do_req)


def colab_download(
    colab_url: str,
    token: str,
    remote_path: str,
    local_path: Path,
    *,
    timeout: int = 180,
    chunk_size: int = DOWNLOAD_CHUNK_BYTES,
) -> int:
    """Download a remote file using 8 MB HTTP Range chunks with per-chunk retry and atomic `.downloading` rename."""
    remote = remote_path.lstrip("/")
    url = f"{colab_url.rstrip('/')}/files/{urllib.parse.quote(remote, safe='/')}"
    lp = Path(local_path)
    lp.parent.mkdir(parents=True, exist_ok=True)
    csize = max(1, int(chunk_size))
    tmp_path = lp.with_name(f"{lp.name}.downloading")

    try:
        try:
            status, first_data, first_cr = _fetch_download_chunk(
                url, token, timeout=timeout, range_header=f"bytes=0-{csize - 1}"
            )
        except urllib.error.HTTPError as exc:
            cr = (exc.headers.get("Content-Range") or "").strip().lower() if exc.headers else ""
            if exc.code == 416 and cr == "bytes */0":
                tmp_path.write_bytes(b"")
                tmp_path.replace(lp)
                return 0
            if exc.code == 416:
                status, first_data, first_cr = _fetch_download_chunk(url, token, timeout=timeout, range_header=None)
            else:
                raise

        if status == 206:
            parsed = _parse_content_range(first_cr)
            if parsed is None:
                raise RuntimeError(f"Server returned HTTP 206 without valid Content-Range for {remote}: {first_cr!r}")
            start, end, total = parsed
            if start != 0 or len(first_data) != (end - start + 1):
                raise RuntimeError(f"Invalid initial chunk response for {remote}: {first_cr!r}")

            written = 0
            with open(tmp_path, "wb") as out_f:
                out_f.write(first_data)
                written += len(first_data)
                offset = end + 1
                while offset < total:
                    req_end = min(offset + csize - 1, total - 1)
                    c_status, c_data, c_cr = _fetch_download_chunk(
                        url, token, timeout=timeout, range_header=f"bytes={offset}-{req_end}"
                    )
                    if c_status != 206:
                        raise RuntimeError(f"Expected HTTP 206 for range {offset}-{req_end} of {remote}, got {c_status}")
                    c_parsed = _parse_content_range(c_cr)
                    if c_parsed is None or c_parsed[0] != offset or c_parsed[2] != total:
                        raise RuntimeError(f"Content-Range mismatch for {remote}: {c_cr!r}")
                    expected_len = c_parsed[1] - c_parsed[0] + 1
                    if len(c_data) != expected_len:
                        raise RuntimeError(f"Chunk byte count mismatch for {remote}: got {len(c_data)}, expected {expected_len}")
                    out_f.write(c_data)
                    written += len(c_data)
                    offset = c_parsed[1] + 1

            if written != total:
                raise RuntimeError(f"Total byte count mismatch for {remote}: wrote {written}, expected {total}")
            tmp_path.replace(lp)
            return written

        tmp_path.write_bytes(first_data)
        tmp_path.replace(lp)
        return len(first_data)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def cmd_sync_runtime(colab_url: str, token: str, remote_root: str = "content/colab-comfy3d") -> dict[str, Any]:
    uploaded: list[str] = []
    for sub_dir, local_dir in [("colab", COLAB_DIR), ("workflows", WORKFLOWS_DIR)]:
        for f in sorted(local_dir.iterdir()):
            if f.is_file() and f.suffix in (".py", ".json"):
                remote = f"{remote_root.strip('/')}/{sub_dir}/{f.name}"
                colab_upload(colab_url, token, f, remote)
                uploaded.append(remote)
    return {"ok": True, "remote_root": remote_root, "count": len(uploaded), "files": uploaded}


def cmd_download_manifest(
    colab_url: str,
    token: str,
    remote_manifest: str,
    out_dir: Path,
    include_all_glbs: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    local_manifest = out_dir / Path(remote_manifest).name
    colab_download(colab_url, token, remote_manifest, local_manifest)
    manifest = json.loads(local_manifest.read_text(encoding="utf-8"))

    downloaded: dict[str, Any] = {"manifest": str(local_manifest)}
    if manifest.get("qa_sheet_remote"):
        qa_local = out_dir / Path(manifest["qa_sheet_remote"]).name
        colab_download(colab_url, token, manifest["qa_sheet_remote"], qa_local)
        downloaded["qa_sheet"] = str(qa_local)

    # Primary GLB and optional highpoly GLB
    primary_remote = manifest.get("primary_glb_remote")
    highpoly_remote = manifest.get("highpoly_glb_remote")
    local_glbs: list[str] = []
    fetched_remotes: set[str] = set()

    if primary_remote:
        dst = out_dir / Path(primary_remote).name
        colab_download(colab_url, token, primary_remote, dst)
        downloaded["primary_glb"] = str(dst)
        local_glbs.append(str(dst))
        fetched_remotes.add(primary_remote)
    else:
        downloaded["primary_glb"] = None

    if highpoly_remote and highpoly_remote not in fetched_remotes:
        hp_dst = out_dir / Path(highpoly_remote).name
        colab_download(colab_url, token, highpoly_remote, hp_dst)
        downloaded["highpoly_glb"] = str(hp_dst)
        local_glbs.append(str(hp_dst))
        fetched_remotes.add(highpoly_remote)
    elif highpoly_remote:
        downloaded["highpoly_glb"] = downloaded["primary_glb"]
    else:
        downloaded["highpoly_glb"] = None

    if include_all_glbs:
        for rglb in manifest.get("all_glbs_remote", []):
            if rglb and rglb not in fetched_remotes:
                dst = out_dir / Path(rglb).name
                colab_download(colab_url, token, rglb, dst)
                local_glbs.append(str(dst))
                fetched_remotes.add(rglb)

    # Independent PBR maps (if exported via --export-maps)
    maps_local: dict[str, str] = {}
    maps_remote = manifest.get("maps_remote") or {}
    if maps_remote:
        maps_dir = out_dir / "maps"
        maps_dir.mkdir(parents=True, exist_ok=True)
        for map_key, rpath in maps_remote.items():
            if rpath:
                dst = maps_dir / Path(rpath).name
                colab_download(colab_url, token, rpath, dst)
                maps_local[map_key] = str(dst)

    downloaded["all_glbs"] = local_glbs
    downloaded["maps"] = maps_local
    downloaded["metrics"] = manifest.get("metrics", {})
    downloaded["effective_params"] = manifest.get("effective_params", {})
    downloaded["elapsed_s"] = manifest.get("elapsed_s")
    downloaded["peak_vram_mib"] = manifest.get("peak_vram_mib")
    return {"ok": True, **downloaded}


def cmd_qa_brief(
    concept: str,
    qa_sheet: str,
    slot: str,
    manifest_path: str | None = None,
    criteria: str | None = None,
) -> str:
    canonical_slot = SLOT_ALIASES.get(slot, slot)
    rubric = SLOT_QA_RUBRICS.get(canonical_slot, SLOT_QA_RUBRICS["custom"])
    metrics_block = ""
    params_block = ""
    if manifest_path and Path(manifest_path).exists():
        m = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        metrics = m.get("metrics", {})
        metrics_block = (
            f"\nMesh metrics (from manifest): geom={m.get('geom')}, refine={m.get('refine')}, tex={m.get('tex')}, "
            f"preset={m.get('preset')}, alpha_bypass={m.get('alpha_bypass')}, "
            f"faces={metrics.get('faces')}, vertices={metrics.get('vertices')}, "
            f"extents_xyz={metrics.get('extents_xyz')}, size_mb={metrics.get('size_mb')}.\n"
        )
        eff = m.get("effective_params")
        if eff:
            compact_keys = (
                "geom", "refine", "tex", "preset", "mv_fov", "geom_steps", "geom_cfg", "refine_steps", "refine_cfg",
                "remesh_res", "remesh_smooth_iters", "remesh_band", "remesh_fill", "remesh_qef", "faces", "crease_angle",
                "tex_size", "bake_cage_dist", "ao_samples", "ao_max_dist", "ao_strength",
                "ultratex_orbit_count", "ultratex_poles", "ultratex_steps", "ultratex_distill_strength",
                "ultratex_sla_keep", "ultratex_blend_exp", "ultratex_albedo_lora", "ultratex_mr_lora",
            )
            snapshot = {k: eff[k] for k in compact_keys if k in eff}
            params_block = f"Effective generation parameters:\n```json\n{json.dumps(snapshot, indent=2)}\n```\n"

    criteria_block = f"\nAdditional task-specific acceptance criteria:\n{criteria}\n" if criteria else ""

    return (
        "You are a brand-new, independent 3D Asset Visual QA Reviewer with NO prior generation context.\n"
        "Inspect both images using `read_file` with `MediaResolution: high`:\n"
        f"1. Reference 2D concept / turnaround: `{concept}`\n"
        f"2. Rendered 3D QA sheet: `{qa_sheet}`\n"
        f"{metrics_block}{params_block}\n"
        f"Category rubric ({slot}):\n{rubric}{criteria_block}\n"
        "Return a concise, strict QA report covering:\n"
        "1. Silhouette, anatomy/proportion & geometric fidelity vs reference (warping, holes, softened features, side-view bloat).\n"
        "2. Surface texture sharpness, UV seams, and front/side/back/top consistency across all rendered views.\n"
        "3. Material separation (albedo, roughness, metallic contrast; note ComfyUI RenderMesh uses flat preview shading without HDRI).\n"
        "4. Clear verdict: `PASS`, `PASS WITH NOTES`, or `FAIL`.\n"
        "5. If NOT a clean `PASS`, give **concrete ranked recommendations** referencing the effective parameters above "
        "(prefer input fix / model pivot over blind seed rerolls; see anti-loop guide below).\n\n"
        f"{wc.format_qa_troubleshooting_guide()}"
    )


def comfy_run_direct(comfy_url: str, wf: dict[str, Any], out_dir: Path, timeout_s: int = 600) -> dict[str, Any]:
    base = comfy_url.rstrip("/")
    req = urllib.request.Request(
        f"{base}/prompt",
        data=json.dumps({"prompt": wf}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        pid = json.loads(r.read().decode("utf-8"))["prompt_id"]
    t0 = time.time()
    while True:
        with urllib.request.urlopen(f"{base}/history/{pid}", timeout=15) as r:
            hist = json.loads(r.read().decode("utf-8"))
        if pid in hist:
            entry = hist[pid]
            if entry.get("status", {}).get("status_str") != "success":
                raise RuntimeError(f"ComfyUI job {pid} failed: {json.dumps(entry.get('status'))}")
            out_dir.mkdir(parents=True, exist_ok=True)
            saved: list[str] = []
            for _nid, out in entry.get("outputs", {}).items():
                for key in ("3d", "images"):
                    for item in out.get(key, []):
                        qs = urllib.parse.urlencode({
                            "filename": item["filename"],
                            "subfolder": item.get("subfolder", ""),
                            "type": item.get("type", "output"),
                        })
                        with urllib.request.urlopen(f"{base}/view?{qs}", timeout=120) as fr:
                            dst = out_dir / item["filename"]
                            dst.write_bytes(fr.read())
                            saved.append(str(dst))
            return {"prompt_id": pid, "elapsed_s": round(time.time() - t0, 1), "files": saved}
        if time.time() - t0 > timeout_s:
            raise TimeoutError(f"ComfyUI job {pid} timed out after {timeout_s}s")
        time.sleep(1.5)


def _compose_from_cli_args(args: argparse.Namespace) -> tuple[wc.ComposedWorkflow, bool]:
    if getattr(args, "workflow_json", None):
        composed = wc.load_external_workflow(
            args.workflow_json,
            overrides=list(getattr(args, "override", []) or []),
            prefix=getattr(args, "prefix", None),
        )
        return composed, False

    spec_dict = wc.namespace_to_spec_dict(args)
    alpha_mode = wc.normalize_alpha_mode(getattr(args, "alpha", "auto"))

    img_arg = getattr(args, "image", None)
    img_path = Path(img_arg) if img_arg else None
    use_alpha = (alpha_mode == "on") or (
        alpha_mode == "auto" and img_path is not None and img_path.exists() and has_real_png_alpha(img_path)
    )
    spec_dict["alpha_bypass"] = use_alpha

    # Normalize local file paths down to ComfyUI/input basenames
    if img_path is not None:
        spec_dict["image"] = img_path.name
    if getattr(args, "normal", None):
        spec_dict["normal"] = Path(args.normal).name
    if getattr(args, "mesh", None):
        spec_dict["mesh"] = Path(args.mesh).name
    if getattr(args, "normal_map", None):
        spec_dict["normal_map"] = Path(args.normal_map).name
    if getattr(args, "ao_map", None):
        spec_dict["ao_map"] = Path(args.ao_map).name

    extra_raw = spec_dict.get("extra_views")
    if isinstance(extra_raw, str):
        extra_raw = json.loads(extra_raw) if extra_raw.strip() else {}
    if isinstance(extra_raw, dict) and extra_raw:
        extra_alpha: dict[str, bool] = {}
        extra_names: dict[str, str] = {}
        for k, v in extra_raw.items():
            if not v:
                continue
            p = Path(v)
            extra_names[k] = p.name
            extra_alpha[k] = (alpha_mode == "on") or (
                alpha_mode == "auto" and p.exists() and has_real_png_alpha(p)
            )
        spec_dict["extra_views"] = extra_names
        spec_dict["extra_views_alpha"] = extra_alpha

    spec = wc.spec_from_dict(spec_dict)
    composed = wc.compose_workflow(spec)
    return composed, use_alpha


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab ComfyUI 3D local client & agent helper")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sync = sub.add_parser("sync-runtime", help="Sync colab scripts and workflow JSONs to a Colab runtime")
    p_sync.add_argument("--colab-url", required=True)
    p_sync.add_argument("--token", required=True)
    p_sync.add_argument("--remote-root", default="content/colab-comfy3d")

    p_params = sub.add_parser("params", help="Print structured quality-tuning parameter registry JSON")
    p_params.add_argument(
        "--stage",
        choices=["pipeline", "preprocess", "geometry", "refine", "mesh", "texture", "output"],
        help="Optional stage filter",
    )

    p_diag = sub.add_parser("diagnose", help="Query symptom-driven troubleshooting & model-pivot playbook")
    p_diag.add_argument("--symptom", help="Keyword matching a defect/symptom (e.g. 'brow visor', '帽檐', 'back hole', 'oily skin')")
    p_diag.add_argument(
        "--stage",
        choices=["pipeline", "preprocess", "geometry", "refine", "mesh", "texture"],
        help="Optional stage filter",
    )

    p_split = sub.add_parser("split-2x2", help="Split a local 2x2 turnaround sheet into 4 lossless PNG views")
    p_split.add_argument("--input", required=True, help="Local 2x2 grid image path")
    p_split.add_argument("--out-dir", required=True, help="Output directory for split PNGs")
    p_split.add_argument("--prefix", required=True, help="Filename prefix for split PNGs")
    p_split.add_argument("--grid-order", default="front,right,back,left", help="Quadrant order TL,TR,BL,BR")
    p_split.add_argument("--trim-border", type=int, default=0, help="Trim inner/outer border pixels from each quadrant")

    p_up = sub.add_parser("upload", help="Upload a file (auto-chunked >25 MB) or --split-2x2 sheet to Colab")
    p_up.add_argument("--colab-url", required=True)
    p_up.add_argument("--token", required=True)
    p_up.add_argument("--local", required=True)
    p_up.add_argument("--remote", required=True, help="Remote path (or remote directory when --split-2x2 is set)")
    p_up.add_argument("--split-2x2", action="store_true", help="Split local 2x2 grid into 4 PNGs and upload all 4")
    p_up.add_argument("--prefix", help="Filename prefix when using --split-2x2 (defaults to input stem)")
    p_up.add_argument("--grid-order", default="front,right,back,left", help="Quadrant order TL,TR,BL,BR for --split-2x2")
    p_up.add_argument("--trim-border", type=int, default=0, help="Trim pixels from each quadrant for --split-2x2")

    p_dn = sub.add_parser("download", help="Download a single file from Colab runtime via proxy HTTP")
    p_dn.add_argument("--colab-url", required=True)
    p_dn.add_argument("--token", required=True)
    p_dn.add_argument("--remote", required=True)
    p_dn.add_argument("--local", required=True)

    p_dm = sub.add_parser("download-manifest", help="Download manifest, QA sheet, GLB(s), and PBR maps from a completed Colab job")
    p_dm.add_argument("--colab-url", required=True)
    p_dm.add_argument("--token", required=True)
    p_dm.add_argument("--remote-manifest", required=True, help="e.g. content/ComfyUI/output/3d/asset_manifest.json")
    p_dm.add_argument("--out-dir", required=True)
    p_dm.add_argument("--all-glbs", action="store_true")

    all_slots = sorted(set(SLOT_QA_RUBRICS.keys()) | set(SLOT_ALIASES.keys()))
    p_qa = sub.add_parser("qa-brief", help="Generate a strict visual QA prompt for a newly spawned QA subagent")
    p_qa.add_argument("--concept", required=True)
    p_qa.add_argument("--qa-sheet", required=True)
    p_qa.add_argument("--slot", default="custom", choices=all_slots)
    p_qa.add_argument("--manifest")
    p_qa.add_argument("--criteria", help="Optional custom task-specific acceptance criteria")

    p_build = sub.add_parser("build", help="Compose a ComfyUI API workflow JSON locally")
    wc.add_composer_arguments(p_build, require_prefix=False)
    p_build.add_argument(
        "--workflow",
        choices=sorted(wc.PIPELINE_CONFIGS.keys()),
        help="Backward-compatible alias for --pipeline",
    )
    p_build.add_argument("--out-json", required=True)

    p_run = sub.add_parser("run", help="Submit a composed workflow directly to a reachable ComfyUI endpoint")
    p_run.add_argument("--comfy-url", default="http://127.0.0.1:8188")
    wc.add_composer_arguments(p_run, require_prefix=False)
    p_run.add_argument(
        "--workflow",
        choices=sorted(wc.PIPELINE_CONFIGS.keys()),
        help="Backward-compatible alias for --pipeline",
    )
    p_run.add_argument("--out-dir", required=True)
    p_run.add_argument("--timeout", type=int, default=600)

    args = parser.parse_args()

    if args.cmd == "sync-runtime":
        print(json.dumps(cmd_sync_runtime(args.colab_url, args.token, args.remote_root), indent=2))
    elif args.cmd == "params":
        print(json.dumps({"params": wc.get_param_registry(args.stage)}, indent=2))
    elif args.cmd == "diagnose":
        print(
            json.dumps(
                {
                    "anti_loop_policy": wc.ANTI_LOOP_POLICY,
                    "matches": wc.get_troubleshooting_playbook(query=args.symptom, stage=args.stage),
                },
                indent=2,
                ensure_ascii=False,
            )
        )
    elif args.cmd == "split-2x2":
        order = wc.parse_grid_order(args.grid_order)
        files = wc.split_grid_2x2(Path(args.input), Path(args.out_dir), args.prefix, order, args.trim_border)
        print(json.dumps({"ok": True, "views": {k: str(v) for k, v in files.items()}}, indent=2))
    elif args.cmd == "upload":
        local_p = Path(args.local)
        if args.split_2x2:
            order = wc.parse_grid_order(args.grid_order)
            pref = args.prefix or local_p.stem
            remote_dir = args.remote.rstrip("/")
            if remote_dir.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                remote_dir = "/".join(remote_dir.split("/")[:-1])
            with tempfile.TemporaryDirectory() as td:
                split_files = wc.split_grid_2x2(local_p, Path(td), pref, order, args.trim_border)
                uploaded_views: dict[str, dict[str, Any]] = {}
                for vname, vpath in split_files.items():
                    rpath = f"{remote_dir}/{vpath.name}" if remote_dir else vpath.name
                    res = colab_upload(args.colab_url, args.token, vpath, rpath)
                    uploaded_views[vname] = {"filename": vpath.name, "remote": rpath, "size": res.get("size")}
            extra = {k: v["filename"] for k, v in uploaded_views.items() if k != "front"}
            print(
                json.dumps(
                    {
                        "ok": True,
                        "split_2x2": True,
                        "front_image": uploaded_views.get("front", {}).get("filename"),
                        "extra_views": extra,
                        "views": uploaded_views,
                    },
                    indent=2,
                )
            )
        else:
            res = colab_upload(args.colab_url, args.token, local_p, args.remote)
            print(json.dumps({"ok": True, **res}, indent=2))
    elif args.cmd == "download":
        nbytes = colab_download(args.colab_url, args.token, args.remote, Path(args.local))
        print(json.dumps({"ok": True, "local": args.local, "bytes": nbytes}))
    elif args.cmd == "download-manifest":
        res = cmd_download_manifest(args.colab_url, args.token, args.remote_manifest, Path(args.out_dir), args.all_glbs)
        print(json.dumps(res, indent=2))
    elif args.cmd == "qa-brief":
        print(cmd_qa_brief(args.concept, args.qa_sheet, args.slot, args.manifest, args.criteria))
    elif args.cmd == "build":
        composed, use_alpha = _compose_from_cli_args(args)
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(composed.workflow, indent=2), encoding="utf-8")
        print(
            json.dumps(
                {
                    "ok": True,
                    "alpha_bypass": use_alpha,
                    "output_roles": composed.output_roles,
                    "required_packs": composed.required_packs,
                    "effective_params": composed.effective_params,
                    "out_json": str(out_p),
                },
                indent=2,
            )
        )
    elif args.cmd == "run":
        composed, use_alpha = _compose_from_cli_args(args)
        res = comfy_run_direct(args.comfy_url, composed.workflow, Path(args.out_dir), timeout_s=args.timeout)
        print(
            json.dumps(
                {
                    "ok": True,
                    "alpha_bypass": use_alpha,
                    "output_roles": composed.output_roles,
                    "effective_params": composed.effective_params,
                    **res,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
