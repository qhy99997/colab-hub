"""Thin stdio MCP server for colab-hub.

All Antigravity sessions connect through this lightweight stdio process, which delegates 100% of
state, queuing, locking, token refresh, and Colab runtime lifecycle to the single local daemon
(`127.0.0.1:18790`).
"""

from __future__ import annotations

import json
import os
from typing import Any

from mcp.server.mcpserver import MCPServer

from . import __version__
from .client import HubClient, HubClientError

INSTRUCTIONS = (
    "Unified Google Colab resource manager and scheduler (`colab-hub`). "
    "All sessions share one singleton local daemon with managed pools (`comfy3d` L4, `rig` L4, `sfx` L4, `general` CPU/GPU), "
    "FIFO queues, automatic proxy-token refresh, and idle auto-release. "
    "Use `colab_exec` for short Python (<90s). For ANY long task (3D generation, cloud auto-rigging, SFX batches, model downloads, training >90s), "
    "use `colab_submit_comfy3d`, `colab_submit_rig`, `colab_submit_sfx`, or `colab_submit_script` followed by `colab_job_wait` (looping on `completed=false`) "
    "so jobs run detached on Colab with unlimited duration and never hit the 3-minute MCP timeout. "
    "Do NOT call `colab_release_pool` unless the user explicitly asks to shut down a runtime immediately; idle TTL reclaims pools safely."
)

mcp = MCPServer(
    name="colab-hub",
    instructions=INSTRUCTIONS,
    version=__version__,
    log_level="WARNING",
)


def _hub() -> HubClient:
    return HubClient()


def _fmt(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=False)


def _safe_call(fn) -> str:
    try:
        return _fmt(fn())
    except HubClientError as exc:
        return _fmt({"ok": False, "error": str(exc), "status_code": exc.status_code})
    except Exception as exc:
        return _fmt({"ok": False, "error": f"{type(exc).__name__}: {exc}"})


@mcp.tool(
    name="colab_status",
    description="Inspect Colab CCU balance, all managed runtime pools (comfy3d/rig/sfx/general), active & queued jobs, and external runtimes.",
)
def colab_status(include_ccu: bool = True) -> str:
    return _safe_call(lambda: _hub().status(include_ccu=include_ccu))


@mcp.tool(
    name="colab_reconcile",
    description="Force-sync live Google Colab assignments, refresh tokens, clear dead VMs, and adopt any warm compatible runtimes.",
)
def colab_reconcile() -> str:
    return _safe_call(lambda: _hub().reconcile())


@mcp.tool(
    name="colab_exec",
    description=(
        "Execute short synchronous Python code directly via Jupyter WebSocket on a managed pool "
        "(default: `general` CPU; pass `accelerator='T4'|'L4'|'A100'` for GPU). "
        "Variables persist in the pool kernel until `reset_kernel=True`. "
        "Capped at 120s per call — for scripts >90s use `colab_submit_script` for unlimited detached execution."
    ),
)
def colab_exec(
    code: str,
    accelerator: str = "NONE",
    pool: str | None = None,
    timeout_s: float = 90.0,
    reset_kernel: bool = False,
) -> str:
    capped = max(5.0, min(float(timeout_s), 120.0))
    return _safe_call(
        lambda: _hub().exec_sync(
            code,
            pool=pool,
            accelerator=accelerator,
            timeout_s=capped,
            reset_kernel=reset_kernel,
        )
    )


@mcp.tool(
    name="colab_submit_script",
    description=(
        "Submit a detached long-running Python script (inline `code` or local `script_path`) to a managed pool "
        "with NO 3-minute timeout. Supports optional `upload_files` ([{'local': ..., 'remote': ...}]) and "
        "`download_files` ([{'remote': ..., 'local': ...}]). Returns `job_id` immediately; poll with `colab_job_wait`."
    ),
)
def colab_submit_script(
    code: str | None = None,
    script_path: str | None = None,
    accelerator: str = "NONE",
    pool: str | None = None,
    args: list[str] | None = None,
    cwd: str = "/content",
    env: dict[str, str] | None = None,
    upload_files: list[dict[str, str]] | None = None,
    download_files: list[dict[str, str]] | None = None,
    caller_tag: str | None = None,
) -> str:
    payload = {
        "code": code,
        "script_path": script_path,
        "accelerator": accelerator,
        "pool": pool,
        "args": args or [],
        "cwd": cwd,
        "env": env or {},
        "upload_files": upload_files or [],
        "download_files": download_files or [],
        "caller_tag": caller_tag,
    }
    return _safe_call(lambda: _hub().submit_script(payload))


@mcp.tool(
    name="colab_submit_comfy3d",
    description=(
        "Submit a 3D asset generation / refinement / PBR re-texturing job (or multi-candidate batch via `seeds` / `variants`) "
        "to the shared `comfy3d` L4 pool. Handles script sync, ComfyUI doctor/auto-bootstrap (with verified commit pinning and optional `ui_tunnel`), "
        "job-isolated input upload (including `--split-2x2`, Alpha Hygiene, and >25 MB chunked meshes), queued detached execution, "
        "and Range-chunked auto-download of manifest(s), GLB(s), PBR maps, QA sheet, and batch `compare_sheet.png` into `out_dir`. "
        "Returns `job_id` immediately; follow up with `colab_job_wait`."
    ),
)
def colab_submit_comfy3d(
    prefix: str,
    out_dir: str,
    image: str | None = None,
    split_2x2: bool = False,
    grid_order: str = "front,right,back,left",
    trim_border: int = 0,
    extra_views: dict[str, str] | None = None,
    mesh: str | None = None,
    normal: str | None = None,
    normal_map: str | None = None,
    ao_map: str | None = None,
    workflow_json: str | None = None,
    tier: str | None = None,
    pipeline: str | None = None,
    multiview: bool = False,
    geom: str | None = None,
    refine: str | None = None,
    tex: str | None = None,
    preset: str | None = None,
    material_preset: str | None = None,
    remesh_res: int | None = None,
    remesh_smooth_iters: int | None = None,
    remesh_fill: float | None = None,
    remesh_qef: bool | None = None,
    faces: int | None = None,
    decimate_mode: str | None = None,
    crease_angle: float | None = None,
    uv_segmenter: str | None = None,
    uv_padding: int | None = None,
    keep_highpoly: bool = False,
    tex_size: int | None = None,
    export_maps: bool = False,
    preview_preset: str | None = None,
    qa_normal_panel: bool | None = None,
    alpha: str = "auto",
    alpha_hygiene: str | None = None,
    alpha_threshold: int | None = None,
    alpha_min_component_ratio: float | None = None,
    bg_res: int | None = None,
    pad_factor: float | None = None,
    grow_mask: int | None = None,
    mv_fov: float | None = None,
    view_convention: str | None = None,
    ultratex_mr_lora: float | None = None,
    ultratex_albedo_lora: float | None = None,
    ultratex_steps: str | None = None,
    ultratex_blend_exp: float | None = None,
    ao_strength: float | None = None,
    ao_max_dist: float | None = None,
    ao_samples: int | None = None,
    seed: int | None = None,
    seeds: list[int] | None = None,
    variants: list[dict[str, Any]] | None = None,
    timeout: int | None = None,
    params_json: dict[str, Any] | str | None = None,
    overrides: list[str] | None = None,
    bootstrap_packs: str | None = None,
    ui_tunnel: bool = False,
    all_glbs: bool = False,
    caller_tag: str | None = None,
) -> str:
    payload: dict[str, Any] = {
        "prefix": prefix,
        "out_dir": out_dir,
        "image": image,
        "split_2x2": split_2x2,
        "grid_order": grid_order,
        "trim_border": trim_border,
        "extra_views": extra_views,
        "mesh": mesh,
        "normal": normal,
        "normal_map": normal_map,
        "ao_map": ao_map,
        "workflow_json": workflow_json,
        "tier": tier,
        "pipeline": pipeline,
        "multiview": multiview,
        "geom": geom,
        "refine": refine,
        "tex": tex,
        "preset": preset,
        "material_preset": material_preset,
        "remesh_res": remesh_res,
        "remesh_smooth_iters": remesh_smooth_iters,
        "remesh_fill": remesh_fill,
        "remesh_qef": remesh_qef,
        "faces": faces,
        "decimate_mode": decimate_mode,
        "crease_angle": crease_angle,
        "uv_segmenter": uv_segmenter,
        "uv_padding": uv_padding,
        "keep_highpoly": keep_highpoly,
        "tex_size": tex_size,
        "export_maps": export_maps,
        "preview_preset": preview_preset,
        "qa_normal_panel": qa_normal_panel,
        "alpha": alpha,
        "alpha_hygiene": alpha_hygiene,
        "alpha_threshold": alpha_threshold,
        "alpha_min_component_ratio": alpha_min_component_ratio,
        "bg_res": bg_res,
        "pad_factor": pad_factor,
        "grow_mask": grow_mask,
        "mv_fov": mv_fov,
        "view_convention": view_convention,
        "ultratex_mr_lora": ultratex_mr_lora,
        "ultratex_albedo_lora": ultratex_albedo_lora,
        "ultratex_steps": ultratex_steps,
        "ultratex_blend_exp": ultratex_blend_exp,
        "ao_strength": ao_strength,
        "ao_max_dist": ao_max_dist,
        "ao_samples": ao_samples,
        "seed": seed,
        "seeds": seeds,
        "variants": variants,
        "timeout": timeout,
        "params_json": params_json,
        "overrides": overrides or [],
        "bootstrap_packs": bootstrap_packs,
        "ui_tunnel": ui_tunnel,
        "all_glbs": all_glbs,
        "caller_tag": caller_tag,
    }
    clean = {k: v for k, v in payload.items() if v is not None and v != [] and v is not False}
    clean["prefix"] = prefix
    clean["out_dir"] = out_dir
    if remesh_qef is not None:
        clean["remesh_qef"] = remesh_qef
    if qa_normal_panel is not None:
        clean["qa_normal_panel"] = qa_normal_panel
    return _safe_call(lambda: _hub().submit_comfy3d(clean))


@mcp.tool(
    name="colab_submit_sfx",
    description=(
        "Submit a batch sound-effect generation job (`stable-audio-open-small` / `1.0`), defaulting to L4 GPU so `sfx` and `comfy3d` "
        "bidirectionally share the same warm L4 machine without teardown (flushes ComfyUI VRAM via `/free` without dropping disk models, "
        "runs inside isolated `/content/colab-sfx/.venv` for zero pip conflict). Pass `accelerator='T4'` for T4 or `accelerator='NONE'` for `sfx_cpu`. "
        "Handles script sync, bootstrap, queued detached execution, raw WAV download into `raw_dir`, and optional Godot 4 WAV cleanup into `out_dir`."
    ),
)
def colab_submit_sfx(
    manifest_path: str,
    raw_dir: str,
    out_dir: str | None = None,
    accelerator: str | None = None,
    model: str | None = None,
    only: str | None = None,
    hf_token_file: str | None = None,
    profile: str = "sfx_3d",
    sample_rate: int = 48000,
    keep_sample_rate: bool = False,
    force_profile: bool = False,
    caller_tag: str | None = None,
) -> str:
    payload = {
        "manifest_path": manifest_path,
        "raw_dir": raw_dir,
        "out_dir": out_dir,
        "accelerator": accelerator,
        "model": model,
        "only": only,
        "hf_token_file": hf_token_file,
        "profile": profile,
        "sample_rate": sample_rate,
        "keep_sample_rate": keep_sample_rate,
        "force_profile": force_profile,
        "caller_tag": caller_tag,
    }
    clean = {k: v for k, v in payload.items() if v is not None}
    return _safe_call(lambda: _hub().submit_sfx(clean))


@mcp.tool(
    name="colab_submit_rig",
    description=(
        "Submit a cloud auto-rigging or neural skinning job (`SkinTokens / TokenRig`) to the `rig` L4 pool, "
        "which automatically co-hosts on the same warm L4 runtime as `comfy3d` and `sfx` (flushing ComfyUI VRAM via `/free` "
        "without dropping disk weights and running inside an isolated Python 3.11 venv `/content/colab-rig/.venv`). "
        "Supports `mode='full'` (end-to-end skeleton + skinning with bone-name backfill) and `mode='skin_only'` "
        "(exact input skeleton preservation with AI neural skinning). Automatically chunks uploads >25 MB and downloads "
        "`<prefix>_rigged.glb` + `<prefix>_rig_manifest.json` via 8 MB HTTP Range chunks. Returns `job_id` immediately; "
        "follow up with `colab_job_wait`."
    ),
)
def colab_submit_rig(
    input_path: str,
    out_dir: str,
    prefix: str,
    engine: str = "skintokens",
    mode: str = "full",
    skeleton_cls: str = "auto",
    preserve_textures: bool = True,
    voxel_postprocess: bool = True,
    max_influences: int = 4,
    seed: int = 42,
    seeds: list[int] | None = None,
    num_beams: int = 10,
    top_k: int = 5,
    top_p: float = 0.95,
    temperature: float = 1.0,
    repetition_penalty: float = 2.0,
    export_fbx: bool = False,
    no_flash_attn: bool = False,
    pool: str | None = None,
    caller_tag: str | None = None,
) -> str:
    payload: dict[str, Any] = {
        "input_path": input_path,
        "out_dir": out_dir,
        "prefix": prefix,
        "engine": engine,
        "mode": mode,
        "skeleton_cls": skeleton_cls,
        "preserve_textures": bool(preserve_textures),
        "voxel_postprocess": bool(voxel_postprocess),
        "max_influences": int(max_influences),
        "seed": int(seed),
        "seeds": seeds,
        "num_beams": int(num_beams),
        "top_k": int(top_k),
        "top_p": float(top_p),
        "temperature": float(temperature),
        "repetition_penalty": float(repetition_penalty),
        "export_fbx": bool(export_fbx),
        "no_flash_attn": bool(no_flash_attn),
        "pool": pool,
        "caller_tag": caller_tag,
    }
    clean = {k: v for k, v in payload.items() if v is not None}
    return _safe_call(lambda: _hub().submit_rig(clean))


@mcp.tool(
    name="colab_job_status",
    description="Get the current state, queue position, result paths, and live stdout/stderr tail of a submitted job.",
)
def colab_job_status(job_id: str, tail_bytes: int = 8192) -> str:
    return _safe_call(lambda: _hub().job_status(job_id, tail_bytes=tail_bytes))


@mcp.tool(
    name="colab_job_wait",
    description=(
        "Wait up to `timeout_s` seconds (default 90s, capped at 120s to avoid MCP client timeouts) for a job to finish. "
        "If `completed` is false, the job is still running cleanly on Colab — inspect progress/log_tail and call `colab_job_wait` again."
    ),
)
def colab_job_wait(job_id: str, timeout_s: float = 90.0, tail_bytes: int = 8192) -> str:
    return _safe_call(lambda: _hub().wait_job(job_id, timeout_s=timeout_s, tail_bytes=tail_bytes))


@mcp.tool(
    name="colab_job_cancel",
    description="Cancel a queued or running job (terminates its remote process group cleanly, interrupts ComfyUI if applicable, and frees the pool queue).",
)
def colab_job_cancel(job_id: str) -> str:
    return _safe_call(lambda: _hub().cancel_job(job_id))


@mcp.tool(
    name="colab_upload",
    description="Upload a local file (auto-chunked & auto-reassembled on Colab when >25 MB) to a managed pool's Colab runtime via direct Proxy HTTP.",
)
def colab_upload(local_path: str, remote_path: str, pool: str = "general", accelerator: str | None = None) -> str:
    return _safe_call(lambda: _hub().upload(local_path, remote_path, pool=pool, accelerator=accelerator))


@mcp.tool(
    name="colab_download",
    description="Download a remote file from a managed pool's Colab runtime via direct Proxy HTTP.",
)
def colab_download(remote_path: str, local_path: str, pool: str = "general", accelerator: str | None = None) -> str:
    return _safe_call(lambda: _hub().download(remote_path, local_path, pool=pool, accelerator=accelerator))


@mcp.tool(
    name="colab_release_pool",
    description=(
        "Release an idle pool's Colab runtime immediately to save Compute Units. "
        "Refuses if the pool has active or queued jobs unless `force=True`. Only call when explicitly requested by the user."
    ),
)
def colab_release_pool(pool: str, force: bool = False) -> str:
    return _safe_call(lambda: _hub().release_pool(pool, force=force))


@mcp.tool(
    name="colab_set_pool_ttl",
    description="Update a pool's idle auto-release timeout in seconds (`0` disables auto-release).",
)
def colab_set_pool_ttl(pool: str, idle_ttl_sec: int) -> str:
    return _safe_call(lambda: _hub().set_pool_ttl(pool, idle_ttl_sec=idle_ttl_sec))


def main() -> None:
    if os.environ.get("COLAB_HUB_PROXY"):
        os.environ.setdefault("HTTP_PROXY", os.environ["COLAB_HUB_PROXY"])
        os.environ.setdefault("HTTPS_PROXY", os.environ["COLAB_HUB_PROXY"])
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
