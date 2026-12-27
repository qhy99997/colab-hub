"""Adapter integrating bundled toolkits/colab-comfy3d into colab-hub."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

from . import transport

_LOG = logging.getLogger(__name__)

ALL_MODEL_PACKS: tuple[str, ...] = ("core", "ultratex", "refine", "refine1536", "multiview", "pixal3d")
DEFAULT_COMFY_JOB_TIMEOUT_S = 3600  # Avoid upstream 600s default cutting off long multi-stage pipelines
_SAFE_PREFIX_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]{0,95}$")


def _load_workflow_composer(comfy3d_root: Path):
    colab_dir = str(comfy3d_root / "colab")
    if colab_dir not in sys.path:
        sys.path.insert(0, colab_dir)
    import workflow_composer as wc  # type: ignore
    return wc


def _load_image_hygiene(comfy3d_root: Path):
    colab_dir = str(comfy3d_root / "colab")
    if colab_dir not in sys.path:
        sys.path.insert(0, colab_dir)
    import image_hygiene as ih  # type: ignore
    return ih


def sanitize_prefix(prefix: str) -> str:
    raw = str(prefix or "asset").strip()
    if "/" in raw or "\\" in raw or ".." in raw:
        raise ValueError(f"Invalid prefix {prefix!r}: must not contain path separators or '..'.")
    if not _SAFE_PREFIX_RE.match(raw):
        cleaned = re.sub(r"[^A-Za-z0-9_\-]", "_", raw).strip("_-")
        if not cleaned:
            raise ValueError(f"Invalid prefix {prefix!r}: must contain alphanumeric characters.")
        return cleaned[:96]
    return raw


def parse_bool_param(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    s = str(val).strip().lower()
    if s in ("true", "1", "yes", "on"):
        return True
    if s in ("false", "0", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean value: {val!r}")


def expand_bootstrap_packs(packs_arg: str) -> list[str]:
    """Expand comma-separated pack names (including `'all'`) into canonical doctor pack keys."""
    tokens = [p.strip().lower() for p in str(packs_arg).split(",") if p.strip()]
    out: list[str] = []
    for tok in tokens:
        if tok == "all":
            for pk in ALL_MODEL_PACKS:
                if pk not in out:
                    out.append(pk)
        else:
            if tok not in ALL_MODEL_PACKS:
                raise ValueError(f"Unknown Comfy3D model pack {tok!r}. Allowed: {list(ALL_MODEL_PACKS) + ['all']}")
            if tok not in out:
                out.append(tok)
    return out


def _load_params_json_dict(pj: Any) -> dict[str, Any]:
    if pj is None:
        return {}
    if isinstance(pj, dict):
        return dict(pj)
    p_str = str(pj).strip()
    if not p_str:
        return {}
    p_path = Path(p_str)
    if p_path.is_file():
        return json.loads(p_path.read_text(encoding="utf-8-sig"))
    return json.loads(p_str)


def compute_sync_digest(comfy3d_root: Path) -> str:
    h = hashlib.sha256()
    for sub in ("colab", "workflows"):
        d = comfy3d_root / sub
        if not d.is_dir():
            continue
        for f in sorted(d.iterdir()):
            if f.is_file() and f.suffix in (".py", ".json"):
                h.update(f"{sub}/{f.name}:".encode("utf-8"))
                h.update(f.read_bytes())
    return h.hexdigest()[:16]


def sync_scripts(colab_url: str, token: str, comfy3d_root: Path, remote_root: str = "content/colab-comfy3d") -> dict[str, Any]:
    uploaded: list[str] = []
    for sub in ("colab", "workflows"):
        d = comfy3d_root / sub
        if not d.is_dir():
            raise FileNotFoundError(f"colab-comfy3d directory missing: {d}")
        for f in sorted(d.iterdir()):
            if f.is_file() and f.suffix in (".py", ".json"):
                remote = f"{remote_root.strip('/')}/{sub}/{f.name}"
                transport.upload_file(colab_url, token, f, remote)
                uploaded.append(remote)
    return {"ok": True, "count": len(uploaded), "files": uploaded}


def _upload_input_with_job_prefix(
    colab_url: str,
    token: str,
    local_path: Path,
    job_id: str,
    tag: str = "",
) -> tuple[str, list[str]]:
    """Upload a local input into content/ComfyUI/input/ with a unique job_id prefix to prevent cross-session clobbering."""
    lp = Path(local_path)
    if not lp.is_file():
        raise FileNotFoundError(f"Input file not found: {lp}")
    suffix = lp.suffix or ""
    stem = lp.stem
    safe_name = f"{job_id}_{tag}_{stem}{suffix}" if tag else f"{job_id}_{stem}{suffix}"
    remote_rel = f"content/ComfyUI/input/{safe_name}"
    res = transport.upload_file(colab_url, token, lp, remote_rel)
    reassemble_paths = [f"/{remote_rel}"] if res.get("chunked") else []
    return safe_name, reassemble_paths


def _should_auto_multiview(params: dict[str, Any], pj_dict: dict[str, Any]) -> bool:
    """Mirror `colab_job_runner.py:442-443`: `split_2x2` auto-enables multiview unless geom/pipeline is explicit."""
    if not params.get("split_2x2"):
        return False
    has_geom = params.get("geom") is not None or pj_dict.get("geom") is not None
    has_pipeline = params.get("pipeline") is not None or pj_dict.get("pipeline") is not None
    return not has_geom and not has_pipeline


def _build_spec_dict_for_infer(params: dict[str, Any]) -> dict[str, Any]:
    # Precedence matches `workflow_composer.spec_from_dict`: params_json base, explicit params overlaid on top.
    pj_dict = _load_params_json_dict(params.get("params_json"))
    spec: dict[str, Any] = dict(pj_dict)
    spec["prefix"] = sanitize_prefix(params.get("prefix") or "asset")
    if params.get("image") or params.get("extra_views") or not params.get("mesh"):
        spec.setdefault("image", "dummy.png")
    if params.get("mesh"):
        spec["mesh"] = "dummy.glb"

    for key in (
        "tier", "pipeline", "multiview", "geom", "refine", "tex", "preset", "material_preset",
        "remesh_res", "remesh_smooth_iters", "remesh_fill",
        "faces", "decimate_mode", "crease_angle", "uv_segmenter", "uv_padding",
        "keep_highpoly", "tex_size", "export_maps", "preview_preset",
        "bg_res", "pad_factor", "grow_mask", "mv_fov", "view_convention",
        "alpha_hygiene", "alpha_threshold", "alpha_min_component_ratio",
        "ultratex_mr_lora", "ultratex_albedo_lora", "ultratex_steps", "ultratex_blend_exp",
        "ao_strength", "ao_max_dist", "ao_samples",
        "seed",
    ):
        if params.get(key) is not None:
            spec[key] = params[key]

    if params.get("remesh_qef") is not None:
        spec["remesh_qef"] = parse_bool_param(params["remesh_qef"])
    if params.get("qa_normal_panel") is not None:
        spec["qa_normal_panel"] = parse_bool_param(params["qa_normal_panel"])

    if params.get("alpha") is not None:
        alpha_str = str(params["alpha"]).strip().lower()
        if alpha_str == "on":
            spec["alpha_bypass"] = True
        elif alpha_str == "off":
            spec["alpha_bypass"] = False

    if _should_auto_multiview(params, pj_dict) and not spec.get("multiview"):
        spec["multiview"] = True

    return spec


def parse_seeds_param(raw: Any) -> list[int]:
    if raw is None:
        return []
    if isinstance(raw, int):
        return [int(raw)]
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return []
        if s.startswith("["):
            parsed = json.loads(s)
            if not isinstance(parsed, list):
                raise ValueError(f"Invalid `seeds`: expected list of ints, got {raw!r}")
            return [int(x) for x in parsed]
        return [int(tok.strip()) for tok in s.split(",") if tok.strip()]
    if isinstance(raw, (list, tuple)):
        return [int(x) for x in raw]
    raise ValueError(f"Invalid `seeds` value: {raw!r}")


def parse_variants_param(raw: Any) -> list[dict[str, Any]]:
    if raw is None:
        return []
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return []
        p = Path(s)
        if p.is_file():
            parsed = json.loads(p.read_text(encoding="utf-8-sig"))
        else:
            parsed = json.loads(s)
    else:
        parsed = raw
    if not isinstance(parsed, list):
        raise ValueError(f"Invalid `variants`: expected a JSON list of override dicts, got {type(parsed).__name__}")
    out: list[dict[str, Any]] = []
    for idx, item in enumerate(parsed):
        if not isinstance(item, dict):
            raise ValueError(f"Invalid `variants[{idx}]`: expected dict, got {type(item).__name__}")
        out.append(dict(item))
    return out


def is_batch_request(params: dict[str, Any]) -> bool:
    return bool(parse_seeds_param(params.get("seeds")) or parse_variants_param(params.get("variants")))


def expand_batch_variants(params: dict[str, Any]) -> list[dict[str, Any]]:
    """Expand `seeds` and/or `variants` into concrete per-candidate override dicts."""
    seeds = parse_seeds_param(params.get("seeds"))
    variants = parse_variants_param(params.get("variants"))
    if not seeds and not variants:
        return []
    if seeds and not variants:
        return [{"seed": s} for s in seeds]
    if variants and not seeds:
        return [dict(v) for v in variants]
    # Cartesian product when both variants and seeds are provided
    expanded: list[dict[str, Any]] = []
    for v in variants:
        for s in seeds:
            merged = dict(v)
            merged["seed"] = s
            expanded.append(merged)
    return expanded


def infer_required_packs(comfy3d_root: Path, params: dict[str, Any]) -> list[str]:
    """Compute required ComfyUI 3D model packs locally before touching the GPU (including batch variants & explicit `bootstrap_packs`)."""
    explicit_bp = params.get("bootstrap_packs")
    explicit_packs = expand_bootstrap_packs(explicit_bp) if explicit_bp else []

    if params.get("workflow_json") and not is_batch_request(params):
        return explicit_packs if explicit_packs else ["core"]

    wc = _load_workflow_composer(comfy3d_root)
    candidate_overrides = expand_batch_variants(params)
    packs: list[str] = []

    if candidate_overrides:
        for ov in candidate_overrides:
            merged = dict(params)
            merged.pop("seeds", None)
            merged.pop("variants", None)
            for k, v in ov.items():
                if k not in ("label", "suffix"):
                    merged[k] = v
            if merged.get("workflow_json"):
                cand_packs = ["core"]
            else:
                spec = wc.spec_from_dict(_build_spec_dict_for_infer(merged))
                cand_packs = list(wc.compose_workflow(spec).required_packs)
            for pk in cand_packs:
                if pk not in packs:
                    packs.append(pk)
    else:
        spec_dict = _build_spec_dict_for_infer(params)
        spec = wc.spec_from_dict(spec_dict)
        composed = wc.compose_workflow(spec)
        packs = list(composed.required_packs)

    for pk in explicit_packs:
        if pk not in packs:
            packs.append(pk)
    return packs


_SCALAR_CLI_FLAGS: tuple[tuple[str, str], ...] = (
    ("tier", "--tier"),
    ("pipeline", "--pipeline"),
    ("geom", "--geom"),
    ("refine", "--refine"),
    ("tex", "--tex"),
    ("preset", "--preset"),
    ("material_preset", "--material-preset"),
    ("remesh_res", "--remesh-res"),
    ("remesh_smooth_iters", "--remesh-smooth-iters"),
    ("remesh_fill", "--remesh-fill"),
    ("faces", "--faces"),
    ("decimate_mode", "--decimate-mode"),
    ("crease_angle", "--crease-angle"),
    ("uv_segmenter", "--uv-segmenter"),
    ("uv_padding", "--uv-padding"),
    ("tex_size", "--tex-size"),
    ("preview_preset", "--preview-preset"),
    ("alpha", "--alpha"),
    ("alpha_hygiene", "--alpha-hygiene"),
    ("alpha_threshold", "--alpha-threshold"),
    ("alpha_min_component_ratio", "--alpha-min-component-ratio"),
    ("bg_res", "--bg-res"),
    ("pad_factor", "--pad-factor"),
    ("grow_mask", "--grow-mask"),
    ("mv_fov", "--mv-fov"),
    ("view_convention", "--view-convention"),
    ("ultratex_mr_lora", "--ultratex-mr-lora"),
    ("ultratex_albedo_lora", "--ultratex-albedo-lora"),
    ("ultratex_steps", "--ultratex-steps"),
    ("ultratex_blend_exp", "--ultratex-blend-exp"),
    ("ao_strength", "--ao-strength"),
    ("ao_max_dist", "--ao-max-dist"),
    ("ao_samples", "--ao-samples"),
    ("seed", "--seed"),
)


def _upload_shared_inputs(
    colab_url: str,
    token: str,
    comfy3d_root: Path,
    job_id: str,
    user_prefix: str,
    params: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    """Upload all local inputs once with job_id isolation; return `(remote_input_refs, reassemble_abs_paths)`."""
    wc = _load_workflow_composer(comfy3d_root)
    reassemble_paths: list[str] = []
    refs: dict[str, Any] = {}

    split_2x2 = bool(params.get("split_2x2", False))
    grid_order_str = str(params.get("grid_order") or "front,right,back,left")
    trim_border = int(params.get("trim_border") or 0)

    extra_views_remote: dict[str, str] = {}
    image_local = params.get("image")
    if split_2x2 and not image_local:
        raise ValueError("`split_2x2=True` requires `image` pointing to a local 2x2 turnaround image.")

    if image_local:
        img_p = Path(str(image_local))
        if split_2x2:
            order = wc.parse_grid_order(grid_order_str)
            with tempfile.TemporaryDirectory() as td:
                split_files = wc.split_grid_2x2(img_p, Path(td), f"{job_id}_{user_prefix}", order, trim_border)
                try:
                    ih = _load_image_hygiene(comfy3d_root)
                    insp = ih.inspect_turnaround_views(split_files)
                    for w_msg in insp.get("warnings") or []:
                        _LOG.warning("Turnaround preflight warning (%s): %s", user_prefix, w_msg)
                except Exception as exc:
                    _LOG.debug("Local turnaround inspection skipped: %s", exc)
                front_name = None
                for vname, vpath in split_files.items():
                    remote_rel = f"content/ComfyUI/input/{vpath.name}"
                    ures = transport.upload_file(colab_url, token, vpath, remote_rel)
                    if ures.get("chunked"):
                        reassemble_paths.append(f"/{remote_rel}")
                    if vname == "front":
                        front_name = vpath.name
                    else:
                        extra_views_remote[vname] = vpath.name
            if front_name:
                refs["image"] = front_name
        else:
            fname, reasm = _upload_input_with_job_prefix(colab_url, token, img_p, job_id, "img")
            reassemble_paths.extend(reasm)
            refs["image"] = fname

    extra_views_in = params.get("extra_views")
    if isinstance(extra_views_in, str) and extra_views_in.strip():
        extra_views_in = json.loads(extra_views_in)
    if isinstance(extra_views_in, dict):
        for view_key, local_view_path in extra_views_in.items():
            if not local_view_path:
                continue
            vname, reasm = _upload_input_with_job_prefix(colab_url, token, Path(str(local_view_path)), job_id, f"v_{view_key}")
            reassemble_paths.extend(reasm)
            extra_views_remote[str(view_key)] = vname

    if extra_views_remote:
        refs["extra_views"] = extra_views_remote

    for local_arg, tag in (
        ("mesh", "mesh"),
        ("normal", "norm"),
        ("normal_map", "nmap"),
        ("ao_map", "aomap"),
    ):
        val = params.get(local_arg)
        if val:
            fname, reasm = _upload_input_with_job_prefix(colab_url, token, Path(str(val)), job_id, tag)
            reassemble_paths.extend(reasm)
            refs[local_arg] = fname

    wf_json_local = params.get("workflow_json")
    if wf_json_local:
        wf_p = Path(str(wf_json_local))
        if not wf_p.is_file():
            raise FileNotFoundError(f"workflow_json file not found: {wf_p}")
        wf_remote = f"content/colab-hub/jobs/{job_id}/external_workflow.json"
        transport.upload_file(colab_url, token, wf_p, wf_remote)
        refs["workflow_json"] = f"/{wf_remote}"

    return refs, reassemble_paths


def prepare_and_upload_inputs(
    colab_url: str,
    token: str,
    comfy3d_root: Path,
    job_id: str,
    params: dict[str, Any],
) -> tuple[list[str], str, list[str]]:
    """
    Upload all local inputs with job_id isolation and build the `colab_job_runner.py run` argv list.
    Returns: (cmd_argv, remote_manifest_rel_path, reassemble_abs_paths).
    """
    user_prefix = sanitize_prefix(params.get("prefix") or "asset")
    remote_prefix = f"{job_id}_{user_prefix}"
    pj_dict = _load_params_json_dict(params.get("params_json"))

    refs, reassemble_paths = _upload_shared_inputs(colab_url, token, comfy3d_root, job_id, user_prefix, params)

    cmd: list[str] = [
        "python3",
        "/content/colab-comfy3d/colab/colab_job_runner.py",
        "run",
        "--prefix",
        remote_prefix,
    ]

    if refs.get("image"):
        cmd.extend(["--image", str(refs["image"])])
    if refs.get("extra_views"):
        cmd.extend(["--extra-views", json.dumps(refs["extra_views"], ensure_ascii=False)])
    for key, flag in (
        ("mesh", "--mesh"),
        ("normal", "--normal"),
        ("normal_map", "--normal-map"),
        ("ao_map", "--ao-map"),
        ("workflow_json", "--workflow-json"),
    ):
        if refs.get(key):
            cmd.extend([flag, str(refs[key])])

    for key, flag in _SCALAR_CLI_FLAGS:
        if params.get(key) is not None:
            cmd.extend([flag, str(params[key])])

    # Always pass an explicit ComfyUI queue timeout (default 3600s instead of upstream 600s)
    job_timeout = int(params["timeout"]) if params.get("timeout") is not None else DEFAULT_COMFY_JOB_TIMEOUT_S
    cmd.extend(["--timeout", str(job_timeout)])

    if params.get("remesh_qef") is not None:
        qef_val = "true" if parse_bool_param(params["remesh_qef"]) else "false"
        cmd.extend(["--remesh-qef", qef_val])
    if params.get("qa_normal_panel") is not None:
        qn_val = "true" if parse_bool_param(params["qa_normal_panel"]) else "false"
        cmd.extend(["--qa-normal-panel", qn_val])

    # Boolean store_true flags (+ auto-multiview when split_2x2 is used without explicit geom/pipeline)
    enable_multiview = bool(params.get("multiview")) or _should_auto_multiview(params, pj_dict)
    if enable_multiview:
        cmd.append("--multiview")
    for key, flag in (
        ("keep_highpoly", "--keep-highpoly"),
        ("export_maps", "--export-maps"),
    ):
        if params.get(key):
            cmd.append(flag)

    # Bulk params_json (normalized UTF-8 JSON string)
    if pj_dict:
        cmd.extend(["--params-json", json.dumps(pj_dict, ensure_ascii=False)])

    # Repeatable --override
    overrides = params.get("overrides") or params.get("override") or []
    if isinstance(overrides, str):
        overrides = [overrides]
    for ov in overrides:
        if ov:
            cmd.extend(["--override", str(ov)])

    remote_manifest = f"content/ComfyUI/output/3d/{remote_prefix}_manifest.json"
    return cmd, remote_manifest, reassemble_paths


def prepare_and_upload_batch(
    colab_url: str,
    token: str,
    comfy3d_root: Path,
    job_id: str,
    params: dict[str, Any],
) -> tuple[list[str], str, list[str]]:
    """
    Upload shared inputs once, upload a multi-candidate `batch_jobs.json`, and build
    `colab_job_runner.py batch --manifest ... --compare-out ... --summary-out ...`.
    Returns: (cmd_argv, remote_batch_manifest_rel_path, reassemble_abs_paths).
    """
    user_prefix = sanitize_prefix(params.get("prefix") or "asset")
    remote_prefix = f"{job_id}_{user_prefix}"
    pj_dict = _load_params_json_dict(params.get("params_json"))
    candidate_overrides = expand_batch_variants(params)
    if not candidate_overrides:
        raise ValueError("prepare_and_upload_batch requires non-empty `seeds` or `variants`.")

    refs, reassemble_paths = _upload_shared_inputs(colab_url, token, comfy3d_root, job_id, user_prefix, params)
    job_timeout = int(params["timeout"]) if params.get("timeout") is not None else DEFAULT_COMFY_JOB_TIMEOUT_S

    base_job: dict[str, Any] = {}
    if pj_dict:
        base_job["params_json"] = pj_dict
    base_job.update(refs)
    for key, _flag in _SCALAR_CLI_FLAGS:
        if params.get(key) is not None:
            base_job[key] = params[key]
    if params.get("remesh_qef") is not None:
        base_job["remesh_qef"] = parse_bool_param(params["remesh_qef"])
    if params.get("qa_normal_panel") is not None:
        base_job["qa_normal_panel"] = parse_bool_param(params["qa_normal_panel"])
    if bool(params.get("multiview")) or _should_auto_multiview(params, pj_dict):
        base_job["multiview"] = True
    if params.get("keep_highpoly"):
        base_job["keep_highpoly"] = True
    if params.get("export_maps"):
        base_job["export_maps"] = True
    overrides = params.get("overrides") or params.get("override") or []
    if isinstance(overrides, str):
        overrides = [overrides]
    if overrides:
        base_job["overrides"] = list(overrides)
    base_job["timeout"] = job_timeout

    jobs_payload: list[dict[str, Any]] = []
    for idx, cand_ov in enumerate(candidate_overrides):
        entry = dict(base_job)
        label = cand_ov.get("label") or cand_ov.get("suffix")
        clean_ov = {k: v for k, v in cand_ov.items() if k not in ("label", "suffix")}
        for k, v in clean_ov.items():
            if k in ("remesh_qef", "qa_normal_panel") and v is not None:
                entry[k] = parse_bool_param(v)
            else:
                entry[k] = v

        seed_tag = entry.get("seed", 42)
        suffix_part = f"_{sanitize_prefix(str(label))}" if label else ""
        entry["prefix"] = f"{remote_prefix}_v{idx + 1:02d}_s{seed_tag}{suffix_part}"
        entry["variant_index"] = idx + 1
        if label:
            entry["variant_label"] = str(label)
        entry["variant_overrides"] = clean_ov
        jobs_payload.append(entry)

    batch_jobs_remote = f"content/colab-hub/jobs/{job_id}/batch_jobs.json"
    transport.put_json(colab_url, token, jobs_payload, batch_jobs_remote)

    compare_remote = f"content/ComfyUI/output/3d/{remote_prefix}_compare_sheet.png"
    summary_remote = f"content/ComfyUI/output/3d/{remote_prefix}_batch_manifest.json"
    cmd = [
        "python3",
        "/content/colab-comfy3d/colab/colab_job_runner.py",
        "batch",
        "--manifest",
        f"/{batch_jobs_remote}",
        "--compare-out",
        f"/{compare_remote}",
        "--summary-out",
        f"/{summary_remote}",
    ]
    return cmd, summary_remote, reassemble_paths


def download_batch_outputs(
    colab_url: str,
    token: str,
    remote_batch_manifest: str,
    out_dir: Path,
    include_all_glbs: bool = False,
) -> dict[str, Any]:
    """Download `batch_manifest.json`, `compare_sheet.png`, and every succeeded candidate's artifacts locally."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    local_batch_manifest = out_dir / Path(remote_batch_manifest).name
    transport.download_file(colab_url, token, remote_batch_manifest, local_batch_manifest)
    summary = json.loads(local_batch_manifest.read_text(encoding="utf-8-sig"))

    compare_local: str | None = None
    if summary.get("compare_sheet_remote"):
        cmp_dst = out_dir / Path(summary["compare_sheet_remote"]).name
        transport.download_file(colab_url, token, summary["compare_sheet_remote"], cmp_dst)
        compare_local = str(cmp_dst)

    candidates_out: list[dict[str, Any]] = []
    for idx, entry in enumerate(summary.get("results") or []):
        if not entry.get("ok"):
            candidates_out.append({
                "ok": False,
                "variant_index": entry.get("variant_index", idx + 1),
                "variant_label": entry.get("variant_label"),
                "variant_overrides": entry.get("variant_overrides"),
                "prefix": entry.get("prefix"),
                "seed": entry.get("seed"),
                "error": entry.get("error"),
            })
            continue

        rm = entry.get("manifest_remote")
        if rm:
            cand_dl = download_manifest_outputs(
                colab_url, token, rm, out_dir, include_all_glbs=include_all_glbs
            )
            candidates_out.append({
                "ok": True,
                "variant_index": entry.get("variant_index", idx + 1),
                "variant_label": entry.get("variant_label"),
                "variant_overrides": entry.get("variant_overrides"),
                "prefix": entry.get("prefix"),
                "seed": entry.get("seed"),
                **cand_dl,
            })
        else:
            candidates_out.append({
                "ok": True,
                "variant_index": entry.get("variant_index", idx + 1),
                "prefix": entry.get("prefix"),
                "seed": entry.get("seed"),
            })

    return {
        "batch": True,
        "batch_manifest": str(local_batch_manifest),
        "compare_sheet": compare_local,
        "total": int(summary.get("total", len(candidates_out))),
        "succeeded": int(summary.get("succeeded", sum(1 for c in candidates_out if c.get("ok")))),
        "failed": int(summary.get("failed", sum(1 for c in candidates_out if not c.get("ok")))),
        "candidates": candidates_out,
    }


def download_manifest_outputs(
    colab_url: str,
    token: str,
    remote_manifest: str,
    out_dir: Path,
    include_all_glbs: bool = False,
) -> dict[str, Any]:
    """Download manifest, QA sheet, primary GLB, optional highpoly GLB, and exported PBR maps locally."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    local_manifest = out_dir / Path(remote_manifest).name
    transport.download_file(colab_url, token, remote_manifest, local_manifest)
    manifest = json.loads(local_manifest.read_text(encoding="utf-8-sig"))

    downloaded: dict[str, Any] = {"manifest": str(local_manifest)}
    if manifest.get("qa_sheet_remote"):
        qa_local = out_dir / Path(manifest["qa_sheet_remote"]).name
        transport.download_file(colab_url, token, manifest["qa_sheet_remote"], qa_local)
        downloaded["qa_sheet"] = str(qa_local)

    primary_remote = manifest.get("primary_glb_remote")
    highpoly_remote = manifest.get("highpoly_glb_remote")
    local_glbs: list[str] = []
    fetched: set[str] = set()

    if primary_remote:
        dst = out_dir / Path(primary_remote).name
        transport.download_file(colab_url, token, primary_remote, dst)
        downloaded["primary_glb"] = str(dst)
        local_glbs.append(str(dst))
        fetched.add(primary_remote)
    else:
        downloaded["primary_glb"] = None

    if highpoly_remote and highpoly_remote not in fetched:
        hp_dst = out_dir / Path(highpoly_remote).name
        transport.download_file(colab_url, token, highpoly_remote, hp_dst)
        downloaded["highpoly_glb"] = str(hp_dst)
        local_glbs.append(str(hp_dst))
        fetched.add(highpoly_remote)
    elif highpoly_remote:
        downloaded["highpoly_glb"] = downloaded["primary_glb"]
    else:
        downloaded["highpoly_glb"] = None

    if include_all_glbs:
        for rglb in manifest.get("all_glbs_remote", []):
            if rglb and rglb not in fetched:
                dst = out_dir / Path(rglb).name
                transport.download_file(colab_url, token, rglb, dst)
                local_glbs.append(str(dst))
                fetched.add(rglb)

    maps_local: dict[str, str] = {}
    maps_remote = manifest.get("maps_remote") or {}
    if maps_remote:
        maps_dir = out_dir / "maps"
        maps_dir.mkdir(parents=True, exist_ok=True)
        for map_key, rpath in maps_remote.items():
            if rpath:
                dst = maps_dir / Path(rpath).name
                transport.download_file(colab_url, token, rpath, dst)
                maps_local[map_key] = str(dst)

    downloaded["all_glbs"] = local_glbs
    downloaded["maps"] = maps_local
    downloaded["metrics"] = manifest.get("metrics", {})
    downloaded["effective_params"] = manifest.get("effective_params", {})
    downloaded["alpha_hygiene"] = manifest.get("alpha_hygiene", {})
    downloaded["input_warnings"] = manifest.get("input_warnings", [])
    downloaded["elapsed_s"] = manifest.get("elapsed_s")
    downloaded["peak_vram_mib"] = manifest.get("peak_vram_mib")
    return downloaded
