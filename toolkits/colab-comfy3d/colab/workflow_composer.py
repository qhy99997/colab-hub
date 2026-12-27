"""
Declarative Single Source of Truth for composing ComfyUI Core Native 3D (0.50+) API workflows.

Shared by both Colab-side execution (`colab/colab_job_runner.py`) and the local Windows CLI
(`client/comfy3d_client.py`) so graph topology, quality defaults, and parameter overrides never drift.
"""

from __future__ import annotations

import argparse
import copy
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Constants, Model Filenames & Presets
# ---------------------------------------------------------------------------

VALID_GEOMS = ("trellis2_draft", "trellis2", "pixal3d", "pixal3d_multiview", "mesh")
VALID_REFINES = ("none", "1024", "1536")
VALID_TEX = ("none", "voxel", "ultratex")
VALID_PRESETS = ("hq", "balanced", "fast")
VALID_PREVIEW_PRESETS = ("object_6view", "character_sheet")
VALID_EXTRA_VIEWS = ("right", "back", "left", "top", "bottom")
VALID_GRID_VIEWS = ("front", "right", "back", "left", "top", "bottom")
VALID_POLES = ("top and bottom", "top", "bottom", "none")
VALID_DECIMATE_MODES = ("qem", "midpoint")
VALID_ALPHA_HYGIENE = ("auto", "off")
VALID_VIEW_CONVENTIONS = ("auto", "anatomical", "orbit")
VALID_MATERIAL_PRESETS = ("default", "skin_matte", "hard_surface")

MATERIAL_PRESET_DEFAULTS: dict[str, dict[str, Any]] = {
    "default": {},
    "skin_matte": {
        "ultratex_mr_lora": 0.65,
        "ao_strength": 0.45,
        "ao_max_dist": 0.20,
        "ao_samples": 64,
        "crease_angle": 65.0,
        "remesh_qef": False,
    },
    "hard_surface": {
        "ultratex_mr_lora": 1.0,
        "ao_samples": 64,
        "crease_angle": 35.0,
        "remesh_qef": True,
    },
}

MODEL_PACK_FILES: dict[str, list[tuple[str, str]]] = {
    "core": [
        ("diffusion_models", "trellis_2_int8_convrot.safetensors"),
        ("vae", "trellis_2_shape_vae_bf16.safetensors"),
        ("vae", "trellis_2_texture_vae_bf16.safetensors"),
        ("clip_vision", "dino_v3_vit_l.safetensors"),
        ("background_removal", "birefnet_v2_dis5k_bf16.safetensors"),
    ],
    "ultratex": [
        ("diffusion_models", "flux-2-klein-base-9b_int8_convrot.safetensors"),
        ("embeddings", "flux-2-klein-9b_empty_prompt.safetensors"),
        ("loras", "flux-2-klein-9b_distill_lora_avg_rank_345_bf16.safetensors"),
        ("loras", "ultratex_flux2_klein_9b_albedo_lora_bf16.safetensors"),
        ("loras", "ultratex_flux2_klein_9b_metallic_roughness_lora_bf16.safetensors"),
        ("vae", "ultratex_flux2_vae_fp32.safetensors"),
    ],
    "refine": [
        ("clip_vision", "dino_v3_vit_h_bf16.safetensors"),
        ("diffusion_models", "direct3d_v3_1.1_512_int8_convrot.safetensors"),
        ("diffusion_models", "direct3d_v3_1.1_1024_int8_convrot.safetensors"),
    ],
    "refine1536": [
        ("diffusion_models", "direct3d_v3_1.1_1536_int8_convrot.safetensors"),
    ],
    "multiview": [
        ("clip_vision", "dino_v3_L_naf_fp32.safetensors"),
        ("diffusion_models", "pixal3d_multiview_int8_convrot.safetensors"),
    ],
    "pixal3d": [
        ("clip_vision", "dino_v3_L_naf_fp32.safetensors"),
        ("diffusion_models", "pixal3d_int8_convrot.safetensors"),
    ],
}

PRESET_DEFAULTS: dict[str, dict[str, Any]] = {
    "hq": {
        "geom_steps": (12, 18, 12),
        "refine_steps": (12, 12, 12),
        "remesh_res": 768,
        "ultratex_poles": "top and bottom",
        "ultratex_orbit_count": 4,
        "ultratex_steps": (4, 8),
        "ultratex_sla_keep": 40.0,
        "ultratex_blend_exp": 2.5,
        "ultratex_distill_mr": False,
    },
    "balanced": {
        "geom_steps": (10, 14, 10),
        "refine_steps": (10, 10, 10),
        "remesh_res": 512,
        "ultratex_poles": "top and bottom",
        "ultratex_orbit_count": 4,
        "ultratex_steps": (4, 6),
        "ultratex_sla_keep": 40.0,
        "ultratex_blend_exp": 2.5,
        "ultratex_distill_mr": False,
    },
    "fast": {
        "geom_steps": (8, 10, 8),
        "refine_steps": (8, 8, 8),
        "remesh_res": 512,
        "ultratex_poles": "none",
        "ultratex_orbit_count": 4,
        "ultratex_steps": (4, 4),
        "ultratex_sla_keep": 40.0,
        "ultratex_blend_exp": 2.5,
        "ultratex_distill_mr": True,
    },
}

# Backward-compatible --tier shorthand configurations. Every field can be overridden by explicit flags.
TIER_CONFIGS: dict[str, dict[str, Any]] = {
    "draft": {
        "geom": "trellis2_draft",
        "refine": "none",
        "remesh_res": 0,
        "faces": 15000,
        "tex": "none",
        "tex_size": 1024,
        "preset": "balanced",
        "description": "Fast 512^3 white-mesh silhouette/seed screening.",
    },
    "common": {
        "geom": "trellis2",
        "refine": "none",
        "remesh_res": 512,
        "faces": 20000,
        "tex": "voxel",
        "tex_size": 1024,
        "preset": "balanced",
        "description": "TRELLIS.2 1024^3 geometry + Voxel PBR texturing.",
    },
    "standard": {
        "geom": "trellis2",
        "refine": "none",
        "remesh_res": 512,
        "faces": 30000,
        "tex": "ultratex",
        "tex_size": 2048,
        "preset": "balanced",
        "description": "TRELLIS.2 1024^3 geometry + UltraTex multi-view PBR.",
    },
    "hero": {
        "geom": "trellis2",
        "refine": "1024",
        "remesh_res": 512,
        "faces": 45000,
        "tex": "ultratex",
        "tex_size": 2048,
        "preset": "balanced",
        "description": "TRELLIS.2 + Direct3D-v3 1.1 (1024) geometry refinement + UltraTex PBR.",
    },
    "multiview": {
        "geom": "pixal3d_multiview",
        "refine": "none",
        "remesh_res": 512,
        "faces": 30000,
        "tex": "ultratex",
        "tex_size": 2048,
        "preset": "balanced",
        "description": "Pixal3D MultiView 4-view geometry + multi-view UltraTex PBR.",
    },
    "skin": {
        "geom": "mesh",
        "refine": "none",
        "remesh_res": 0,
        "faces": 0,
        "tex": "ultratex",
        "tex_size": 2048,
        "preset": "balanced",
        "description": "UV-preserving UltraTex PBR projection directly onto an input mesh.",
    },
}

# Backward-compatible --pipeline / --workflow shorthand mappings.
PIPELINE_CONFIGS: dict[str, dict[str, Any]] = {
    "draft": {"geom": "trellis2_draft", "refine": "none", "remesh_res": 0, "tex": "none"},
    "trellis2_draft": {"geom": "trellis2_draft", "refine": "none", "remesh_res": 0, "tex": "none"},
    "prod": {"geom": "trellis2", "refine": "none", "remesh_res": 512, "tex": "voxel"},
    "trellis2_prod": {"geom": "trellis2", "refine": "none", "remesh_res": 512, "tex": "voxel"},
    "prod_ultratex": {"geom": "trellis2", "refine": "none", "remesh_res": 512, "tex": "ultratex"},
    "trellis2_ultratex": {"geom": "trellis2", "refine": "none", "remesh_res": 512, "tex": "ultratex"},
    "hero": {"geom": "trellis2", "refine": "1024", "remesh_res": 512, "tex": "ultratex"},
    "hero_pipeline": {"geom": "trellis2", "refine": "1024", "remesh_res": 512, "tex": "ultratex"},
    "refine": {"geom": "mesh", "refine": "1024", "remesh_res": 512, "tex": "none"},
    "direct3d_v3_refine": {"geom": "mesh", "refine": "1024", "remesh_res": 512, "tex": "none"},
    "ultratex": {"geom": "mesh", "refine": "none", "remesh_res": 0, "faces": 0, "tex": "ultratex"},
    "ultratex_pbr": {"geom": "mesh", "refine": "none", "remesh_res": 0, "faces": 0, "tex": "ultratex"},
    "multiview": {"geom": "pixal3d_multiview", "refine": "none", "remesh_res": 512, "tex": "none"},
    "pixal3d_multiview": {"geom": "pixal3d_multiview", "refine": "none", "remesh_res": 512, "tex": "none"},
}

OUTPUT_ROLE_NAMES = (
    "save_glb_final",
    "save_glb_highpoly",
    "save_map_albedo",
    "save_map_normal",
    "save_map_roughness",
    "save_map_metallic",
    "save_map_ao",
    "save_preview_side",
    "save_preview_iso",
    "save_preview_closeup",
    "save_preview_normal",
)


# ---------------------------------------------------------------------------
# Structured Parameter Registry (Self-Discovery for `params` subcommand)
# ---------------------------------------------------------------------------

PARAM_REGISTRY: list[dict[str, Any]] = [
    # Stage composition
    {
        "name": "geom",
        "stage": "pipeline",
        "default": "trellis2",
        "type": "str",
        "range_or_choices": list(VALID_GEOMS),
        "when_to_tune": "Use 'pixal3d' for single-image pixel-aligned geometry, 'pixal3d_multiview' for 4-view turnarounds, 'trellis2_draft' for 2.5s silhouette screening, 'mesh' to refine/retexture an existing GLB.",
        "cost_hint": "trellis2_draft ~2.5s; trellis2 ~25-40s; pixal3d ~45-60s; pixal3d_multiview ~75s (lower peak VRAM).",
    },
    {
        "name": "refine",
        "stage": "pipeline",
        "default": "none",
        "type": "str",
        "range_or_choices": list(VALID_REFINES),
        "when_to_tune": "Set '1024' or '1536' for embossed reliefs, thin shields with back holes, or crisp sculpted faces needing extra geometric frequency.",
        "cost_hint": "'1024' adds ~40-150s and ~4 GB peak VRAM; '1536' adds extra decode time & VRAM (requires refine1536 pack).",
    },
    {
        "name": "tex",
        "stage": "pipeline",
        "default": "ultratex",
        "type": "str",
        "range_or_choices": list(VALID_TEX),
        "when_to_tune": "Use 'none' for pure geometry/highpoly sculpts, 'voxel' for fast background props, 'ultratex' for sharp multi-view PBR.",
        "cost_hint": "'none' 0s; 'voxel' ~10s; 'ultratex' ~35-75s.",
    },
    {
        "name": "preset",
        "stage": "pipeline",
        "default": "balanced",
        "type": "str",
        "range_or_choices": list(VALID_PRESETS),
        "when_to_tune": "Use 'hq' when faces/fine reliefs show soft convergence; 'fast' only for rough layout previews.",
        "cost_hint": "'hq' +25-35% runtime; 'fast' -35% runtime (drops top/bottom views and distills MetRough).",
    },
    {
        "name": "keep_highpoly",
        "stage": "output",
        "default": False,
        "type": "bool",
        "range_or_choices": [True, False],
        "when_to_tune": "Enable to export both the pre-decimation high-poly GLB (for Blender Cycles cage baking) and the decimated final GLB.",
        "cost_hint": "Adds ~1-3s disk write; highpoly GLB may be 20-120 MB.",
    },
    {
        "name": "export_maps",
        "stage": "output",
        "default": False,
        "type": "bool",
        "range_or_choices": [True, False],
        "when_to_tune": "Enable to export standalone lossless PNG maps (albedo, normal, roughness, metallic, ao) alongside the GLB.",
        "cost_hint": "Adds ~1-4s PNG encoding depending on tex_size.",
    },
    {
        "name": "preview_preset",
        "stage": "output",
        "default": "object_6view",
        "type": "str",
        "range_or_choices": list(VALID_PREVIEW_PRESETS),
        "when_to_tune": "Use 'character_sheet' for humanoids/faces/busts to render 1024px views plus aspect-adaptive head/bust/eyes QA panels.",
        "cost_hint": "'character_sheet' adds ~2-4s preview rendering.",
    },
    {
        "name": "qa_normal_panel",
        "stage": "output",
        "default": True,
        "type": "bool",
        "range_or_choices": [True, False],
        "when_to_tune": "Renders 2 world-normal geometry views (Front + 35deg 3/4) into qa_sheet.png to expose pitting/faceting hidden by flat albedo preview shading. Enabled by default on non-draft jobs.",
        "cost_hint": "Adds ~0.5-1.5s preview rendering.",
    },
    {
        "name": "material_preset",
        "stage": "texture",
        "default": "default",
        "type": "str",
        "range_or_choices": list(VALID_MATERIAL_PRESETS),
        "when_to_tune": "Use 'skin_matte' for organic faces/skin/fabric (mr_lora=0.65, ao_strength=0.45, ao_max_dist=0.20, ao_samples=64, crease_angle=65, remesh_qef=False) or 'hard_surface' for armor/weapons (mr_lora=1.0, ao_samples=64, crease_angle=35, remesh_qef=True). Explicit flags always override.",
        "cost_hint": "Zero extra VRAM cost; ao_samples=64 adds ~1-2s.",
    },
    {
        "name": "view_convention",
        "stage": "preprocess",
        "default": "auto",
        "type": "str",
        "range_or_choices": list(VALID_VIEW_CONVENTIONS),
        "when_to_tune": "Controls left/right side view slot mapping. Keep 'auto' normally; pass 'anatomical' when reusing Pixal3D split views with '--geom mesh --tex ultratex' so left/right are swapped into UltraTex viewer-orbit slots without flipping azimuth.",
        "cost_hint": "Zero runtime/VRAM cost.",
    },
    # Preprocessing
    {
        "name": "bg_res",
        "stage": "preprocess",
        "default": 1024,
        "type": "int",
        "range_or_choices": [512, 1024, 1536, 2048],
        "when_to_tune": "Raise to 1536-2048 if thin hair tips, blades, chains, or straps get clipped by BiRefNet-v2 (only ~2x VRAM from ~2.1 to ~4.4 GB, huge edge rescue). Add --grow-mask -2 to strip grey halos.",
        "cost_hint": "Minimal (<1s at 1024, ~1-2s at 2048); skipped automatically when RGBA alpha bypass is active.",
    },
    {
        "name": "crop_size",
        "stage": "preprocess",
        "default": 1024,
        "type": "int",
        "range_or_choices": [512, 1024],
        "when_to_tune": "Keep 1024 for production; lower to 512 only for extreme speed tests.",
        "cost_hint": "Negligible preprocessing cost.",
    },
    {
        "name": "pad_factor",
        "stage": "preprocess",
        "default": 1.05,
        "type": "float",
        "range_or_choices": "1.0 - 1.4 (auto: 1.05 single-view, 1.10 multiview)",
        "when_to_tune": "Raise to 1.12-1.20 if outstretched fingers, sword tips, or hair silhouettes touch frame borders and get truncated.",
        "cost_hint": "Zero runtime/VRAM cost.",
    },
    {
        "name": "grow_mask",
        "stage": "preprocess",
        "default": 0,
        "type": "int",
        "range_or_choices": "-16 to 32 px",
        "when_to_tune": "Set positive (2-6) if thin spikes/straps are eroded; negative (-2 to -4) to trim dark background halos.",
        "cost_hint": "Zero runtime/VRAM cost.",
    },
    {
        "name": "mv_fov",
        "stage": "preprocess",
        "default": 12.0,
        "type": "float",
        "range_or_choices": "5.0 - 60.0 deg",
        "when_to_tune": "Calibrated default 12.0 for orthographic 4-view character turnarounds (beat 15-20 deg in double-blind ablation); raise to 25-40 only for perspective photos. FREQUENT PITFALL: inspect left/right side profiles and remove stray far-side eyelashes or wispy hairs protruding into white background before running—Pixal3D visual hulls extrude them into brow visors/bone spurs.",
        "cost_hint": "Zero runtime/VRAM cost.",
    },
    {
        "name": "alpha_hygiene",
        "stage": "preprocess",
        "default": "auto",
        "type": "str",
        "range_or_choices": list(VALID_ALPHA_HYGIENE),
        "when_to_tune": "Automatically cleans transparent PNGs (zeros low-alpha ghost noise, drops tiny stray specks/text captions, and decontaminates semi-transparent edge fringes) whenever alpha_bypass is active. Set 'off' only to disable cleaning.",
        "cost_hint": "Pure CPU (<0.3s at 2K), zero GPU VRAM.",
    },
    {
        "name": "alpha_threshold",
        "stage": "preprocess",
        "default": 24,
        "type": "int",
        "range_or_choices": "1 - 249",
        "when_to_tune": "Pixels with alpha < alpha_threshold are zeroed as ghost noise during Alpha Hygiene. Raise to 32-48 for noisy AI cutouts; lower to 8-16 for very soft translucent fringes.",
        "cost_hint": "Zero GPU VRAM.",
    },
    {
        "name": "alpha_min_component_ratio",
        "stage": "preprocess",
        "default": 0.015,
        "type": "float",
        "range_or_choices": "0.0 - 0.5",
        "when_to_tune": "Drops isolated foreground islands smaller than largest_component * ratio (e.g. stray dust or 'FRONT VIEW' labels). Set 0.0 to preserve legitimate tiny floating accessories (earrings, runes).",
        "cost_hint": "Zero GPU VRAM.",
    },
    # Geometry diffusion sampling
    {
        "name": "geom_steps",
        "stage": "geometry",
        "default": "10,14,10",
        "type": "tuple[int,int,int]",
        "range_or_choices": "3 comma-separated ints (struct,512,1024), e.g. '12,18,12' or '16,24,16'",
        "when_to_tune": "Raise to '12,18,12' or '14,20,14' if fine facial anatomy, finger separation, or hard bevels look under-converged.",
        "cost_hint": "Linear scaling with step count (+25-40% geometry time for 12,18,12).",
    },
    {
        "name": "geom_cfg",
        "stage": "geometry",
        "default": 7.5,
        "type": "float",
        "range_or_choices": "3.0 - 12.0",
        "when_to_tune": "Lower to 5.5-6.5 if surfaces look over-sharpened/lumpy; raise to 8.5-9.5 if silhouette drifts from the concept.",
        "cost_hint": "Zero runtime/VRAM cost.",
    },
    {
        "name": "geom_shift",
        "stage": "geometry",
        "default": 5.0,
        "type": "float",
        "range_or_choices": "1.0 - 10.0",
        "when_to_tune": "Adjust SD3 flow-matching timestep shift (lower 3-4 emphasizes fine detail; higher 6-7 stabilizes global proportions).",
        "cost_hint": "Zero runtime/VRAM cost.",
    },
    {
        "name": "geom_rescale_cfg",
        "stage": "geometry",
        "default": "0.7,0.5",
        "type": "tuple[float,float]",
        "range_or_choices": "2 comma-separated floats in 0.0 - 1.0 (struct,shape)",
        "when_to_tune": "Lower toward 0.3-0.4 if geometry has harsh artifacts or floating blobs; raise toward 0.8 for stronger guidance.",
        "cost_hint": "Zero runtime/VRAM cost.",
    },
    {
        "name": "geom_sampler",
        "stage": "geometry",
        "default": "euler",
        "type": "str",
        "range_or_choices": ["euler", "euler_ancestral", "dpmpp_2m", "heun", "uni_pc"],
        "when_to_tune": "Keep 'euler' for predictable flow-matching; try 'heun' or 'dpmpp_2m' if testing smoother surface convergence.",
        "cost_hint": "'heun' is ~2x geometry sampling time; others similar to 'euler'.",
    },
    {
        "name": "geom_scheduler",
        "stage": "geometry",
        "default": "auto",
        "type": "str",
        "range_or_choices": ["auto", "normal", "simple", "sgm_uniform", "beta"],
        "when_to_tune": "'auto' uses 'normal' for struct/512 and 'simple' for 1024 upsample (ComfyUI reference). Override only for targeted experiments.",
        "cost_hint": "Zero runtime/VRAM cost.",
    },
    {
        "name": "geom_upsample_res",
        "stage": "geometry",
        "default": 1024,
        "type": "int",
        "range_or_choices": [512, 1024],
        "when_to_tune": "Set 512 to skip the 1024 upsample stage for faster coarse iteration when Direct3D-v3 refine will reconstruct fine detail.",
        "cost_hint": "512 saves ~10-15s and ~3 GB VRAM compared to 1024.",
    },
    {
        "name": "refine_steps",
        "stage": "refine",
        "default": "10,10,10",
        "type": "tuple[int,int,int]",
        "range_or_choices": "3 comma-separated ints (512,1024,1536), e.g. '12,12,12' or '15,15,15'",
        "when_to_tune": "Raise to '15,15,12' (upstream official default is 15/stage) if Direct3D-v3 reliefs or thin cavities look noisy or under-converged. For --normal conditioning, pass a neutral grey matte clay render (NEVER a blue/purple tangent-space RGB normal map, which breaks DINOv3-ViT-H).",
        "cost_hint": "Linear scaling on Direct3D-v3 stages (+20-50% refine time).",
    },
    {
        "name": "refine_cfg",
        "stage": "refine",
        "default": 4.0,
        "type": "float",
        "range_or_choices": "1.5 - 8.0",
        "when_to_tune": "Lower to 2.5-3.0 if Direct3D-v3 introduces spiky back bumps; raise to 5.0-6.0 for crisper front-view engraving.",
        "cost_hint": "Zero runtime/VRAM cost.",
    },
    {
        "name": "refine_sampler",
        "stage": "refine",
        "default": "lcm",
        "type": "str",
        "range_or_choices": ["lcm", "euler", "dpmpp_2m"],
        "when_to_tune": "Keep 'lcm' for Direct3D-v3 1.1 defaults; try 'euler' with higher steps if testing smoother shading.",
        "cost_hint": "Minimal difference at equal steps.",
    },
    # Mesh post-processing & UV
    {
        "name": "remesh_res",
        "stage": "mesh",
        "default": 512,
        "type": "int",
        "range_or_choices": "0 (raw highpoly only with faces=0) or 256 - 1024 (balanced: 512, hq: 768)",
        "when_to_tune": "Keep 512 (balanced) or 768 (hq) with remesh_smooth_iters=1; set 0 ONLY alongside --faces 0 to export raw untouched geometry (combining remesh_res=0 with DecimateMesh shatters raw TRELLIS.2/Pixal3D meshes).",
        "cost_hint": "512 vs 768 adds ~1-3s; 0 skips remesh (~2-5s).",
    },
    {
        "name": "remesh_band",
        "stage": "mesh",
        "default": 1.0,
        "type": "float",
        "range_or_choices": "0.5 - 3.0",
        "when_to_tune": "Lower to 0.7-1.0 for crisp thin blades/eyelids; raise to 1.5-2.0 only if thin shells tear open during remesh.",
        "cost_hint": "Negligible.",
    },
    {
        "name": "remesh_smooth_iters",
        "stage": "mesh",
        "default": 1,
        "type": "int",
        "range_or_choices": "0 - 5",
        "when_to_tune": "Keep 1 whenever DecimateMesh runs: double-blind ablation showed smooth_iters=0 drops hard-surface bevel/plate quality (8.6 -> 6.0) and can starve open-bottom bust QEM decimation at res=768. Use 0 only for --faces 0 highpoly exports.",
        "cost_hint": "Zero noticeable cost.",
    },
    {
        "name": "remesh_fill",
        "stage": "mesh",
        "default": 20.0,
        "type": "float",
        "range_or_choices": "0.0 - 100.0",
        "when_to_tune": "Smaller values cap openings more aggressively: lower (1.0-5.0) to seal large open bust/collar bottoms and prevent double-walled hollow eggshell pinholes; raise (20.0-50.0) to only bridge tiny cracks while preserving intentional openings.",
        "cost_hint": "Zero noticeable cost.",
    },
    {
        "name": "remesh_qef",
        "stage": "mesh",
        "default": True,
        "type": "bool",
        "range_or_choices": [True, False],
        "when_to_tune": "Set false for organic human faces/skin to avoid QEF dual-contouring jagged creases; keep true for crisp hard-surface armor, weapons, or architecture.",
        "cost_hint": "Zero noticeable cost.",
    },
    {
        "name": "remesh_project_back",
        "stage": "mesh",
        "default": 0.0,
        "type": "float",
        "range_or_choices": "0.0 - 1.0",
        "when_to_tune": "Raise to 0.5-1.0 to snap remeshed vertices back onto the original decoded surface for crisper silhouette fidelity.",
        "cost_hint": "Adds ~1-3s geometry projection.",
    },
    {
        "name": "drop_small_components",
        "stage": "mesh",
        "default": 0.01,
        "type": "float",
        "range_or_choices": "0.0 - 0.2",
        "when_to_tune": "Set 0.0 if small legitimate detached parts (earrings, floating runes) disappear; raise to 0.02-0.05 to remove stray floating noise.",
        "cost_hint": "Zero noticeable cost.",
    },
    {
        "name": "faces",
        "stage": "mesh",
        "default": 30000,
        "type": "int",
        "range_or_choices": "0 (skip decimate / keep raw highpoly) or 2000 - 500000",
        "when_to_tune": "Set 0 to skip DecimateMesh completely (ideal high-poly sculpt for Blender retopo/bake); raise to 80k-200k for hero characters.",
        "cost_hint": "0 skips decimation time (~2-5s) but outputs larger GLB and slower UV unwrap if texturing.",
    },
    {
        "name": "decimate_mode",
        "stage": "mesh",
        "default": "qem",
        "type": "str",
        "range_or_choices": list(VALID_DECIMATE_MODES),
        "when_to_tune": "Use 'qem' (default) with feature_edge_quadric_weight to preserve sharp hard-surface bevels; switch to 'midpoint' (ComfyUI/CuMesh preset) to preserve thin delicate structures like hair strands, spikes, or antennae.",
        "cost_hint": "Zero noticeable runtime difference.",
    },
    {
        "name": "qem_feature_weight",
        "stage": "mesh",
        "default": 10.0,
        "type": "float",
        "range_or_choices": "0.0 - 50.0",
        "when_to_tune": "Raise to 20-30 for sharp architectural/armor edges; lower to 2-5 for smooth organic skin/faces.",
        "cost_hint": "Zero noticeable cost.",
    },
    {
        "name": "crease_angle",
        "stage": "mesh",
        "default": 45.0,
        "type": "float",
        "range_or_choices": "15.0 - 120.0 deg",
        "when_to_tune": "Raise to 60-75 for organic skin/characters to avoid faceted shading splits; lower to 30-35 for hard-surface armor bevels.",
        "cost_hint": "Zero noticeable cost.",
    },
    {
        "name": "uv_segmenter",
        "stage": "mesh",
        "default": "pec",
        "type": "str",
        "range_or_choices": ["pec", "xatlas"],
        "when_to_tune": "Keep 'pec' for fast low-distortion charts; try 'xatlas' if UV islands break awkwardly across curved faces.",
        "cost_hint": "'xatlas' can be slower on dense meshes (>100k faces).",
    },
    {
        "name": "uv_padding",
        "stage": "mesh",
        "default": 2,
        "type": "int",
        "range_or_choices": "1 - 16 px",
        "when_to_tune": "Raise to 4-8 at 2K/4K if mipmap bleeding causes dark UV seam lines in engine.",
        "cost_hint": "Zero noticeable cost.",
    },
    # Baking & UltraTex PBR
    {
        "name": "tex_size",
        "stage": "texture",
        "default": 2048,
        "type": "int",
        "range_or_choices": [1024, 2048, 4096],
        "when_to_tune": "Keep 2048 for UltraTex (4096 doubles GLB size and caused warm-dark drift on heads without visible gain) and 1024 for Voxel PBR (2048 is visually indistinguishable from 1024).",
        "cost_hint": "4096 adds ~35s baking/encoding and ~2x GLB file size.",
    },
    {
        "name": "bake_cage_dist",
        "stage": "texture",
        "default": 0.05,
        "type": "float",
        "range_or_choices": "0.005 - 0.2",
        "when_to_tune": "Lower to 0.01-0.02 if fingers, folds, or tight gaps show cross-surface normal bake ray hits/bleeding.",
        "cost_hint": "Zero noticeable cost.",
    },
    {
        "name": "ao_samples",
        "stage": "texture",
        "default": 32,
        "type": "int",
        "range_or_choices": "8 - 128",
        "when_to_tune": "Raise to 64 (upstream ComfyUI default) if baked AO shows grainy speckle in crevices; lower to 16 for fast previews.",
        "cost_hint": "Adds ~1-3s at 64 samples.",
    },
    {
        "name": "ao_max_dist",
        "stage": "texture",
        "default": 0.5,
        "type": "float",
        "range_or_choices": "0.05 - 2.0",
        "when_to_tune": "Lower to 0.15-0.25 if armpits, neck, or eye sockets get overly dark AO shadowing.",
        "cost_hint": "Zero noticeable cost.",
    },
    {
        "name": "ao_strength",
        "stage": "texture",
        "default": 1.0,
        "type": "float",
        "range_or_choices": "0.0 - 2.0",
        "when_to_tune": "Lower to 0.5-0.7 for clean skin/faces so AO doesn't muddy subtle complexion shading.",
        "cost_hint": "Zero noticeable cost.",
    },
    {
        "name": "ultratex_orbit_count",
        "stage": "texture",
        "default": 4,
        "type": "int",
        "range_or_choices": [4],
        "when_to_tune": "Must remain 4: ComfyUI UltraTexConditioning strictly accepts 4 side views (poles='none') or 6 canonical views (orbit=4, poles='top and bottom'). Passing 6 or 8 raises ValueError.",
        "cost_hint": "Fixed by UltraTex model architecture.",
    },
    {
        "name": "ultratex_poles",
        "stage": "texture",
        "default": "top and bottom",
        "type": "str",
        "range_or_choices": ["top and bottom", "none"],
        "when_to_tune": "Keep 'top and bottom' (6 canonical views) for production; use 'none' (4 side views) only for fast throwaway previews.",
        "cost_hint": "'top and bottom' adds 2 views to UltraTex batch; 'none' saves ~25% UltraTex time.",
    },
    {
        "name": "ultratex_steps",
        "stage": "texture",
        "default": "4,6",
        "type": "tuple[int,int]",
        "range_or_choices": "2 comma-separated ints (albedo,metrough), e.g. '4,6', '6,6', '10,8'",
        "when_to_tune": "Keep '4,6' with distill=0.5 as the empirically verified Pareto winner. Switch to '4,8' (or --preset hq, upstream official split) if metallic/matte separation looks muddy or noisy.",
        "cost_hint": "Linear scaling on UltraTex denoising (~2-4s per step on L4).",
    },
    {
        "name": "ultratex_distill_strength",
        "stage": "texture",
        "default": 0.5,
        "type": "float",
        "range_or_choices": "0.0 - 1.0",
        "when_to_tune": "Keep 0.5 by default: double-blind ablation showed 0.5 + steps=4,6 + sla=40 + blend=2.5 outperforms 0.0 on metallic/armor PBR (avoids crushed shadows and glossy glare) and ties on organic skin at 2x speed.",
        "cost_hint": "0.0 requires more steps (~1.5-2x runtime).",
    },
    {
        "name": "ultratex_distill_mr",
        "stage": "texture",
        "default": False,
        "type": "bool",
        "range_or_choices": [True, False],
        "when_to_tune": "Keep False for clean metallic/roughness separation; True only for fast throwaway previews.",
        "cost_hint": "False avoids grainy metallic/roughness noise at negligible extra cost.",
    },
    {
        "name": "ultratex_sla_keep",
        "stage": "texture",
        "default": 40.0,
        "type": "float",
        "range_or_choices": "10.0 - 100.0 (%)",
        "when_to_tune": "Calibrated default 40.0 (with blend_exp=2.5 boosted hard-surface shield PBR from 7.3 to 8.9 at zero extra runtime vs 20.0); raise to 50-80 only if multi-view color still drifts.",
        "cost_hint": "40 adds <2s vs 20; 80-100 adds noticeable attention time.",
    },
    {
        "name": "ultratex_blend_exp",
        "stage": "texture",
        "default": 2.5,
        "type": "float",
        "range_or_choices": "1.0 - 10.0",
        "when_to_tune": "Calibrated default 2.5 (smoother view blending and cleaner satin metallic roughness than 4.0); raise toward 4.0-5.0 only if front details need harder view isolation.",
        "cost_hint": "Zero noticeable cost.",
    },
    {
        "name": "ultratex_fill_unseen",
        "stage": "texture",
        "default": True,
        "type": "bool",
        "range_or_choices": [True, False],
        "when_to_tune": "Keep True to inpaint occluded cavities (under arms/chin/skirt); set False only to inspect raw coverage.",
        "cost_hint": "Negligible.",
    },
    {
        "name": "ultratex_albedo_lora",
        "stage": "texture",
        "default": 1.0,
        "type": "float",
        "range_or_choices": "0.0 - 1.5",
        "when_to_tune": "Tune slightly (0.85-1.15) if albedo looks washed out or over-saturated.",
        "cost_hint": "Zero runtime/VRAM cost.",
    },
    {
        "name": "ultratex_mr_lora",
        "stage": "texture",
        "default": 1.0,
        "type": "float",
        "range_or_choices": "0.0 - 1.5",
        "when_to_tune": "Lower to 0.7-0.85 if skin/cloth turns overly glossy or metallic; raise to 1.1 for punchier metal specularity.",
        "cost_hint": "Zero runtime/VRAM cost.",
    },
]


def get_param_registry(stage: str | None = None) -> list[dict[str, Any]]:
    if not stage:
        return copy.deepcopy(PARAM_REGISTRY)
    key = stage.strip().lower()
    return [copy.deepcopy(entry) for entry in PARAM_REGISTRY if entry["stage"] == key]


# ---------------------------------------------------------------------------
# Symptom-Driven Troubleshooting & Pivot Playbook (Anti-Loop Guardrails)
# ---------------------------------------------------------------------------

ANTI_LOOP_POLICY = (
    "Anti-loop rule: Multi-seed geometry screening (`tier='draft'` with `seeds`) and fixed-mesh UltraTex "
    "material/roughness parameter sweeps (`geom='mesh'` with `variants`) are recommended workflows. "
    "However, when QA reveals an input-image structural defect (side-profile wisps/eyelashes causing brow spurs, "
    "heavy shadows, misaligned 4-view proportions) or model boundary limit, do NOT blindly reroll seeds: allow at "
    "most 1 targeted parameter tweak on the same model, then fix the 2D input, switch pipeline/model, or route "
    "geometry through local Blender cleanup."
)

TROUBLESHOOTING_PLAYBOOK: list[dict[str, Any]] = [
    {
        "id": "mv_brow_visor_spur",
        "symptoms": ["brow visor", "bone spur", "eyelash spike", "hat brim", "帽檐", "骨刺", "睫毛", "碎发"],
        "stage": "preprocess",
        "likely_cause": "Pixal3D visual hull extrudes stray far-side eyelashes, wispy hairs, or background specks on side profiles into solid geometry.",
        "first_fix": "Input fix (do NOT reroll seed): zoom into left/right side profiles and erase any protruding eyelashes/wispy hairs on the #FFFFFF background; ensure consistent object scale (1/1.1 frame width) across all 4 views.",
        "param_tweak": "mv_fov=12.0 (orthographic turnarounds), pad_factor=1.10, bg_res=2048",
        "pivot_model": "If 4 views still disagree across angles, regenerate the turnaround sheet for strict alignment or fall back to single-view trellis2.",
        "max_same_model_retries": 0,
    },
    {
        "id": "thin_back_holes",
        "symptoms": ["back hole", "torn back", "thin shield hole", "穿洞", "破洞", "薄盾"],
        "stage": "geometry",
        "likely_cause": "TRELLIS.2 O-Voxel open-surface output can tear through very thin embossed plates/shields on the unseen back.",
        "first_fix": "Switch stage rather than rerolling TRELLIS.2: enable Direct3D-v3 1.1 geometry refinement.",
        "param_tweak": "refine=1024, refine_cfg=4.0, refine_steps=15,15,12 (pass neutral grey matte clay render to --normal, NEVER a blue/purple tangent-space RGB normal map).",
        "pivot_model": "geom=trellis2 + refine=1024 (--tier hero); avoid refine=1536 unless exporting highpoly for Blender baking.",
        "max_same_model_retries": 1,
    },
    {
        "id": "clipped_thin_edges",
        "symptoms": ["clipped hair", "cut blade tip", "broken strap", "lost chain", "细刃被切", "发丝丢失", "断链", "尖刺消失"],
        "stage": "preprocess",
        "likely_cause": "BiRefNet-v2 at 1024px erodes sub-pixel strands/tips, OR QEM decimation collapses thin tubular silhouettes.",
        "first_fix": "Raise background removal resolution and switch decimation preset to midpoint.",
        "param_tweak": "bg_res=2048, pad_factor=1.12, decimate_mode=midpoint (add grow_mask=2 only if still eroded; use -2 if dark halos appear).",
        "pivot_model": "If paper-thin detached hair/chains vanish, export faces=0 --keep-highpoly and author hair/chains separately (e.g., blender-equip-fitter).",
        "max_same_model_retries": 1,
    },
    {
        "id": "bust_pitting_double_shell",
        "symptoms": ["facial pitting", "hollow shell", "double wall", "faceted cranium", "麻点", "双层壳", "空心", "光头刻面", "折痕"],
        "stage": "mesh",
        "likely_cause": "Default remesh_fill=20.0 leaves open-bottom busts hollow/double-walled, and QEF dual contouring creates jagged creases on smooth skin.",
        "first_fix": "Seal the open bottom during solid remesh, disable QEF for organic skin, and preserve high-poly for smoothing.",
        "param_tweak": "remesh_fill=1.0, remesh_qef=false, remesh_smooth_iters=1, faces=0, keep_highpoly=true, crease_angle=65.",
        "pivot_model": "Do NOT turn on Direct3D-v3 1536^3 (leaves 32^3 cranial faceting). Export highpoly white mesh -> blender-equip-fitter smooth-sculpt -> re-texture with --geom mesh --tex ultratex.",
        "max_same_model_retries": 0,
    },
    {
        "id": "organic_back_bumps",
        "symptoms": ["back bump", "barnacle noise", "spiky back", "helmet slow", "背面长痘", "藤壶噪点", "头盔太慢"],
        "stage": "refine",
        "likely_cause": "Direct3D-v3 introduces spine/back noise on organic monsters and slows 3.5x (~22.4 GB VRAM) on thick closed helmets.",
        "first_fix": "Disable Direct3D-v3 refinement immediately instead of tuning refine_cfg endlessly.",
        "param_tweak": "refine=none (or if testing a hard-surface relief, lower refine_cfg to 2.5-3.0).",
        "pivot_model": "Switch back to --tier standard (TRELLIS.2 + UltraTex); for asymmetric organic bosses with turnarounds, use --geom pixal3d_multiview --tex ultratex.",
        "max_same_model_retries": 1,
    },
    {
        "id": "skin_cloth_glare_dark_ao",
        "symptoms": ["oily skin", "plastic cloth", "dark armpit", "black eye socket", "油光", "塑料感", "眼窝发黑", "腋窝黑"],
        "stage": "texture",
        "likely_cause": "UltraTex MR LoRA at 1.0 over-predicts specular/metallic sheen on skin/fabric, and default AO distance (0.5) over-darkens crevices.",
        "first_fix": "Dial down MR LoRA strength and soften AO bake distance/strength.",
        "param_tweak": "ultratex_mr_lora=0.75 (0.70-0.85), ao_strength=0.5, ao_max_dist=0.20, ao_samples=64.",
        "pivot_model": "If skin tone drifts warm-dark at 4K, keep tex_size=2048 (UltraTex renders 1024px views internally).",
        "max_same_model_retries": 1,
    },
    {
        "id": "muddy_metal_roughness",
        "symptoms": ["muddy metal", "flat roughness", "crushed dark armor", "washed color", "金属发灰", "粗糙度糊", "暗甲死黑"],
        "stage": "texture",
        "likely_cause": "Undistilled UltraTex 10/8 crushes dark shadows; low SLA keep_percent or high blend_exponent causes view drift or harsh seams.",
        "first_fix": "Keep distill=0.5 on Albedo, disable distill on MetRough, and bump MetRough steps to upstream 8.",
        "param_tweak": "ultratex_distill_strength=0.5, ultratex_distill_mr=false, ultratex_steps=4,8 (--preset hq), ultratex_sla_keep=40.0, ultratex_blend_exp=2.5.",
        "pivot_model": "If reference image is small/blurry or heavily shadowed, regenerate a flat-lit high-res concept image first.",
        "max_same_model_retries": 1,
    },
    {
        "id": "uv_seams_and_bake_bleed",
        "symptoms": ["dark seam", "mipmap seam", "finger bake bleed", "ao speckle", "黑缝", "串色", "噪点", "碎uv"],
        "stage": "texture",
        "likely_cause": "Tight UV padding causes mipmap bleed; large bake_cage_dist shoots rays across narrow gaps; 32 AO samples can speckle deep crevices.",
        "first_fix": "Adjust UV weld/padding and baking ray parameters.",
        "param_tweak": "uv_padding=6 (4-8), weld_distance via override (unwrap_mesh.weld_distance=0.001), bake_cage_dist=0.015, ao_samples=64.",
        "pivot_model": "For hero meshes with awkward PEC island splits, try uv_segmenter=xatlas or unwrap cleanly in Blender before --geom mesh --tex ultratex.",
        "max_same_model_retries": 1,
    },
    {
        "id": "painted_spandex_armor",
        "symptoms": ["painted spandex", "flat armor", "missing plate relief", "紧身彩绘", "盔甲扁平"],
        "stage": "pipeline",
        "likely_cause": "Using --tier skin projects textures onto a smooth body template with zero 3D relief (and ComfyUI SaveGLB strips glTF skinning).",
        "first_fix": "Do NOT tune UltraTex LoRA strengths—wrong pipeline for heavy layered armor.",
        "param_tweak": "Switch to --tier standard (remesh_qef=true, crease_angle=35).",
        "pivot_model": "Generate a headless A-pose 3D armor suit with TRELLIS.2 + UltraTex, then auto-rig via blender-equip-fitter --slot armor_suit.",
        "max_same_model_retries": 0,
    },
    {
        "id": "wrong_back_or_asymmetry",
        "symptoms": ["wrong back", "hallucinated back", "asymmetric swap", "left right flipped", "背面不对", "左右反了", "非对称"],
        "stage": "pipeline",
        "likely_cause": "Single-view TRELLIS.2 hallucinates unseen backs; reusing Pixal3D split views with --geom mesh without swapping left/right flips azimuth.",
        "first_fix": "Verify left/right filename convention (Pixal3D=anatomical, UltraTex=viewer-orbit).",
        "param_tweak": "mv_fov=12.0, pad_factor=1.10.",
        "pivot_model": "Upgrade from single-view trellis2 to --geom pixal3d_multiview --tex ultratex using a 4-view turnaround (lower VRAM on L4: ~14 GB vs ~19 GB).",
        "max_same_model_retries": 0,
    },
]


def get_troubleshooting_playbook(query: str | None = None, stage: str | None = None) -> list[dict[str, Any]]:
    items = TROUBLESHOOTING_PLAYBOOK
    if stage:
        s = stage.strip().lower()
        items = [e for e in items if e["stage"] == s]
    if query:
        q = query.strip().lower()
        matched = [
            e for e in items
            if q in e["id"].lower()
            or q in e["likely_cause"].lower()
            or q in e["first_fix"].lower()
            or q in e["param_tweak"].lower()
            or q in e["pivot_model"].lower()
            or any(q in sym.lower() for sym in e["symptoms"])
        ]
        items = matched
    return copy.deepcopy(items)


def format_qa_troubleshooting_guide() -> str:
    """Compact symptom->action block embedded into independent QA briefs to prevent retry loops."""
    lines = [
        ANTI_LOOP_POLICY,
        "Common failure -> action quick lookup (prefer fixing input / pivoting model over blind seed rerolls):",
        "- Pixal3D brow visor / bone spur / hat brim -> Erase protruding side-profile eyelashes/wispy hairs on #FFFFFF background first (0 retries on same image).",
        "- Thin shield/plate back holes -> Switch to `geom=trellis2, refine=1024, refine_cfg=4.0, refine_steps=15,15,12` (optional neutral grey matte clay render, NEVER tangent-space normal map).",
        "- Clipped thin hair/blades/chains -> Raise `bg_res=2048`, `pad_factor=1.12`, switch `decimate_mode=midpoint` (or export `faces=0` highpoly).",
        "- Bust facial pitting / hollow shell / cranial faceting -> `remesh_fill=1.0, remesh_qef=false, faces=0, keep_highpoly=true` -> Blender `smooth-sculpt` -> `--geom mesh --tex ultratex`.",
        "- Direct3D-v3 organic back bumps / helmet too slow -> Disable `refine=none` and return to `standard` (or `pixal3d_multiview`).",
        "- Oily skin/cloth glare or dark AO -> `ultratex_mr_lora=0.75, ao_strength=0.5, ao_max_dist=0.20, ao_samples=64`.",
        "- Muddy metal/roughness separation -> `ultratex_steps=4,8` (`--preset hq`), keep `distill=0.5, distill_mr=false, sla_keep=40, blend_exp=2.5`.",
        "- Dark UV seams / finger bake bleed / AO speckle -> `uv_padding=6`, `bake_cage_dist=0.015`, `ao_samples=64` (or `uv_segmenter=xatlas`).",
        "- Heavy armor looks like painted spandex -> Leave `--tier skin`, generate 3D A-pose suit with `--tier standard` + `blender-equip-fitter`.",
        "- Wrong/hallucinated back or asymmetry -> Switch single-view `trellis2` to `pixal3d_multiview` (4-view turnaround, `mv_fov=12`); check left/right azimuth on `--geom mesh`.",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Helpers for Parsing CLI / JSON Values
# ---------------------------------------------------------------------------

def _parse_int_tuple(val: Any, length: int, name: str) -> tuple[int, ...]:
    if isinstance(val, (tuple, list)):
        nums = [int(x) for x in val]
    elif isinstance(val, str):
        parts = [p.strip() for p in val.split(",") if p.strip()]
        nums = [int(p) for p in parts]
    elif isinstance(val, int):
        nums = [val] * length
    else:
        raise ValueError(f"Invalid {name}: {val!r}")
    if len(nums) == 1:
        nums = nums * length
    elif len(nums) == 2 and length == 3:
        nums.append(nums[-1])
    if len(nums) != length:
        raise ValueError(f"Expected {length} integers for {name}, got {val!r}")
    return tuple(nums)


def _parse_float_tuple(val: Any, length: int, name: str) -> tuple[float, ...]:
    if isinstance(val, (tuple, list)):
        nums = [float(x) for x in val]
    elif isinstance(val, str):
        parts = [p.strip() for p in val.split(",") if p.strip()]
        nums = [float(p) for p in parts]
    elif isinstance(val, (int, float)):
        nums = [float(val)] * length
    else:
        raise ValueError(f"Invalid {name}: {val!r}")
    if len(nums) == 1:
        nums = nums * length
    if len(nums) != length:
        raise ValueError(f"Expected {length} floats for {name}, got {val!r}")
    return tuple(nums)


def _parse_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("1", "true", "yes", "on"):
            return True
        if s in ("0", "false", "no", "off"):
            return False
    raise ValueError(f"Cannot parse boolean from {val!r}")


def normalize_alpha_mode(mode: str | None) -> str:
    if not mode:
        return "auto"
    m = mode.strip().lower()
    if m in ("keep", "on", "true"):
        return "on"
    if m in ("birefnet", "off", "false"):
        return "off"
    if m == "auto":
        return "auto"
    raise ValueError(f"Invalid alpha mode '{mode}'. Valid: auto, on/keep, off/birefnet")


def normalize_alpha_hygiene(mode: str | None) -> str:
    if not mode:
        return "auto"
    m = str(mode).strip().lower()
    if m in ("auto", "on", "true", "1"):
        return "auto"
    if m in ("off", "false", "0"):
        return "off"
    raise ValueError(f"Invalid alpha_hygiene mode '{mode}'. Valid: {VALID_ALPHA_HYGIENE}")


# ---------------------------------------------------------------------------
# Declarative JobSpec & ComposedWorkflow
# ---------------------------------------------------------------------------

@dataclass
class JobSpec:
    # Stage selection
    geom: str = "trellis2"
    refine: str = "none"
    tex: str = "ultratex"
    preset: str = "balanced"

    # Primary inputs
    image: str | None = None
    normal: str | None = None  # legacy normal-image override for Direct3DV3Conditioning
    mesh: str | None = None
    extra_views: dict[str, str] = field(default_factory=dict)
    alpha_bypass: bool = False
    extra_views_alpha: dict[str, bool] = field(default_factory=dict)
    normal_map: str | None = None  # optional existing normal map PNG to attach to ApplyTextureToMesh
    ao_map: str | None = None  # optional existing AO map PNG to attach to ApplyTextureToMesh

    # Output controls
    prefix: str = "asset"
    seed: int = 42
    keep_highpoly: bool = False
    export_maps: bool = False
    preview_preset: str = "object_6view"
    qa_normal_panel: bool = True

    # Preprocessing
    bg_res: int = 1024
    crop_size: int = 1024
    pad_factor: float | None = None  # None -> 1.05 (single-view) / 1.10 (pixal3d / pixal3d_multiview)
    grow_mask: int = 0
    mv_fov: float = 12.0
    view_convention: str = "auto"
    alpha_hygiene: str = "auto"
    alpha_threshold: int = 24
    alpha_min_component_ratio: float = 0.015

    # Geometry diffusion sampling
    geom_steps: tuple[int, int, int] = (10, 14, 10)
    geom_cfg: float = 7.5
    geom_shift: float = 5.0
    geom_rescale_cfg: tuple[float, float] = (0.7, 0.5)
    geom_sampler: str = "euler"
    geom_scheduler: str = "auto"
    geom_upsample_res: int = 1024
    voxel_tex_steps: int = 10

    # Direct3D-v3 refinement sampling
    refine_steps: tuple[int, int, int] = (10, 10, 10)
    refine_cfg: float = 4.0
    refine_sampler: str = "lcm"
    refine_scheduler: str = "simple"

    # Mesh post-processing & UV
    remesh_res: int = 512
    remesh_band: float = 1.0
    remesh_smooth_iters: int = 1
    remesh_fill: float = 20.0
    remesh_qef: bool = True
    remesh_project_back: float = 0.0
    drop_small_components: float = 0.01
    faces: int = 30000
    decimate_mode: str = "qem"
    qem_feature_weight: float = 10.0
    crease_angle: float = 45.0
    uv_segmenter: str = "pec"
    uv_padding: int = 2
    unwrap: str = "auto"  # auto | on | off

    # Baking & UltraTex PBR
    tex_size: int = 2048
    bake_cage_dist: float = 0.05
    ao_samples: int = 32
    ao_max_dist: float = 0.5
    ao_strength: float = 1.0
    bake_ao: bool = True
    ultratex_orbit_count: int = 4
    ultratex_poles: str = "top and bottom"
    ultratex_steps: tuple[int, int] = (4, 6)
    ultratex_distill_strength: float = 0.5
    ultratex_distill_mr: bool = False
    ultratex_sla_keep: float = 40.0
    ultratex_blend_exp: float = 2.5
    ultratex_fill_unseen: bool = True
    ultratex_albedo_lora: float = 1.0
    ultratex_mr_lora: float = 1.0
    material_preset: str = "default"

    # Metadata & arbitrary node overrides
    tier: str | None = None
    pipeline: str | None = None
    overrides: list[str] = field(default_factory=list)

    def effective_pad_factor(self) -> float:
        if self.pad_factor is not None:
            return float(self.pad_factor)
        return 1.1 if self.geom in ("pixal3d", "pixal3d_multiview") else 1.05

    def to_effective_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["pad_factor"] = self.effective_pad_factor()
        d["geom_steps"] = list(self.geom_steps)
        d["geom_rescale_cfg"] = list(self.geom_rescale_cfg)
        d["refine_steps"] = list(self.refine_steps)
        d["ultratex_steps"] = list(self.ultratex_steps)
        return d


@dataclass
class ComposedWorkflow:
    workflow: dict[str, Any]
    output_roles: dict[str, str]
    node_roles: dict[str, str]
    effective_params: dict[str, Any]
    required_packs: list[str]
    hygiene_report: dict[str, Any] = field(default_factory=dict)
    input_warnings: list[str] = field(default_factory=list)


def spec_from_dict(raw: dict[str, Any]) -> JobSpec:
    """Resolve tier/pipeline/multiview/preset shorthands plus explicit parameter overrides into a JobSpec."""
    data: dict[str, Any] = {}
    params_json = raw.get("params_json")
    if params_json:
        if isinstance(params_json, dict):
            data.update(params_json)
        elif isinstance(params_json, str):
            p = Path(params_json)
            if p.exists() and p.is_file():
                data.update(json.loads(p.read_text(encoding="utf-8")))
            else:
                data.update(json.loads(params_json))

    # Overlay explicit non-None fields from raw on top of params_json
    for k, v in raw.items():
        if k == "params_json":
            continue
        if v is not None:
            data[k] = v

    tier = data.get("tier")
    pipeline = data.get("pipeline") or data.get("workflow")
    multiview_flag = bool(data.get("multiview", False))

    # Base defaults come from --tier (or standard default)
    resolved: dict[str, Any] = {}
    if tier:
        if tier not in TIER_CONFIGS:
            raise ValueError(f"Unknown tier '{tier}'. Valid: {list(TIER_CONFIGS.keys())}")
        resolved.update({k: v for k, v in TIER_CONFIGS[tier].items() if k != "description"})
    elif pipeline:
        if pipeline not in PIPELINE_CONFIGS:
            raise ValueError(f"Unknown pipeline '{pipeline}'. Valid: {list(PIPELINE_CONFIGS.keys())}")
        resolved.update(PIPELINE_CONFIGS[pipeline])
    else:
        resolved.update({k: v for k, v in TIER_CONFIGS["standard"].items() if k != "description"})

    # If both --tier and --pipeline were passed, --pipeline refines stage choices
    if tier and pipeline:
        if pipeline not in PIPELINE_CONFIGS:
            raise ValueError(f"Unknown pipeline '{pipeline}'. Valid: {list(PIPELINE_CONFIGS.keys())}")
        resolved.update(PIPELINE_CONFIGS[pipeline])

    # CRITICAL FIX: --multiview routes base geometry through Pixal3D MultiView WITHOUT dropping UltraTex/Refine!
    if multiview_flag:
        resolved["geom"] = "pixal3d_multiview"

    # Explicit stage overrides always win
    for stage_key in ("geom", "refine", "tex", "preset", "remesh_res", "faces", "tex_size"):
        if stage_key in data and data[stage_key] is not None:
            resolved[stage_key] = data[stage_key]

    # For direct external mesh texturing/pass-through (`--geom mesh` without geometry refinement),
    # default to preserving the input mesh's existing topology & UVs unless explicitly overridden.
    if resolved.get("geom") == "mesh" and resolved.get("refine", "none") == "none":
        if data.get("remesh_res") is None:
            resolved["remesh_res"] = 0
        if data.get("faces") is None:
            resolved["faces"] = 0

    preset = str(resolved.get("preset", "balanced"))
    if preset not in PRESET_DEFAULTS:
        raise ValueError(f"Unknown preset '{preset}'. Valid: {list(VALID_PRESETS)}")

    # Apply preset values across ALL geometry/refine/texture stages before checking explicit overrides
    preset_cfg = PRESET_DEFAULTS[preset]
    for pk, pv in preset_cfg.items():
        if pk == "remesh_res":
            # Upgrade active remesh resolution on preset=hq (768) without overriding remesh_res=0 tiers (draft/skin)
            if data.get("remesh_res") is None and resolved.get("remesh_res", 512) > 0:
                resolved["remesh_res"] = pv
        else:
            resolved.setdefault(pk, pv)

    # Apply material_preset defaults (skin_matte / hard_surface) beneath any explicit user overrides
    material_preset = str(data.get("material_preset") or resolved.get("material_preset") or "default").strip().lower()
    if material_preset not in MATERIAL_PRESET_DEFAULTS:
        raise ValueError(f"Unknown material_preset '{material_preset}'. Valid: {VALID_MATERIAL_PRESETS}")
    for mk, mv in MATERIAL_PRESET_DEFAULTS[material_preset].items():
        resolved[mk] = mv

    # Default qa_normal_panel to True on non-draft jobs, False on draft screening jobs
    is_draft = (resolved.get("geom") == "trellis2_draft") or (tier == "draft")
    resolved.setdefault("qa_normal_panel", not is_draft)

    # Copy all remaining explicit fields from data
    extra_views = data.get("extra_views") or {}
    if isinstance(extra_views, str):
        extra_views = json.loads(extra_views) if extra_views.strip() else {}
    extra_views_alpha = data.get("extra_views_alpha") or {}
    overrides = list(data.get("overrides") or data.get("override") or [])

    def pick(name: str, default: Any) -> Any:
        if name in data and data[name] is not None:
            return data[name]
        if name in resolved and resolved[name] is not None:
            return resolved[name]
        return default

    spec = JobSpec(
        geom=str(pick("geom", "trellis2")),
        refine=str(pick("refine", "none")),
        tex=str(pick("tex", "ultratex")),
        preset=preset,
        image=data.get("image"),
        normal=data.get("normal"),
        mesh=data.get("mesh"),
        extra_views=dict(extra_views),
        alpha_bypass=_parse_bool(pick("alpha_bypass", False)),
        extra_views_alpha={k: _parse_bool(v) for k, v in extra_views_alpha.items()},
        normal_map=data.get("normal_map"),
        ao_map=data.get("ao_map"),
        prefix=str(pick("prefix", "asset")),
        seed=int(pick("seed", 42)),
        keep_highpoly=_parse_bool(pick("keep_highpoly", False)),
        export_maps=_parse_bool(pick("export_maps", False)),
        preview_preset=str(pick("preview_preset", "object_6view")),
        qa_normal_panel=_parse_bool(pick("qa_normal_panel", True)),
        bg_res=int(pick("bg_res", 1024)),
        crop_size=int(pick("crop_size", 1024)),
        pad_factor=float(data["pad_factor"]) if data.get("pad_factor") is not None else None,
        grow_mask=int(pick("grow_mask", 0)),
        mv_fov=float(pick("mv_fov", 12.0)),
        view_convention=str(pick("view_convention", "auto")).strip().lower(),
        alpha_hygiene=normalize_alpha_hygiene(pick("alpha_hygiene", "auto")),
        alpha_threshold=int(pick("alpha_threshold", 24)),
        alpha_min_component_ratio=float(pick("alpha_min_component_ratio", 0.015)),
        geom_steps=_parse_int_tuple(pick("geom_steps", preset_cfg["geom_steps"]), 3, "geom_steps"),  # type: ignore[arg-type]
        geom_cfg=float(pick("geom_cfg", 7.5)),
        geom_shift=float(pick("geom_shift", 5.0)),
        geom_rescale_cfg=_parse_float_tuple(pick("geom_rescale_cfg", (0.7, 0.5)), 2, "geom_rescale_cfg"),  # type: ignore[arg-type]
        geom_sampler=str(pick("geom_sampler", "euler")),
        geom_scheduler=str(pick("geom_scheduler", "auto")),
        geom_upsample_res=int(pick("geom_upsample_res", 1024)),
        voxel_tex_steps=int(pick("voxel_tex_steps", 10)),
        refine_steps=_parse_int_tuple(pick("refine_steps", preset_cfg["refine_steps"]), 3, "refine_steps"),  # type: ignore[arg-type]
        refine_cfg=float(pick("refine_cfg", 4.0)),
        refine_sampler=str(pick("refine_sampler", "lcm")),
        refine_scheduler=str(pick("refine_scheduler", "simple")),
        remesh_res=int(pick("remesh_res", 512)),
        remesh_band=float(pick("remesh_band", 1.0)),
        remesh_smooth_iters=int(pick("remesh_smooth_iters", 1)),
        remesh_fill=float(pick("remesh_fill", 20.0)),
        remesh_qef=_parse_bool(pick("remesh_qef", True)),
        remesh_project_back=float(pick("remesh_project_back", 0.0)),
        drop_small_components=float(pick("drop_small_components", 0.01)),
        faces=int(pick("faces", 30000)),
        decimate_mode=str(pick("decimate_mode", "qem")).strip().lower(),
        qem_feature_weight=float(pick("qem_feature_weight", 10.0)),
        crease_angle=float(pick("crease_angle", 45.0)),
        uv_segmenter=str(pick("uv_segmenter", "pec")),
        uv_padding=int(pick("uv_padding", 2)),
        unwrap=str(pick("unwrap", "auto")),
        tex_size=int(pick("tex_size", 2048)),
        bake_cage_dist=float(pick("bake_cage_dist", 0.05)),
        ao_samples=int(pick("ao_samples", 32)),
        ao_max_dist=float(pick("ao_max_dist", 0.5)),
        ao_strength=float(pick("ao_strength", 1.0)),
        bake_ao=_parse_bool(pick("bake_ao", True)),
        ultratex_orbit_count=int(pick("ultratex_orbit_count", preset_cfg["ultratex_orbit_count"])),
        ultratex_poles=str(pick("ultratex_poles", preset_cfg["ultratex_poles"])),
        ultratex_steps=_parse_int_tuple(pick("ultratex_steps", preset_cfg["ultratex_steps"]), 2, "ultratex_steps"),  # type: ignore[arg-type]
        ultratex_distill_strength=float(pick("ultratex_distill_strength", 0.5)),
        ultratex_distill_mr=_parse_bool(pick("ultratex_distill_mr", preset_cfg["ultratex_distill_mr"])),
        ultratex_sla_keep=float(pick("ultratex_sla_keep", preset_cfg["ultratex_sla_keep"])),
        ultratex_blend_exp=float(pick("ultratex_blend_exp", preset_cfg["ultratex_blend_exp"])),
        ultratex_fill_unseen=_parse_bool(pick("ultratex_fill_unseen", True)),
        ultratex_albedo_lora=float(pick("ultratex_albedo_lora", 1.0)),
        ultratex_mr_lora=float(pick("ultratex_mr_lora", 1.0)),
        material_preset=material_preset,
        tier=tier,
        pipeline=pipeline,
        overrides=overrides,
    )
    validate_spec(spec)
    return spec


def validate_spec(spec: JobSpec) -> None:
    if spec.geom not in VALID_GEOMS:
        raise ValueError(f"Invalid geom '{spec.geom}'. Valid: {VALID_GEOMS}")
    if spec.refine not in VALID_REFINES:
        raise ValueError(f"Invalid refine '{spec.refine}'. Valid: {VALID_REFINES}")
    if spec.tex not in VALID_TEX:
        raise ValueError(f"Invalid tex '{spec.tex}'. Valid: {VALID_TEX}")
    if spec.preset not in VALID_PRESETS:
        raise ValueError(f"Invalid preset '{spec.preset}'. Valid: {VALID_PRESETS}")
    if spec.preview_preset not in VALID_PREVIEW_PRESETS:
        raise ValueError(f"Invalid preview_preset '{spec.preview_preset}'. Valid: {VALID_PREVIEW_PRESETS}")
    if spec.tex_size not in (1024, 2048, 4096):
        raise ValueError(f"Invalid tex_size {spec.tex_size}. Valid: 1024, 2048, 4096")
    if spec.geom_upsample_res not in (512, 1024):
        raise ValueError(f"Invalid geom_upsample_res {spec.geom_upsample_res}. Valid: 512, 1024")
    if spec.ultratex_poles not in VALID_POLES:
        raise ValueError(f"Invalid ultratex_poles '{spec.ultratex_poles}'. Valid: {VALID_POLES}")
    if spec.remesh_res < 0:
        raise ValueError(f"remesh_res must be >= 0 (0 skips remesh), got {spec.remesh_res}")
    if spec.faces < 0:
        raise ValueError(f"faces must be >= 0 (0 skips decimate), got {spec.faces}")
    if spec.decimate_mode not in VALID_DECIMATE_MODES:
        raise ValueError(f"Invalid decimate_mode '{spec.decimate_mode}'. Valid: {VALID_DECIMATE_MODES}")
    if spec.view_convention not in VALID_VIEW_CONVENTIONS:
        raise ValueError(f"Invalid view_convention '{spec.view_convention}'. Valid: {VALID_VIEW_CONVENTIONS}")
    if spec.material_preset not in VALID_MATERIAL_PRESETS:
        raise ValueError(f"Invalid material_preset '{spec.material_preset}'. Valid: {VALID_MATERIAL_PRESETS}")
    if spec.alpha_hygiene not in VALID_ALPHA_HYGIENE:
        raise ValueError(f"Invalid alpha_hygiene '{spec.alpha_hygiene}'. Valid: {VALID_ALPHA_HYGIENE}")
    if not (1 <= spec.alpha_threshold <= 249):
        raise ValueError(f"alpha_threshold must be in [1, 249], got {spec.alpha_threshold}")
    if not (0.0 <= spec.alpha_min_component_ratio <= 1.0):
        raise ValueError(
            f"alpha_min_component_ratio must be in [0.0, 1.0], got {spec.alpha_min_component_ratio}"
        )
    if (
        spec.remesh_res == 0
        and spec.faces > 0
        and (spec.geom in ("trellis2", "pixal3d", "pixal3d_multiview") or spec.refine != "none")
    ):
        raise ValueError(
            "Invalid mesh post-process combination: --remesh-res 0 with --faces > 0 on raw TRELLIS.2/Pixal3D/Direct3D-v3 "
            "geometry shatters non-manifold triangles during QEM DecimateMesh. Use --remesh-res >= 512 (with --remesh-smooth-iters 1) "
            "or set --faces 0 to export the raw highpoly mesh untouched."
        )
    if spec.tex == "ultratex":
        if spec.ultratex_orbit_count != 4:
            raise ValueError(
                f"Invalid ultratex_orbit_count {spec.ultratex_orbit_count}: ComfyUI UltraTexConditioning strictly "
                "requires 4 side views (poles='none') or 6 canonical views (orbit_count=4, poles='top and bottom')."
            )
        if spec.ultratex_poles not in ("top and bottom", "none"):
            raise ValueError(
                f"Invalid ultratex_poles '{spec.ultratex_poles}' for UltraTex: ComfyUI UltraTexConditioning strictly "
                "requires 'top and bottom' (6 views) or 'none' (4 side views)."
            )
    if spec.tex == "voxel" and spec.geom == "mesh":
        raise ValueError("tex='voxel' requires TRELLIS.2 or Pixal3D geometry; use tex='ultratex' for geom='mesh'.")
    if spec.geom == "mesh" and not spec.mesh:
        raise ValueError("geom='mesh' requires --mesh <filename>.")
    if spec.geom != "mesh" and not (spec.image or spec.extra_views.get("front")):
        raise ValueError(f"geom='{spec.geom}' requires --image <filename> (or extra_views['front']).")
    if spec.tex == "ultratex" and not (spec.image or spec.extra_views.get("front")):
        raise ValueError("tex='ultratex' requires --image <filename> (or extra_views['front']).")
    if spec.refine != "none" and not (spec.normal or spec.image or spec.extra_views.get("front")):
        raise ValueError(f"refine='{spec.refine}' requires --image (or --normal) <filename>.")


# ---------------------------------------------------------------------------
# Graph Builder
# ---------------------------------------------------------------------------

class _GraphBuilder:
    def __init__(self) -> None:
        self._counter = 0
        self.nodes: dict[str, dict[str, Any]] = {}
        self.node_roles: dict[str, str] = {}
        self.output_roles: dict[str, str] = {}
        self._bg_loader_id: str | None = None
        self._loaded_views: dict[str, tuple[str, list[Any]]] = {}  # view_name -> (load_id, fg_mask_ref)

    def add(self, class_type: str, inputs: dict[str, Any], role: str | None = None, is_output: bool = False) -> str:
        self._counter += 1
        nid = str(self._counter)
        node: dict[str, Any] = {"class_type": class_type, "inputs": inputs}
        if role:
            node["_meta"] = {"title": role}
            self.node_roles[role] = nid
            if is_output:
                self.output_roles[role] = nid
        self.nodes[nid] = node
        return nid

    def ensure_bg_loader(self) -> str:
        if self._bg_loader_id is None:
            self._bg_loader_id = self.add(
                "LoadBackgroundRemovalModel",
                {"bg_removal_name": "birefnet_v2_dis5k_bf16.safetensors"},
                role="bg_removal_model",
            )
        return self._bg_loader_id

    def load_image_with_fg_mask(
        self,
        view_name: str,
        filename: str,
        alpha_bypass: bool,
        bg_res: int,
    ) -> tuple[str, list[Any]]:
        """Load an image and produce its foreground mask (either InvertMask(alpha) or BiRefNet RemoveBackground)."""
        if view_name in self._loaded_views:
            return self._loaded_views[view_name]
        load_id = self.add("LoadImage", {"image": filename}, role=f"load_image_{view_name}")
        if alpha_bypass:
            inv_id = self.add("InvertMask", {"mask": [load_id, 1]}, role=f"invert_alpha_{view_name}")
            mask_ref: list[Any] = [inv_id, 0]
        else:
            bg_id = self.ensure_bg_loader()
            rembg_id = self.add(
                "RemoveBackground",
                {"bg_removal_model": [bg_id, 0], "image": [load_id, 0], "resolution": bg_res},
                role=f"remove_bg_{view_name}",
            )
            mask_ref = [rembg_id, 0]
        self._loaded_views[view_name] = (load_id, mask_ref)
        return load_id, mask_ref

    def build_padded_reference(
        self,
        view_name: str,
        load_id: str,
        fg_mask_ref: list[Any],
        target_size: int = 1024,
    ) -> tuple[list[Any], list[Any]]:
        """
        Build a pixel-aligned (image, mask) pair padded to target_size x target_size.
        Fixes non-square RGBA PNG alpha mask mismatch by routing the mask through:
            MaskToImage -> ResizeAndPadImage(target_size, "black") -> ImageToMask("red")
        to stay 1:1 pixel-aligned with:
            LoadImage[0] -> ResizeAndPadImage(target_size, "white").
        """
        pad_img_id = self.add(
            "ResizeAndPadImage",
            {
                "image": [load_id, 0],
                "target_width": target_size,
                "target_height": target_size,
                "padding_color": "white",
                "interpolation": "area",
            },
            role=f"ref_pad_{view_name}",
        )
        m2i_id = self.add("MaskToImage", {"mask": fg_mask_ref}, role=f"ref_mask_to_img_{view_name}")
        pad_mask_img_id = self.add(
            "ResizeAndPadImage",
            {
                "image": [m2i_id, 0],
                "target_width": target_size,
                "target_height": target_size,
                "padding_color": "black",
                "interpolation": "area",
            },
            role=f"ref_mask_pad_{view_name}",
        )
        i2m_id = self.add(
            "ImageToMask",
            {"image": [pad_mask_img_id, 0], "channel": "red"},
            role=f"ref_mask_aligned_{view_name}",
        )
        return [pad_img_id, 0], [i2m_id, 0]


def _compute_required_packs(spec: JobSpec) -> list[str]:
    packs: list[str] = []
    if spec.geom in ("trellis2_draft", "trellis2") or spec.tex == "voxel":
        packs.append("core")
    if spec.geom == "pixal3d":
        if "core" not in packs:
            packs.append("core")  # shares TRELLIS.2 shape/texture VAEs & BiRefNet
        packs.append("pixal3d")
    if spec.geom == "pixal3d_multiview":
        if "core" not in packs:
            packs.append("core")  # shares TRELLIS.2 shape VAE & BiRefNet
        packs.append("multiview")
    if spec.refine == "1024":
        packs.append("refine")
    elif spec.refine == "1536":
        packs.extend(["refine", "refine1536"])
    if spec.tex == "ultratex":
        packs.append("ultratex")
        if not spec.alpha_bypass and "core" not in packs:
            packs.append("core")  # BiRefNet-v2 lives in core
    # Deduplicate preserving order
    return list(dict.fromkeys(packs))


def _resolve_scheduler(scheduler: str, stage: str) -> str:
    if scheduler != "auto":
        return scheduler
    return "simple" if stage == "upsample" else "normal"


def _compute_ultratex_batch_size(orbit_count: int, poles: str) -> int:
    if poles == "top and bottom":
        return orbit_count + 2
    if poles in ("top", "bottom"):
        return orbit_count + 1
    return orbit_count


def compose_workflow(spec: JobSpec) -> ComposedWorkflow:
    """Compose a complete, validated ComfyUI 0.50+ native 3D API workflow from a declarative JobSpec."""
    validate_spec(spec)
    g = _GraphBuilder()
    pad_factor = spec.effective_pad_factor()

    front_image = spec.image or spec.extra_views.get("front")
    front_padded_pair: tuple[list[Any], list[Any]] | None = None

    def get_front_padded_pair() -> tuple[list[Any], list[Any]]:
        nonlocal front_padded_pair
        if front_padded_pair is None:
            assert front_image is not None
            f_load, f_mask = g.load_image_with_fg_mask("front", front_image, spec.alpha_bypass, spec.bg_res)
            front_padded_pair = g.build_padded_reference("front", f_load, f_mask, target_size=1024)
        return front_padded_pair

    # ------------------------------------------------------------------
    # Stage 1: Base Geometry (TRELLIS.2 / Pixal3D MultiView / Existing Mesh)
    # ------------------------------------------------------------------
    raw_mesh_ref: list[Any]
    geom_positive_ref: list[Any] | None = None
    geom_negative_ref: list[Any] | None = None
    geom_shape_latent_ref: list[Any] | None = None
    geom_shape_subdivides_ref: list[Any] | None = None
    geom_attn_model_ref: list[Any] | None = None
    trellis_raw_mesh_ref: list[Any] | None = None

    if spec.geom == "mesh":
        assert spec.mesh is not None
        load3d_id = g.add(
            "Load3DAdvanced",
            {"model_file": spec.mesh, "viewport_state": "", "width": 1024, "height": 1024},
            role="load_mesh",
        )
        comp_id = g.add("Get3DComponents", {"model_3d": [load3d_id, 0]}, role="get_mesh_components")
        raw_mesh_ref = [comp_id, 0]
    else:
        assert front_image is not None
        shape_vae_id = g.add("VAELoader", {"vae_name": "trellis_2_shape_vae_bf16.safetensors"}, role="geom_shape_vae")

        if spec.geom == "pixal3d_multiview":
            clip_id = g.add("CLIPVisionLoader", {"clip_name": "dino_v3_L_naf_fp32.safetensors"}, role="geom_clip_vision")
            unet_id = g.add(
                "UNETLoader",
                {"unet_name": "pixal3d_multiview_int8_convrot.safetensors", "weight_dtype": "default"},
                role="geom_unet",
            )
            attn_id = g.add(
                "ModelAttentionBackend",
                {"model": [unet_id, 0], "attention": "comfy kitchen attention"},
                role="geom_attn",
            )
            cond_inputs: dict[str, Any] = {"clip_vision_model": [clip_id, 0], "fov": spec.mv_fov}
            # Pixal3DMultiViewConditioning uses anatomical left/right; swap if caller explicitly supplied viewer-orbit views.
            p3d_view_remap = {"left": "right", "right": "left"} if spec.view_convention == "orbit" else {}
            mv_views: dict[str, str | None] = {
                "front": front_image,
                "left": spec.extra_views.get("left"),
                "back": spec.extra_views.get("back"),
                "right": spec.extra_views.get("right"),
            }
            for vname, vfile in mv_views.items():
                if not vfile:
                    continue
                target_slot = p3d_view_remap.get(vname, vname)
                v_alpha = spec.extra_views_alpha.get(vname, spec.alpha_bypass)
                v_load, v_mask = g.load_image_with_fg_mask(vname, vfile, v_alpha, spec.bg_res)
                v_crop = g.add(
                    "ImageCropToMask",
                    {
                        "images": [v_load, 0],
                        "masks": v_mask,
                        "width": spec.crop_size,
                        "height": spec.crop_size,
                        "pad_factor": pad_factor,
                        "grow_mask": spec.grow_mask,
                        "background": "#000000",
                    },
                    role=f"crop_{target_slot}",
                )
                cond_inputs[target_slot] = [v_crop, 0]
            cond_id = g.add("Pixal3DMultiViewConditioning", cond_inputs, role="geom_cond")
        elif spec.geom == "pixal3d":
            f_load, f_mask = g.load_image_with_fg_mask("front", front_image, spec.alpha_bypass, spec.bg_res)
            f_crop = g.add(
                "ImageCropToMask",
                {
                    "images": [f_load, 0],
                    "masks": f_mask,
                    "width": spec.crop_size,
                    "height": spec.crop_size,
                    "pad_factor": pad_factor,
                    "grow_mask": spec.grow_mask,
                    "background": "#000000",
                },
                role="crop_front",
            )
            clip_id = g.add("CLIPVisionLoader", {"clip_name": "dino_v3_L_naf_fp32.safetensors"}, role="geom_clip_vision")
            unet_id = g.add(
                "UNETLoader",
                {"unet_name": "pixal3d_int8_convrot.safetensors", "weight_dtype": "default"},
                role="geom_unet",
            )
            attn_id = g.add(
                "ModelAttentionBackend",
                {"model": [unet_id, 0], "attention": "comfy kitchen attention"},
                role="geom_attn",
            )
            # Verified against ComfyUI nodes_trellis2.py (908b255d): Pixal3DConditioning input key is `camera_angle_x` (degrees).
            cond_id = g.add(
                "Pixal3DConditioning",
                {
                    "clip_vision_model": [clip_id, 0],
                    "image": [f_crop, 0],
                    "camera_angle_x": spec.mv_fov,
                },
                role="geom_cond",
            )
        else:
            f_load, f_mask = g.load_image_with_fg_mask("front", front_image, spec.alpha_bypass, spec.bg_res)
            f_crop = g.add(
                "ImageCropToMask",
                {
                    "images": [f_load, 0],
                    "masks": f_mask,
                    "width": spec.crop_size,
                    "height": spec.crop_size,
                    "pad_factor": pad_factor,
                    "grow_mask": spec.grow_mask,
                    "background": "#000000",
                },
                role="crop_front",
            )
            clip_id = g.add("CLIPVisionLoader", {"clip_name": "dino_v3_vit_l.safetensors"}, role="geom_clip_vision")
            unet_id = g.add(
                "UNETLoader",
                {"unet_name": "trellis_2_int8_convrot.safetensors", "weight_dtype": "default"},
                role="geom_unet",
            )
            attn_id = g.add(
                "ModelAttentionBackend",
                {"model": [unet_id, 0], "attention": "comfy kitchen attention"},
                role="geom_attn",
            )
            cond_id = g.add(
                "Trellis2Conditioning",
                {"clip_vision_model": [clip_id, 0], "image": [f_crop, 0]},
                role="geom_cond",
            )

        geom_attn_model_ref = [attn_id, 0]

        # Structure stage (32^3 sparse voxels)
        empty_struct_id = g.add("EmptyTrellis2LatentStructure", {"batch_size": 1}, role="geom_empty_struct")
        cfg_s1 = g.add(
            "CFGOverride",
            {"model": [attn_id, 0], "cfg": 1.0, "start_percent": 0.667, "end_percent": 1.0},
            role="geom_cfg_struct",
        )
        resc_s1 = g.add(
            "RescaleCFG",
            {"model": [cfg_s1, 0], "multiplier": spec.geom_rescale_cfg[0]},
            role="geom_rescale_struct",
        )
        sd3_s1 = g.add(
            "ModelSamplingSD3",
            {"model": [resc_s1, 0], "shift": spec.geom_shift},
            role="geom_sampling_sd3",
        )
        ks_s1 = g.add(
            "KSampler",
            {
                "model": [sd3_s1, 0],
                "positive": [cond_id, 0],
                "negative": [cond_id, 1],
                "latent_image": [empty_struct_id, 0],
                "seed": spec.seed,
                "steps": spec.geom_steps[0],
                "cfg": spec.geom_cfg,
                "sampler_name": spec.geom_sampler,
                "scheduler": _resolve_scheduler(spec.geom_scheduler, "struct"),
                "denoise": 1.0,
            },
            role="geom_sampler_struct",
        )
        dec_struct_id = g.add(
            "VaeDecodeStructureTrellis2",
            {"samples": [ks_s1, 0], "vae": [shape_vae_id, 0], "resolution": "32"},
            role="geom_decode_struct",
        )

        # Shape stage (512^3)
        shape_stage_id = g.add(
            "Trellis2ShapeStage",
            {"positive": [cond_id, 0], "negative": [cond_id, 1], "voxel": [dec_struct_id, 0]},
            role="geom_shape_stage",
        )
        cfg_s2 = g.add(
            "CFGOverride",
            {"model": [attn_id, 0], "cfg": 1.0, "start_percent": 0.769, "end_percent": 1.0},
            role="geom_cfg_shape",
        )
        resc_s2 = g.add(
            "RescaleCFG",
            {"model": [cfg_s2, 0], "multiplier": spec.geom_rescale_cfg[1]},
            role="geom_rescale_shape",
        )
        ks_s2 = g.add(
            "KSampler",
            {
                "model": [resc_s2, 0],
                "positive": [shape_stage_id, 0],
                "negative": [shape_stage_id, 1],
                "latent_image": [shape_stage_id, 2],
                "seed": spec.seed,
                "steps": spec.geom_steps[1],
                "cfg": spec.geom_cfg,
                "sampler_name": spec.geom_sampler,
                "scheduler": _resolve_scheduler(spec.geom_scheduler, "shape"),
                "denoise": 1.0,
            },
            role="geom_sampler_shape",
        )

        # Optional 1024^3 Upsample stage (skipped for trellis2_draft or geom_upsample_res=512)
        if spec.geom != "trellis2_draft" and spec.geom_upsample_res == 1024:
            up_stage_id = g.add(
                "Trellis2UpsampleStage",
                {
                    "positive": [shape_stage_id, 0],
                    "negative": [shape_stage_id, 1],
                    "shape_latent": [ks_s2, 0],
                    "vae": [shape_vae_id, 0],
                    "target_resolution": 1024,
                },
                role="geom_upsample",
            )
            ks_s3 = g.add(
                "KSampler",
                {
                    "model": [resc_s2, 0],
                    "positive": [up_stage_id, 0],
                    "negative": [up_stage_id, 1],
                    "latent_image": [up_stage_id, 2],
                    "seed": spec.seed,
                    "steps": spec.geom_steps[2],
                    "cfg": spec.geom_cfg,
                    "sampler_name": spec.geom_sampler,
                    "scheduler": _resolve_scheduler(spec.geom_scheduler, "upsample"),
                    "denoise": 1.0,
                },
                role="geom_sampler_upsample",
            )
            geom_positive_ref = [up_stage_id, 0]
            geom_negative_ref = [up_stage_id, 1]
            geom_shape_latent_ref = [ks_s3, 0]
        else:
            geom_positive_ref = [shape_stage_id, 0]
            geom_negative_ref = [shape_stage_id, 1]
            geom_shape_latent_ref = [ks_s2, 0]

        dec_shape_id = g.add(
            "VaeDecodeShapeTrellis",
            {"samples": geom_shape_latent_ref, "vae": [shape_vae_id, 0]},
            role="geom_decode_shape",
        )
        raw_mesh_ref = [dec_shape_id, 0]
        trellis_raw_mesh_ref = raw_mesh_ref
        geom_shape_subdivides_ref = [dec_shape_id, 1]

    # ------------------------------------------------------------------
    # Stage 2: Optional Direct3D-v3 1.1 Geometry Refinement (1024 / 1536)
    # ------------------------------------------------------------------
    if spec.refine in ("1024", "1536"):
        ref_seed = spec.seed + 100 if spec.geom != "mesh" else spec.seed
        d3d_clip_id = g.add(
            "CLIPVisionLoader",
            {"clip_name": "dino_v3_vit_h_bf16.safetensors"},
            role="refine_clip_vision",
        )
        u512 = g.add(
            "UNETLoader",
            {"unet_name": "direct3d_v3_1.1_512_int8_convrot.safetensors", "weight_dtype": "default"},
            role="refine_unet_512",
        )
        u1024 = g.add(
            "UNETLoader",
            {"unet_name": "direct3d_v3_1.1_1024_int8_convrot.safetensors", "weight_dtype": "default"},
            role="refine_unet_1024",
        )
        a512 = g.add(
            "ModelAttentionBackend",
            {"model": [u512, 0], "attention": "comfy kitchen attention"},
            role="refine_attn_512",
        )
        a1024 = g.add(
            "ModelAttentionBackend",
            {"model": [u1024, 0], "attention": "comfy kitchen attention"},
            role="refine_attn_1024",
        )

        if spec.normal:
            if front_image:
                norm_load = g.add("LoadImage", {"image": spec.normal}, role="load_image_refine_override")
                d3d_img_ref = [
                    g.add(
                        "ResizeAndPadImage",
                        {
                            "image": [norm_load, 0],
                            "target_width": 1024,
                            "target_height": 1024,
                            "padding_color": "white",
                            "interpolation": "area",
                        },
                        role="refine_override_pad",
                    ),
                    0,
                ]
                _, d3d_mask_ref = get_front_padded_pair()
            else:
                n_load, n_mask = g.load_image_with_fg_mask("refine_override", spec.normal, spec.alpha_bypass, spec.bg_res)
                d3d_img_ref, d3d_mask_ref = g.build_padded_reference("refine_override", n_load, n_mask, target_size=1024)
        else:
            d3d_img_ref, d3d_mask_ref = get_front_padded_pair()

        d3d_cond = g.add(
            "Direct3DV3Conditioning",
            {
                "clip_vision": [d3d_clip_id, 0],
                "resolution": "512",
                "mesh": raw_mesh_ref,
                "front_image": d3d_img_ref,
                "front_mask": d3d_mask_ref,
            },
            role="refine_cond",
        )
        d3d_cfg512 = g.add(
            "CFGOverride",
            {"model": [a512, 0], "cfg": spec.refine_cfg, "start_percent": 0.1, "end_percent": 0.9},
            role="refine_cfg_512",
        )
        d3d_ks512 = g.add(
            "KSampler",
            {
                "model": [d3d_cfg512, 0],
                "positive": [d3d_cond, 0],
                "negative": [d3d_cond, 1],
                "latent_image": [d3d_cond, 2],
                "seed": ref_seed,
                "steps": spec.refine_steps[0],
                "cfg": 1.0,
                "sampler_name": spec.refine_sampler,
                "scheduler": spec.refine_scheduler,
                "denoise": 1.0,
            },
            role="refine_sampler_512",
        )
        d3d_up1024 = g.add(
            "Direct3DV3UpsampleStage",
            {"positive": [d3d_cond, 0], "samples": [d3d_ks512, 0], "resolution": "1024"},
            role="refine_upsample_1024",
        )
        d3d_cfg1024 = g.add(
            "CFGOverride",
            {"model": [a1024, 0], "cfg": spec.refine_cfg, "start_percent": 0.1, "end_percent": 0.9},
            role="refine_cfg_1024",
        )
        d3d_ks1024 = g.add(
            "KSampler",
            {
                "model": [d3d_cfg1024, 0],
                "positive": [d3d_up1024, 0],
                "negative": [d3d_up1024, 1],
                "latent_image": [d3d_up1024, 2],
                "seed": ref_seed,
                "steps": spec.refine_steps[1],
                "cfg": 1.0,
                "sampler_name": spec.refine_sampler,
                "scheduler": spec.refine_scheduler,
                "denoise": 1.0,
            },
            role="refine_sampler_1024",
        )

        final_d3d_samples = [d3d_ks1024, 0]

        if spec.refine == "1536":
            u1536 = g.add(
                "UNETLoader",
                {"unet_name": "direct3d_v3_1.1_1536_int8_convrot.safetensors", "weight_dtype": "default"},
                role="refine_unet_1536",
            )
            a1536 = g.add(
                "ModelAttentionBackend",
                {"model": [u1536, 0], "attention": "comfy kitchen attention"},
                role="refine_attn_1536",
            )
            d3d_up1536 = g.add(
                "Direct3DV3UpsampleStage",
                {"positive": [d3d_up1024, 0], "samples": [d3d_ks1024, 0], "resolution": "1536"},
                role="refine_upsample_1536",
            )
            d3d_cfg1536 = g.add(
                "CFGOverride",
                {"model": [a1536, 0], "cfg": spec.refine_cfg, "start_percent": 0.1, "end_percent": 0.9},
                role="refine_cfg_1536",
            )
            d3d_ks1536 = g.add(
                "KSampler",
                {
                    "model": [d3d_cfg1536, 0],
                    "positive": [d3d_up1536, 0],
                    "negative": [d3d_up1536, 1],
                    "latent_image": [d3d_up1536, 2],
                    "seed": ref_seed,
                    "steps": spec.refine_steps[2],
                    "cfg": 1.0,
                    "sampler_name": spec.refine_sampler,
                    "scheduler": spec.refine_scheduler,
                    "denoise": 1.0,
                },
                role="refine_sampler_1536",
            )
            final_d3d_samples = [d3d_ks1536, 0]

        d3d_dec = g.add("Direct3DV3Decode", {"samples": final_d3d_samples}, role="refine_decode")
        raw_mesh_ref = [d3d_dec, 0]

    # ------------------------------------------------------------------
    # Stage 3: Mesh Post-Processing (Remesh / Highpoly Export / Decimate / Normals / UV)
    # ------------------------------------------------------------------
    topology_modified = (spec.geom != "mesh") or (spec.refine != "none")

    if spec.remesh_res > 0:
        remesh_id = g.add(
            "RemeshMesh",
            {
                "mesh": raw_mesh_ref,
                "resolution": spec.remesh_res,
                "sign_mode": "solid",
                "sign_mode.fill": spec.remesh_fill,
                "sign_mode.qef": spec.remesh_qef,
                "band": spec.remesh_band,
                "project_back": spec.remesh_project_back,
                "fix_poles": False,
                "smooth_iters": spec.remesh_smooth_iters,
                "drop_small_components": spec.drop_small_components,
                "precluster_max_verts": 20000000,
            },
            role="remesh",
        )
        highpoly_mesh_ref: list[Any] = [remesh_id, 0]
        topology_modified = True
    else:
        highpoly_mesh_ref = raw_mesh_ref

    if spec.keep_highpoly:
        g.add(
            "SaveGLB",
            {"mesh": highpoly_mesh_ref, "filename_prefix": f"3d/{spec.prefix}_highpoly"},
            role="save_glb_highpoly",
            is_output=True,
        )

    if spec.faces > 0:
        dec_inputs: dict[str, Any] = {
            "mesh": highpoly_mesh_ref,
            "target_face_count": spec.faces,
            "placement_mode": spec.decimate_mode,
        }
        if spec.decimate_mode == "qem":
            dec_inputs.update({
                "placement_mode.line_quadric_weight": 0.5,
                "placement_mode.feature_edge_quadric_weight": spec.qem_feature_weight,
                "placement_mode.feature_edge_min_dihedral_deg": 35.0,
                "placement_mode.clamp_v_to_edge": True,
            })
        dec_id = g.add("DecimateMesh", dec_inputs, role="decimate")
        working_mesh_ref: list[Any] = [dec_id, 0]
        topology_modified = True
    else:
        working_mesh_ref = highpoly_mesh_ref

    if topology_modified:
        smooth_id = g.add(
            "MeshSmoothNormals",
            {"mesh": working_mesh_ref, "crease_angle": spec.crease_angle},
            role="smooth_normals",
        )
        working_mesh_ref = [smooth_id, 0]

    # Decide whether to run UnwrapMesh
    if spec.unwrap == "on":
        do_unwrap = True
    elif spec.unwrap == "off":
        do_unwrap = False
    else:  # auto
        if not topology_modified:
            # Preserve existing UVs on imported pre-rigged/UV meshes
            do_unwrap = False
        elif spec.tex in ("voxel", "ultratex"):
            do_unwrap = True
        else:
            # White-mesh UV unwrap when decimated and not draft
            do_unwrap = (spec.geom != "trellis2_draft") and (spec.faces > 0)

    if do_unwrap:
        unwrap_id = g.add(
            "UnwrapMesh",
            {
                "mesh": working_mesh_ref,
                "segmenter": spec.uv_segmenter,
                "resolution": spec.tex_size,
                "padding": spec.uv_padding,
                "weld_distance": 0.0002,
            },
            role="unwrap_mesh",
        )
        uv_mesh_ref: list[Any] = [unwrap_id, 0]
    else:
        uv_mesh_ref = working_mesh_ref

    # ------------------------------------------------------------------
    # Stage 4: PBR Texturing & Normal/AO Baking
    # ------------------------------------------------------------------
    map_refs: dict[str, list[Any]] = {}
    final_mesh_ref = uv_mesh_ref

    if spec.tex in ("voxel", "ultratex"):
        # Normal map: explicit external PNG override OR bake from highpoly -> lowpoly when topology was generated/modified
        normal_ref: list[Any] | None = None
        if spec.normal_map:
            nm_load = g.add("LoadImage", {"image": spec.normal_map}, role="load_normal_map")
            normal_ref = [nm_load, 0]
        elif topology_modified:
            bake_nm_id = g.add(
                "BakeNormalMapFromMesh",
                {
                    "low_poly": uv_mesh_ref,
                    "high_poly": highpoly_mesh_ref,
                    "resolution": spec.tex_size,
                    "cage_distance": spec.bake_cage_dist,
                    "ignore_backfaces": True,
                },
                role="bake_normal",
            )
            normal_ref = [bake_nm_id, 0]
        if normal_ref is not None:
            map_refs["normal"] = normal_ref

        # AO map: explicit external PNG override OR BakeAmbientOcclusion at tex_size
        ao_ref: list[Any] | None = None
        if spec.ao_map:
            ao_load = g.add("LoadImage", {"image": spec.ao_map}, role="load_ao_map")
            ao_ref = [ao_load, 0]
        elif spec.bake_ao:
            bake_ao_id = g.add(
                "BakeAmbientOcclusion",
                {
                    "low_poly": uv_mesh_ref,
                    "high_poly": highpoly_mesh_ref,
                    "resolution": spec.tex_size,
                    "samples": spec.ao_samples,
                    "max_distance": spec.ao_max_dist,
                    "strength": spec.ao_strength,
                    "bias": 0.01,
                },
                role="bake_ao",
            )
            ao_ref = [bake_ao_id, 0]
        if ao_ref is not None:
            map_refs["ao"] = ao_ref

        if spec.tex == "voxel":
            assert geom_positive_ref is not None and geom_negative_ref is not None
            assert geom_shape_latent_ref is not None and geom_shape_subdivides_ref is not None
            assert geom_attn_model_ref is not None and trellis_raw_mesh_ref is not None

            tex_vae_id = g.add("VAELoader", {"vae_name": "trellis_2_texture_vae_bf16.safetensors"}, role="geom_tex_vae")
            tex_stage_id = g.add(
                "Trellis2TextureStage",
                {
                    "positive": geom_positive_ref,
                    "negative": geom_negative_ref,
                    "shape_latent": geom_shape_latent_ref,
                },
                role="geom_tex_stage",
            )
            ks_tex = g.add(
                "KSampler",
                {
                    "model": geom_attn_model_ref,
                    "positive": [tex_stage_id, 0],
                    "negative": [tex_stage_id, 1],
                    "latent_image": [tex_stage_id, 2],
                    "seed": spec.seed + 1,
                    "steps": spec.voxel_tex_steps,
                    "cfg": 1.0,
                    "sampler_name": spec.geom_sampler,
                    "scheduler": "normal",
                    "denoise": 1.0,
                },
                role="geom_sampler_voxel_tex",
            )
            dec_tex_id = g.add(
                "VaeDecodeTextureTrellis",
                {
                    "samples": [ks_tex, 0],
                    "vae": [tex_vae_id, 0],
                    "shape_subdivides": geom_shape_subdivides_ref,
                },
                role="geom_decode_voxel_tex",
            )
            bake_vox_id = g.add(
                "BakeTextureFromVoxel",
                {
                    "mesh": uv_mesh_ref,
                    "voxel_colors": [dec_tex_id, 0],
                    "reference_mesh": trellis_raw_mesh_ref,
                    "texture_size": spec.tex_size,
                },
                role="bake_voxel_pbr",
            )
            map_refs["albedo"] = [bake_vox_id, 0]
            map_refs["metallic"] = [bake_vox_id, 1]
            map_refs["roughness"] = [bake_vox_id, 2]

        elif spec.tex == "ultratex":
            utex_unet = g.add(
                "UNETLoader",
                {"unet_name": "flux-2-klein-base-9b_int8_convrot.safetensors", "weight_dtype": "default"},
                role="ultratex_unet",
            )
            utex_bsa = g.add(
                "BlockSparseAttention",
                {
                    "model": [utex_unet, 0],
                    "selection": "sla",
                    "selection.keep_percent": spec.ultratex_sla_keep,
                    "start_percent": 0.0,
                    "end_percent": 1.0,
                    "dense_blocks": "",
                    "min_tokens": 12288,
                    "extra_tokens": 256,
                    "sink_conditioning": "exact_kv_and_rows",
                    "verbose": False,
                },
                role="ultratex_bsa",
            )
            if spec.ultratex_distill_strength > 0.0:
                utex_distill = g.add(
                    "LoraLoaderModelOnly",
                    {
                        "model": [utex_bsa, 0],
                        "lora_name": "flux-2-klein-9b_distill_lora_avg_rank_345_bf16.safetensors",
                        "strength_model": spec.ultratex_distill_strength,
                    },
                    role="ultratex_lora_distill",
                )
                albedo_model_base: list[Any] = [utex_distill, 0]
                mr_model_base: list[Any] = [utex_distill, 0] if spec.ultratex_distill_mr else [utex_bsa, 0]
            else:
                albedo_model_base = [utex_bsa, 0]
                mr_model_base = [utex_bsa, 0]

            albedo_lora = g.add(
                "LoraLoaderModelOnly",
                {
                    "model": albedo_model_base,
                    "lora_name": "ultratex_flux2_klein_9b_albedo_lora_bf16.safetensors",
                    "strength_model": spec.ultratex_albedo_lora,
                },
                role="ultratex_lora_albedo",
            )
            mr_lora = g.add(
                "LoraLoaderModelOnly",
                {
                    "model": mr_model_base,
                    "lora_name": "ultratex_flux2_klein_9b_metallic_roughness_lora_bf16.safetensors",
                    "strength_model": spec.ultratex_mr_lora,
                },
                role="ultratex_lora_mr",
            )
            empty_cond = g.add(
                "ConditioningLoader",
                {"conditioning_name": "flux-2-klein-9b_empty_prompt.safetensors"},
                role="ultratex_empty_cond",
            )
            utex_vae = g.add(
                "VAELoader",
                {"vae_name": "ultratex_flux2_vae_fp32.safetensors"},
                role="ultratex_vae",
            )
            utex_orbit = g.add(
                "CreateCameraOrbit",
                {
                    "camera_info": uv_mesh_ref,
                    "count": spec.ultratex_orbit_count,
                    "yaw": 360.0,
                    "pitch": 0.0,
                    "poles": spec.ultratex_poles,
                },
                role="ultratex_orbit",
            )
            utex_normals = g.add(
                "RenderMesh",
                {
                    "mesh": uv_mesh_ref,
                    "mode": "world normal",
                    "width": 1024,
                    "height": 1024,
                    "background": "#ffffff",
                    "camera_info": [utex_orbit, 0],
                },
                role="ultratex_render_normals",
            )

            ref_img_ref, ref_mask_ref = get_front_padded_pair()
            valid_extra = {
                k: v for k, v in spec.extra_views.items() if k in VALID_EXTRA_VIEWS and v
            }
            utex_cond_inputs: dict[str, Any] = {
                "conditioning": [empty_cond, 0],
                "vae": [utex_vae, 0],
                "normals": [utex_normals, 0],
                "masks": [utex_normals, 1],
                "reference": ref_img_ref,
                "reference_mask": ref_mask_ref,
                "extra_views": "on" if valid_extra else "off",
            }
            # Pixal3D uses anatomical object-side names (left=+90deg, right=270deg), whereas
            # UltraTex CreateCameraOrbit uses viewer-orbit names (right=+90deg, left=270deg).
            if spec.view_convention == "anatomical":
                utex_view_remap = {"left": "right", "right": "left"}
            elif spec.view_convention == "orbit":
                utex_view_remap = {}
            else:  # auto: preserve backward-compatible swap only for pixal3d_multiview
                utex_view_remap = (
                    {"left": "right", "right": "left"}
                    if spec.geom == "pixal3d_multiview"
                    else {}
                )
            for view_name, fname in valid_extra.items():
                utex_slot = utex_view_remap.get(view_name, view_name)
                v_alpha = spec.extra_views_alpha.get(view_name, spec.alpha_bypass)
                v_load, v_mask = g.load_image_with_fg_mask(view_name, fname, v_alpha, spec.bg_res)
                # Background-removed & centered 1024x1024 white-padded view for UltraTex extra_views
                v_clean = g.add(
                    "ImageCropToMask",
                    {
                        "images": [v_load, 0],
                        "masks": v_mask,
                        "width": 1024,
                        "height": 1024,
                        "pad_factor": pad_factor,
                        "grow_mask": spec.grow_mask,
                        "background": "#ffffff",
                    },
                    role=f"ultratex_extra_{utex_slot}",
                )
                utex_cond_inputs[f"extra_views.{utex_slot}"] = [v_clean, 0]

            utex_cond = g.add("UltraTexConditioning", utex_cond_inputs, role="ultratex_cond")
            utex_batch = _compute_ultratex_batch_size(spec.ultratex_orbit_count, spec.ultratex_poles)
            utex_latent = g.add(
                "EmptyFlux2LatentImage",
                {"width": 1024, "height": 1024, "batch_size": utex_batch},
                role="ultratex_latent",
            )

            # Albedo branch
            ks_alb = g.add(
                "KSampler",
                {
                    "model": [albedo_lora, 0],
                    "positive": [utex_cond, 0],
                    "negative": [utex_cond, 0],
                    "latent_image": [utex_latent, 0],
                    "seed": spec.seed + 1,
                    "steps": spec.ultratex_steps[0],
                    "cfg": 1.0,
                    "sampler_name": "euler",
                    "scheduler": "simple",
                    "denoise": 1.0,
                },
                role="ultratex_sampler_albedo",
            )
            dec_alb = g.add("VAEDecode", {"samples": [ks_alb, 0], "vae": [utex_vae, 0]}, role="ultratex_decode_albedo")
            bake_alb = g.add(
                "BakeTextureFromViews",
                {
                    "mesh": uv_mesh_ref,
                    "images": [dec_alb, 0],
                    "camera_info": [utex_orbit, 0],
                    "resolution": spec.tex_size,
                    "blend_exponent": spec.ultratex_blend_exp,
                    "fill_unseen": spec.ultratex_fill_unseen,
                },
                role="ultratex_bake_albedo",
            )

            # Metallic / Roughness branch
            ks_mr = g.add(
                "KSampler",
                {
                    "model": [mr_lora, 0],
                    "positive": [utex_cond, 0],
                    "negative": [utex_cond, 0],
                    "latent_image": [utex_latent, 0],
                    "seed": spec.seed + 4,
                    "steps": spec.ultratex_steps[1],
                    "cfg": 1.0,
                    "sampler_name": "euler",
                    "scheduler": "simple",
                    "denoise": 1.0,
                },
                role="ultratex_sampler_mr",
            )
            dec_mr = g.add("VAEDecode", {"samples": [ks_mr, 0], "vae": [utex_vae, 0]}, role="ultratex_decode_mr")
            bake_mr = g.add(
                "BakeTextureFromViews",
                {
                    "mesh": uv_mesh_ref,
                    "images": [dec_mr, 0],
                    "camera_info": [utex_orbit, 0],
                    "resolution": spec.tex_size,
                    "blend_exponent": spec.ultratex_blend_exp,
                    "fill_unseen": spec.ultratex_fill_unseen,
                },
                role="ultratex_bake_mr",
            )
            split_mr = g.add("SplitImageChannels", {"image": [bake_mr, 0]}, role="ultratex_split_mr")
            map_refs["albedo"] = [bake_alb, 0]
            map_refs["roughness"] = [split_mr, 1]
            map_refs["metallic"] = [split_mr, 2]

        apply_inputs: dict[str, Any] = {
            "mesh": uv_mesh_ref,
            "base_color": map_refs["albedo"],
            "roughness": map_refs["roughness"],
            "metallic": map_refs["metallic"],
        }
        if "normal" in map_refs:
            apply_inputs["normal_map"] = map_refs["normal"]
        if "ao" in map_refs:
            apply_inputs["occlusion"] = map_refs["ao"]

        apply_id = g.add("ApplyTextureToMesh", apply_inputs, role="apply_texture")
        final_mesh_ref = [apply_id, 0]

    # Optional independent PNG map exports
    if spec.export_maps:
        for map_key, role_name in (
            ("albedo", "save_map_albedo"),
            ("normal", "save_map_normal"),
            ("roughness", "save_map_roughness"),
            ("metallic", "save_map_metallic"),
            ("ao", "save_map_ao"),
        ):
            if map_key in map_refs:
                g.add(
                    "SaveImage",
                    {"images": map_refs[map_key], "filename_prefix": f"3d/{spec.prefix}_map_{map_key}"},
                    role=role_name,
                    is_output=True,
                )

    # ------------------------------------------------------------------
    # Stage 5: Final GLB & Preview Renders
    # ------------------------------------------------------------------
    g.add(
        "SaveGLB",
        {"mesh": final_mesh_ref, "filename_prefix": f"3d/{spec.prefix}"},
        role="save_glb_final",
        is_output=True,
    )

    preview_mode = "auto" if spec.tex != "none" else "solid"
    preview_res = 1024 if spec.preview_preset == "character_sheet" else 512

    side_orbit = g.add(
        "CreateCameraOrbit",
        {"camera_info": final_mesh_ref, "count": 4, "yaw": 360.0, "pitch": 0.0, "poles": "none"},
        role="preview_orbit_side",
    )
    side_render = g.add(
        "RenderMesh",
        {
            "mesh": final_mesh_ref,
            "mode": preview_mode,
            "width": preview_res,
            "height": preview_res,
            "background": "#484852",
            "camera_info": [side_orbit, 0],
        },
        role="preview_render_side",
    )
    g.add(
        "SaveImage",
        {"images": [side_render, 0], "filename_prefix": f"3d/{spec.prefix}_side"},
        role="save_preview_side",
        is_output=True,
    )

    iso_orbit = g.add(
        "CreateCameraOrbit",
        {
            "camera_info": final_mesh_ref,
            "count": 2,
            "yaw": 180.0,
            "pitch": 0.0,
            "poles": "none",
            "start_yaw": 35.0,
            "start_pitch": 40.0,
        },
        role="preview_orbit_iso",
    )
    iso_render = g.add(
        "RenderMesh",
        {
            "mesh": final_mesh_ref,
            "mode": preview_mode,
            "width": preview_res,
            "height": preview_res,
            "background": "#484852",
            "camera_info": [iso_orbit, 0],
        },
        role="preview_render_iso",
    )
    g.add(
        "SaveImage",
        {"images": [iso_render, 0], "filename_prefix": f"3d/{spec.prefix}_iso"},
        role="save_preview_iso",
        is_output=True,
    )

    if spec.preview_preset == "character_sheet":
        closeup_orbit = g.add(
            "CreateCameraOrbit",
            {
                "camera_info": final_mesh_ref,
                "count": 2,
                "yaw": 70.0,
                "pitch": 0.0,
                "poles": "none",
                "start_yaw": -35.0,
                "start_pitch": 5.0,
            },
            role="preview_orbit_closeup",
        )
        closeup_render = g.add(
            "RenderMesh",
            {
                "mesh": final_mesh_ref,
                "mode": preview_mode,
                "width": 1024,
                "height": 1024,
                "background": "#484852",
                "camera_info": [closeup_orbit, 0],
            },
            role="preview_render_closeup",
        )
        g.add(
            "SaveImage",
            {"images": [closeup_render, 0], "filename_prefix": f"3d/{spec.prefix}_closeup"},
            role="save_preview_closeup",
            is_output=True,
        )

    if spec.qa_normal_panel:
        # Non-full sweep (yaw=35.0, count=2) renders Front (0deg) and 3/4 oblique (35deg) world-normal views.
        normal_orbit = g.add(
            "CreateCameraOrbit",
            {
                "camera_info": final_mesh_ref,
                "count": 2,
                "yaw": 35.0,
                "pitch": 0.0,
                "poles": "none",
                "start_yaw": 0.0,
                "start_pitch": 0.0,
            },
            role="preview_orbit_normal",
        )
        normal_render = g.add(
            "RenderMesh",
            {
                "mesh": final_mesh_ref,
                "mode": "world normal",
                "width": preview_res,
                "height": preview_res,
                "background": "#484852",
                "camera_info": [normal_orbit, 0],
            },
            role="preview_render_normal",
        )
        g.add(
            "SaveImage",
            {"images": [normal_render, 0], "filename_prefix": f"3d/{spec.prefix}_normal"},
            role="save_preview_normal",
            is_output=True,
        )

    wf = g.nodes
    if spec.overrides:
        apply_overrides(wf, spec.overrides)

    return ComposedWorkflow(
        workflow=wf,
        output_roles=dict(g.output_roles),
        node_roles=dict(g.node_roles),
        effective_params=spec.to_effective_dict(),
        required_packs=_compute_required_packs(spec),
    )


# ---------------------------------------------------------------------------
# Node Overrides & External Workflow Pass-Through
# ---------------------------------------------------------------------------

def _parse_override_value(raw: str) -> Any:
    text = raw.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def extract_roles_from_workflow(wf: dict[str, Any]) -> tuple[dict[str, str], dict[str, str]]:
    """Scan any ComfyUI workflow dict for semantic `_meta.title` node roles and output roles."""
    node_roles: dict[str, str] = {}
    output_roles: dict[str, str] = {}
    for nid, node in wf.items():
        if not isinstance(node, dict):
            continue
        title = node.get("_meta", {}).get("title")
        if isinstance(title, str) and title.strip():
            role = title.strip()
            node_roles[role] = nid
            if role in OUTPUT_ROLE_NAMES:
                output_roles[role] = nid

    # Fallback inference for external workflows without _meta.title tags
    if "save_glb_final" not in output_roles:
        glb_ids = [nid for nid, n in wf.items() if isinstance(n, dict) and n.get("class_type") == "SaveGLB"]
        if glb_ids:
            output_roles["save_glb_final"] = glb_ids[-1]
    return node_roles, output_roles


def apply_overrides(wf: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """
    Apply `--override <role_or_id.input=value>` patches in-place.
    Supports dotted ComfyUI input names (e.g. `remesh.sign_mode.fill=30.0`, `ultratex_bsa.selection.keep_percent=50.0`).
    """
    node_roles, _ = extract_roles_from_workflow(wf)
    for expr in overrides:
        if "=" not in expr:
            raise ValueError(f"Invalid override '{expr}': expected '<role_or_id>.<input>=<value>'.")
        lhs, raw_val = expr.split("=", 1)
        if "." not in lhs:
            raise ValueError(f"Invalid override target '{lhs}': expected '<role_or_id>.<input>'.")
        node_key, input_key = lhs.split(".", 1)
        node_key = node_key.strip()
        input_key = input_key.strip()

        if node_key in wf:
            target_id = node_key
        elif node_key in node_roles:
            target_id = node_roles[node_key]
        else:
            available = sorted(node_roles.keys())[:25]
            raise KeyError(
                f"Override target '{node_key}' not found as node ID or _meta.title role. "
                f"Sample available roles: {available}"
            )
        wf[target_id].setdefault("inputs", {})[input_key] = _parse_override_value(raw_val)
    return wf


def load_external_workflow(
    workflow_json_path: str | Path,
    overrides: list[str] | None = None,
    prefix: str | None = None,
) -> ComposedWorkflow:
    """Load an external ComfyUI API workflow JSON, apply overrides, and extract semantic output roles."""
    path = Path(workflow_json_path)
    wf = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(wf, dict):
        raise ValueError(f"External workflow JSON must be a dict mapping node IDs to node specs: {path}")
    if overrides:
        apply_overrides(wf, overrides)
    node_roles, output_roles = extract_roles_from_workflow(wf)
    return ComposedWorkflow(
        workflow=wf,
        output_roles=output_roles,
        node_roles=node_roles,
        effective_params={
            "workflow_json": str(path),
            "prefix": prefix or path.stem,
            "overrides": list(overrides or []),
        },
        required_packs=[],
    )


def validate_workflow_graph(wf: dict[str, Any]) -> list[str]:
    """Verify every node link `[src_id, slot]` points to an existing node ID with integer slot >= 0."""
    errors: list[str] = []
    for nid, node in wf.items():
        if not isinstance(node, dict) or "class_type" not in node:
            errors.append(f"Node '{nid}' missing class_type.")
            continue
        inputs = node.get("inputs", {})
        if not isinstance(inputs, dict):
            errors.append(f"Node '{nid}' inputs must be dict.")
            continue
        for field_name, val in inputs.items():
            if isinstance(val, list) and len(val) == 2:
                src_id, slot = val
                if str(src_id) not in wf:
                    errors.append(f"Node '{nid}' ({node['class_type']}).{field_name} references missing node '{src_id}'.")
                if not isinstance(slot, int) or slot < 0:
                    errors.append(f"Node '{nid}' ({node['class_type']}).{field_name} has invalid slot {slot!r}.")
    return errors


# ---------------------------------------------------------------------------
# Shared 2x2 Turnaround Grid Splitter
# ---------------------------------------------------------------------------

def parse_grid_order(order_str: str) -> tuple[str, str, str, str]:
    parts = [p.strip().lower() for p in order_str.split(",") if p.strip()]
    if len(parts) != 4:
        raise ValueError(f"--grid-order must list exactly 4 views (TL,TR,BL,BR), got {order_str!r}")
    if len(set(parts)) != 4:
        raise ValueError(f"--grid-order views must be distinct, got {order_str!r}")
    for p in parts:
        if p not in VALID_GRID_VIEWS:
            raise ValueError(f"Unknown view '{p}' in --grid-order. Valid: {VALID_GRID_VIEWS}")
    return (parts[0], parts[1], parts[2], parts[3])


def split_grid_2x2(
    image_path: Path,
    out_dir: Path,
    prefix: str,
    grid_order: tuple[str, str, str, str] = ("front", "right", "back", "left"),
    trim_border_px: int = 0,
) -> dict[str, Path]:
    """Split a 2x2 turnaround image into 4 lossless PNG quadrants (TL, TR, BL, BR)."""
    from PIL import Image

    out_dir.mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as im:
        w, h = im.size
        mx, my = w // 2, h // 2
        boxes = [
            (0, 0, mx, my),
            (mx, 0, w, my),
            (0, my, mx, h),
            (mx, my, w, h),
        ]
        result: dict[str, Path] = {}
        for view_name, (x0, y0, x1, y1) in zip(grid_order, boxes):
            t = max(0, int(trim_border_px))
            if t > 0 and (x1 - x0) > 2 * t and (y1 - y0) > 2 * t:
                box = (x0 + t, y0 + t, x1 - t, y1 - t)
            else:
                box = (x0, y0, x1, y1)
            crop = im.crop(box)
            out_path = out_dir / f"{prefix}_{view_name}.png"
            crop.save(out_path, format="PNG")
            result[view_name] = out_path
    return result


# ---------------------------------------------------------------------------
# Shared CLI Argument Registration
# ---------------------------------------------------------------------------

def add_composer_arguments(parser: argparse.ArgumentParser, require_prefix: bool = False) -> None:
    """Register unified declarative stage, quality-tuning, and override CLI flags."""
    # Backward-compatible shorthands
    parser.add_argument("--tier", choices=list(TIER_CONFIGS.keys()), help="Shorthand quality preset (overridable)")
    parser.add_argument(
        "--pipeline",
        choices=sorted(PIPELINE_CONFIGS.keys()),
        help="Backward-compatible pipeline shorthand (overridable by --geom/--refine/--tex)",
    )
    parser.add_argument("--multiview", action="store_true", default=None, help="Route geometry via Pixal3D MultiView (preserves --tex/--refine)")

    # Declarative stage switches
    parser.add_argument("--geom", choices=list(VALID_GEOMS), help="Geometry stage: trellis2_draft|trellis2|pixal3d|pixal3d_multiview|mesh")
    parser.add_argument("--refine", choices=list(VALID_REFINES), help="Direct3D-v3 1.1 refinement stage: none|1024|1536")
    parser.add_argument("--tex", choices=list(VALID_TEX), help="Texturing stage: none|voxel|ultratex")
    parser.add_argument("--preset", choices=list(VALID_PRESETS), help="Global step/view quality preset: hq|balanced|fast")
    parser.add_argument("--material-preset", choices=list(VALID_MATERIAL_PRESETS), help="Material/surface preset: default|skin_matte|hard_surface")

    # Inputs & outputs
    parser.add_argument("--image", help="Front/primary reference image filename")
    parser.add_argument("--normal", help="Optional Direct3D-v3 conditioning image override filename")
    parser.add_argument("--mesh", help="Input .glb/.obj filename (required for --geom mesh)")
    parser.add_argument("--normal-map", help="Optional existing Normal Map PNG filename to attach on ApplyTextureToMesh")
    parser.add_argument("--ao-map", help="Optional existing AO Map PNG filename to attach on ApplyTextureToMesh")
    parser.add_argument("--extra-views", default=None, help='JSON map of extra views, e.g. \'{"right":"r.png","back":"b.png","left":"l.png"}\'')
    parser.add_argument("--alpha", choices=["auto", "on", "off", "keep", "birefnet"], default="auto")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--prefix", required=require_prefix, default=None)
    parser.add_argument("--keep-highpoly", action="store_true", default=None, help="Also save the pre-decimation high-poly GLB")
    parser.add_argument("--export-maps", action="store_true", default=None, help="Also export standalone PNG maps (albedo/normal/roughness/metallic/ao)")
    parser.add_argument("--preview-preset", choices=list(VALID_PREVIEW_PRESETS), default=None)
    parser.add_argument("--qa-normal-panel", type=str, choices=["true", "false"], default=None, help="Include 2 world-normal geometry panels (Front + 35deg) in qa_sheet.png (default true on non-draft)")

    # Preprocessing quality knobs
    parser.add_argument("--bg-res", type=int, help="BiRefNet-v2 background removal resolution (default 1024)")
    parser.add_argument("--crop-size", type=int, help="ImageCropToMask width/height (default 1024)")
    parser.add_argument("--pad-factor", type=float, help="ImageCropToMask pad factor (default 1.05 single / 1.10 pixal3d)")
    parser.add_argument("--grow-mask", type=int, help="ImageCropToMask mask dilation/erosion px (default 0)")
    parser.add_argument("--mv-fov", type=float, help="Pixal3D / Pixal3DMultiView horizontal FOV degrees (default 12.0)")
    parser.add_argument("--view-convention", choices=list(VALID_VIEW_CONVENTIONS), help="Side-view naming convention: auto|anatomical|orbit")
    parser.add_argument("--alpha-hygiene", choices=list(VALID_ALPHA_HYGIENE), help="Transparent PNG alpha cleaning: auto (default) | off")
    parser.add_argument("--alpha-threshold", type=int, help="Alpha threshold for clearing ghost noise pixels (default 24)")
    parser.add_argument("--alpha-min-component-ratio", type=float, help="Min connected component area ratio vs largest island (default 0.015; 0.0 disables)")

    # Geometry & Refine diffusion knobs
    parser.add_argument("--geom-steps", help="Comma-separated geometry KSampler steps: struct,512,1024 (default 10,14,10)")
    parser.add_argument("--geom-cfg", type=float, help="Geometry KSampler CFG (default 7.5)")
    parser.add_argument("--geom-shift", type=float, help="ModelSamplingSD3 shift (default 5.0)")
    parser.add_argument("--geom-rescale-cfg", help="Comma-separated RescaleCFG multipliers: struct,shape (default 0.7,0.5)")
    parser.add_argument("--geom-sampler", help="Geometry KSampler sampler_name (default euler)")
    parser.add_argument("--geom-scheduler", help="Geometry KSampler scheduler (default auto)")
    parser.add_argument("--geom-upsample-res", type=int, choices=[512, 1024], help="TRELLIS/Pixal3D upsample target (512 skips upsample)")
    parser.add_argument("--refine-steps", help="Comma-separated Direct3D-v3 steps: 512,1024,1536 (default 10,10,10)")
    parser.add_argument("--refine-cfg", type=float, help="Direct3D-v3 CFGOverride cfg (default 4.0)")
    parser.add_argument("--refine-sampler", help="Direct3D-v3 KSampler sampler_name (default lcm)")

    # Mesh post-processing & UV knobs
    parser.add_argument("--remesh-res", type=int, help="RemeshMesh resolution (0 skips RemeshMesh; default 512, auto 0 for --geom mesh --refine none)")
    parser.add_argument("--remesh-band", type=float, help="RemeshMesh band width (default 1.0)")
    parser.add_argument("--remesh-smooth-iters", type=int, help="RemeshMesh smoothing iterations (0 preserves sharpness; default 1)")
    parser.add_argument("--remesh-fill", type=float, help="RemeshMesh sign_mode.fill (smaller closes larger open bottoms; larger only bridges tiny cracks; default 20.0)")
    parser.add_argument("--remesh-qef", type=str, choices=["true", "false"], help="RemeshMesh sign_mode.qef (false avoids jagged creases on organic faces; default true)")
    parser.add_argument("--remesh-project-back", type=float, help="RemeshMesh project_back factor (default 0.0)")
    parser.add_argument("--drop-small-components", type=float, help="RemeshMesh drop_small_components ratio (default 0.01)")
    parser.add_argument("--faces", type=int, help="Target face count (0 skips DecimateMesh completely; auto 0 for --geom mesh --refine none)")
    parser.add_argument("--decimate-mode", choices=list(VALID_DECIMATE_MODES), help="DecimateMesh placement_mode: qem (sharp hard-surface) | midpoint (preserves thin hair/spikes)")
    parser.add_argument("--qem-feature-weight", type=float, help="DecimateMesh QEM feature_edge_quadric_weight (default 10.0)")
    parser.add_argument("--crease-angle", type=float, help="MeshSmoothNormals crease_angle degrees (default 45.0)")
    parser.add_argument("--uv-segmenter", help="UnwrapMesh segmenter (default pec)")
    parser.add_argument("--uv-padding", type=int, help="UnwrapMesh UV island padding px (default 2)")
    parser.add_argument("--unwrap", choices=["auto", "on", "off"], help="Control UnwrapMesh execution (default auto)")

    # Baking & UltraTex knobs
    parser.add_argument("--tex-size", type=int, choices=[1024, 2048, 4096], help="Unified resolution for Unwrap/Normal/AO/Bake")
    parser.add_argument("--bake-cage-dist", type=float, help="BakeNormalMapFromMesh cage_distance (default 0.05)")
    parser.add_argument("--ao-samples", type=int, help="BakeAmbientOcclusion samples (default 32)")
    parser.add_argument("--ao-max-dist", type=float, help="BakeAmbientOcclusion max_distance (default 0.5)")
    parser.add_argument("--ao-strength", type=float, help="BakeAmbientOcclusion strength (default 1.0)")
    parser.add_argument("--no-bake-ao", action="store_true", default=None, help="Disable automatic BakeAmbientOcclusion when no --ao-map is set")
    parser.add_argument("--ultratex-orbit-count", type=int, help="UltraTex CreateCameraOrbit side view count (must be 4)")
    parser.add_argument("--ultratex-poles", choices=["top and bottom", "none"], help="UltraTex camera poles ('top and bottom'=6 views or 'none'=4 views; default 'top and bottom')")
    parser.add_argument("--ultratex-steps", help="Comma-separated UltraTex steps: albedo,metrough (default 4,6)")
    parser.add_argument("--ultratex-distill-strength", type=float, help="UltraTex distill LoRA strength (default 0.5)")
    parser.add_argument("--ultratex-distill-mr", type=str, choices=["true", "false"], help="Apply distill LoRA to MetRough branch (default false)")
    parser.add_argument("--ultratex-sla-keep", type=float, help="UltraTex BlockSparseAttention keep_percent (default 40.0)")
    parser.add_argument("--ultratex-blend-exp", type=float, help="UltraTex BakeTextureFromViews blend_exponent (default 2.5)")
    parser.add_argument("--ultratex-fill-unseen", type=str, choices=["true", "false"], help="UltraTex fill_unseen (default true)")
    parser.add_argument("--ultratex-albedo-lora", type=float, help="UltraTex albedo LoRA strength (default 1.0)")
    parser.add_argument("--ultratex-mr-lora", type=float, help="UltraTex metallic/roughness LoRA strength (default 1.0)")

    # Structured batch params, overrides & external workflow pass-through
    parser.add_argument("--params-json", help="JSON string or file path with bulk JobSpec parameters")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Repeatable node override '<role_or_id>.<input>=<value>' (applied after composition or external workflow load)",
    )
    parser.add_argument("--workflow-json", help="Pass through an external ComfyUI API workflow JSON (compatible with --override)")


def namespace_to_spec_dict(args: argparse.Namespace) -> dict[str, Any]:
    """Convert parsed argparse Namespace from `add_composer_arguments` into a `spec_from_dict`-ready dict."""
    d: dict[str, Any] = {}
    simple_keys = (
        "tier",
        "pipeline",
        "workflow",
        "multiview",
        "geom",
        "refine",
        "tex",
        "preset",
        "material_preset",
        "image",
        "normal",
        "mesh",
        "normal_map",
        "ao_map",
        "extra_views",
        "seed",
        "prefix",
        "keep_highpoly",
        "export_maps",
        "preview_preset",
        "qa_normal_panel",
        "bg_res",
        "crop_size",
        "pad_factor",
        "grow_mask",
        "mv_fov",
        "view_convention",
        "alpha_hygiene",
        "alpha_threshold",
        "alpha_min_component_ratio",
        "geom_steps",
        "geom_cfg",
        "geom_shift",
        "geom_rescale_cfg",
        "geom_sampler",
        "geom_scheduler",
        "geom_upsample_res",
        "refine_steps",
        "refine_cfg",
        "refine_sampler",
        "remesh_res",
        "remesh_band",
        "remesh_smooth_iters",
        "remesh_fill",
        "remesh_qef",
        "remesh_project_back",
        "drop_small_components",
        "faces",
        "decimate_mode",
        "qem_feature_weight",
        "crease_angle",
        "uv_segmenter",
        "uv_padding",
        "unwrap",
        "tex_size",
        "bake_cage_dist",
        "ao_samples",
        "ao_max_dist",
        "ao_strength",
        "ultratex_orbit_count",
        "ultratex_poles",
        "ultratex_steps",
        "ultratex_distill_strength",
        "ultratex_distill_mr",
        "ultratex_sla_keep",
        "ultratex_blend_exp",
        "ultratex_fill_unseen",
        "ultratex_albedo_lora",
        "ultratex_mr_lora",
        "params_json",
    )
    for key in simple_keys:
        if hasattr(args, key):
            val = getattr(args, key)
            if val is not None:
                d[key] = val
    if getattr(args, "no_bake_ao", False):
        d["bake_ao"] = False
    if getattr(args, "override", None):
        d["overrides"] = list(args.override)
    return d
