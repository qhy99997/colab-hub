---
name: colab-comfy3d
description: >-
  Use when generating, refining, or PBR-texturing 3D .glb meshes on Google Colab GPUs using native
  ComfyUI 3D workflows (TRELLIS.2, Direct3D-v3 1.1, UltraTex PBR, Pixal3D Single-Image & MultiView)
  via the unified `colab-hub` MCP scheduler (`colab_submit_comfy3d` / `colab_job_wait`) and its
  bundled `toolkits/colab-comfy3d` toolkit.
---

# Colab ComfyUI 3D CLI Reference (`toolkits/colab-comfy3d`)

Cloud-GPU 3D asset generation toolkit running ComfyUI Core Native 3D (`0.50+`) on Google Colab (`Comfy-Org/*` ungated weights, no Hugging Face token required).

Workflows are composed declaratively from `colab/workflow_composer.py` (shared by both cloud and local CLIs). Combine stages, face counts, texture resolutions, material presets, and multi-candidate batch sampling freely per task.

---

## 1. Model Packs & Declarative Stages

| Model Pack (`--packs`) | Models Included |
| :--- | :--- |
| `core` | `TRELLIS.2` (`trellis_2_int8_convrot`), Shape/Texture VAEs, `DINOv3-L`, `BiRefNet-v2` |
| `ultratex` | `UltraTex` multi-view PBR (`flux-2-klein-base-9b_int8_convrot` + Distill/Albedo/MetRough LoRAs) |
| `refine` | `Direct3D-v3 1.1` (`512` / `1024`) geometry refinement |
| `refine1536` | `Direct3D-v3 1.1` `1536³` high-resolution geometry stage |
| `multiview` | `Pixal3D MultiView` (`pixal3d_multiview_int8_convrot` + `dino_v3_L_naf_fp32`, 4-view turnaround to 3D mesh) |
| `pixal3d` | `Pixal3D` single-image (`pixal3d_int8_convrot` + `dino_v3_L_naf_fp32`, zero-compile pixel-aligned single-image 3D) |
| `all` | All 6 packs above (`core,ultratex,refine,refine1536,multiview,pixal3d`) |

### Declarative Stage & Tuning Flags (`colab_job_runner.py run` / `comfy3d_client.py build`)
- `--geom`: `trellis2_draft | trellis2 | pixal3d | pixal3d_multiview | mesh` (`pixal3d` uses `Pixal3DConditioning` with `camera_angle_x = mv_fov` and `pad_factor = 1.1`, sharing the 3-stage TRELLIS.2 decode & downstream Direct3D-v3 / UltraTex pipeline)
- `--refine`: `none | 1024 | 1536`
- `--tex`: `none | voxel | ultratex`
- `--material-preset default|skin_matte|hard_surface`:
  - `skin_matte`: presets `ultratex_mr_lora=0.65`, `ao_strength=0.45`, `ao_max_dist=0.20`, `ao_samples=64`, `crease_angle=65.0`, `remesh_qef=False` (any explicit flag overrides)
  - `hard_surface`: presets `ultratex_mr_lora=1.0`, `ao_samples=64`, `crease_angle=35.0`, `remesh_qef=True`
- `--view-convention auto|anatomical|orbit`: controls `left`/`right` side-view slot mapping (`auto` preserves default behavior; pass `anatomical` when reusing Pixal3D split views with `--geom mesh --tex ultratex` so `left`/`right` swap cleanly into UltraTex viewer-orbit slots)
- `--alpha`: `auto | on | off` (`auto` detects RGBA transparency and bypasses `BiRefNet-v2`; opaque images automatically fall back to `BiRefNet-v2`)
- `--alpha-hygiene auto|off`, `--alpha-threshold <int>` (default `24`), `--alpha-min-component-ratio <float>` (default `0.015`, set `0.0` to retain legitimate tiny floating parts): pure-CPU zero-VRAM cleaning for transparent PNGs (zeros low-alpha ghost pixels, removes tiny isolated specks / caption text islands, decontaminates semi-transparent edge fringes)
- `--remesh-res <N>`: `RemeshMesh` resolution (`0` skips remeshing; default `512`, auto `0` for `--geom mesh --refine none` to preserve external topology & UVs)
- `--remesh-fill <f>` / `--remesh-qef true|false`: solid remesh hole-capping threshold (smaller closes larger open bust/collar bottoms; larger only bridges tiny cracks) and QEF toggle (`false` avoids jagged creases on organic human faces)
- `--faces <N>`: target face count (`0` skips `DecimateMesh` to retain raw high-poly geometry; auto `0` for `--geom mesh --refine none`)
- `--decimate-mode qem|midpoint`: `qem` (default, sharp hard-surface bevels) or `midpoint` (ComfyUI/CuMesh preset protecting thin hair strands, spikes, or antennae)
- `--keep-highpoly`: additionally export the pre-decimation high-poly `.glb` (`highpoly_glb_remote`)
- `--tex-size <N>`: `1024 | 2048 | 4096` (propagates to `UnwrapMesh`, `BakeNormalMapFromMesh`, `BakeAmbientOcclusion`, and PBR bake)
- `--export-maps`: also export standalone PNG maps (`albedo`, `normal`, `roughness`, `metallic`, `ao`) under `maps_remote`
- `--preview-preset`: `object_6view | character_sheet` (`character_sheet` automatically adapts close-up crops by foreground height/width ratio: full-body `>= 1.8` vs head/bust `< 1.8` focusing on facial features and eye/nose detail)
- `--qa-normal-panel true|false`: appends 2 world-normal geometry views (`Front` + `35°` 3/4) to `qa_sheet.png` so pitting/faceting hidden under flat albedo shading is immediately visible (enabled by default on non-`draft` jobs)
- `--extra-views '<JSON>'`, `--split-2x2`, `--grid-order front,right,back,left`, `--mv-fov <deg>`
- `--normal-map <PNG>`, `--ao-map <PNG>`: optional external maps attached onto `ApplyTextureToMesh` (useful for `--geom mesh`)
- Shorthands (overridable by any explicit flag): `--tier draft|common|standard|hero|multiview|skin`, `--pipeline ...`, `--multiview` (routes geometry via `pixal3d_multiview` while keeping `--tex`/`--refine`), `--preset fast|balanced|hq`

### Self-Discovery, Batch Params, Overrides & Custom Workflows
Query all tunable quality parameters (defaults, ranges, QA symptoms, cost hints) on demand:
```powershell
uv run --directory "<COLAB_HUB_ROOT>" python toolkits/colab-comfy3d/client/comfy3d_client.py params [--stage pipeline|preprocess|geometry|refine|mesh|texture|output]
uv run --directory "<COLAB_HUB_ROOT>" python toolkits/colab-comfy3d/client/comfy3d_client.py diagnose [--symptom "<defect keyword>"] [--stage pipeline|preprocess|geometry|refine|mesh|texture]
```
Pass bulk overrides via `--params-json <file_or_json>`, patch any node input via repeatable `--override <role_or_id.input=value>`, or submit an arbitrary ComfyUI API graph via `--workflow-json <path>`.

---

## 2. Execution Interface (Unified via `colab-hub` Scheduler)

All 3D cloud GPU jobs run through the singleton local `colab-hub` resource scheduler (`colab-hub` MCP or CLI). Do **not** provision/manage raw Colab runtimes directly — `colab-hub` automatically manages the shared `comfy3d` L4 pool across all concurrent sessions:
- Adopts existing warm L4 runtimes or allocates one on demand (strictly serialized FIFO queue, max 1 L4 by default).
- Syncs `colab-comfy3d` scripts automatically when changed, runs `doctor`, and auto-bootstraps missing model packs or ComfyUI if cold (pinning `VERIFIED_COMFY_COMMIT` by default via `comfy3d_pin_verified: true` in `config.json`; pass `ui_tunnel=true` when a temporary ComfyUI web UI tunnel is needed for manual graph inspection).
- Isolates uploaded inputs & remote outputs per `job_id`, runs local turnaround preflight inspection on `--split-2x2`, auto-chunks uploads `> 25 MB`, and downloads all outputs via resilient **8 MB HTTP `Range` chunking** with per-chunk retry.
- Runs jobs detached on Colab with HTTP polling and automatic 1-hour proxy-token refresh (**zero 3-minute MCP timeout**).
- Auto-downloads `<job_id>_<prefix>_manifest.json`, `primary_glb`, optional `highpoly_glb`, `maps/*.png`, and `_qa_sheet.png` (or `batch_manifest.json` + `compare_sheet.png` + all succeeded candidates in batch mode) into `out_dir`.
- Auto-reclaims the idle L4 after TTL (`60 min` default; configurable in `<COLAB_HUB_ROOT>/config.json`). **Never call `colab_release_pool("comfy3d")` unless the user explicitly asks to shut down the L4 immediately.**

### Step 1: Optional Status Check (`colab-hub` MCP)
Call `colab_status()` to inspect CCU balance, whether the `comfy3d` L4 pool is already warm, and current queue length.

### Step 2: Submit Single or Multi-Candidate Batch 3D Job (`colab-hub` MCP — Preferred)

#### Single-Asset Example
```json
{
  "prefix": "asset_name",
  "out_dir": "C:\\path\\to\\out_dir",
  "image": "C:\\path\\to\\turnaround_2x2.png",
  "split_2x2": true,
  "grid_order": "front,right,back,left",
  "geom": "pixal3d_multiview",
  "tex": "ultratex",
  "material_preset": "skin_matte",
  "tex_size": 2048,
  "faces": 0,
  "export_maps": true,
  "preview_preset": "character_sheet",
  "caller_tag": "optional-session-or-task-name"
}
```

#### Batch Sampling Examples (`seeds` / `variants` — Uploads Input Once, Stitches `compare_sheet.png`)
1. **Multi-seed geometry screening (`tier="draft"` + `seeds`)**:
```json
{
  "prefix": "hero_screen",
  "out_dir": "C:\\path\\to\\screen_out",
  "image": "C:\\path\\to\\concept.png",
  "tier": "draft",
  "seeds": [42, 101, 202, 303]
}
```
2. **Fixed-mesh UltraTex material parameter comparison (`geom="mesh"` + `variants`)**:
```json
{
  "prefix": "bust_pbr_sweep",
  "out_dir": "C:\\path\\to\\pbr_out",
  "geom": "mesh",
  "tex": "ultratex",
  "mesh": "C:\\path\\to\\sculpted_bust.glb",
  "image": "C:\\path\\to\\turnaround_2x2.png",
  "split_2x2": true,
  "view_convention": "anatomical",
  "preview_preset": "character_sheet",
  "variants": [
    {"label": "skin_matte_s42", "material_preset": "skin_matte", "seed": 42},
    {"label": "mr075_s42", "ultratex_mr_lora": 0.75, "ao_strength": 0.5, "ao_max_dist": 0.20, "seed": 42},
    {"label": "skin_matte_s101", "material_preset": "skin_matte", "seed": 101}
  ]
}
```

Supported explicit parameters in `colab_submit_comfy3d` (and `colab-hub submit-comfy3d`):
- Inputs: `image`, `split_2x2`, `grid_order`, `trim_border`, `extra_views`, `mesh`, `normal`, `normal_map`, `ao_map`, `workflow_json`
- Stages & presets: `tier`, `pipeline`, `multiview`, `geom` (`trellis2_draft|trellis2|pixal3d|pixal3d_multiview|mesh`), `refine`, `tex`, `preset`, `material_preset` (`default|skin_matte|hard_surface`)
- Preprocessing & hygiene: `alpha`, `alpha_hygiene`, `alpha_threshold`, `alpha_min_component_ratio`, `bg_res`, `pad_factor`, `grow_mask`, `mv_fov`, `view_convention` (`auto|anatomical|orbit`)
- Mesh & UV: `remesh_res`, `remesh_smooth_iters`, `remesh_fill`, `remesh_qef`, `faces`, `decimate_mode`, `crease_angle`, `uv_segmenter`, `uv_padding`, `keep_highpoly`
- Texture & AO: `tex_size`, `export_maps`, `ultratex_mr_lora`, `ultratex_albedo_lora`, `ultratex_steps`, `ultratex_blend_exp`, `ao_strength`, `ao_max_dist`, `ao_samples`
- QA, batch & runtime: `preview_preset`, `qa_normal_panel`, `seed`, `seeds`, `variants`, `timeout`, `params_json`, `overrides`, `bootstrap_packs`, `ui_tunnel`, `all_glbs`, `caller_tag`

Equivalent CLI invocation:
```powershell
uv run --directory "<COLAB_HUB_ROOT>" colab-hub submit-comfy3d `
  --prefix "hero_screen" --out-dir "<TARGET_DIR>" `
  --image "<CONCEPT_PNG>" --tier draft --seeds "42,101,202" --wait
```

### Step 3: Wait for Completion (No 3-Minute Timeout)
`colab_submit_comfy3d` returns `job_id` immediately. Call `colab_job_wait(job_id="<JOB_ID>", timeout_s=90)`:
- If `completed` is `false` (still queuing, bootstrapping, or rendering), inspect `progress_msg` / `stdout_tail` and call `colab_job_wait` again until `completed` is `true`.
- Call `colab_job_cancel(job_id)` to cleanly abort a queued or running job.
- When `state == "succeeded"`, `result` contains downloaded local paths (`primary_glb`, `highpoly_glb`, `qa_sheet`, `manifest`, `maps`, `metrics`, `alpha_hygiene`, `input_warnings`, or in batch mode `compare_sheet`, `batch_manifest`, `candidates`, `succeeded`, `failed`).

### Step 4: Independent Visual QA
Inspect `compare_sheet.png` (for batches) or generate a parameter-aware visual QA brief for a fresh read-only QA subagent:
```powershell
uv run --directory "<COLAB_HUB_ROOT>" python toolkits/colab-comfy3d/client/comfy3d_client.py qa-brief `
  --concept "<LOCAL_CONCEPT_IMAGE>" `
  --qa-sheet "<RESULT.qa_sheet>" `
  --slot "character" `
  --manifest "<RESULT.manifest>" `
  --criteria "<OPTIONAL_CUSTOM_CRITERIA>"
```

---

## 3. Production Guardrails & Recipes

- **Transparent PNG Alpha Hygiene & Turnaround Preflight**: Transparent PNG inputs (`--alpha auto`) automatically run pure-CPU Alpha Hygiene before ComfyUI ingestion, clearing `<24/255` ghost pixels, dropping stray text captions/dust islands, and decontaminating semi-transparent edge fringes (set `--alpha-min-component-ratio 0.0` only when preserving intentional tiny detached accessories; opaque inputs remain on `BiRefNet-v2` automatically). Multi-view / `--split-2x2` jobs record non-blocking `input_warnings` in `manifest.json` for height spread `> 12%`, canvas-edge clipping `< 4px`, or residual small islands.
- **Inspect both `qa_normal_panel` and Blender lighting**: Non-draft jobs automatically include 2 `world normal` panels (`Front` + `35°` 3/4) in `qa_sheet.png` to catch pitting/faceting early. Still verify hero `.glb` assets under 3D lighting in Blender (`blender-equip-fitter` `render-qa` or Cycles) before final sign-off.
- **Calibrated defaults (double-blind L4 ablation winners)**: Keep default `UltraTex` (`distill=0.5, steps=4/6, sla_keep=40, blend_exp=2.5, orbit=4 + poles, 2K`), `mv_fov=12°` for orthographic turnarounds, `tex_size=1024` for `voxel` PBR, and `refine=1024 (cfg=4.0)` for thin embossed shields (`1536³` stays opt-in).
- **Remesh & Decimate safety**: Always keep `--remesh-smooth-iters 1` whenever `DecimateMesh` runs. Never combine `--remesh-res 0` with `--faces > 0` on raw `TRELLIS.2`/`Pixal3D` geometry (shatters non-manifold triangles; validated by CLI).
- **Open-bottom busts & organic faces**: Use `--material-preset skin_matte --remesh-fill 1.0 --faces 0 --keep-highpoly --preview-preset character_sheet`. For hero characters, run `blender-equip-fitter` `smooth-sculpt` on the watertight high-poly white mesh, then re-texture with `--geom mesh --tex ultratex --material-preset skin_matte --view-convention anatomical` (when reusing Pixal3D split views).
- **Full-body modular base characters (A-pose underarm clearance)**: Author 2D inputs in a symmetric A-pose with arms abducted ~45°, legs slightly apart, and a form-fitting sleeveless silhouette so underarms and inner thighs stay cleanly separated with zero fused geometry. If the generated white mesh still retains minor underarm lumps or creases, clean it locally with `blender-equip-fitter smooth-sculpt --mode organic` before final texturing or rigging.
- **Single-image Pixal3D vs TRELLIS.2**: Use `--geom pixal3d` as a zero-compile single-image alternative when testing sharper pixel-aligned front silhouette fidelity (`mv_fov=12°` for orthographic concepts, `35°–49°` for perspective photos).
- **Standalone hair guide shells**: Author hair 4-views as a thick continuous matte-clay volume blockout on a smooth light-grey mannequin head and remesh with `--remesh-fill 1.0 --remesh-smooth-iters 1`.
- **Multi-view left/right azimuth**: `pixal3d_multiview` takes anatomical left/right and automatically remaps `left`/`right` for UltraTex. When reusing Pixal3D split views with `--geom mesh --tex ultratex`, pass `--view-convention anatomical` instead of manually renaming files.

---

## 4. Sampling Strategy & Anti-Loop Troubleshooting Playbook

### Recommended Multi-Candidate Sampling vs Anti-Loop Boundary
- **Encouraged (proactive multi-candidate & parameter iteration)**:
  1. **Multi-seed geometry screening**: Run `tier="draft"` (or a fast candidate pass) with `seeds=[42, 101, 202, ...]` in a single batch call on warm weights, review `compare_sheet.png`, and promote the best seed to full geometry/PBR.
  2. **Fixed-mesh UltraTex look-dev sweeps**: Once mesh geometry is clean (`--geom mesh --tex ultratex`), iterate freely with `variants=[...]` or targeted re-runs across `material_preset`, `ultratex_mr_lora`, `ao_strength`, `ao_max_dist`, and `seed` to dial in roughness, metalness, and complexion without regenerating geometry.
- **Anti-loop hard boundary (when NOT to reroll seeds)**:
  - When QA reveals a **2D input structural defect** (side-profile eyelashes/wispy hairs causing brow visors, harsh baked lighting/shadows, misaligned 4-view scale/pose, clipped framing) or a **model-architecture boundary** (e.g. `TRELLIS.2` punching holes through thin shields, `Direct3D-v3` adding organic back bumps, `--tier skin` painting flat armor), **do not blindly reroll seeds on the same input/model**. Allow at most **1 targeted parameter tweak** on the same model; if the defect persists or is structural, fix the 2D input, switch pipeline/model, or clean geometry in Blender immediately. Query dynamically via `comfy3d_client.py diagnose --symptom "<keyword>"`.

| Symptom (QA Defect) | Likely Root Cause | First Fix / Param Tweak | Switch Model / Pivot When Needed |
| :--- | :--- | :--- | :--- |
| **Pixal3D brow visor / bone spur / hat brim** *(frequent pitfall!)* | Side-profile far-side eyelashes, wispy hairs, or specks protruding into background are extruded by visual hulls | **0 seed rerolls on same image**: zoom into `left`/`right` profiles and erase stray eyelashes/hairs; check `input_warnings` for scale consistency | Regenerate strict orthographic 4-view sheet, or fall back to single-view `trellis2` / `pixal3d` |
| **Thin shield/plate back holes** | `TRELLIS.2` O-Voxel open surface tears through very thin embossed backs | Switch to `--refine 1024` (`refine_cfg=4.0`, `--refine-steps 15,15,12` if under-converged) | Use `--tier hero` (`Direct3D-v3 1.1`). If passing `--normal`, use a **neutral grey matte clay render** — *never* a blue/purple tangent-space RGB normal map |
| **Clipped hair tips, blades, chains, spikes** | `BiRefNet-v2` at `1024px` erodes sub-pixel edges, or `qem` collapses thin tubes | `--bg-res 2048 --pad-factor 1.12 --decimate-mode midpoint` (`--grow-mask -2` for grey halos; use `--alpha-min-component-ratio 0.0` if tiny detached parts vanish on transparent PNGs) | Export `--faces 0 --keep-highpoly` and author paper-thin hair/chains separately in Blender |
| **Bust facial pitting / hollow double shell / cranial faceting** | `remesh_fill=20.0` leaves open bottoms hollow; `qef=true` creases skin; `1536³` still shows `32³` faceting | `--material-preset skin_matte --remesh-fill 1.0 --remesh-smooth-iters 1 --faces 0 --keep-highpoly` | Run `blender-equip-fitter` `smooth-sculpt`, then re-texture via `--geom mesh --tex ultratex --material-preset skin_matte` |
| **Direct3D-v3 organic back bumps / helmet too slow** | `Direct3D-v3` adds spine noise on organics & slows `3.5×` (`~22.4 GB`) on thick helmets | Immediately set `--refine none` (max 1 try lowering `refine_cfg` to `2.5–3.0`) | Return to `--tier standard`, or use `--geom pixal3d_multiview --tex ultratex` for 4-view bosses |
| **Oily skin / plastic cloth glare / dark AO** | `ultratex_mr_lora=1.0` over-predicts specular sheen; `ao_max_dist=0.5` darkens armpits/eyes | `--material-preset skin_matte` (or sweep `ultratex_mr_lora` in `0.60–0.80` via `variants` on fixed `--geom mesh`) | Keep `--tex-size 2048` (UltraTex renders `1024px` views internally) |
| **Muddy metal / flat roughness separation** | Undistilled `10/8` crushes dark shadows; low `sla_keep` drifts views | `--material-preset hard_surface`, keep `distill=0.5, distill_mr=false, sla_keep=40, blend_exp=2.5`, bump `--ultratex-steps 4,8` (`--preset hq`) | If reference image is soft/heavily shadowed, regenerate flat-lit high-res concept art first |
| **Dark UV seams / finger bake bleed / AO speckle** | Tight padding bleeds mipmaps; wide cage shoots across narrow gaps; `32` AO samples speckle | `--uv-padding 6 --bake-cage-dist 0.015 --ao-samples 64` (`--override unwrap_mesh.weld_distance=0.001` for shattered UV islands) | Try `--uv-segmenter xatlas` or unwrap cleanly in Blender before `--geom mesh --tex ultratex` |
| **Heavy armor looks like painted spandex** | `--tier skin` projects onto smooth bare body with zero 3D relief (`SaveGLB` strips skinning) | **0 LoRA tweaks** — wrong pipeline | Switch to `--tier standard` (real 3D A-pose plate armor) + `blender-equip-fitter --slot armor_suit` |
| **Wrong/hallucinated back or L/R flip** | Single-view `TRELLIS.2` guesses backs; unswapped Pixal3D views fed into `--geom mesh` | Pass `--view-convention anatomical` when feeding Pixal3D split views into `--geom mesh --tex ultratex`; keep `mv_fov=12.0` | Switch single-view `trellis2` → `--geom pixal3d_multiview --tex ultratex` (~5 GB lower VRAM on L4) |
