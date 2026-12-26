---
name: colab-comfy3d
description: >-
  Use when generating, refining, or PBR-texturing 3D .glb meshes on Google Colab GPUs using native
  ComfyUI 3D workflows (TRELLIS.2, Direct3D-v3 1.1, UltraTex PBR, Pixal3D MultiView) via the
  unified `colab-hub` MCP scheduler (`colab_submit_comfy3d` / `colab_job_wait`) and its bundled
  `toolkits/colab-comfy3d` toolkit.
---

# Colab ComfyUI 3D CLI Reference (`toolkits/colab-comfy3d`)

Cloud-GPU 3D asset generation toolkit running ComfyUI Core Native 3D (`0.50+`) on Google Colab (`Comfy-Org/*` ungated weights, no Hugging Face token required).

Workflows are composed declaratively from `colab/workflow_composer.py` (shared by both cloud and local CLIs). Combine stages, face counts, texture resolutions, and quality parameters freely per task.

---

## 1. Model Packs & Declarative Stages

| Model Pack (`--packs`) | Models Included |
| :--- | :--- |
| `core` | `TRELLIS.2` (`trellis_2_int8_convrot`), `BiRefNet-v2` |
| `ultratex` | `UltraTex` multi-view PBR (`flux-2-klein-base-9b_int8_convrot` + Distill/Albedo/MetRough LoRAs) |
| `refine` | `Direct3D-v3 1.1` (`512` / `1024`) geometry refinement |
| `refine1536` | `Direct3D-v3 1.1` `1536³` high-resolution geometry stage |
| `multiview` | `Pixal3D MultiView` (4-view turnaround to 3D mesh) |
| `all` | All 5 packs above (`core,ultratex,refine,refine1536,multiview`) |

### Declarative Stage Flags (`colab_job_runner.py run` / `comfy3d_client.py build`)
- `--geom`: `trellis2_draft | trellis2 | pixal3d_multiview | mesh`
- `--refine`: `none | 1024 | 1536`
- `--tex`: `none | voxel | ultratex`
- `--remesh-res <N>`: `RemeshMesh` resolution (`0` skips remeshing; default `512`, auto `0` for `--geom mesh --refine none` to preserve external topology & UVs)
- `--remesh-fill <f>` / `--remesh-qef true|false`: solid remesh hole-capping threshold (smaller closes larger open bust/collar bottoms; larger only bridges tiny cracks) and QEF toggle (`false` avoids jagged creases on organic human faces)
- `--faces <N>`: target face count (`0` skips `DecimateMesh` to retain raw high-poly geometry; auto `0` for `--geom mesh --refine none`)
- `--decimate-mode qem|midpoint`: `qem` (default, sharp hard-surface bevels) or `midpoint` (ComfyUI/CuMesh preset protecting thin hair strands, spikes, or antennae)
- `--keep-highpoly`: additionally export the pre-decimation high-poly `.glb` (`highpoly_glb_remote`)
- `--tex-size <N>`: `1024 | 2048 | 4096` (propagates to `UnwrapMesh`, `BakeNormalMapFromMesh`, `BakeAmbientOcclusion`, and PBR bake)
- `--export-maps`: also export standalone PNG maps (`albedo`, `normal`, `roughness`, `metallic`, `ao`) under `maps_remote`
- `--preview-preset`: `object_6view | character_sheet` (`character_sheet` renders 1024px views + zoomed head/upper-body QA panels)
- `--alpha`: `auto | on | off` (`auto` detects RGBA transparency and pixel-aligns masks with `ResizeAndPadImage`)
- `--extra-views '<JSON>'`, `--split-2x2`, `--grid-order front,right,back,left`, `--mv-fov <deg>`
- `--normal-map <PNG>`, `--ao-map <PNG>`: optional external maps attached onto `ApplyTextureToMesh` (useful for `--geom mesh`)
- Shorthands (overridable by any explicit flag): `--tier draft|common|standard|hero|multiview|skin`, `--pipeline ...`, `--multiview` (routes geometry via `pixal3d_multiview` while keeping `--tex`/`--refine`), `--preset fast|balanced|hq`

### Self-Discovery, Batch Params, Overrides & Custom Workflows
Query all tunable quality parameters (defaults, ranges, QA symptoms, cost hints) on demand:
```powershell
uv run --directory "<COLAB_HUB_ROOT>" python toolkits/colab-comfy3d/client/comfy3d_client.py params [--stage pipeline|preprocess|geometry|refine|mesh|texture|output]
uv run --directory "<COLAB_HUB_ROOT>" python toolkits/colab-comfy3d/client/comfy3d_client.py diagnose [--symptom "<defect keyword>"] [--stage pipeline|preprocess|geometry|refine|mesh|texture]
```
Pass bulk overrides via `--params-json <file_or_json>`, patch any node input via repeatable `--override <role_or_id.input=value>` (e.g. `--override remesh.smooth_iters=0 --override ultratex_bsa.selection.keep_percent=50`), or submit an arbitrary ComfyUI API graph via `--workflow-json <path>`.

---

## 2. Execution Interface (Unified via `colab-hub` Scheduler)

All 3D cloud GPU jobs run through the singleton local `colab-hub` resource scheduler (`colab-hub` MCP or CLI). Do **not** provision/manage raw Colab runtimes directly — `colab-hub` automatically manages the shared `comfy3d` L4 pool across all concurrent sessions:
- Adopts existing warm L4 runtimes or allocates one on demand (strictly serialized FIFO queue, max 1 L4 by default).
- Syncs `colab-comfy3d` scripts automatically when changed, runs `doctor`, and auto-bootstraps missing model packs or ComfyUI if cold.
- Isolates uploaded inputs & remote outputs per `job_id` (prevents cross-session filename clobbering) and auto-chunks files `> 25 MB`.
- Runs jobs detached on Colab with HTTP polling and automatic 1-hour proxy-token refresh (**zero 3-minute MCP timeout**).
- Auto-downloads `<job_id>_<prefix>_manifest.json`, `primary_glb`, optional `highpoly_glb`, `maps/*.png`, and `_qa_sheet.png` into `out_dir` (read exact local file paths from `result`).
- Auto-reclaims the idle L4 after TTL (`20 min` default; configurable in `<COLAB_HUB_ROOT>/config.json`). **Never call `colab_release_pool("comfy3d")` unless the user explicitly asks to shut down the L4 immediately.**

### Step 1: Optional Status Check (`colab-hub` MCP)
Call `colab_status()` to inspect CCU balance, whether the `comfy3d` L4 pool is already warm, and current queue length.

### Step 2: Submit 3D Job (`colab-hub` MCP — Preferred)
Call `colab_submit_comfy3d(...)` directly with **local Windows paths**:
```json
{
  "prefix": "asset_name",
  "out_dir": "C:\\path\\to\\out_dir",
  "image": "C:\\path\\to\\turnaround_2x2.png",
  "split_2x2": true,
  "grid_order": "front,right,back,left",
  "geom": "pixal3d_multiview",
  "tex": "ultratex",
  "tex_size": 2048,
  "faces": 0,
  "export_maps": true,
  "preview_preset": "character_sheet",
  "caller_tag": "optional-session-or-task-name"
}
```
Supported inputs & flags map 1:1 to Section 1:
- Single concept image: `image="C:\\...\\concept.png"`
- 2×2 turnaround sheet: `image="C:\\...\\grid.png", split_2x2=true, grid_order="front,right,back,left", trim_border=0`
- Explicit separate views: `image="...front.png", extra_views={"right": "...right.png", "back": "...back.png", "left": "...left.png"}`
- Existing mesh re-texturing / refinement: `geom="mesh", mesh="C:\\...\\model.glb"` (auto-chunked if `> 25 MB`), optional `normal`, `normal_map`, `ao_map`
- Declarative stages & tuning: `tier`, `pipeline`, `multiview`, `geom`, `refine`, `tex`, `preset`, `remesh_res`, `remesh_smooth_iters`, `remesh_fill`, `remesh_qef`, `faces`, `keep_highpoly`, `tex_size`, `export_maps`, `preview_preset`, `alpha`, `mv_fov`, `seed`, `timeout`, `params_json`, `overrides`, `workflow_json`, `bootstrap_packs`, `all_glbs`.

Equivalent CLI invocation (uses the exact same singleton daemon & queue):
```powershell
uv run --directory "<COLAB_HUB_ROOT>" colab-hub submit-comfy3d `
  --prefix "asset_name" --out-dir "<TARGET_DIR>" `
  --image "<2X2_GRID_PNG>" --split-2x2 --grid-order "front,right,back,left" `
  --geom pixal3d_multiview --tex ultratex --tex-size 2048 --export-maps --wait
```

### Step 3: Wait for Completion (No 3-Minute Timeout)
`colab_submit_comfy3d` returns `job_id` immediately. Call `colab_job_wait(job_id="<JOB_ID>", timeout_s=90)`:
- If `completed` is `false` (still queuing, bootstrapping, or rendering), inspect `progress_msg` / `stdout_tail` and call `colab_job_wait` again until `completed` is `true`.
- Call `colab_job_cancel(job_id)` to cleanly abort a queued or running job.
- When `state == "succeeded"`, `result` already contains downloaded local paths: `primary_glb`, `highpoly_glb`, `qa_sheet`, `manifest`, `maps`, `metrics`, and `effective_params`.

### Step 4: Independent Visual QA
Generate a parameter-aware visual QA brief (for a fresh read-only subagent):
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

- **Verify geometry under 3D lighting before sign-off**: Inspect exported `.glb` files in Blender (`blender-equip-fitter` `render-qa` or cloud Cycles) rather than relying solely on ComfyUI `qa_sheet.png`; `RenderMesh` flat shading conceals pitting, hollow shells, and coarse faceting.
- **Calibrated defaults (double-blind L4 ablation winners)**: Keep default `UltraTex` (`distill=0.5, steps=4/6, sla_keep=40, blend_exp=2.5, orbit=4 + poles, 2K`) — disabling distill at `10/8` crushed dark armor shadows and took 2× longer with zero face gain, and `4K` doubled GLB size with warm-dark head drift. Keep `mv_fov=12°` for orthographic 4-view sheets, `tex_size=1024` for `voxel` PBR, and `refine=1024 (cfg=4.0)` for thin embossed shields (`1536³` runs on L4 at 14 GB / ~275s but is 2.5× slower without beating `1024` at 60k faces).
- **Remesh & Decimate safety**: Always keep `--remesh-smooth-iters 1` whenever `DecimateMesh` runs (`smooth_iters=0` degrades hard-surface bevels and can starve open-bottom bust QEM decimation at `res=768`). Never combine `--remesh-res 0` with `--faces > 0` on raw `TRELLIS.2`/`Pixal3D` geometry (shatters non-manifold triangles; validated by CLI).
- **Open-bottom busts & organic faces**: Pass `--remesh-fill 1.0 --remesh-qef false` when remeshing open-bottom busts or organic human skin. Lower `remesh_fill` caps wide bottoms into a solid volume (default `20.0` leaves a hollow double-walled shell with facial pitting); `remesh_qef=false` avoids dual-contouring creases on skin.
- **Hero characters (bald head/body split & silky face recipe)**: Generate a full-body 4-view plus a dedicated bald head close-up 4-view on pure `#FFFFFF` shadowless background with a clean horizontal mid-clavicle cut (`w/h ≈ 0.80–0.85`, ~12% top margin above the rounded ovoid crown) and bare uniform scalp skin (free of grey stubble shadows). Before uploading to `pixal3d_multiview`, inspect the zoomed `left`/`right` side-profile nasion silhouette and clean any stray far-side eyelashes or brow hairs protruding into the white background (side-silhouette protrusions cause visual-hull brow visor extrusions). Export the watertight high-poly white mesh (`--keep-highpoly --faces 0`), run `blender-equip-fitter` `smooth-sculpt`, then re-texture via `--geom mesh --tex ultratex --tex-size 2048 --export-maps` with gentle skin AO (`--params-json '{"ao_strength": 0.5, "ao_max_dist": 0.2}'`).
- **Standalone hair guide shells**: Author hair 4-views as a **thick, continuous matte-clay hair volume blockout mounted on a smooth featureless light-grey mannequin head** and remesh with `--remesh-fill 1.0 --remesh-smooth-iters 1`. Never feed paper-thin hollow dark wigs (`--remesh-fill 20` perforates thin walls into a sieve) or long-hair Front views that enclose a white face oval (`BiRefNet`/`Pixal3D` converts enclosed white face cutouts into solid ghost masks).
- **Multi-view left/right azimuth**: `pixal3d_multiview` takes anatomical left/right and automatically remaps `left`/`right` for UltraTex; `--geom mesh --tex ultratex` consumes `--extra-views` directly in UltraTex viewer-orbit convention (swap Pixal3D `left`/`right` filenames when reusing Pixal3D split views with `--geom mesh`).

---

## 4. Troubleshooting & Model-Pivot Playbook (Anti-Loop Guardrail)

**Anti-loop rule**: Do **not** blindly reroll seeds on the same model when QA fails. Allow at most **1 targeted parameter tweak** on the same model for a defect; if it persists (or is structural), fix the input image, route geometry through Blender, or switch model/pipeline immediately. Query dynamically via `comfy3d_client.py diagnose --symptom "<keyword>"`.

| Symptom (QA Defect) | Likely Root Cause | First Fix / Param Tweak | Switch Model / Pivot When Needed |
| :--- | :--- | :--- | :--- |
| **Pixal3D brow visor / bone spur / hat brim** *(frequent pitfall!)* | Side-profile far-side eyelashes, wispy hairs, or specks protruding into `#FFFFFF` are extruded by visual hulls | **0 retries on same image**: zoom into `left`/`right` profiles and erase stray eyelashes/hairs; keep subject scale consistent (`1/1.1` width) | Regenerate strict orthographic 4-view sheet, or fall back to single-view `trellis2` |
| **Thin shield/plate back holes** | `TRELLIS.2` O-Voxel open surface tears through very thin embossed backs | Switch to `--refine 1024` (`refine_cfg=4.0`, `--refine-steps 15,15,12` if under-converged) | Use `--tier hero` (`Direct3D-v3 1.1`). If passing `--normal`, use a **neutral grey matte clay render** — *never* a blue/purple tangent-space RGB normal map (breaks `DINOv3-ViT-H`) |
| **Clipped hair tips, blades, chains, spikes** | `BiRefNet-v2` at `1024px` erodes sub-pixel edges, or `qem` collapses thin tubes | `--bg-res 2048 --pad-factor 1.12 --decimate-mode midpoint` (`--grow-mask -2` for grey halos) | Export `--faces 0 --keep-highpoly` and author paper-thin hair/chains separately in Blender |
| **Bust facial pitting / hollow double shell / cranial faceting** | `remesh_fill=20.0` leaves open bottoms hollow; `qef=true` creases skin; `1536³` still shows `32³` faceting | `--remesh-fill 1.0 --remesh-qef false --remesh-smooth-iters 1 --faces 0 --keep-highpoly --crease-angle 65` | Run `blender-equip-fitter` `smooth-sculpt`, then re-texture via `--geom mesh --tex ultratex` |
| **Direct3D-v3 organic back bumps / helmet too slow** | `Direct3D-v3` adds spine noise on organics & slows `3.5×` (`~22.4 GB`) on thick helmets | Immediately set `--refine none` (max 1 try lowering `refine_cfg` to `2.5–3.0`) | Return to `--tier standard`, or use `--geom pixal3d_multiview --tex ultratex` for 4-view bosses |
| **Oily skin / plastic cloth glare / dark AO** | `ultratex_mr_lora=1.0` over-predicts specular sheen; `ao_max_dist=0.5` darkens armpits/eyes | `--ultratex-mr-lora 0.75` (`0.70–0.85`), `--ao-strength 0.5 --ao-max-dist 0.20 --ao-samples 64` | Keep `--tex-size 2048` (UltraTex generates `1024px` views internally; `4K` only upsamples & drifted heads warm-dark) |
| **Muddy metal / flat roughness separation** | Undistilled `10/8` crushes dark shadows; low `sla_keep` drifts views | Keep `distill=0.5, distill_mr=false, sla_keep=40, blend_exp=2.5`, bump `--ultratex-steps 4,8` (`--preset hq`) | If reference image is soft/heavily shadowed, regenerate flat-lit high-res concept art first |
| **Dark UV seams / finger bake bleed / AO speckle** | Tight padding bleeds mipmaps; wide cage shoots across narrow gaps; `32` AO samples speckle | `--uv-padding 6 --bake-cage-dist 0.015 --ao-samples 64` (`--override unwrap_mesh.weld_distance=0.001` for shattered UV islands) | Try `--uv-segmenter xatlas` or unwrap cleanly in Blender before `--geom mesh --tex ultratex` |
| **Heavy armor looks like painted spandex** | `--tier skin` projects onto smooth bare body with zero 3D relief (`SaveGLB` strips skinning) | **0 LoRA tweaks** — wrong pipeline | Switch to `--tier standard` (real 3D A-pose plate armor) + `blender-equip-fitter --slot armor_suit` |
| **Wrong/hallucinated back or L/R flip** | Single-view `TRELLIS.2` guesses backs; unswapped Pixal3D views fed into `--geom mesh` | Verify L/R naming (`Pixal3D`=anatomical, `UltraTex`=viewer-orbit); keep `mv_fov=12.0` | Switch single-view `trellis2` → `--geom pixal3d_multiview --tex ultratex` (~5 GB lower VRAM on L4) |
