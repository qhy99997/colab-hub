# Colab ComfyUI 3D Asset Generation Toolkit (`toolkits/colab-comfy3d`)

Standalone cloud-GPU 3D asset generation toolkit and AI Agent skill built on **ComfyUI Core Native 3D (`0.50+`)** running headless on Google Colab **NVIDIA L4 (24 GB VRAM)**. Completely decoupled from any game workspace so generated `.glb` assets, 6-view QA sheets, and JSON manifests can feed into any downstream Blender / engine pipeline.

---

## 1. Directory Structure

```text
toolkits/colab-comfy3d/
├── README.md                          # Architecture, empirical benchmarks, CLI usage, QA & wearability spec
├── colab/
│   ├── bootstrap_comfy3d.py           # Idempotent Colab installer, parallel HF model puller & headless ComfyUI launcher (+ optional --ui-tunnel)
│   ├── image_hygiene.py               # Pure-CPU transparent PNG Alpha Hygiene & 4-view turnaround preflight inspection
│   ├── workflow_composer.py           # Declarative workflow graph composer shared by cloud & local CLIs
│   └── colab_job_runner.py            # Colab-side single-command executor (doctor | run | batch), QA/compare stitcher, trimesh metrics & manifest writer
├── workflows/
│   ├── trellis2_draft.json            # Fast 512^3 white-mesh prototyping (~2.5s warm)
│   ├── trellis2_prod.json             # TRELLIS.2 1024^3 + GPU Remesh/QEM/UV + Voxel PBR/Normal/AO
│   ├── trellis2_ultratex.json         # Unified TRELLIS.2 white -> GPU Normal/AO Bake -> UltraTex 2K PBR (default clean hard-surface pipeline, ~45s warm)
│   ├── hero_pipeline.json             # Unified TRELLIS.2 white -> Direct3D-v3 1.1 (512->1024) -> 2K Normal/AO Bake -> UltraTex 2K PBR (~50-65s warm)
│   ├── direct3d_v3_refine.json        # Standalone Direct3D-v3 1.1 white-mesh refiner
│   ├── ultratex_pbr.json              # Standalone UltraTex 2K PBR on existing UV mesh (ideal for pre-rigged humanoid armor template reskinning)
│   └── pixal3d_multiview.json         # Pixal3D MultiView INT8 (4-view turnaround -> 3D mesh)
├── client/
│   └── comfy3d_client.py              # Local CLI: sync-runtime, upload, download, download-manifest, qa-brief, build, run
└── tests/                             # Offline unit tests (zero GPU required)
```

---

## 2. How AI Agents Call This Service

This tool is designed for **zero-boilerplate AI Agent operation** via three layers:

1. **Global Progressive-Disclosure Skill**: Bundled inside the `colab-hub` plugin at `skills/colab-comfy3d/SKILL.md`. Every Antigravity conversation in any workspace automatically discovers it on demand without bloating context when 3D work is not active.
2. **Thin Local CLI (`client/comfy3d_client.py`)**: Handles authenticated Colab proxy file transfers (`sync-runtime`, `upload`, `download`, `download-manifest`) and slot-specific QA prompt generation (`qa-brief`), avoiding base64 payloads inside tool calls.
3. **Single-Command Cloud Orchestrator (`colab/colab_job_runner.py`)**: Replaces verbose inline scripts inside `google-colab` MCP `execute_code` with deterministic JSON-returning commands (`doctor`, `run`, `batch`), automatic RGBA alpha detection, automatic 6-view labeled QA sheet stitching, and fast `trimesh` geometry metrics.

### End-to-End Agent Loop
```text
list_runtimes / create_runtime (L4)
  -> local:  comfy3d_client.py sync-runtime
  -> colab:  colab_job_runner.py doctor  (run bootstrap_comfy3d.py if fresh VM)
  -> local:  comfy3d_client.py upload    (concept PNG / normal map / rigged template GLB)
  -> colab:  colab_job_runner.py run --pipeline prod_ultratex|hero|... (or batch)
  -> local:  comfy3d_client.py download-manifest  (pulls .glb + 6-view QA sheet + manifest.json)
  -> local:  comfy3d_client.py qa-brief --slot weapon_1h ...
  -> agent:  spawn BRAND-NEW independent Visual QA subagent to approve or request re-run
```

---

## 3. Architecture & Runtime Principles

### 3.1 Zero-Compilation, Zero-Token Native ComfyUI Stack
All pipelines run on **ComfyUI 0.50+ native core nodes** (`Python 3.13 + PyTorch 2.14+cu130 + Triton 3.8 + comfy-kitchen 0.2.45` on Colab L4) with **zero third-party CUDA compilation** and **zero Hugging Face tokens required** (every repo below is `gated=False`):

| Pack (`--packs`) | Hugging Face Repos (`gated=False`) | Size | Role |
| :--- | :--- | :---: | :--- |
| `core` | `Comfy-Org/TRELLIS.2`, `Comfy-Org/BiRefNet-v2` | ~9.1 GB | Primary MIT-licensed image-to-3D (`trellis_2_int8_convrot` + BF16 VAEs + DINOv3-L + BiRefNet-v2 fallback) |
| `ultratex` | `Comfy-Org/UltraTex` | ~12.7 GB | 2K multi-view PBR texturing (`flux-2-klein-base-9b_int8_convrot` + Distill/Albedo/MetRough LoRAs + FP32 VAE + precomputed empty prompt—no 8B text encoder needed) |
| `refine` | `Comfy-Org/Direct3D-v3` | ~4.8 GB | White-mesh geometry refinement (`direct3d_v3_1.1_512/1024_int8_convrot` + DINOv3-H; ideal with clay/normal maps) |
| `refine1536` | `Comfy-Org/Direct3D-v3` | +1.6 GB | Optional 1536^3 ultra-high-res geometry stage |
| `multiview` | `Comfy-Org/Pixal3D` | ~6.8 GB | 4-view turnaround image-to-3D (`pixal3d_multiview_int8_convrot`, reuses TRELLIS.2 VAEs) |
| `pixal3d` | `Comfy-Org/Pixal3D` | ~6.8 GB | Single-image pixel-aligned 3D (`pixal3d_int8_convrot` + `dino_v3_L_naf_fp32`, reuses TRELLIS.2 VAEs) |

### 3.2 Three-Layer Reuse & Warm-Session Policy
- **Layer 1 — Scripts & Workflows**: Versioned locally in `toolkits/colab-comfy3d/` and synced to any Colab VM in ~15 seconds via `sync-runtime`.
- **Layer 2 — Compiled CUDA Wheels**: Not required by the native stack. Only if an external compiled extension is ever added should its `.whl` files (~100–300 MB) be cached locally; never compress and upload a multi-GB Python environment over home broadband.
- **Layer 3 — Model Weights**: Pulled directly from Hugging Face inside Google's datacenter via `bootstrap_comfy3d.py` (4 parallel `hf_transfer` workers, ~200–356 MB/s, ~1–2 minutes for all 33.5 GB).
- **Warm Runtime Reuse**: Keep the Colab L4 runtime alive across active work blocks so consecutive runs hit warm weights (~3–50 s/asset); delete the runtime only when finishing a production block.

### 3.3 Hardware Precision & Empirically Tuned Parameters (NVIDIA L4, `sm_89`)
- **Mixed-Precision Policy**: `int8_convrot` weights on all diffusion backbones + unquantized `bf16` / `fp32` VAEs to preserve thin edges, crease sharpness, and clean UVs.
- **Hardware Attention Acceleration**: `ModelAttentionBackend = comfy kitchen attention` (INT8 attention on Ada Lovelace) for `TRELLIS.2`, `Pixal3D`, and `Direct3D-v3`; `BlockSparseAttention (sla, keep_percent=40, exact_kv_and_rows)` for `UltraTex`.
- **Double-Blind Multi-Workflow Ablation Verdict** (30 controlled runs on NVIDIA L4, rendered via cloud Blender 4.2.9 Cycles OPTIX and blind-ranked by 4 zero-context independent QA reviewers):
  - **`UltraTex` Sweet Spot (Locked Default)**: `distill=0.5, steps=4/6, sla_keep=40.0, blend_exp=2.5, orbit=4 + top & bottom, 2K`. Raised hard-surface shield blind score from `7.3 -> 8.9` (+1.6 pts) at identical speed (~55s) and tied `#1 (8.0)` on organic heads; undistilled `10/8` scored worse (`5.2`) on dark metal armor and took 2× longer, while `4K` doubled GLB size with warm-dark head shift (`7.1`). Note `UltraTexConditioning` strictly accepts `4` side views or `6` canonical views (`orbit=4` + poles); `orbit=6/8` is rejected.
  - **`TRELLIS.2` Remesh & `Voxel PBR`**: Keep `remesh_smooth_iters=1` whenever `DecimateMesh` runs (`res=768, smooth=1, qef=True` scored `8.6`, near-tied with `res=512` at `8.5`; dropping `smooth_iters` to `0` fell to `6.0`; skipping remesh `res=0` + `DecimateMesh` shattered the mesh at `1.0`). `Voxel PBR` `1K` and `2K` tied visually (`7.8 = 7.8`), keeping `common` at `1024`.
  - **`Pixal3D MultiView`**: `mv_fov=12°` (locked default) scored `#1 (7.2)` over `20° (6.5)` and `15° (5.4)` with zero extra cost. Avoid `res=768 + smooth_iters=0 + DecimateMesh` on open-bottom busts (collar noise starves QEM decimation); export `--faces 0 --keep-highpoly` and run local `blender-equip-fitter` `smooth-sculpt` to erase `32³` cranial faceting.
  - **`Direct3D-v3 1.1` (`1024` vs `1536³`)**: On thin embossed shields, `1024 (cfg=4.0)` scored `#1 (8.6, 109.6s, 8.9 GB)` — repairing `TRELLIS.2` back holes (`4.5`) and beating `1536³ (8.3, 275.1s, 14.1 GB)` at 2.5× speed (`cfg=3.0` softened details to `7.1`). On bald heads, `1536³` still left cranial faceting (`5.2`), confirming `smooth-sculpt` (`8.0`) as the superior organic path.
  - **Neutral QA Background**: Standardized 6-view QA sheets render on `#484852` mid-grey (instead of near-black `#222228`) so dark leather grips and blackened iron silhouettes remain crisp during visual inspection.

---

## 4. Code-Enforced Asset Quality Tiers (`--tier`) & L4 Benchmarks

Prefer passing `--tier draft | common | standard | hero | skin` to `colab_job_runner.py run` (or `comfy3d_client.py build`). Every tier automatically sets the pipeline, cloud face count, and texture resolution while still allowing explicit overrides (`--faces`, `--tex-size`, `--pipeline`, `--multiview`, `--preset`).

| Tier (`--tier`) | Auto Pipeline | Default Cloud Faces / Tex | Measured L4 Time (Cross-Category) | Peak VRAM | Empirically Verified Best Use |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `draft` | `draft` (512³ white) | `15k` / — | **2.5 s** (warm) | ~18.0 GB* | Instant silhouette & seed screening |
| `common` | `prod` (`TRELLIS.2` 1024³ + Voxel PBR) | `20k` / `1K` | **42 s** (monster) · **129 s** (cold helmet) | **9–15 GB** | Distant/background props, barrels, rocks, crates, dense low-detail fodder |
| `standard` *(default winner)* | `prod_ultratex` (`TRELLIS.2` white → `UltraTex` 2K PBR) | `30k` / `2K` | **45 s** (sword) · **65 s** (monster) · **75 s** (armor) · **84 s** (helmet) | **16.5–20.8 GB** | **Proven default across ALL main assets**: weapons, helmets, shields, pauldrons, organic monsters/bosses, and 3D A-pose heavy armor suits |
| `hero` | `hero` (`TRELLIS.2` → `Direct3D-v3 1.1` → `UltraTex` 2K PBR) | `45k` / `2K` | **50–90 s** (thin sword) · **155 s** (relief shield) · **297 s** (thick helmet) | **20.7–22.4 GB** | **Selective hard-surface relief use (COLOR image only)**: deeply embossed shields/plaques where `TRELLIS.2` punches holes through thin backs. *Avoid on organic monsters (back bump noise), routine thick helmets (3.5× slower, near-OOM), and do NOT pass tangent-space `--normal` maps into Direct3D-v3.* |
| `multiview` *(4-view turnaround)* | `pixal3d_multiview` → 4-view `ultratex` (`extra_views=on`) | `30k` / `2K` | **155.5 s** (`77 s` geom + `78.5 s` PBR) | **14.0 GB** | **Bosses, hero units & asymmetric/back-detailed characters** with 2×2 orthographic turnarounds: 5 GB lower VRAM than `standard` and much richer side/back weathered PBR. *(Generate protruding diagonal back props separately via `--slot back_prop`.)* |
| `skin` | `ultratex` (UV-preserving 2K PBR) | *(template UV)* / `2K` | **47 s** | **13.3 GB** | **Tight zero-relief layers only** (undersuits, cloth tunics, skin/tattoos) on clean anatomical-UV meshes; *do not use for layered heavy plate armor* (fails with painted-spandex flatness; use `--tier standard` + `blender-equip-fitter --slot armor_suit` instead) |

### Cross-Category Empirical Benchmark Verdict (Independent Fresh-Subagent Blind QA)
Tested end-to-end across **6 distinct asset categories** (`1H Sword`, `Closed Knight Helmet`, `Organic Crypt Gargoyle Monster`, `Full Heavy Plate Armor`, `Embossed Relief Shield`, `Asymmetric 4-View Relic Golem`) on `NVIDIA L4 (23,034 MiB VRAM, sm_89)`, `ComfyUI 0.50.0`:
- **Closed Helmet**: `standard` (**84.1 s**, `PASS`) won decisively over `common` (muddy 1K textures, `PASS WITH NOTES`) and `hero` (**296.8 s / 22.4 GB VRAM**, `PASS` — Direct3D-v3 sparse voxel attention slows 3.5× on thick solid volumes for only tiny side-pivot polish).
- **Organic Monster**: `standard` (**64.7 s**, `PASS`) beat BOTH `common` (42.1 s, soft teeth/eyes, `PASS WITH NOTES`) and `hero` (128.9 s, `PASS WITH NOTES` — Direct3D-v3 degraded the back with barnacle-like spine bumps and still left thin dangling wrist chains fused).
- **Embossed Relief Shield & `--normal` Test**: `hero` fed the **clean color image** (**154.7 s**, `PASS WITH NOTES`) beat `standard` (`FAIL` — TRELLIS.2 punched two torn holes behind the skull horns through the thin shield back!). Injecting a pixel-aligned tangent-space RGB normal map via `--normal` (**138.6 s**) gave **zero relief improvement** and added minor front/back regressions because `Direct3D-v3`'s DINOv3-ViT-H encoder expects natural shaded RGB imagery. **Do not feed tangent-space normal maps into Direct3D-v3**; use them directly in Blender PBR/displacement instead.
- **4-View `--multiview` (`Pixal3D MultiView` + 4-View `UltraTex`, 155.5 s, 14.0 GB VRAM)**: Beat single-view `standard` (`94.1 s, 19.0 GB`) on asymmetric/back-detailed characters with **zero left/right swap**, **5 GB lower VRAM**, far crisper 6-view cracked stone/bronze weathering, and true 3D back-prop reconstruction (`PASS WITH NOTES`; keep protruding diagonal back props as separate `--slot back_prop` assets to avoid spine-centering fusion).
- **Full Heavy Plate Armor**: `--tier skin` on an inflated body mesh **FAILED** (`47.4 s`, painted-spandex flatness, Smart-UV muddiness, and ComfyUI `SaveGLB` strips glTF skinning); generating real 3D A-pose plate armor via `--tier standard` (**75.3 s**, `PASS WITH NOTES`) + Blender `armor_suit` auto-rigging passed multi-pose deformation QA (`PASS WITH NOTES`) and supports `--split-parts` 4-piece mix-and-match export (`chest`, `gloves`, `legs`, `boots`).

*\*Warm VRAM includes other cached models remaining resident in L4 VRAM under ComfyUI's dynamic memory manager; cold standalone `TRELLIS.2` peaks at 9.0 GB.*

---

## 5. Nano Banana 3 Native Channel Integration

1. **RGBA Transparent PNG Auto-Bypass (`--alpha auto`)**: Both `colab_job_runner.py` and `comfy3d_client.py` inspect PNG alpha channels (`min_alpha < 250`). Transparent PNGs automatically bypass `BiRefNet-v2` and feed `InvertMask(LoadImage[1])` directly into all mask consumers (verified zero tip-cut or halo artifacts).
2. **Multi-Layer Set Decomposition**: Generate a matching dark-fantasy equipment set sheet in Nano Banana 3, decompose into separate transparent layers (helmet, pauldron, shield, weapon), and process them together via `colab_job_runner.py batch`.
3. **Aligned Surface Normal Maps (PBR / Blender Only — NOT Direct3D-v3)**: Empirical A/B testing proved that passing tangent-space RGB normal maps (`--normal`) into `Direct3DV3Conditioning` gives zero geometric relief gain and adds minor artifacts because `DINOv3-ViT-H` expects shaded RGB inputs. Use Nano Banana 3 normal maps directly as Blender/Godot PBR material normal maps or displacement maps instead.

---

## 6. Character Equipment Assembly & Wearability Specification

Enforce this end-to-end contract across 2D concept generation, cloud 3D generation, local Blender normalization, and engine attachment:

1. **Canonical Reference Mannequin**: Anchor all equipment scaling and clearance tests on a single project reference mannequin (`standard_humanoid_ref.glb`, `1.80 m` height) defining exact sockets for `Hand_R`, `Hand_L`, `Forearm_L`, `Head`, `Shoulder_L`, `Shoulder_R`, and `Spine_Upper`.
2. **Handheld Weapons**: Require strictly orthographic vertical 2D framing (grip straight down, blade tip straight up, 12–15% margins, zero tilt). Normalize in Blender to physical length targets (`1H sword 1.05 m`, `2H greatsword 1.55 m`, `staff 1.85 m`), check grip diameter (`2.8–4.2 cm`), align `+Y` toward tip and `+Z` primary edge forward, and snap origin/pivot to **palm grip center**.
3. **Shields**: Orthographic front view; scale to diameter budget (`~0.72–0.95 m`); snap pivot to **rear forearm-strap contact center**.
4. **Helmets & Headgear**:
   - **Full closed helmets**: Scale shell +8–12% over standard head envelope; **hide base character head/hair submeshes at runtime** (100% zero clipping).
   - **Open/half helmets**: Enforce `1–2 cm` inner clearance cavity around the reference head shell.
5. **Pauldrons & Back Props**: Generate one side cleanly and mirror in Blender for symmetric pairs; align pivot to outer acromion contact point with `10°–15°` outward clearance angle; never generate solid static AI capes.
6. **Full-Body Deforming Armor (Plate / Layered / Leather Suits)**:
   - **Empirically verified primary track (Heavy/Layered Armor)**: Generate a headless, symmetrical standing A-pose 3D armor suit via **`--tier standard`** (`TRELLIS.2` + `UltraTex` 2K PBR, ~75 s) with real 3D gorget, pauldrons, cuirass, belt, tassets, and greaves, then auto-rig it directly onto the 53-bone humanoid skeleton using `blender-equip-fitter --slot armor_suit` (pose-matched `DATA_TRANSFER`, Dual Quaternion bind-pose retargeting, collapsed gauntlet fingers, integrated dark mail neck liner, and runtime `Body` submesh hiding).
   - **Tight Zero-Relief Undersuits Only (`--tier skin`)**: Reserve `UltraTex` direct projection strictly for form-fitting cloth tunics, undersuits, or skin/tattoo maps on clean anatomical-UV meshes; never project layered heavy plate onto a bare body template (causes painted-spandex flatness and ComfyUI `SaveGLB` strips glTF skinning).
7. **Automated Multi-Pose Wear-Test**: After Blender calibration, mount processed assets onto `standard_humanoid_ref.glb` and render a 4-panel wear-test sheet (45°–55° gameplay top-down Idle + Attack/Raised-Arm Swing + Front close-up + Side close-up) for independent QA review.

---

## 7. Mandatory Fresh-Subagent Independent Visual QA Protocol

Every 6-view 3D generation sheet and every post-Blender wear-test sheet **must be reviewed by a brand-new, independent read-only visual QA subagent**:
- Never self-approve renders in the generating conversation.
- Always spawn a new QA subagent per review round (no shared generation history).
- Generate slot-specific QA prompts via `comfy3d_client.py qa-brief --concept ... --qa-sheet ... --slot <slot> --manifest ...`.
- Only promote assets rated `PASS` (or resolved `PASS WITH NOTES`) downstream.

---

## 8. CLI Quick Reference (`pwsh`)

```pwsh
# 1. Sync scripts & workflows to a Colab runtime
uv run python toolkits/colab-comfy3d/client/comfy3d_client.py sync-runtime `
  --colab-url "<COLAB_URL>" --token "<COLAB_TOKEN>"

# 2. Upload input concept image (or rigged template .glb)
uv run python toolkits/colab-comfy3d/client/comfy3d_client.py upload `
  --colab-url "<COLAB_URL>" --token "<COLAB_TOKEN>" `
  --local .\sword_rgba.png `
  --remote content/ComfyUI/input/sword_rgba.png

# 3. Download GLB + 6-view QA sheet + manifest from completed Colab job
uv run python toolkits/colab-comfy3d/client/comfy3d_client.py download-manifest `
  --colab-url "<COLAB_URL>" --token "<COLAB_TOKEN>" `
  --remote-manifest content/ComfyUI/output/3d/iron_sword_manifest.json `
  --out-dir .\output\iron_sword

# 4. Generate strict slot-aware prompt for a fresh QA subagent
uv run python toolkits/colab-comfy3d/client/comfy3d_client.py qa-brief `
  --concept .\sword_rgba.png `
  --qa-sheet .\output\iron_sword\iron_sword_qa_sheet.png `
  --slot weapon_1h `
  --manifest .\output\iron_sword\iron_sword_manifest.json
```
