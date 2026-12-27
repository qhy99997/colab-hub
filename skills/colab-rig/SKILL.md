---
name: colab-rig
description: Use when automatically rigging 3D character or creature meshes (.glb/.fbx/.obj) or predicting AI neural skinning weights for an existing skeleton on Google Colab L4 GPUs using SkinTokens (TokenRig) via the unified colab-hub MCP scheduler (`colab_submit_rig` / `colab_job_wait`) and its bundled `toolkits/colab-rig` toolkit.
---

# Colab Rig Workflow Reference (`toolkits/colab-rig`)

Cloud AI auto-rigging and neural skinning powered by **SkinTokens (`TokenRig`)** (`VAST-AI-Research/SkinTokens`, MIT license, public Hugging Face weights with no `HF_TOKEN` required).

## Runtime Isolation & Shared L4 Co-Hosting

- **Three-way single-L4 co-hosting**: The `rig` pool targets an L4 GPU (`idle_ttl_sec=900`) and automatically shares the warm L4 runtime with `comfy3d` and `sfx` when `max_concurrent_gpus == 1`.
- **VRAM handoff without dropping caches**: Before executing rigging on a shared L4, `colab-hub` calls ComfyUI `POST /free` to flush VRAM while keeping downloaded 3D weights intact on NVMe disk.
- **Isolated Python 3.11 venv**: Runs strictly inside `/content/colab-rig/.venv` (created via `uv venv --python 3.11`) so `bpy>=4.2`, `transformers>=4.57`, and `diffusers>=0.35` never conflict with ComfyUI or `colab-sfx`.
- **Zero source compilation**: Never installs `spconv`, `torch_scatter`, `torch_cluster`, or `pyrender`. Attempts prebuilt `flash-attn` wheels (`--only-binary=flash-attn`) and falls back automatically to the built-in PyTorch SDPA shim (`sdpa_shim.py`) when no matching wheel exists.

---

## Asset-Class Recommended Parameters

### 1. Bare / Minimal-Clothing Humanoid Base Body (Hybrid Exact-53-Bone Skinning)
When the character already has an exact 53-bone MPFB / Godot humanoid armature (for example from local `blender-equip-fitter direct-rig`) and needs AI neural skinning without disturbing joint coordinates:
```json
{
  "input_path": "C:\\path\\to\\hero_53bones.glb",
  "out_dir": "C:\\path\\to\\rig_out",
  "prefix": "hero_skin",
  "mode": "skin_only",
  "skeleton_cls": "auto",
  "preserve_textures": true,
  "voxel_postprocess": true,
  "max_influences": 4
}
```
`mode="skin_only"` preserves 100% of the input skeleton (`joint_names`, `parents`, `lengths`, `matrix_local`, `matrix_basis`) without 256-level quantization drift and transfers only top-4 normalized predicted weights.

### 2. Clothed Character / Multi-Layer Outfit / Skirt / Cape
For unrigged humanoid characters with outfits or layered accessories:
```json
{
  "input_path": "C:\\path\\to\\clothed_character.glb",
  "out_dir": "C:\\path\\to\\rig_out",
  "prefix": "clothed_hero",
  "mode": "full",
  "skeleton_cls": "vroid",
  "preserve_textures": true,
  "voxel_postprocess": true,
  "max_influences": 4
}
```
If the active checkpoint does not list `"vroid"` in `cls_token_id`, `rig_job_runner.py` logs a warning in `<prefix>_rig_manifest.json` and falls back to `"articulation"`, which local `rig-normalize` can still remap topologically.

### 3. Non-Humanoid Creature / Quadruped / Monster
For arbitrary non-humanoid anatomy:
```json
{
  "input_path": "C:\\path\\to\\quadruped_monster.glb",
  "out_dir": "C:\\path\\to\\rig_out",
  "prefix": "beast",
  "mode": "full",
  "skeleton_cls": "articulation",
  "preserve_textures": true,
  "voxel_postprocess": true,
  "max_influences": 4,
  "seeds": [42, 101]
}
```

---

## Submission & Polling

### Via `colab-hub` MCP
1. Call `colab_submit_rig(...)` — returns `job_id` immediately.
2. Loop `colab_job_wait(job_id="<JOB_ID>", timeout_s=90)` until `completed` is `true`.
3. Inspect `result.manifest` (`<prefix>_rig_manifest.json`) for `attention_backend`, `joint_count`, `bone_names`, `has_textures`, `integrity` (before/after materials, textures, images, UV layers), and `warnings`.

### Via CLI
```powershell
$HUB = "$env:USERPROFILE\.gemini\config\plugins\colab-hub"
uv run --directory "$HUB" colab-hub submit-rig `
  --input "C:\path\to\character.glb" `
  --out-dir "C:\path\to\rig_out" `
  --prefix character `
  --mode full `
  --skeleton-cls auto `
  --wait
```

---

## Handoff to Local `blender-equip-fitter`

After downloading `<prefix>_rigged.glb`, run local normalization, optional 5-finger wrist swap, 8-region semantic body partitioning, and quantitative auditing:

```powershell
# Humanoid: normalize facing/height, remap VRoid/Mixamo/anonymous bones to 53-bone mpfb_game_engine, partition 8 submeshes
python "C:\Users\12050\Documents\tools\blender-equip-fitter\client\equip_fitter.py" rig-normalize `
  --input "C:\path\to\rig_out\character_rigged.glb" `
  --output "C:\path\to\rig_out\character_godot.glb" `
  --target-profile mpfb_game_engine `
  --height 1.72 `
  --partition-body

# Non-humanoid monster: preserve predicted bone hierarchy while normalizing ground contact and top-4 weights
python "C:\Users\12050\Documents\tools\blender-equip-fitter\client\equip_fitter.py" rig-normalize `
  --input "C:\path\to\rig_out\beast_rigged.glb" `
  --output "C:\path\to\rig_out\beast_godot.glb" `
  --target-profile keep

# Quantitative skinning & deformation audit
python "C:\Users\12050\Documents\tools\blender-equip-fitter\client\equip_fitter.py" rig-audit `
  --input "C:\path\to\rig_out\character_godot.glb" `
  --checks islands,weights,mirror,scan `
  --shots 6 `
  --out-dir "C:\path\to\rig_out\audit"
```

---

## Troubleshooting

- **Missing textures or UV layers warning in manifest**: Inspect `manifest.integrity.before` vs `manifest.integrity.after`. Ensure `--preserve-textures` is enabled (default) and verify the source GLB contains valid packed images and `TEXCOORD_0`.
- **Unsupported `skeleton_cls` warning**: Check `doctor` output `supported_cls` (introspected directly from the checkpoint's `tokenizer_config.cls_token_id`). Use `"auto"` or `"articulation"` and let local `rig-normalize` remap bone names.
- **`mode="skin_only"` rejected**: Verify the input `.glb` already contains an armature with valid bones and weights.
- **Slow first run**: Cold bootstrap creates `/content/colab-rig/.venv`, clones pinned `SkinTokens`, installs pure-Python/wheel deps, and caches public checkpoints to `/content/SkinTokens/`. Subsequent jobs on the same warm L4 skip bootstrap and start inference directly.
