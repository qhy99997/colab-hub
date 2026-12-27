# colab-rig

Isolated cloud auto-rigging and neural skinning toolkit for `colab-hub`, powered by **SkinTokens (`TokenRig`)** (`VAST-AI-Research/SkinTokens`) running inside a dedicated Python 3.11 virtual environment (`/content/colab-rig/.venv`).

## Architecture Highlights

- **Strict Environment Isolation**: Installs into `/content/colab-rig/.venv` (Python 3.11 via `uv`) so `bpy>=4.2`, `transformers>=4.57`, and `diffusers>=0.35` never conflict with the co-hosted ComfyUI 3D stack or `colab-sfx` venv on the same L4 GPU runtime.
- **No Native Extension Compilation**: Excludes `spconv`, `torch_scatter`, `torch_cluster`, and `pyrender`. Attempts binary-only `flash-attn` wheel installation (`--only-binary=flash-attn`) and automatically falls back to a PyTorch native SDPA shim (`sdpa_shim.py`) when no prebuilt wheel matches the runtime ABI.
- **Dual Rigging Modes**:
  - `full`: End-to-end skeleton hierarchy + discrete SkinTokens autoregressive prediction (`--skeleton-cls auto|articulation|vroid|mixamo`), with bone-name backfill from `detokenize_output.joint_names` and optional `voxel_skin` anti-bleed postprocessing.
  - `skin_only`: Preserves the input asset's exact original skeleton (`joint_names`, `parents`, `lengths`, `matrix_local`, `matrix_basis`, `matrix_world`) without 256-level quantization drift, applying only AI-predicted neural skinning weights (top-4 normalized by default).
- **Texture & UV Integrity Verification**: Transfers rigging back onto the original high-resolution mesh (`--preserve-textures`, enabled by default) and audits pre/post GLB material, texture, image, and UV set counts in `<prefix>_rig_manifest.json`.
- **VRAM & Subprocess Cleanup**: Terminates the companion `bpy_server.py` process group and releases CUDA memory in `finally` blocks so the shared L4 machine returns cleanly to `comfy3d` or `sfx`.

## Colab Remote Entrypoints

```bash
# Check environment readiness without modifying packages
/content/colab-rig/.venv/bin/python /content/colab-rig/colab/bootstrap_rig.py --check-only

# Idempotent bootstrap (repo pin + deps + prebuilt flash-attn or SDPA fallback + public HF weights)
/content/colab-rig/.venv/bin/python /content/colab-rig/colab/bootstrap_rig.py

# Hardware, dependency, attention backend, and checkpoint cls introspection
/content/colab-rig/.venv/bin/python /content/colab-rig/colab/rig_job_runner.py doctor

# End-to-end rigging (preserving original PBR textures & top-4 skin weights)
/content/colab-rig/.venv/bin/python /content/colab-rig/colab/rig_job_runner.py run \
  --input /content/colab-rig/jobs/job1/character.glb \
  --out-dir /content/colab-rig/output/job1 \
  --prefix character \
  --mode full \
  --skeleton-cls auto

# Skin-only neural weighting on an existing rigged skeleton (exact bone preservation)
/content/colab-rig/.venv/bin/python /content/colab-rig/colab/rig_job_runner.py run \
  --input /content/colab-rig/jobs/job2/character_53bones.glb \
  --out-dir /content/colab-rig/output/job2 \
  --prefix character_skin \
  --mode skin_only
```

## Offline Tests

```powershell
uv run --no-sync pytest -v toolkits/colab-rig/tests/test_colab_rig.py
```
