---
name: colab-sfx
description: Use when generating short one-shot game sound effects (0.2-3s hits, slashes, footsteps, spells, UI clicks) on an isolated Google Colab T4/CPU runtime via stable-audio-open-small, or locally trimming leading/trailing silence and converting raw WAV/FLAC/OGG SFX into Godot 4 16-bit PCM WAV (3D mono / 2D stereo, 48kHz or native sample rate) via colab-hub's bundled toolkits/colab-sfx.
---

# Colab SFX CLI Reference (`toolkits/colab-sfx`)

Standalone toolkit for two decoupled branches:
- **Local DSP cleanup (`process`)**: Zero-FFmpeg (`numpy` + `scipy` + `soundfile`) silence trimming, DC/rumble high-pass (`25 Hz`), Godot channel conversion (`sfx_3d` Mono / `sfx_2d` Stereo), polyphase resampling (default `48000 Hz`, or `--keep-sample-rate`), and `-1.0 dBFS` peak normalization into `PCM_16` WAV. Works offline on Colab outputs and external libraries (Sonniss GDC, Kenney, Freesound).
- **Cloud batch generation (`colab/`)**: Drives `stabilityai/stable-audio-open-small` (~341M params, `steps=8`, `sampler_type="pingpong"`, `cfg_scale=1.0`, up to `11s`) or `stabilityai/stable-audio-open-1.0` on the `sfx` L4 pool managed by `colab-hub` MCP (`colab_submit_sfx` / `colab_job_wait`).

Invoke via the plugin's managed Python environment (`<COLAB_HUB_ROOT>` defaults to `~/.gemini/config/plugins/colab-hub`):
```powershell
$HUB = "$env:USERPROFILE\.gemini\config\plugins\colab-hub"
$PY  = "$HUB\.venv\Scripts\python.exe"
$CLI = "$HUB\toolkits\colab-sfx\client\sfx_client.py"
```

---

## Branch A: Local Silence Trimming & Godot WAV Conversion (Offline)

Run directly on any local directory (or `--in-file` / `--out-file`) without Colab or `HF_TOKEN`:

```powershell
# 3D world/combat SFX -> Mono, 48kHz, 16-bit PCM WAV, -1.0 dBFS peak
& $PY $CLI process `
  --in-dir "<RAW_DIR>" `
  --out-dir "<OUT_DIR>" `
  --profile sfx_3d `
  --sample-rate 48000 `
  --manifest "<OPTIONAL_JOBS_OR_RAW_MANIFEST_JSON>"

# 2D UI SFX preserving stereo and source sample rate (e.g. native 44100 Hz)
& $PY $CLI process `
  --in-dir "<RAW_UI_DIR>" `
  --out-dir "<OUT_UI_DIR>" `
  --profile sfx_2d `
  --keep-sample-rate
```

Key flags:
- `--profile sfx_3d|sfx_2d`: `sfx_3d` downmixes to Mono for Godot `AudioStreamPlayer3D`; `sfx_2d` keeps Stereo for UI `AudioStreamPlayer`. Pass `--force-profile` to ignore per-job manifest `profile` overrides.
- `--sample-rate 48000` (default) or `--keep-sample-rate`: matches Flow Music 48kHz WAV and desktop audio mixers by default; keep native 44.1kHz on demand.
- `--max-duration-sec <sec>`: optional hard cap with raised-cosine fade-out for models that emit stray late noise.
- `--recursive`: mirrors nested folder structure for external SFX libraries.

**Completion criterion**: Verify stdout JSON has `"ok": true` and inspect `process_report.json` in `<OUT_DIR>` for any `qc_flags` (`empty_or_too_quiet`, `trimmed_excessive_leading`, `capped_to_max_duration`, `mono_phase_cancellation`).

---

## Branch B: Isolated Colab Batch Generation + Pull-and-Process (via `colab-hub`)

### Prerequisites & Runtime Isolation
- **Bidirectional single-L4 co-hosting (`colab-hub`)**:
  - Defaults to **L4 GPU**, so `colab-sfx` and `colab-comfy3d` bidirectionally share the **exact same warm L4 machine** regardless of which one starts first (zero VM teardown, zero 3D weight re-download).
  - Before running SFX on a shared L4, `colab-hub` waits for any active 3D job, calls ComfyUI `POST /free` to flush VRAM (keeping models on NVMe disk), and executes SFX inside an isolated `/content/colab-sfx/.venv` (`--system-site-packages`, zero pip conflict with ComfyUI).
  - Pass `accelerator="T4"` for T4 or `accelerator="NONE"` to run on `sfx_cpu` (parallel to any GPU job).
- **Hugging Face gated license**: `stabilityai/stable-audio-open-small` requires accepting the Stability AI Community License (commercial use permitted under $1M annual revenue) and supplying a read-only `HF_TOKEN` via `~/.cache/huggingface/token`, explicit `hf_token_file`, or caller shell `HF_TOKEN` (forwarded transiently by `colab-hub` CLI/MCP without persisting on disk; cleaned up on Colab after job exit). Keep secrets out of git repos, CLI argv, and logs.

### Step 1: Prepare Job Manifest
Scaffold a starter manifest (or write custom JSON matching `manifests/rpg_combat_starter.json`):
```powershell
& $PY $CLI init-manifest --out "<LOCAL_MANIFEST_JSON>"
```
Each job entry sets `id`, `prompt`, `seconds_total` (`<= 11.0` for `small`), `variants` (default `3`), `profile` (`sfx_3d` | `sfx_2d`), `max_duration_sec`, and deterministic `seed`.

### Step 2: Submit Batch via `colab-hub` MCP (or CLI)
Call `colab_submit_sfx(...)` from `colab-hub` MCP:
```json
{
  "manifest_path": "C:\\path\\to\\sfx_jobs.json",
  "raw_dir": "C:\\path\\to\\raw_dir",
  "out_dir": "C:\\path\\to\\godot_wav_dir",
  "profile": "sfx_3d",
  "sample_rate": 48000
}
```
Optional fields: `model="stabilityai/stable-audio-open-1.0"`, `only="id1,id2"`, `hf_token_file`, `keep_sample_rate=true`, `force_profile=true`.

Equivalent CLI invocation:
```powershell
uv run --directory "$HUB" colab-hub submit-sfx `
  --manifest "<LOCAL_MANIFEST_JSON>" `
  --raw-dir "<LOCAL_RAW_DIR>" `
  --out-dir "<LOCAL_OUT_DIR>" --wait
```
`colab-hub` automatically syncs `colab-sfx` scripts, bootstraps `stable-audio-tools` if needed, runs `sfx_job_runner.py batch` detached (zero 3-minute timeout), downloads all raw WAV clips into `raw_dir`, and runs local `sfx_client.py process` into `out_dir` when `out_dir` is provided.

### Step 3: Wait & Inspect QC
Loop `colab_job_wait(job_id="<JOB_ID>", timeout_s=90)` until `completed` is `true`.

**Completion criterion**: Confirm `result.downloaded_count` matches expected clip variants, `result.process.ok` is `true`, review `qc_flags` in `<LOCAL_OUT_DIR>/process_report.json`, and stage audition candidates in a scratch directory before copying approved WAVs into the game project's `Assets/Audio/Sfx/` folder (Godot 4 generates `.wav.import` automatically).
