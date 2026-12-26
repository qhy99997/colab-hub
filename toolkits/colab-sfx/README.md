# colab-sfx

短音效（One-Shot SFX）批量生成与 Godot 4 规格 WAV 本地后处理工具链，由两个解耦部分组成：

1. **Colab 批量生成端（`colab/`）**：在独立的 Google Colab T4 GPU 或 CPU 运行时上驱动 `stabilityai/stable-audio-open-small`（341M 参数，8 步扩散，支持可选切换 `stabilityai/stable-audio-open-1.0`），按任务清单批量生成多变体原始 WAV。
2. **本地后处理与同步端（`client/`）**：纯 Python DSP（`numpy` + `scipy` + `soundfile`，处理 WAV/FLAC/OGG 无需安装 `ffmpeg`），自动完成去直流与超低频杂音、首尾静音裁剪、微淡入淡出防爆音、声道转换（`sfx_3d` 单声道 / `sfx_2d` 立体声）、多相重采样（默认 `48000 Hz`，支持 `--keep-sample-rate` 保留原生采样率）与峰值归一化，最终输出 Godot 4 可直接导入的 `16-bit PCM WAV` 与 `process_report.json`。

---

## 环境初始化

```powershell
uv sync --dev
uv run pytest -v toolkits/colab-sfx/tests/
```

---

## 用法一：仅本地清洗外部素材库（Sonniss GDC / Kenney / Freesound / 已有 WAV）

无需 Colab 或 Hugging Face Token，直接把任意本地音频目录洗成 Godot 规格 16-bit PCM WAV：

```powershell
# 3D 空间音效（单声道、48kHz、-1 dBFS、自动裁首尾静音）
uv run python toolkits/colab-sfx/client/sfx_client.py process `
  --in-dir .\raw_sfx `
  --out-dir .\godot_sfx `
  --profile sfx_3d `
  --sample-rate 48000

# 2D UI 音效（保留立体声、保留原生采样率）
uv run python toolkits/colab-sfx/client/sfx_client.py process `
  --in-dir .\raw_ui `
  --out-dir .\godot_ui `
  --profile sfx_2d `
  --keep-sample-rate
```

---

## 用法二：Google Colab 批量文生短 SFX + 本地自动清洗

### 前置条件（Hugging Face 门控模型授权）

1. 登录 Hugging Face 并访问 [stabilityai/stable-audio-open-small](https://huggingface.co/stabilityai/stable-audio-open-small)，同意 **Stability AI Community License**（年总营收低于 100 万美元可免费商用）。
2. 创建只读权限的 Hugging Face Access Token（`hf_...`），在 Colab 运行时中通过 `HF_TOKEN` 环境变量或受保护 Token 文件提供（切勿提交至版本库）。
3. **运行时隔离**：使用独立的 Colab T4 GPU（约 3～4 GB 显存，单条 0.5～1.5 秒）或独立 Colab CPU 运行时，避免与正在执行 3D 生成任务的运行时混用。

### 标准执行步骤

1. **生成示例任务清单**：
   ```powershell
   uv run python toolkits/colab-sfx/client/sfx_client.py init-manifest `
     --out .\.scratch\sfx_jobs.json
   ```
2. **同步脚本并上传任务清单到独立 Colab 运行时**：
   ```powershell
   uv run python toolkits/colab-sfx/client/sfx_client.py sync-runtime `
     --colab-url "<URL>" --token "<TOKEN>"

   uv run python toolkits/colab-sfx/client/sfx_client.py upload `
     --colab-url "<URL>" --token "<TOKEN>" `
     --local .\.scratch\sfx_jobs.json `
     --remote "content/colab-sfx/sfx_jobs.json"
   ```
3. **在 Colab 运行时安装依赖并批量生成**（通过 `colab-hub` MCP 或 `colab-hub exec`）：
   ```python
   import subprocess
   print(subprocess.check_output(["python3", "/content/colab-sfx/colab/bootstrap_sfx.py"], text=True))
   print(subprocess.check_output(["python3", "/content/colab-sfx/colab/sfx_job_runner.py", "doctor"], text=True))
   print(subprocess.check_output([
       "python3", "/content/colab-sfx/colab/sfx_job_runner.py", "batch",
       "--manifest", "/content/colab-sfx/sfx_jobs.json",
       "--out-dir", "/content/colab-sfx/output/rpg_combat_starter",
   ], text=True))
   ```
4. **一键拉取并清洗为 Godot 规格 WAV**：
   ```powershell
   uv run python toolkits/colab-sfx/client/sfx_client.py pull-and-process `
     --colab-url "<URL>" --token "<TOKEN>" `
     --remote-manifest "content/colab-sfx/output/rpg_combat_starter/rpg_combat_starter_raw_manifest.json" `
     --raw-dir .\.scratch\sfx_raw\rpg_combat_starter `
     --out-dir .\.scratch\sfx_out\rpg_combat_starter
   ```

---

## Godot 4 规格说明

- **编码格式**：`16-bit PCM WAV`，Godot 4 默认导入为非循环未压缩 PCM，播放短 SFX 零解码延迟。
- **声道**：`sfx_3d` 强制单声道（供 `AudioStreamPlayer3D` 正确执行空间衰减与方位定位）；`sfx_2d` 保留立体声（供 UI `AudioStreamPlayer`）。
- **采样率**：默认 `48000 Hz`，与 Flow Music 输出和桌面端声卡混音率对齐；支持 `--sample-rate 44100` 或 `--keep-sample-rate`。
- **响度上限**：默认峰值归一化至 `-1.0 dBFS`，避免削波失真并保持批量素材音量齐平。
