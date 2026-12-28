# Colab Hub

自包含的本地 Google Colab GPU/CPU 统一资源调度器、CLI 与 Antigravity MCP 插件，内置 ComfyUI 原生 3D 生成工作流（`colab-comfy3d`）、云端 AI 自动绑骨与神经蒙皮工具链（`colab-rig`）以及短音效批量生成/Godot WAV 清洗工具链（`colab-sfx`）。

## 核心特性

- **单实例回环守护进程（`127.0.0.1:18790`）**：多个会话的 `colab-hub-mcp` 与 `colab-hub` CLI 统一汇聚到本地单实例 Bearer 鉴权守护进程，提供跨会话 FIFO 排队、单 GPU 热机共宿主调度（`max_concurrent_gpus: 1`）、代理 Token 过期前自动续期与闲置 TTL 自动回收。
- **无 3 分钟超时限制的托管执行**：长任务通过 Colab 侧独立监督进程（`run_wrapper.py`）脱离会话运行，本地通过轻量代理 HTTP 轮询进度并自动拉取产物。
- **隔离算力池设计**：
  - `comfy3d`（`L4`，默认闲置 TTL `3600s`）：ComfyUI Core Native 3D 队列（`TRELLIS.2` / `Direct3D-v3 1.1` / `UltraTex 2K PBR` / `Pixal3D MultiView`），自动同步脚本、依赖检查/冷启动引导、按 `job_id` 隔离上传与 `> 25 MB` 分片传输，完成后自动下载 GLB、6 视图 QA 图、PBR 贴图与清单。
  - `rig`（`L4`，默认闲置 TTL `3600s`）：`SkinTokens / TokenRig` 云端 AI 自动绑骨与神经蒙皮队列，通过 ComfyUI `/free` 释放显存并在隔离的 Python 3.11 虚拟环境（`/content/colab-rig/.venv`）中与 `comfy3d`、`sfx` 三向共享同一台 L4 热机；支持端到端绑骨（`full`）与精确骨架保留蒙皮（`skin_only`），缺失预编译 `flash-attn` 时自动回退 PyTorch SDPA 零编译运行。
  - `sfx`（默认 `L4`，默认闲置 TTL `3600s`；可选 `sfx_t4` / `sfx_cpu`，默认 `900s`）：`stable-audio-open-small` / `1.0` 批量短音效队列，通过 ComfyUI `/free` 释放显存并在隔离的 `/content/colab-sfx/.venv` 中与 `comfy3d`、`rig` 共享同一台 L4 热机；本地纯 Python（`numpy` + `scipy` + `soundfile`，免 FFmpeg）自动去静音并输出 Godot 4 规格 16-bit PCM WAV。
  - `general`（默认 `CPU`，按需 `general_t4` / `general_l4` / `general_a100`）：持久化内核同步 `exec` 与不限时异步 `submit-script`。
- **外部热机接管**：启动或对账时自动识别并接管已有兼容运行时（开启 `adopt_blank_external_gpus` 时支持自动复用预先打开的空白 L4/T4 运行时）。

## 目录结构

```text
colab-hub/
├── plugin.json                     # Antigravity 插件清单
├── mcp_config.json                 # 使用 ${PLUGIN_ROOT} 的 MCP 配置
├── pyproject.toml                  # Python >= 3.12 统一依赖与 CLI/MCP 入口
├── config.example.json             # 调度器默认配置模板
├── assets/logo.svg                 # 插件图标
├── rules/AGENTS.md                 # 预开运行时复用规范
├── skills/
│   ├── colab-comfy3d/SKILL.md      # 3D 资产生成与视觉 QA 技能规范
│   ├── colab-rig/SKILL.md          # 云端 AI 自动绑骨与神经蒙皮技能规范
│   └── colab-sfx/SKILL.md          # 短音效生成与 Godot WAV 清洗技能规范
├── colab_hub/                      # 调度守护进程、MCP 服务、CLI 与适配器源码
├── toolkits/
│   ├── colab-comfy3d/              # ComfyUI 3D 声明式工作流编排与 Colab 运行器
│   ├── colab-rig/                  # SkinTokens 隔离环境引导、SDPA 垫片与绑骨运行器
│   └── colab-sfx/                  # stable-audio-open 运行器与本地 DSP 清洗工具
└── tests/                          # 调度器与适配器离线测试套件
```

## 安装与快速开始

需要 Python `>= 3.12` 与 [`uv`](https://docs.astral.sh/uv/)。

```powershell
# 1. 克隆到 Antigravity 全局插件目录
git clone https://github.com/qhy99997/colab-hub.git "$env:USERPROFILE\.gemini\config\plugins\colab-hub"
cd "$env:USERPROFILE\.gemini\config\plugins\colab-hub"

# 2. 创建统一虚拟环境（含 colab-hub 及内置工具箱依赖）
uv sync

# 3. 可选：从模板生成本地配置（首次启动亦会自动生成默认 config.json）
Copy-Item config.example.json config.json

# 4. 完成一次 Google Colab OAuth2 登录（凭据由系统凭据管理器保存）
uv run colab-hub login
```

如需代理访问 Google OAuth，可传入 `--proxy http://127.0.0.1:<port>` 或在 `config.json` 中设置 `"proxy"`。

### 给 AI Agent 的自动配置步骤
1. 检查 `uv --version`（需已安装 `uv` 与 Python `>= 3.12`），克隆仓库到 `~/.gemini/config/plugins/colab-hub`。
2. 在插件目录执行 `uv sync` 创建统一虚拟环境，并从 `config.example.json` 复制生成 `config.json`（如不存在）。
3. 可运行 `uv run pytest -v tests/` 校验本地安装完整。
4. 仅剩**人工操作**：请用户在终端执行 `uv run colab-hub login`（需代理时加 `--proxy`）完成一次 Google OAuth2 登录，并在 Antigravity **Plugins** 页面启用 **Colab Hub**。若需使用 `colab-sfx`，另需准备只读 `HF_TOKEN`（`~/.cache/huggingface/token`）。

## 常用 CLI 命令

```powershell
# 查看 CCU 余额、算力池状态、排队与历史任务
uv run colab-hub status

# 在 general CPU 池执行短同步 Python（可传 --accelerator T4/L4/A100）
uv run colab-hub exec "print('hello from colab')"

# 异步提交长脚本并等待完成（无 3 分钟超时）
uv run colab-hub submit-script --script my_train.py --accelerator T4 --wait

# 提交 ComfyUI 3D 任务到共享 comfy3d L4 池
uv run colab-hub submit-comfy3d --prefix sword --out-dir .\out --image .\concept.png --tier standard --wait

# 提交云端 AI 自动绑骨或仅神经蒙皮任务（共享暖机 L4）
uv run colab-hub submit-rig --input .\character.glb --out-dir .\rig_out --prefix character --mode full --wait

# 提交短音效批次并自动清洗为 Godot 16-bit PCM WAV
uv run colab-hub submit-sfx --manifest .\sfx_jobs.json --raw-dir .\raw --out-dir .\godot_wav --wait

# 动态调整闲置回收 TTL 或手动释放空闲算力池
uv run colab-hub set-ttl comfy3d 1800
uv run colab-hub release-pool general
```

## MCP 工具列表（`colab`）

| 工具名 | 用途 |
| :--- | :--- |
| `colab_status` | 查询 CCU 余额、算力池状态、队列与外部运行时 |
| `colab_reconcile` | 强制同步 Colab 实例、刷新 Token 并接管兼容热机 |
| `colab_exec` | 在持久化 Jupyter 内核中同步执行短 Python 代码 |
| `colab_submit_script` | 异步提交不限时 Python 脚本（支持文件上传与产物回传） |
| `colab_submit_comfy3d` | 提交声明式 3D 生成/精修/PBR 重绘任务并自动拉取产物 |
| `colab_submit_rig` | 提交云端 AI 自动绑骨或精确骨架保留蒙皮任务并自动拉取 GLB 与清单 |
| `colab_submit_sfx` | 提交短音效批次任务并可选自动执行本地 Godot WAV 清洗 |
| `colab_job_status` / `colab_job_wait` / `colab_job_cancel` | 查询、等待与取消异步任务 |
| `colab_upload` / `colab_download` | 自动分片上传或下载 Colab 运行时文件 |
| `colab_set_pool_ttl` / `colab_release_pool` | 调整闲置自动回收 TTL 或手动释放算力池 |

## 开发与测试

```powershell
uv sync --dev
uv run pytest -v tests/
uv run python -m unittest discover -s toolkits/colab-comfy3d/tests -v
uv run pytest -v toolkits/colab-rig/tests/
uv run pytest -v toolkits/colab-sfx/tests/
```
