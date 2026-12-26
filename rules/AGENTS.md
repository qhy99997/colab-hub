# Colab Hub 预开运行时复用规范

当 `colab_status` 或 `colab_reconcile` 报告存在未纳管的外部 Colab GPU 运行时（`external_runtimes`），且加速器规格兼容当前任务（如用户提前手动开好的空白 L4/T4）：

- **直接接管复用**：用户习惯提前手动开好 Colab GPU 机器，不要要求用户去 Colab 网页端关闭或终止它。
- `colab-hub` 的 `config.json` 已启用 `"adopt_blank_external_gpus": true`，正常对账时会自动把空白 L4 接管到 `comfy3d` 池（与 `colab-sfx` 隔离共宿主）、空白 T4 接管到 `sfx_t4` / `sfx` 池。
- 若遇到旧守护进程尚未重载新配置而仍将空白 GPU 留在 `external_runtimes`，可调用 `colab-hub` 自身 `OfficialColabBackend` + `transport.put_json` 向该机器写入 `content/.colab_hub/pool_meta.json`（匹配目标池名如 `comfy3d`），再调用 `colab_reconcile` 完成接管并直接提交任务。
