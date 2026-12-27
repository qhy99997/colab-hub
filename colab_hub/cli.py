"""Command-line interface for colab-hub (wraps the singleton local daemon + interactive login)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from .client import HubClient, HubClientError
from .config import HubConfig
from .daemon import run_daemon


def _print_json(data: Any) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False))


def _parse_pair_list(entries: list[str], flag_name: str, key1: str, key2: str) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for item in entries:
        if "::" not in item:
            raise ValueError(f"Invalid {flag_name} value {item!r}: expected `{key1.upper()}::{key2.upper()}`.")
        left, right = item.split("::", 1)
        if not left.strip() or not right.strip():
            raise ValueError(f"Invalid {flag_name} value {item!r}: both sides of `::` must be non-empty.")
        out.append({key1: left.strip(), key2: right.strip()})
    return out


def _cmd_login(proxy: str | None) -> int:
    import requests
    from colab_cli import auth, client as colab_client

    if proxy:
        os.environ["HTTP_PROXY"] = proxy
        os.environ["HTTPS_PROXY"] = proxy
        os.environ["ALL_PROXY"] = proxy

    try:
        r = requests.get("https://oauth2.googleapis.com/token", timeout=8)
        print(f"[preflight] oauth2.googleapis.com reachable (HTTP {r.status_code})")
    except Exception as exc:
        print(
            f"[preflight] Cannot reach oauth2.googleapis.com: {exc}\n"
            "Run this command inside the Antigravity integrated terminal or pass --proxy http://127.0.0.1:<port>.",
            file=sys.stderr,
        )
        return 1

    session = auth.get_credentials(provider=auth.AuthProvider.OAUTH2)
    c = colab_client.Client(colab_client.Prod(), session)
    pub_ok, tun_ok = c.check_api_access()
    ccu = c.get_consumption_user_info()
    assignments = c.list_assignments()
    _print_json(
        {
            "ok": bool(tun_ok or pub_ok),
            "tunnel_api_ok": tun_ok,
            "public_api_ok": pub_ok,
            "ccu": ccu.model_dump(mode="json") if hasattr(ccu, "model_dump") else repr(ccu),
            "assignments_count": len(assignments),
        }
    )
    return 0 if (tun_ok or pub_ok) else 1


def _wait_loop(hub: HubClient, job_id: str, max_wait_s: float) -> dict[str, Any]:
    deadline = time.time() + max_wait_s if max_wait_s > 0 else float("inf")
    while True:
        remaining = deadline - time.time()
        if remaining <= 0:
            return hub.job_status(job_id)
        slice_t = min(90.0, remaining)
        res = hub.wait_job(job_id, timeout_s=slice_t)
        if res.get("completed"):
            return res


def _exit_code_for_result(res: dict[str, Any], *, waited_job: bool = False) -> int:
    if not res.get("ok", True):
        return 1
    if waited_job and res.get("state") in ("failed", "cancelled"):
        return 1
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="colab-hub: unified local Google Colab resource scheduler CLI")
    parser.add_argument("--config", type=Path, help="Optional config.json path")
    parser.add_argument("--port", type=int, help="Override daemon port (default from config.json / 18790)")
    parser.add_argument("--proxy", help="Optional proxy URL (used by `login` / `daemon`)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("login", help="Interactive OAuth2 login (stores token in Windows Credential Manager)")
    sub.add_parser("daemon", help="Run the singleton daemon in the foreground")

    p_st = sub.add_parser("status", help="Show CCU balance, runtime pools, queues, and recent jobs")
    p_st.add_argument("--no-ccu", action="store_true", help="Skip CCU query for faster response")

    sub.add_parser("reconcile", help="Force sync with live Google Colab assignments & adopt warm runtimes")
    sub.add_parser("stop-daemon", help="Gracefully stop the local colab-hub daemon (keeps Colab VMs running)")

    p_exec = sub.add_parser("exec", help="Execute short Python code synchronously via WebSocket")
    p_exec.add_argument("code", nargs="?", help="Python code (or read from stdin when omitted)")
    p_exec.add_argument("--pool", help="Target pool name (default: resolved from --accelerator)")
    p_exec.add_argument("--accelerator", default="NONE", help="NONE (CPU) | T4 | L4 | A100")
    p_exec.add_argument("--timeout", type=float, default=120.0)
    p_exec.add_argument("--reset-kernel", action="store_true")

    p_sub_py = sub.add_parser("submit-script", help="Submit a detached long-running Python script (no 3-min limit)")
    p_sub_py.add_argument("--script", dest="script_path", help="Local Python file to run")
    p_sub_py.add_argument("--code", help="Inline Python code to run")
    p_sub_py.add_argument("--pool", help="Target pool name")
    p_sub_py.add_argument("--accelerator", default="NONE", help="NONE (CPU) | T4 | L4 | A100")
    p_sub_py.add_argument("--arg", dest="args", action="append", default=[], help="Repeatable script CLI arg")
    p_sub_py.add_argument("--cwd", default="/content")
    p_sub_py.add_argument("--upload", dest="uploads", action="append", default=[], help="LOCAL::REMOTE pairs to upload first")
    p_sub_py.add_argument("--download", dest="downloads", action="append", default=[], help="REMOTE::LOCAL pairs to download after")
    p_sub_py.add_argument("--caller-tag")
    p_sub_py.add_argument("--wait", action="store_true", help="Wait until completion (polls in 90s slices)")
    p_sub_py.add_argument("--max-wait", type=float, default=0.0, help="Max total wait seconds when --wait is set (0 = unlimited)")

    p_c3d = sub.add_parser("submit-comfy3d", help="Submit a ComfyUI 3D job to the shared comfy3d L4 pool")
    p_c3d.add_argument("--prefix", required=True)
    p_c3d.add_argument("--out-dir", required=True)
    p_c3d.add_argument("--image", help="Local concept/front/2x2 PNG path")
    p_c3d.add_argument("--split-2x2", action="store_true")
    p_c3d.add_argument("--grid-order", default="front,right,back,left")
    p_c3d.add_argument("--trim-border", type=int, default=0)
    p_c3d.add_argument("--extra-views", help='JSON map of view->local_path, e.g. \'{"right":"r.png",...}\'')
    p_c3d.add_argument("--mesh", help="Local .glb mesh path (for --geom mesh re-texturing/refinement)")
    p_c3d.add_argument("--normal", help="Optional Direct3D-v3 conditioning normal image path")
    p_c3d.add_argument("--normal-map")
    p_c3d.add_argument("--ao-map")
    p_c3d.add_argument("--workflow-json")
    p_c3d.add_argument("--tier")
    p_c3d.add_argument("--pipeline")
    p_c3d.add_argument("--multiview", action="store_true")
    p_c3d.add_argument("--geom")
    p_c3d.add_argument("--refine")
    p_c3d.add_argument("--tex")
    p_c3d.add_argument("--preset")
    p_c3d.add_argument("--material-preset", choices=("default", "skin_matte", "hard_surface"))
    p_c3d.add_argument("--remesh-res", type=int)
    p_c3d.add_argument("--remesh-smooth-iters", type=int)
    p_c3d.add_argument("--remesh-fill", type=float)
    p_c3d.add_argument("--remesh-qef", choices=("true", "false"))
    p_c3d.add_argument("--faces", type=int)
    p_c3d.add_argument("--decimate-mode", choices=("qem", "midpoint"))
    p_c3d.add_argument("--crease-angle", type=float)
    p_c3d.add_argument("--uv-segmenter")
    p_c3d.add_argument("--uv-padding", type=int)
    p_c3d.add_argument("--keep-highpoly", action="store_true")
    p_c3d.add_argument("--tex-size", type=int)
    p_c3d.add_argument("--export-maps", action="store_true")
    p_c3d.add_argument("--preview-preset")
    p_c3d.add_argument("--qa-normal-panel", choices=("true", "false"))
    p_c3d.add_argument("--alpha", default="auto")
    p_c3d.add_argument("--alpha-hygiene", choices=("auto", "off"))
    p_c3d.add_argument("--alpha-threshold", type=int)
    p_c3d.add_argument("--alpha-min-component-ratio", type=float)
    p_c3d.add_argument("--bg-res", type=int)
    p_c3d.add_argument("--pad-factor", type=float)
    p_c3d.add_argument("--grow-mask", type=int)
    p_c3d.add_argument("--mv-fov", type=float)
    p_c3d.add_argument("--view-convention", choices=("auto", "anatomical", "orbit"))
    p_c3d.add_argument("--ultratex-mr-lora", type=float)
    p_c3d.add_argument("--ultratex-albedo-lora", type=float)
    p_c3d.add_argument("--ultratex-steps")
    p_c3d.add_argument("--ultratex-blend-exp", type=float)
    p_c3d.add_argument("--ao-strength", type=float)
    p_c3d.add_argument("--ao-max-dist", type=float)
    p_c3d.add_argument("--ao-samples", type=int)
    p_c3d.add_argument("--seed", type=int)
    p_c3d.add_argument("--seeds", help="Comma-separated list of seeds for multi-candidate batch sampling, e.g. '42,101,202'")
    p_c3d.add_argument("--variants", help="JSON list (or file path) of per-candidate override dicts for batch sampling")
    p_c3d.add_argument("--timeout", type=int, help="ComfyUI remote queue timeout in seconds (default: 3600)")
    p_c3d.add_argument("--params-json")
    p_c3d.add_argument("--override", dest="overrides", action="append", default=[])
    p_c3d.add_argument("--bootstrap-packs", help="Override bootstrap packs if ComfyUI is cold or packs missing (e.g. 'all')")
    p_c3d.add_argument("--ui-tunnel", action="store_true", help="Open a temporary trycloudflare UI URL on the remote ComfyUI runtime")
    p_c3d.add_argument("--all-glbs", action="store_true")
    p_c3d.add_argument("--caller-tag")
    p_c3d.add_argument("--wait", action="store_true")
    p_c3d.add_argument("--max-wait", type=float, default=0.0)

    p_sfx = sub.add_parser("submit-sfx", help="Submit an SFX batch job (defaults to L4 sharing warm GPU with comfy3d; or --accelerator T4|NONE)")
    p_sfx.add_argument("--manifest", dest="manifest_path", required=True)
    p_sfx.add_argument("--raw-dir", required=True)
    p_sfx.add_argument("--out-dir", help="Optional Godot WAV output dir (triggers local DSP cleanup automatically)")
    p_sfx.add_argument("--accelerator", choices=("L4", "T4", "NONE", "CPU"), help="L4 (default; shares warm L4 with comfy3d), T4, or NONE/CPU")
    p_sfx.add_argument("--model")
    p_sfx.add_argument("--only")
    p_sfx.add_argument("--hf-token-file")
    p_sfx.add_argument("--profile", default="sfx_3d", choices=("sfx_3d", "sfx_2d"))
    p_sfx.add_argument("--sample-rate", type=int, default=48000)
    p_sfx.add_argument("--keep-sample-rate", action="store_true")
    p_sfx.add_argument("--force-profile", action="store_true")
    p_sfx.add_argument("--caller-tag")
    p_sfx.add_argument("--wait", action="store_true")
    p_sfx.add_argument("--max-wait", type=float, default=0.0)

    p_rig = sub.add_parser("submit-rig", help="Submit a cloud auto-rigging / neural skinning job (co-hosts on L4 with comfy3d & sfx)")
    p_rig.add_argument("--input", dest="input_path", required=True, help="Local input .glb/.fbx/.obj mesh path")
    p_rig.add_argument("--out-dir", required=True, help="Local output directory for rigged GLB and manifest")
    p_rig.add_argument("--prefix", required=True, help="Output filename prefix")
    p_rig.add_argument("--engine", choices=("skintokens",), default="skintokens")
    p_rig.add_argument("--mode", choices=("full", "skin_only"), default="full")
    p_rig.add_argument("--skeleton-cls", choices=("auto", "articulation", "vroid", "mixamo"), default="auto")
    p_rig.add_argument("--preserve-textures", action=argparse.BooleanOptionalAction, default=True)
    p_rig.add_argument("--voxel-postprocess", action=argparse.BooleanOptionalAction, default=True)
    p_rig.add_argument("--max-influences", type=int, default=4)
    p_rig.add_argument("--seed", type=int, default=42)
    p_rig.add_argument("--seeds", help="Optional comma-separated seed list for multi-candidate sampling, e.g. '42,101'")
    p_rig.add_argument("--num-beams", type=int, default=10)
    p_rig.add_argument("--top-k", type=int, default=5)
    p_rig.add_argument("--top-p", type=float, default=0.95)
    p_rig.add_argument("--temperature", type=float, default=1.0)
    p_rig.add_argument("--repetition-penalty", type=float, default=2.0)
    p_rig.add_argument("--export-fbx", action="store_true")
    p_rig.add_argument("--no-flash-attn", action="store_true")
    p_rig.add_argument("--pool", help="Optional explicit pool override (default: rig, auto co-hosting on warm L4)")
    p_rig.add_argument("--caller-tag")
    p_rig.add_argument("--wait", action="store_true")
    p_rig.add_argument("--max-wait", type=float, default=0.0)

    p_job = sub.add_parser("job", help="Inspect a job's status and live log tail")
    p_job.add_argument("job_id")
    p_job.add_argument("--tail-bytes", type=int, default=8192)

    p_wait = sub.add_parser("wait", help="Wait for a job to finish (or up to --timeout seconds)")
    p_wait.add_argument("job_id")
    p_wait.add_argument("--timeout", type=float, default=90.0)
    p_wait.add_argument("--tail-bytes", type=int, default=8192)

    p_cancel = sub.add_parser("cancel", help="Cancel a queued or running job")
    p_cancel.add_argument("job_id")

    p_up = sub.add_parser("upload", help="Upload a local file (auto-chunked & reassembled >25 MB) to a pool runtime")
    p_up.add_argument("--local", required=True)
    p_up.add_argument("--remote", required=True)
    p_up.add_argument("--pool", default="general")
    p_up.add_argument("--accelerator")

    p_dn = sub.add_parser("download", help="Download a remote file from a pool runtime")
    p_dn.add_argument("--remote", required=True)
    p_dn.add_argument("--local", required=True)
    p_dn.add_argument("--pool", default="general")
    p_dn.add_argument("--accelerator")

    p_rel = sub.add_parser("release-pool", help="Release an idle pool's Colab runtime")
    p_rel.add_argument("pool")
    p_rel.add_argument("--force", action="store_true")

    p_ttl = sub.add_parser("set-ttl", help="Update a pool's idle auto-release TTL in seconds (0 disables)")
    p_ttl.add_argument("pool")
    p_ttl.add_argument("seconds", type=int)

    args = parser.parse_args()
    cfg = HubConfig.load(config_path=args.config)
    if args.port:
        cfg.port = args.port
    if args.proxy:
        cfg.proxy = args.proxy

    if args.cmd == "login":
        sys.exit(_cmd_login(cfg.proxy))
    if args.cmd == "daemon":
        sys.exit(run_daemon(cfg))

    hub = HubClient(cfg)
    try:
        res: dict[str, Any]
        waited = False
        if args.cmd == "status":
            res = hub.status(include_ccu=not args.no_ccu)
        elif args.cmd == "reconcile":
            res = hub.reconcile()
        elif args.cmd == "stop-daemon":
            res = hub.shutdown_daemon()
        elif args.cmd == "exec":
            code = args.code if args.code is not None else sys.stdin.read()
            res = hub.exec_sync(
                code,
                pool=args.pool,
                accelerator=args.accelerator,
                timeout_s=args.timeout,
                reset_kernel=args.reset_kernel,
            )
        elif args.cmd == "submit-script":
            uploads = _parse_pair_list(args.uploads, "--upload", "local", "remote")
            downloads = _parse_pair_list(args.downloads, "--download", "remote", "local")
            payload = {
                "script_path": args.script_path,
                "code": args.code,
                "pool": args.pool,
                "accelerator": args.accelerator,
                "args": args.args,
                "cwd": args.cwd,
                "upload_files": uploads,
                "download_files": downloads,
                "caller_tag": args.caller_tag,
            }
            res = hub.submit_script(payload)
            if args.wait and res.get("job_id"):
                res = _wait_loop(hub, res["job_id"], args.max_wait)
                waited = True
        elif args.cmd == "submit-comfy3d":
            payload = {
                k: v
                for k, v in vars(args).items()
                if k not in ("cmd", "config", "port", "proxy", "wait", "max_wait") and v is not None and v != [] and v is not False
            }
            if args.remesh_qef is not None:
                payload["remesh_qef"] = args.remesh_qef == "true"
            if args.qa_normal_panel is not None:
                payload["qa_normal_panel"] = args.qa_normal_panel == "true"
            if args.seeds:
                from . import comfy3d_adapter
                payload["seeds"] = comfy3d_adapter.parse_seeds_param(args.seeds)
            if args.variants:
                from . import comfy3d_adapter
                payload["variants"] = comfy3d_adapter.parse_variants_param(args.variants)
            res = hub.submit_comfy3d(payload)
            if args.wait and res.get("job_id"):
                res = _wait_loop(hub, res["job_id"], args.max_wait)
                waited = True
        elif args.cmd == "submit-sfx":
            payload = {
                k: v
                for k, v in vars(args).items()
                if k not in ("cmd", "config", "port", "proxy", "wait", "max_wait") and v is not None and v is not False
            }
            res = hub.submit_sfx(payload)
            if args.wait and res.get("job_id"):
                res = _wait_loop(hub, res["job_id"], args.max_wait)
                waited = True
        elif args.cmd == "submit-rig":
            payload = {
                k: v
                for k, v in vars(args).items()
                if k not in ("cmd", "config", "port", "proxy", "wait", "max_wait") and v is not None
            }
            if args.seeds:
                from . import rig_adapter
                payload["seeds"] = rig_adapter.parse_seeds_param(args.seeds)
            res = hub.submit_rig(payload)
            if args.wait and res.get("job_id"):
                res = _wait_loop(hub, res["job_id"], args.max_wait)
                waited = True
        elif args.cmd == "job":
            res = hub.job_status(args.job_id, tail_bytes=args.tail_bytes)
        elif args.cmd == "wait":
            res = hub.wait_job(args.job_id, timeout_s=args.timeout, tail_bytes=args.tail_bytes)
            waited = True
        elif args.cmd == "cancel":
            res = hub.cancel_job(args.job_id)
        elif args.cmd == "upload":
            res = hub.upload(args.local, args.remote, pool=args.pool, accelerator=args.accelerator)
        elif args.cmd == "download":
            res = hub.download(args.remote, args.local, pool=args.pool, accelerator=args.accelerator)
        elif args.cmd == "release-pool":
            res = hub.release_pool(args.pool, force=args.force)
        elif args.cmd == "set-ttl":
            res = hub.set_pool_ttl(args.pool, args.seconds)
        else:
            raise ValueError(f"Unknown command: {args.cmd}")

        _print_json(res)
        sys.exit(_exit_code_for_result(res, waited_job=waited))
    except (HubClientError, ValueError) as exc:
        _print_json({"ok": False, "error": str(exc), "status_code": getattr(exc, "status_code", None)})
        sys.exit(1)


if __name__ == "__main__":
    main()
