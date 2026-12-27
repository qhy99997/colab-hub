"""Colab-side detached job supervisor script and helpers (eliminates 3-minute MCP/WS timeouts)."""

from __future__ import annotations

POOL_META_REMOTE = "content/colab-hub/pool_meta.json"
JOBS_REMOTE_ROOT = "content/colab-hub/jobs"

# Self-contained zero-dependency supervisor uploaded to `/content/colab-hub/jobs/<job_id>/run_wrapper.py`.
# Runs in its own POSIX session (`start_new_session=True`), heartbeats `status.json` every 3s,
# handles chunk reassembly (including overwrite), cleans up secret files/specs, and escalates SIGTERM->SIGKILL.
REMOTE_WRAPPER_PY = r'''#!/usr/bin/env python3
"""Detached job supervisor for colab-hub."""
from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

JOB_DIR = Path(__file__).resolve().parent
SPEC_PATH = JOB_DIR / "job_spec.json"
STATUS_PATH = JOB_DIR / "status.json"
STDOUT_PATH = JOB_DIR / "stdout.log"
STDERR_PATH = JOB_DIR / "stderr.log"


def atomic_write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def reassemble_if_chunks(path_str: str, heartbeat_cb=None) -> None:
    p = Path(path_str)
    manifest = Path(str(p) + ".chunks.json")
    if not manifest.exists():
        return
    meta = json.loads(manifest.read_text(encoding="utf-8-sig"))
    parts = meta.get("parts") or []
    if not parts:
        raise RuntimeError(f"Chunk manifest has no parts: {manifest}")
    tmp = p.with_name(p.name + ".assembling")
    p.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    total_written = 0
    last_hb = time.time()
    with open(tmp, "wb") as out_f:
        for part in parts:
            raw_p = Path(str(part))
            pp = raw_p if raw_p.is_absolute() else (Path("/") / str(part).lstrip("/"))
            if not pp.exists():
                tmp.unlink(missing_ok=True)
                raise FileNotFoundError(f"Missing upload chunk: {pp}")
            with open(pp, "rb") as in_f:
                while True:
                    buf = in_f.read(4 * 1024 * 1024)
                    if not buf:
                        break
                    out_f.write(buf)
                    h.update(buf)
                    total_written += len(buf)
                    if heartbeat_cb and (time.time() - last_hb >= 3.0):
                        heartbeat_cb()
                        last_hb = time.time()
    expected_bytes = meta.get("total_bytes")
    if expected_bytes is not None and total_written != int(expected_bytes):
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Chunk size mismatch for {p}: got {total_written}, expected {expected_bytes}")
    expected_sha = meta.get("sha256")
    if expected_sha and h.hexdigest().lower() != str(expected_sha).lower():
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Chunk SHA-256 mismatch for {p}")
    os.replace(tmp, p)
    for part in parts:
        raw_p = Path(str(part))
        (raw_p if raw_p.is_absolute() else (Path("/") / str(part).lstrip("/"))).unlink(missing_ok=True)
    manifest.unlink(missing_ok=True)


def main() -> None:
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8-sig"))
    # Immediately strip potentially sensitive env vars from job_spec.json on disk
    try:
        sanitized_spec = {k: v for k, v in spec.items() if k != "env"}
        atomic_write_json(SPEC_PATH, sanitized_spec)
    except Exception:
        pass

    cmd = spec["cmd"]
    cwd = spec.get("cwd") or "/content"
    env_extra = spec.get("env") or {}
    reassemble_paths = spec.get("reassemble_paths") or []
    chmod_600_files = spec.get("chmod_600_files") or []
    cleanup_files = spec.get("cleanup_files") or []
    result_file = spec.get("result_file")

    t0 = time.time()
    status = {
        "job_id": spec["job_id"],
        "hub_job_id": spec.get("hub_job_id"),
        "state": "running",
        "wrapper_pid": os.getpid(),
        "child_pid": None,
        "pgid": None,
        "started_at": t0,
        "heartbeat_at": t0,
        "finished_at": None,
        "elapsed_s": 0.0,
        "exit_code": None,
        "error": None,
        "result_file": result_file,
    }
    atomic_write_json(STATUS_PATH, status)

    def _bump_heartbeat() -> None:
        now = time.time()
        status["heartbeat_at"] = now
        status["elapsed_s"] = round(now - t0, 2)
        atomic_write_json(STATUS_PATH, status)

    cancelled = False
    try:
        for cf in chmod_600_files:
            try:
                os.chmod(cf, 0o600)
            except Exception:
                pass

        for rp in reassemble_paths:
            reassemble_if_chunks(rp, heartbeat_cb=_bump_heartbeat)

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        for k, v in env_extra.items():
            if v is not None:
                env[str(k)] = str(v)

        os.makedirs(cwd, exist_ok=True)
        with open(STDOUT_PATH, "wb") as out_f, open(STDERR_PATH, "wb") as err_f:
            proc = subprocess.Popen(
                cmd,
                cwd=cwd,
                env=env,
                stdout=out_f,
                stderr=err_f,
                start_new_session=True,
            )
            try:
                pgid = os.getpgid(proc.pid)
            except Exception:
                pgid = proc.pid

            status["child_pid"] = proc.pid
            status["pgid"] = pgid
            atomic_write_json(STATUS_PATH, status)

            def _handle_term(signum, _frame):
                nonlocal cancelled
                cancelled = True
                try:
                    os.killpg(pgid, signal.SIGTERM)
                except Exception:
                    try:
                        proc.terminate()
                    except Exception:
                        pass

            signal.signal(signal.SIGTERM, _handle_term)

            cancel_deadline = None
            while True:
                rc = proc.poll()
                now = time.time()
                status["heartbeat_at"] = now
                status["elapsed_s"] = round(now - t0, 2)
                if rc is not None:
                    status["exit_code"] = rc
                    status["finished_at"] = now
                    if cancelled:
                        status["state"] = "cancelled"
                        status["error"] = "Cancelled by signal"
                    elif rc == 0:
                        status["state"] = "succeeded"
                    else:
                        status["state"] = "failed"
                        status["error"] = f"Process exited with code {rc}"
                    atomic_write_json(STATUS_PATH, status)
                    return
                if cancelled:
                    if cancel_deadline is None:
                        cancel_deadline = now + 2.0
                    elif now >= cancel_deadline:
                        try:
                            os.killpg(pgid, signal.SIGKILL)
                        except Exception:
                            try:
                                proc.kill()
                            except Exception:
                                pass
                atomic_write_json(STATUS_PATH, status)
                time.sleep(3.0)
    except Exception as exc:
        now = time.time()
        status["heartbeat_at"] = now
        status["finished_at"] = now
        status["elapsed_s"] = round(now - t0, 2)
        status["exit_code"] = -1
        status["state"] = "cancelled" if cancelled else "failed"
        status["error"] = f"{type(exc).__name__}: {exc}"
        atomic_write_json(STATUS_PATH, status)
    finally:
        for fp in cleanup_files:
            try:
                Path(fp).unlink(missing_ok=True)
            except Exception:
                pass


if __name__ == "__main__":
    main()
'''


def build_launch_snippet(remote_wrapper_abs: str, remote_job_dir_abs: str) -> str:
    """Build a <1s Python snippet executed via WebSocket to spawn `run_wrapper.py` detached."""
    return (
        "import os, subprocess, sys\n"
        f"job_dir = {remote_job_dir_abs!r}\n"
        f"wrapper = {remote_wrapper_abs!r}\n"
        "os.makedirs(job_dir, exist_ok=True)\n"
        "with open(os.path.join(job_dir, 'wrapper_boot.log'), 'wb') as log_f:\n"
        "    p = subprocess.Popen([sys.executable, wrapper], cwd=job_dir, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)\n"
        "print(f'COLAB_HUB_LAUNCHED pid={p.pid}')\n"
    )


def build_cancel_snippet(
    pgid: int | None,
    wrapper_pid: int | None,
    *,
    interrupt_comfy_url: str | None = None,
) -> str:
    """Build a <1s Python snippet to terminate a detached job's process group and optionally interrupt ComfyUI."""
    lines = [
        "import os, signal, time, urllib.request",
        f"pgid = {pgid!r}",
        f"wpid = {wrapper_pid!r}",
        f"comfy_url = {interrupt_comfy_url!r}",
        "if comfy_url:",
        "    try:",
        "        req = urllib.request.Request(comfy_url.rstrip('/') + '/interrupt', data=b'{}', method='POST')",
        "        urllib.request.urlopen(req, timeout=3).close()",
        "    except Exception:",
        "        pass",
        "for sig in (signal.SIGTERM, signal.SIGKILL):",
        "    if pgid:",
        "        try: os.killpg(int(pgid), sig)",
        "        except ProcessLookupError: pass",
        "        except Exception: pass",
        "    if wpid:",
        "        try: os.kill(int(wpid), sig)",
        "        except ProcessLookupError: pass",
        "        except Exception: pass",
        "    if sig == signal.SIGTERM: time.sleep(1.5)",
        "print('COLAB_HUB_CANCELLED')",
    ]
    return "\n".join(lines) + "\n"


def build_reassemble_snippet(remote_abs_path: str) -> str:
    """Build a short Python snippet to reassemble a chunked upload (>25 MB) immediately on Colab."""
    return (
        "import hashlib, json, os\n"
        "from pathlib import Path\n"
        f"p = Path({remote_abs_path!r})\n"
        "manifest = Path(str(p) + '.chunks.json')\n"
        "if not manifest.exists():\n"
        "    raise FileNotFoundError(f'Missing chunk manifest: {manifest}')\n"
        "meta = json.loads(manifest.read_text(encoding='utf-8-sig'))\n"
        "parts = meta.get('parts') or []\n"
        "if not parts:\n"
        "    raise ValueError('Chunk manifest has no parts')\n"
        "tmp = p.with_name(p.name + '.assembling')\n"
        "p.parent.mkdir(parents=True, exist_ok=True)\n"
        "h = hashlib.sha256()\n"
        "total = 0\n"
        "with open(tmp, 'wb') as out_f:\n"
        "    for part in parts:\n"
        "        pp = Path('/') / str(part).lstrip('/')\n"
        "        with open(pp, 'rb') as in_f:\n"
        "            while True:\n"
        "                buf = in_f.read(4 * 1024 * 1024)\n"
        "                if not buf: break\n"
        "                out_f.write(buf)\n"
        "                h.update(buf)\n"
        "                total += len(buf)\n"
        "if meta.get('total_bytes') is not None and total != int(meta['total_bytes']):\n"
        "    tmp.unlink(missing_ok=True)\n"
        "    raise RuntimeError(f'Size mismatch: {total} != {meta[\"total_bytes\"]}')\n"
        "if meta.get('sha256') and h.hexdigest().lower() != str(meta['sha256']).lower():\n"
        "    tmp.unlink(missing_ok=True)\n"
        "    raise RuntimeError('SHA-256 mismatch')\n"
        "os.replace(tmp, p)\n"
        "for part in parts:\n"
        "    (Path('/') / str(part).lstrip('/')).unlink(missing_ok=True)\n"
        "manifest.unlink(missing_ok=True)\n"
        "print(json.dumps({'ok': True, 'path': str(p), 'bytes': total}))\n"
    )


def build_free_comfy_vram_snippet(comfy_url: str = "http://127.0.0.1:8188") -> str:
    """Flush ComfyUI VRAM weights to host/disk (keeps downloaded models on NVMe) before co-hosting SFX/general GPU jobs."""
    return (
        "import json, urllib.request\n"
        f"url = {comfy_url.rstrip('/') + '/free'!r}\n"
        "try:\n"
        "    req = urllib.request.Request(\n"
        "        url,\n"
        "        data=json.dumps({'unload_models': True, 'free_memory': True}).encode('utf-8'),\n"
        "        method='POST',\n"
        "        headers={'Content-Type': 'application/json'},\n"
        "    )\n"
        "    urllib.request.urlopen(req, timeout=5).close()\n"
        "    print('COMFY_VRAM_FREED=1')\n"
        "except Exception:\n"
        "    print('COMFY_VRAM_FREED=0')\n"
    )


def build_ensure_sfx_venv_snippet(venv_dir: str = "/content/colab-sfx/.venv") -> str:
    """Ensure an isolated `--system-site-packages` venv exists for colab-sfx so pip never conflicts with ComfyUI."""
    return (
        "import os, subprocess, sys\n"
        "from pathlib import Path\n"
        f"venv = Path({venv_dir!r})\n"
        "py = venv / 'bin' / 'python'\n"
        "if not py.is_file():\n"
        "    venv.parent.mkdir(parents=True, exist_ok=True)\n"
        "    r = subprocess.run([sys.executable, '-m', 'venv', '--system-site-packages', str(venv)], capture_output=True, text=True)\n"
        "    if r.returncode != 0 or not py.is_file():\n"
        "        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'virtualenv'], check=True)\n"
        "        subprocess.run([sys.executable, '-m', 'virtualenv', '--system-site-packages', str(venv)], check=True)\n"
        "print(f'SFX_VENV_PY={py}')\n"
    )


def build_ensure_rig_venv_snippet(
    venv_dir: str = "/content/colab-rig/.venv",
    python_version: str = "3.11",
) -> str:
    """Ensure an isolated Python 3.11 venv exists for colab-rig via `uv` (fully isolated from system/ComfyUI Python)."""
    return (
        "import os, shutil, subprocess, sys\n"
        "from pathlib import Path\n"
        f"venv = Path({venv_dir!r})\n"
        f"py_ver = {python_version!r}\n"
        "py = venv / 'bin' / 'python'\n"
        "if not py.is_file():\n"
        "    venv.parent.mkdir(parents=True, exist_ok=True)\n"
        "    uv = shutil.which('uv')\n"
        "    if not uv:\n"
        "        for cand in (Path.home() / '.local' / 'bin' / 'uv', Path('/usr/local/bin/uv')):\n"
        "            if cand.is_file():\n"
        "                uv = str(cand)\n"
        "                break\n"
        "    if not uv:\n"
        "        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'uv'], check=True)\n"
        "        uv = shutil.which('uv') or str(Path(sys.executable).parent / 'uv')\n"
        "    r = subprocess.run([uv, 'venv', '--python', py_ver, '--seed', str(venv)], capture_output=True, text=True)\n"
        "    if r.returncode != 0 or not py.is_file():\n"
        "        py_bin = shutil.which(f'python{py_ver}') or sys.executable\n"
        "        subprocess.run([py_bin, '-m', 'venv', str(venv)], check=True)\n"
        "print(f'RIG_VENV_PY={py}')\n"
    )


def build_pid_alive_snippet(pid: int) -> str:
    return (
        "import os\n"
        f"pid = {int(pid)}\n"
        "try:\n"
        "    os.kill(pid, 0)\n"
        "    print('PID_ALIVE=1')\n"
        "except ProcessLookupError:\n"
        "    print('PID_ALIVE=0')\n"
        "except PermissionError:\n"
        "    print('PID_ALIVE=1')\n"
    )


def build_prune_snippet(keep_dirs: list[str], comfy_input_prefixes: list[str]) -> str:
    return (
        "import shutil\n"
        "from pathlib import Path\n"
        f"keep = set({keep_dirs!r})\n"
        "jobs_root = Path('/content/colab-hub/jobs')\n"
        "removed = 0\n"
        "if jobs_root.is_dir():\n"
        "    for d in sorted(jobs_root.iterdir()):\n"
        "        if d.is_dir() and d.name not in keep:\n"
        "            shutil.rmtree(d, ignore_errors=True)\n"
        "            removed += 1\n"
        "comfy_in = Path('/content/ComfyUI/input')\n"
        f"prefixes = {comfy_input_prefixes!r}\n"
        "if comfy_in.is_dir() and prefixes:\n"
        "    for f in comfy_in.iterdir():\n"
        "        if f.is_file() and any(f.name.startswith(px) for px in prefixes):\n"
        "            try: f.unlink(missing_ok=True); removed += 1\n"
        "            except Exception: pass\n"
        "print(f'PRUNED={removed}')\n"
    )
