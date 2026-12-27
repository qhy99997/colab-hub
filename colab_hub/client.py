"""Thin localhost HTTP client & singleton daemon auto-spawner for colab-hub (Bearer authenticated)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from filelock import FileLock, Timeout as FileLockTimeout

from .config import HubConfig

# Always bypass system/env proxies when talking to loopback 127.0.0.1!
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class HubClientError(RuntimeError):
    def __init__(self, message: str, status_code: int | None = None, payload: Any = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.payload = payload


class HubClient:
    """Connects to the singleton local colab-hub daemon with Bearer auth, auto-starting it on demand."""

    def __init__(
        self,
        config: HubConfig | None = None,
        *,
        auto_start: bool = True,
        auth_token: str | None = None,
    ) -> None:
        self.config = config or HubConfig.load()
        self.auto_start = auto_start
        self._explicit_token = auth_token
        self._cached_token: str | None = auth_token

    @property
    def base_url(self) -> str:
        return self.config.base_url

    def _load_auth_token(self, force_reload: bool = False) -> str | None:
        if self._explicit_token is not None:
            return self._explicit_token
        if self._cached_token and not force_reload:
            return self._cached_token
        meta_path = Path(self.config.state_dir) / "daemon.json"
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
                tok = meta.get("auth_token")
                if isinstance(tok, str) and tok:
                    self._cached_token = tok
                    return tok
            except Exception:
                pass
        return self._cached_token

    def health(self, timeout: float = 2.0) -> dict[str, Any] | None:
        try:
            return self._raw_request("GET", "/health", timeout=timeout, send_auth=False)
        except Exception:
            return None

    def _spawn_daemon_process(self) -> subprocess.Popen:
        cmd = [sys.executable, "-m", "colab_hub.daemon", "--port", str(self.config.port)]
        if self.config.config_path:
            cmd.extend(["--config", str(self.config.config_path)])

        env = os.environ.copy()
        env["COLAB_HUB_STATE_DIR"] = str(self.config.state_dir)
        if self.config.proxy:
            env["COLAB_HUB_PROXY"] = str(self.config.proxy)

        kwargs: dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
            "close_fds": True,
            "env": env,
        }
        if sys.platform == "win32":
            base_flags = (
                subprocess.CREATE_NEW_PROCESS_GROUP
                | getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
            )
            breakaway = getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0x01000000)
            try:
                return subprocess.Popen(cmd, creationflags=base_flags | breakaway, **kwargs)
            except OSError:
                return subprocess.Popen(cmd, creationflags=base_flags, **kwargs)

        kwargs["start_new_session"] = True
        return subprocess.Popen(cmd, **kwargs)

    def ensure_daemon(self, wait_timeout: float = 20.0) -> dict[str, Any]:
        h = self.health(timeout=1.5)
        if h and h.get("ok"):
            self._load_auth_token(force_reload=False)
            return h

        state_dir = Path(self.config.state_dir)
        state_dir.mkdir(parents=True, exist_ok=True)
        start_lock = FileLock(str(state_dir / "daemon_spawn.lock"), timeout=wait_timeout)
        try:
            with start_lock:
                h = self.health(timeout=1.5)
                if h and h.get("ok"):
                    self._load_auth_token(force_reload=True)
                    return h

                proc = self._spawn_daemon_process()
                respawned = False
                deadline = time.time() + wait_timeout
                while time.time() < deadline:
                    h = self.health(timeout=1.5)
                    if h and h.get("ok"):
                        self._load_auth_token(force_reload=True)
                        return h
                    if proc.poll() is not None and not respawned:
                        # Handle overlap with a shutting-down previous daemon: retry spawning once
                        respawned = True
                        time.sleep(0.5)
                        h = self.health(timeout=1.5)
                        if h and h.get("ok"):
                            self._load_auth_token(force_reload=True)
                            return h
                        proc = self._spawn_daemon_process()
                    time.sleep(0.2)
        except FileLockTimeout as exc:
            raise HubClientError(f"Timed out waiting for daemon spawn lock: {exc}") from exc

        log_hint = state_dir / "daemon.log"
        raise HubClientError(
            f"colab-hub daemon failed to become ready on {self.base_url} within {wait_timeout}s. "
            f"Check logs at {log_hint}"
        )

    def _raw_request(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        timeout: float = 150.0,
        *,
        send_auth: bool = True,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
        headers = {"Accept": "application/json"}
        if data is not None or method.upper() == "POST":
            headers["Content-Type"] = "application/json; charset=utf-8"
            if data is None:
                data = b"{}"
        if send_auth:
            tok = self._load_auth_token()
            if tok:
                headers["Authorization"] = f"Bearer {tok}"

        req = urllib.request.Request(url, data=data, method=method, headers=headers)
        try:
            with _NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            try:
                payload = json.loads(raw)
                msg = payload.get("error") or raw
            except Exception:
                payload = raw
                msg = raw
            raise HubClientError(f"HTTP {exc.code}: {msg}", status_code=exc.code, payload=payload) from exc
        except urllib.error.URLError as exc:
            raise HubClientError(f"Cannot reach colab-hub daemon at {self.base_url}: {exc}") from exc

    def request(self, method: str, path: str, body: dict[str, Any] | None = None, timeout: float = 150.0) -> dict[str, Any]:
        if self.auto_start:
            self.ensure_daemon()
        try:
            return self._raw_request(method, path, body=body, timeout=timeout)
        except HubClientError as exc:
            # Daemon may have restarted and rotated its Bearer token; reload daemon.json once and retry
            if exc.status_code == 401 and self._explicit_token is None:
                self._load_auth_token(force_reload=True)
                return self._raw_request(method, path, body=body, timeout=timeout)
            raise

    # High-level convenience wrappers
    def status(self, include_ccu: bool = True) -> dict[str, Any]:
        return self.request("GET", f"/status?ccu={'1' if include_ccu else '0'}", timeout=30.0)

    def reconcile(self) -> dict[str, Any]:
        return self.request("POST", "/reconcile", {}, timeout=45.0)

    def exec_sync(
        self,
        code: str,
        *,
        pool: str | None = None,
        accelerator: str | None = None,
        timeout_s: float = 120.0,
        reset_kernel: bool = False,
    ) -> dict[str, Any]:
        return self.request(
            "POST",
            "/exec",
            {
                "code": code,
                "pool": pool,
                "accelerator": accelerator,
                "timeout_s": timeout_s,
                "reset_kernel": reset_kernel,
            },
            timeout=max(30.0, timeout_s + 45.0),
        )

    def submit_script(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.request("POST", "/jobs/script", payload, timeout=30.0)

    def submit_comfy3d(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.request("POST", "/jobs/comfy3d", payload, timeout=30.0)

    def submit_sfx(self, payload: dict[str, Any]) -> dict[str, Any]:
        # Forward caller shell HF_TOKEN transiently if no explicit hf_token_file is provided
        body = dict(payload)
        if not body.get("hf_token_file") and not body.get("hf_token"):
            caller_hf = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
            if caller_hf and caller_hf.strip():
                body["hf_token"] = caller_hf.strip()
        return self.request("POST", "/jobs/sfx", body, timeout=30.0)

    def submit_rig(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.request("POST", "/jobs/rig", payload, timeout=30.0)

    def job_status(self, job_id: str, tail_bytes: int = 8192) -> dict[str, Any]:
        qid = urllib.parse.quote(job_id, safe="")
        return self.request("GET", f"/jobs/{qid}?tail_bytes={int(tail_bytes)}", timeout=30.0)

    def wait_job(self, job_id: str, timeout_s: float = 90.0, tail_bytes: int = 8192) -> dict[str, Any]:
        qid = urllib.parse.quote(job_id, safe="")
        capped = max(1.0, min(float(timeout_s), 120.0))
        return self.request("POST", f"/jobs/{qid}/wait", {"timeout_s": capped, "tail_bytes": int(tail_bytes)}, timeout=capped + 20.0)

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        qid = urllib.parse.quote(job_id, safe="")
        return self.request("POST", f"/jobs/{qid}/cancel", {}, timeout=35.0)

    def upload(self, local_path: str, remote_path: str, pool: str = "general", accelerator: str | None = None) -> dict[str, Any]:
        return self.request(
            "POST",
            "/files/upload",
            {"local_path": local_path, "remote_path": remote_path, "pool": pool, "accelerator": accelerator},
            timeout=300.0,
        )

    def download(self, remote_path: str, local_path: str, pool: str = "general", accelerator: str | None = None) -> dict[str, Any]:
        return self.request(
            "POST",
            "/files/download",
            {"remote_path": remote_path, "local_path": local_path, "pool": pool, "accelerator": accelerator},
            timeout=300.0,
        )

    def release_pool(self, pool: str, force: bool = False) -> dict[str, Any]:
        qp = urllib.parse.quote(pool, safe="")
        return self.request("POST", f"/pools/{qp}/release", {"force": force}, timeout=45.0)

    def set_pool_ttl(self, pool: str, idle_ttl_sec: int) -> dict[str, Any]:
        qp = urllib.parse.quote(pool, safe="")
        return self.request("POST", f"/pools/{qp}/config", {"idle_ttl_sec": int(idle_ttl_sec)}, timeout=20.0)

    def shutdown_daemon(self) -> dict[str, Any]:
        self._load_auth_token(force_reload=True)
        return self._raw_request("POST", "/shutdown", {}, timeout=10.0)
