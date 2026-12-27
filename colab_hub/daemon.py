"""Single-instance loopback HTTP daemon for colab-hub (`127.0.0.1:18790`) with Bearer auth & CSRF defense."""

from __future__ import annotations

import argparse
import hmac
import json
import logging
import os
import re
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from filelock import FileLock, Timeout as FileLockTimeout

from . import __version__
from .backend import ColabBackend, OfficialColabBackend
from .config import HubConfig
from .scheduler import HubManager, PoolBusyError

logger = logging.getLogger("colab_hub.daemon")

MAX_JSON_BODY_BYTES = 16 * 1024 * 1024  # 16 MB
_ALLOWED_HOST_RE = re.compile(r"^(127\.0\.0\.1|localhost|\[::1\])(:\d+)?$", re.IGNORECASE)
_REDACT_PATTERNS = (
    (re.compile(r"([?&](?:token|colab-runtime-proxy-token|access_token)=)[^&\s'\"]+", re.IGNORECASE), r"\1<REDACTED>"),
    (re.compile(r"(Bearer\s+)[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE), r"\1<REDACTED>"),
    (re.compile(r"(X-Colab-Runtime-Proxy-Token['\"]?\s*[:=]\s*['\"]?)[^\s,'\"]+", re.IGNORECASE), r"\1<REDACTED>"),
    (re.compile(r"\bhf_[A-Za-z0-9]{12,}\b"), "<REDACTED_HF_TOKEN>"),
)


class RedactingFormatter(logging.Formatter):
    """Logging formatter that strips proxy tokens, bearer tokens, and HF tokens before writing to disk."""

    def format(self, record: logging.LogRecord) -> str:
        msg = super().format(record)
        for pat, repl in _REDACT_PATTERNS:
            msg = pat.sub(repl, msg)
        return msg


def _restrict_file_permissions(path: Path) -> None:
    """Best-effort restrict daemon.json (which contains the local bearer token) to the current OS user."""
    try:
        if sys.platform != "win32":
            os.chmod(path, 0o600)
            return
        user = os.environ.get("USERNAME")
        if user:
            subprocess.run(
                ["icacls", str(path), "/inheritance:r", "/grant:r", f"{user}:(R,W)"],
                capture_output=True,
                timeout=5,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
            )
    except Exception:
        pass


def _require_str(body: dict[str, Any], key: str) -> str:
    val = body.get(key)
    if val is None or not isinstance(val, str) or not val.strip():
        raise ValueError(f"Missing or invalid required string field: {key!r}")
    return val


class HubHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = False
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        manager: HubManager,
        *,
        auth_token: str | None = None,
    ) -> None:
        self.manager = manager
        self.started_at = time.time()
        self.auth_token = auth_token or secrets.token_urlsafe(32)
        super().__init__(server_address, HubRequestHandler)

    def server_bind(self) -> None:
        if sys.platform == "win32" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            try:
                self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            except OSError:
                pass
        super().server_bind()


class HubRequestHandler(BaseHTTPRequestHandler):
    server: HubHTTPServer  # type: ignore[assignment]

    def log_message(self, fmt: str, *args: Any) -> None:
        logger.debug("HTTP %s - " + fmt, self.address_string(), *args)

    def _send_json(self, code: int, payload: Any) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _check_security(self, *, require_auth: bool = True, require_json_ct: bool = False) -> bool:
        # 1) Block DNS rebinding via Host header
        host_hdr = (self.headers.get("Host") or "").strip()
        if host_hdr and not _ALLOWED_HOST_RE.match(host_hdr):
            self._send_json(403, {"ok": False, "error": "Forbidden Host header"})
            return False

        # 2) Block browser cross-origin CSRF (local CLI/MCP clients never send Origin)
        if self.headers.get("Origin"):
            self._send_json(403, {"ok": False, "error": "Browser Origin requests are forbidden"})
            return False

        # 3) Require per-daemon random Bearer token
        if require_auth:
            auth_hdr = (self.headers.get("Authorization") or "").strip()
            expected = f"Bearer {self.server.auth_token}"
            if not hmac.compare_digest(auth_hdr, expected):
                self._send_json(401, {"ok": False, "error": "Unauthorized: missing or invalid Bearer token"})
                return False

        # 4) Enforce application/json on POST to block CORS-safelisted simple requests
        if require_json_ct:
            ct = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if ct != "application/json":
                self._send_json(415, {"ok": False, "error": "Unsupported Media Type: expected application/json"})
                return False

        return True

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length")
        try:
            length = int(raw_len) if raw_len else 0
        except ValueError as exc:
            raise ValueError(f"Invalid Content-Length header: {raw_len!r}") from exc
        if length < 0:
            raise ValueError("Negative Content-Length")
        if length > MAX_JSON_BODY_BYTES:
            raise OverflowError(f"Request body exceeds limit ({MAX_JSON_BODY_BYTES} bytes)")
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"Invalid JSON body: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("JSON request body must be an object")
        return parsed

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        qs = urllib.parse.parse_qs(parsed.query)
        try:
            if path == "/health":
                if not self._check_security(require_auth=False):
                    return
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "pid": os.getpid(),
                        "version": __version__,
                        "port": self.server.server_port,
                        "uptime_s": round(time.time() - self.server.started_at, 1),
                    },
                )
                return

            if not self._check_security(require_auth=True):
                return

            if path == "/status":
                include_ccu = qs.get("ccu", ["1"])[0] != "0"
                self._send_json(200, self.server.manager.get_status(include_ccu=include_ccu))
                return

            if path.startswith("/jobs/"):
                parts = path.strip("/").split("/")
                if len(parts) == 2:
                    job_id = urllib.parse.unquote(parts[1])
                    try:
                        tail_bytes = int(qs.get("tail_bytes", ["8192"])[0])
                    except ValueError as exc:
                        raise ValueError("`tail_bytes` must be an integer") from exc
                    self._send_json(200, self.server.manager.get_job_status(job_id, tail_bytes=tail_bytes))
                    return

            self._send_json(404, {"ok": False, "error": f"Unknown GET endpoint: {path}"})
        except KeyError as exc:
            self._send_json(404, {"ok": False, "error": str(exc)})
        except ValueError as exc:
            self._send_json(400, {"ok": False, "error": str(exc)})
        except Exception as exc:
            logger.exception("GET %s failed", path)
            self._send_json(500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        if not self._check_security(require_auth=True, require_json_ct=True):
            return
        try:
            body = self._read_json_body()

            if path == "/reconcile":
                self._send_json(200, self.server.manager.reconcile_runtimes())
                return

            if path == "/exec":
                code = _require_str(body, "code")
                res = self.server.manager.exec_sync(
                    code,
                    pool=body.get("pool"),
                    accelerator=body.get("accelerator"),
                    timeout_s=float(body.get("timeout_s", 120.0)),
                    reset_kernel=bool(body.get("reset_kernel", False)),
                )
                self._send_json(200, res)
                return

            if path == "/jobs/script":
                self._send_json(200, self.server.manager.submit_script(body))
                return

            if path == "/jobs/comfy3d":
                self._send_json(200, self.server.manager.submit_comfy3d(body))
                return

            if path == "/jobs/sfx":
                self._send_json(200, self.server.manager.submit_sfx(body))
                return

            if path == "/jobs/rig":
                self._send_json(200, self.server.manager.submit_rig(body))
                return

            if path == "/files/upload":
                res = self.server.manager.upload_file(
                    _require_str(body, "local_path"),
                    _require_str(body, "remote_path"),
                    pool=str(body.get("pool") or "general"),
                    accelerator=body.get("accelerator"),
                )
                self._send_json(200, res)
                return

            if path == "/files/download":
                res = self.server.manager.download_file(
                    _require_str(body, "remote_path"),
                    _require_str(body, "local_path"),
                    pool=str(body.get("pool") or "general"),
                    accelerator=body.get("accelerator"),
                )
                self._send_json(200, res)
                return

            if path.startswith("/jobs/"):
                parts = path.strip("/").split("/")
                if len(parts) == 3 and parts[2] == "wait":
                    job_id = urllib.parse.unquote(parts[1])
                    res = self.server.manager.wait_job(
                        job_id,
                        timeout_s=float(body.get("timeout_s", 90.0)),
                        tail_bytes=int(body.get("tail_bytes", 8192)),
                    )
                    self._send_json(200, res)
                    return
                if len(parts) == 3 and parts[2] == "cancel":
                    job_id = urllib.parse.unquote(parts[1])
                    self._send_json(200, self.server.manager.cancel_job(job_id))
                    return

            if path.startswith("/pools/"):
                parts = path.strip("/").split("/")
                if len(parts) == 3 and parts[2] == "release":
                    pname = urllib.parse.unquote(parts[1])
                    res = self.server.manager.release_pool(pname, force=bool(body.get("force", False)))
                    self._send_json(200 if res.get("ok") else 409, res)
                    return
                if len(parts) == 3 and parts[2] == "config":
                    pname = urllib.parse.unquote(parts[1])
                    res = self.server.manager.update_pool_config(
                        pname,
                        idle_ttl_sec=body.get("idle_ttl_sec"),
                    )
                    self._send_json(200, res)
                    return

            if path == "/shutdown":
                self._send_json(200, {"ok": True, "message": "Shutting down colab-hub daemon."})
                threading.Thread(target=self.server.shutdown, daemon=True).start()
                return

            self._send_json(404, {"ok": False, "error": f"Unknown POST endpoint: {path}"})
        except OverflowError as exc:
            self._send_json(413, {"ok": False, "error": str(exc)})
        except PoolBusyError as exc:
            self._send_json(409, {"ok": False, "error": str(exc)})
        except KeyError as exc:
            self._send_json(404, {"ok": False, "error": str(exc)})
        except (ValueError, FileNotFoundError) as exc:
            self._send_json(400, {"ok": False, "error": str(exc)})
        except Exception as exc:
            logger.exception("POST %s failed", path)
            self._send_json(500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})


def _configure_logging(log_path: Path) -> None:
    handler = RotatingFileHandler(log_path, maxBytes=10 * 1024 * 1024, backupCount=3, encoding="utf-8")
    handler.setFormatter(RedactingFormatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()
    root.addHandler(handler)


def run_daemon(config: HubConfig | None = None, backend: ColabBackend | None = None) -> int:
    cfg = config or HubConfig.load()
    state_dir = Path(cfg.state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)

    _configure_logging(state_dir / "daemon.log")

    lock = FileLock(str(state_dir / "daemon.lock"), timeout=3.0)
    try:
        lock.acquire()
    except FileLockTimeout:
        logger.info("Another colab-hub daemon already holds %s; exiting.", state_dir / "daemon.lock")
        return 0

    meta_path = state_dir / "daemon.json"
    manager: HubManager | None = None
    server: HubHTTPServer | None = None
    try:
        be = backend or OfficialColabBackend(proxy=cfg.proxy)
        # Bind HTTP server FIRST before network reconciliation so `/health` responds immediately!
        manager = HubManager(cfg, be, auto_reconcile=False)
        server = HubHTTPServer((cfg.host, cfg.port), manager)

        meta_tmp = state_dir / f"daemon.{os.getpid()}.tmp"
        meta_tmp.write_text(
            json.dumps(
                {
                    "pid": os.getpid(),
                    "host": cfg.host,
                    "port": server.server_port,
                    "version": __version__,
                    "started_at": time.time(),
                    "auth_token": server.auth_token,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        _restrict_file_permissions(meta_tmp)
        meta_tmp.replace(meta_path)
        _restrict_file_permissions(meta_path)

        # Trigger initial runtime reconciliation asynchronously after port is bound
        def _bg_reconcile() -> None:
            try:
                assert manager is not None
                manager.reconcile_runtimes()
            except Exception as exc:
                logger.warning("Background initial reconcile failed: %s", exc)

        threading.Thread(target=_bg_reconcile, name="colab-hub-init-reconcile", daemon=True).start()
        logger.info("colab-hub daemon listening on http://%s:%d (pid=%d)", cfg.host, server.server_port, os.getpid())

        def _sig_handler(_signum, _frame):
            if server is not None:
                threading.Thread(target=server.shutdown, daemon=True).start()

        for sig_name in ("SIGINT", "SIGTERM", "SIGBREAK"):
            sig = getattr(signal, sig_name, None)
            if sig is not None:
                try:
                    signal.signal(sig, _sig_handler)
                except Exception:
                    pass

        server.serve_forever(poll_interval=0.5)
    finally:
        if manager is not None:
            manager.shutdown(join_timeout=5.0)
        if server is not None:
            server.server_close()
        try:
            meta_path.unlink(missing_ok=True)
        except OSError:
            pass
        lock.release()
        logger.info("colab-hub daemon stopped cleanly.")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="colab-hub single-instance local daemon")
    parser.add_argument("--config", type=Path, help="Optional config.json path")
    parser.add_argument("--port", type=int, help="Override listen port")
    args = parser.parse_args()
    cfg = HubConfig.load(config_path=args.config)
    if args.port:
        cfg.port = args.port
    sys.exit(run_daemon(cfg))


if __name__ == "__main__":
    main()
