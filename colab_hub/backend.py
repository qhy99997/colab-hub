"""Colab backend abstraction wrapping Google's official `google-colab-cli` (thread-safe & Windows-native)."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import urllib.request
import uuid
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

from colab_cli import auth, client, runtime
from colab_cli.utils import get_status_code
from google.auth.exceptions import RefreshError
from google.auth.transport.requests import AuthorizedSession, Request
from google.oauth2.credentials import Credentials

from . import transport

logger = logging.getLogger("colab_hub.backend")


@dataclass
class RemoteRuntime:
    endpoint: str
    accelerator: str
    variant: str
    high_mem: bool
    url: str
    token: str
    expires_at: float  # Unix timestamp (UTC)
    kernel_id: str | None = None
    session_id: str | None = None
    notebook_hash: str | None = None
    assigned_at: float = field(default_factory=time.monotonic)

    def seconds_until_expiry(self) -> float:
        return self.expires_at - time.time()

    def with_refreshed(self, url: str, token: str, expires_at: float) -> "RemoteRuntime":
        """Copy-on-write refresh so readers never observe half-mutated credentials."""
        return replace(self, url=url, token=token, expires_at=expires_at)

    def public_summary(self) -> dict[str, Any]:
        return {
            "endpoint": self.endpoint,
            "accelerator": self.accelerator,
            "variant": self.variant,
            "high_mem": self.high_mem,
            "url": self.url,
            "token_ttl_sec": max(0, int(self.seconds_until_expiry())),
            "kernel_id": self.kernel_id,
        }


@dataclass
class ExecResult:
    ok: bool
    stdout: str = ""
    stderr: str = ""
    result: str | None = None
    error: str | None = None
    kernel_id: str | None = None
    session_id: str | None = None
    elapsed_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "result": self.result,
            "error": self.error,
            "kernel_id": self.kernel_id,
            "session_id": self.session_id,
            "elapsed_s": self.elapsed_s,
        }


class ColabBackend(Protocol):
    def get_ccu_info(self) -> dict[str, Any]: ...
    def list_assignments(self) -> list[RemoteRuntime]: ...
    def assign_runtime(self, accelerator: str, variant: str, high_mem: bool = False) -> RemoteRuntime: ...
    def unassign_runtime(self, endpoint: str) -> None: ...
    def execute_ws(
        self,
        rt: RemoteRuntime,
        code: str,
        *,
        timeout: float = 120.0,
        reuse_kernel: bool = True,
    ) -> ExecResult: ...
    def restart_kernel(self, rt: RemoteRuntime) -> None: ...


def _is_ws_proxy_auth_error(exc: BaseException) -> bool:
    """Detect proxy 401/403/404 auth/gone errors raised by requests or websocket-client."""
    code = get_status_code(exc)
    if code in (401, 403, 404):
        return True
    status_attr = getattr(exc, "status_code", None)
    if status_attr in (401, 403, 404):
        return True
    resp = getattr(exc, "response", None)
    if resp is not None and getattr(resp, "status_code", None) in (401, 403, 404):
        return True
    msg = str(exc)
    for marker in ("Handshake status 401", "Handshake status 403", "Handshake status 404", "401 Unauthorized", "403 Forbidden"):
        if marker in msg:
            return True
    return False


def _configure_proxy_once(explicit_proxy: str | None) -> None:
    """Align proxy env vars once at init so requests, urllib, and websocket-client use the same proxy."""
    no_proxy = os.environ.get("NO_PROXY") or os.environ.get("no_proxy") or ""
    existing_items = [x.strip() for x in no_proxy.split(",") if x.strip()]
    for host in ("127.0.0.1", "localhost", "::1"):
        if host not in existing_items:
            existing_items.append(host)
    os.environ["NO_PROXY"] = ",".join(existing_items)
    os.environ["no_proxy"] = os.environ["NO_PROXY"]

    effective = explicit_proxy or os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    if not effective:
        # On Windows system-proxy setups, requests/urllib read WinINET registry while websocket-client only reads env.
        sys_proxies = urllib.request.getproxies()
        effective = sys_proxies.get("https") or sys_proxies.get("http")
        if effective and "://" not in effective:
            effective = f"http://{effective}"

    if effective:
        if effective.lower().startswith("socks"):
            logger.warning(
                "SOCKS proxy %r detected; urllib/websocket-client may require an HTTP proxy port instead.",
                effective,
            )
        else:
            os.environ["HTTP_PROXY"] = effective
            os.environ["HTTPS_PROXY"] = effective


class OfficialColabBackend:
    """Thread-safe backend using `colab_cli.auth` (non-interactive keyring), `colab_cli.client.Client`, and `ColabRuntime`."""

    def __init__(self, proxy: str | None = None) -> None:
        self._proxy = proxy
        self._auth_lock = threading.Lock()
        self._creds: Credentials | None = None
        _configure_proxy_once(proxy)

    def _get_valid_creds(self) -> Credentials:
        """Load or refresh OAuth2 Credentials from Windows Credential Manager without ever calling interactive input()."""
        with self._auth_lock:
            if self._creds is None:
                token_json = auth._get_token_from_keyring()
                if not token_json:
                    raise RuntimeError(
                        "Google Colab OAuth token missing from Windows Credential Manager. "
                        "Run `colab-hub login` in an Antigravity terminal first."
                    )
                self._creds = Credentials.from_authorized_user_info(json.loads(token_json))

            if not self._creds.valid:
                if self._creds.expired and self._creds.refresh_token:
                    try:
                        self._creds.refresh(Request())
                        try:
                            auth._save_token_to_keyring(self._creds.to_json())
                        except Exception as save_exc:
                            logger.debug("Could not persist refreshed OAuth token to keyring: %s", save_exc)
                    except RefreshError as exc:
                        # Clear cached credentials so a subsequent `colab-hub login` recovers the running daemon immediately.
                        self._creds = None
                        raise RuntimeError(
                            f"Google Colab OAuth token refresh failed ({exc}). Run `colab-hub login` to re-authenticate."
                        ) from exc
                else:
                    self._creds = None
                    raise RuntimeError(
                        "Stored Google Colab OAuth token is invalid and has no refresh_token. Run `colab-hub login`."
                    )
            return self._creds

    def _new_client(self) -> client.Client:
        """Create a per-call Client with its own AuthorizedSession (requests.Session is not thread-safe)."""
        creds = self._get_valid_creds()
        session = AuthorizedSession(creds)
        return client.Client(client.Prod(), session, use_public_api=False)

    def get_ccu_info(self) -> dict[str, Any]:
        c = self._new_client()
        info = c.get_consumption_user_info()
        if hasattr(info, "model_dump"):
            return info.model_dump(mode="json")
        return {"repr": repr(info)}

    def list_assignments(self) -> list[RemoteRuntime]:
        c = self._new_client()
        now = time.time()
        out: list[RemoteRuntime] = []
        for a in c.list_assignments():
            acc = a.accelerator.value if hasattr(a.accelerator, "value") else str(a.accelerator)
            var_val = a.variant.value if hasattr(a.variant, "value") else a.variant
            var_str = {0: "DEFAULT", 1: "GPU", 2: "TPU"}.get(var_val, str(var_val))
            shape_val = a.machine_shape.value if hasattr(a.machine_shape, "value") else a.machine_shape
            high_mem = shape_val in (1, "HIGH_RAM", "SHAPE_HIGHMEM")
            ttl = max(60, int(a.runtime_proxy_info.token_expires_in_seconds))
            out.append(
                RemoteRuntime(
                    endpoint=a.endpoint,
                    accelerator=str(acc).upper(),
                    variant=var_str,
                    high_mem=high_mem,
                    url=a.runtime_proxy_info.url,
                    token=a.runtime_proxy_info.token,
                    expires_at=now + ttl,
                )
            )
        return out

    def assign_runtime(self, accelerator: str, variant: str, high_mem: bool = False) -> RemoteRuntime:
        c = self._new_client()
        acc_enum = client.Accelerator(accelerator.upper())
        var_enum = client.Variant(variant.upper()) if variant.upper() in ("DEFAULT", "GPU", "TPU") else (
            client.Variant.GPU if acc_enum != client.Accelerator.NONE else client.Variant.DEFAULT
        )
        shape_enum = client.resolve_assign_shape(acc_enum, high_mem=high_mem)
        nbh = uuid.uuid4()
        now = time.time()
        assigned = c.assign(nbh, variant=var_enum, accelerator=acc_enum, shape=shape_enum)
        ttl = max(60, int(assigned.runtime_proxy_info.token_expires_in_seconds))
        return RemoteRuntime(
            endpoint=assigned.endpoint,
            accelerator=acc_enum.value,
            variant=var_enum.value,
            high_mem=(shape_enum == client.Shape.HIGH_RAM),
            url=assigned.runtime_proxy_info.url,
            token=assigned.runtime_proxy_info.token,
            expires_at=now + ttl,
            notebook_hash=str(nbh),
        )

    def unassign_runtime(self, endpoint: str) -> None:
        c = self._new_client()
        c.unassign(endpoint)

    def execute_ws(
        self,
        rt: RemoteRuntime,
        code: str,
        *,
        timeout: float = 120.0,
        reuse_kernel: bool = True,
    ) -> ExecResult:
        t0 = time.time()
        col_rt = runtime.ColabRuntime(
            url=rt.url,
            token=rt.token,
            kernel_id=rt.kernel_id if reuse_kernel else None,
            session_id=rt.session_id if reuse_kernel else None,
        )
        try:
            outputs = col_rt.execute_code(code, timeout=timeout)
            if reuse_kernel:
                rt.kernel_id = col_rt.kernel_id
                rt.session_id = col_rt.session_id
            stdout_parts: list[str] = []
            stderr_parts: list[str] = []
            result_val: str | None = None
            err_msg: str | None = None
            for out in outputs:
                otype = out.get("output_type")
                if otype == "stream":
                    if out.get("name") == "stderr":
                        stderr_parts.append(out.get("text", ""))
                    else:
                        stdout_parts.append(out.get("text", ""))
                elif otype in ("execute_result", "display_data"):
                    data = out.get("data") or {}
                    if "text/plain" in data:
                        txt = data["text/plain"]
                        result_val = "".join(txt) if isinstance(txt, list) else str(txt)
                elif otype == "error":
                    ename = out.get("ename", "Error")
                    evalue = out.get("evalue", "")
                    tb = out.get("traceback") or []
                    err_msg = f"{ename}: {evalue}" + ("\n" + "\n".join(tb[-8:]) if tb else "")
            return ExecResult(
                ok=(err_msg is None),
                stdout="".join(stdout_parts),
                stderr="".join(stderr_parts),
                result=result_val,
                error=err_msg,
                kernel_id=col_rt.kernel_id,
                session_id=col_rt.session_id,
                elapsed_s=round(time.time() - t0, 2),
            )
        except Exception as exc:
            if reuse_kernel:
                rt.kernel_id = None
                rt.session_id = None
            if _is_ws_proxy_auth_error(exc):
                raise transport.ProxyAuthExpiredError(
                    f"Colab proxy auth/runtime error during WebSocket execution: {type(exc).__name__}: {exc}"
                ) from exc
            return ExecResult(
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
                elapsed_s=round(time.time() - t0, 2),
            )
        finally:
            try:
                # Shut down ephemeral kernels (`reuse_kernel=False`) to prevent Colab host RAM leaks.
                col_rt.stop(shutdown_kernel=(not reuse_kernel))
            except Exception:
                pass

    def restart_kernel(self, rt: RemoteRuntime) -> None:
        if not rt.kernel_id:
            return
        col_rt = runtime.ColabRuntime(
            url=rt.url,
            token=rt.token,
            kernel_id=rt.kernel_id,
            session_id=rt.session_id,
        )
        try:
            col_rt.restart(timeout=30.0)
        except Exception as exc:
            rt.kernel_id = None
            rt.session_id = None
            if _is_ws_proxy_auth_error(exc):
                raise transport.ProxyAuthExpiredError(
                    f"Colab proxy auth error during kernel restart: {type(exc).__name__}: {exc}"
                ) from exc
            raise
        finally:
            try:
                col_rt.stop(shutdown_kernel=False)
            except Exception:
                pass
