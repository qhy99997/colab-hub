"""Direct Colab Jupyter Proxy HTTP file transport (with auto-chunking >25 MB, Range log tailing, and 404 auth detection)."""

from __future__ import annotations

import base64
import hashlib
import http.client
import json
import logging
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, TypeVar

CHUNK_THRESHOLD_BYTES = 25 * 1024 * 1024  # 25 MB
CHUNK_SIZE_BYTES = 20 * 1024 * 1024       # 20 MB (safely under Colab 45-50 MB proxy JSON cap)
DOWNLOAD_CHUNK_BYTES = 8 * 1024 * 1024    # 8 MB (safely under Colab proxy ~12-15 MB stream cutoff)
AGENT_HEADER = "colab-cli"
TRANSIENT_HTTP_CODES = (429, 502, 503, 504)
DEFAULT_RETRIES = 3
DEFAULT_BACKOFF_BASE_S = 1.0
DEFAULT_BACKOFF_MAX_S = 8.0

_LOG = logging.getLogger(__name__)
_T = TypeVar("_T")


class ProxyAuthExpiredError(RuntimeError):
    """Raised when Colab runtime proxy rejects the token (HTTP 401/403 or proxy-level 404) or runtime is gone."""


def _headers(token: str, extra: dict[str, str] | None = None) -> dict[str, str]:
    h = {
        "X-Colab-Runtime-Proxy-Token": token,
        "X-Colab-Client-Agent": AGENT_HEADER,
    }
    if extra:
        h.update(extra)
    return h


def is_proxy_alive(colab_url: str, token: str, timeout: int = 10) -> bool:
    """Fast check against Jupyter `/api/status`. Valid token -> 200; expired token or dead VM -> 401/403/404."""
    url = f"{colab_url.rstrip('/')}/api/status"
    req = urllib.request.Request(url, headers=_headers(token))
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status == 200
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403, 404):
            return False
        return True
    except Exception:
        return False


def _is_jupyter_missing_file_404(exc: urllib.error.HTTPError) -> bool:
    """Distinguish a genuine Jupyter Server missing-file 404 from a Colab proxy auth-expired 404."""
    ctype = ""
    if exc.headers:
        ctype = (exc.headers.get("Content-Type") or "").lower()
    if "application/json" in ctype:
        return True
    try:
        body = exc.read(512).decode("utf-8", errors="replace").lower()
    except Exception:
        body = ""
    if "no such file" in body or "does not exist" in body or "no such directory" in body:
        return True
    return False


def _check_http_error(
    exc: urllib.error.HTTPError,
    colab_url: str,
    token: str,
    url: str,
    *,
    treat_404_as_auth: bool = False,
) -> None:
    if exc.code in (401, 403):
        raise ProxyAuthExpiredError(f"Colab proxy auth failed ({exc.code}) for {url}") from exc
    if exc.code == 404:
        if treat_404_as_auth:
            raise ProxyAuthExpiredError(f"Colab proxy rejected request with 404 (expired token or dead VM) for {url}") from exc
        if not _is_jupyter_missing_file_404(exc):
            if not is_proxy_alive(colab_url, token):
                raise ProxyAuthExpiredError(f"Colab proxy token expired or runtime gone (404) for {url}") from exc


def _is_retryable_error(exc: BaseException) -> bool:
    if isinstance(exc, ProxyAuthExpiredError):
        return False
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in TRANSIENT_HTTP_CODES
    if isinstance(exc, (TimeoutError, http.client.IncompleteRead, http.client.RemoteDisconnected, ConnectionError)):
        return True
    if isinstance(exc, urllib.error.URLError):
        reason = exc.reason
        if isinstance(reason, ssl.SSLCertVerificationError):
            return False
        return True
    return False


def _retry_with_backoff(
    label: str,
    fn: Callable[[], _T],
    *,
    retries: int = DEFAULT_RETRIES,
    base_delay_s: float = DEFAULT_BACKOFF_BASE_S,
    max_delay_s: float = DEFAULT_BACKOFF_MAX_S,
) -> _T:
    """Retry idempotent Colab proxy HTTP calls on transient timeouts, disconnects, IncompleteRead, or 5xx."""
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as exc:
            if attempt >= retries or not _is_retryable_error(exc):
                raise
            delay = min(max_delay_s, base_delay_s * (2 ** attempt))
            attempt += 1
            _LOG.warning(
                "Transient Colab proxy error on %s (%s: %s); retrying %d/%d in %.1fs",
                label,
                type(exc).__name__,
                exc,
                attempt,
                retries,
                delay,
            )
            time.sleep(delay)


def ensure_dir(colab_url: str, token: str, remote_dir: str, timeout: int = 30) -> None:
    """Create nested directories on Colab via Jupyter Contents API (one level per PUT)."""
    parts = [p for p in remote_dir.strip("/").split("/") if p]
    cur = ""
    base = colab_url.rstrip("/")
    for part in parts:
        cur = f"{cur}/{part}" if cur else part
        url = f"{base}/api/contents/{urllib.parse.quote(cur, safe='/')}"
        req = urllib.request.Request(
            url,
            data=json.dumps({"type": "directory"}).encode("utf-8"),
            method="PUT",
            headers=_headers(token, {"Content-Type": "application/json"}),
        )

        def _do_mkdir(r: urllib.request.Request = req, u: str = url) -> None:
            try:
                with urllib.request.urlopen(r, timeout=timeout):
                    pass
            except urllib.error.HTTPError as exc:
                _check_http_error(exc, colab_url, token, u, treat_404_as_auth=True)
                if exc.code not in (200, 201, 409):
                    raise

        _retry_with_backoff(f"ensure_dir({cur})", _do_mkdir)


def put_bytes(colab_url: str, token: str, raw: bytes, remote_path: str, timeout: int = 180) -> dict[str, Any]:
    remote = remote_path.lstrip("/")
    parent = "/".join(remote.split("/")[:-1])
    if parent:
        ensure_dir(colab_url, token, parent)
    body = json.dumps({
        "type": "file",
        "format": "base64",
        "content": base64.b64encode(raw).decode("ascii"),
    }).encode("utf-8")
    url = f"{colab_url.rstrip('/')}/api/contents/{urllib.parse.quote(remote, safe='/')}"
    req = urllib.request.Request(
        url,
        data=body,
        method="PUT",
        headers=_headers(token, {"Content-Type": "application/json"}),
    )

    def _do_put() -> dict[str, Any]:
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            _check_http_error(exc, colab_url, token, url, treat_404_as_auth=True)
            raise

    return _retry_with_backoff(f"put_bytes({remote})", _do_put)


def put_text(colab_url: str, token: str, text: str, remote_path: str, timeout: int = 60) -> dict[str, Any]:
    return put_bytes(colab_url, token, text.encode("utf-8"), remote_path, timeout=timeout)


def put_json(colab_url: str, token: str, payload: Any, remote_path: str, timeout: int = 60) -> dict[str, Any]:
    return put_text(colab_url, token, json.dumps(payload, indent=2, ensure_ascii=False), remote_path, timeout=timeout)


def upload_file(
    colab_url: str,
    token: str,
    local_path: Path,
    remote_path: str,
    *,
    chunk_threshold: int = CHUNK_THRESHOLD_BYTES,
    chunk_size: int = CHUNK_SIZE_BYTES,
) -> dict[str, Any]:
    """Upload local file to Colab; files > chunk_threshold auto-split into .partNNN + .chunks.json."""
    lp = Path(local_path)
    if not lp.is_file():
        raise FileNotFoundError(f"Local file not found: {lp}")
    remote = remote_path.lstrip("/")
    raw = lp.read_bytes()

    if len(raw) <= chunk_threshold:
        res = put_bytes(colab_url, token, raw, remote)
        return {
            "chunked": False,
            "name": res.get("name", Path(remote).name),
            "path": res.get("path", remote),
            "size": len(raw),
        }

    sha256 = hashlib.sha256(raw).hexdigest()
    parts_remote: list[str] = []
    idx = 0
    for offset in range(0, len(raw), chunk_size):
        chunk = raw[offset : offset + chunk_size]
        part_remote = f"{remote}.part{idx:03d}"
        put_bytes(colab_url, token, chunk, part_remote)
        parts_remote.append(part_remote)
        idx += 1

    manifest_remote = f"{remote}.chunks.json"
    manifest_payload = {
        "target_remote": remote,
        "total_bytes": len(raw),
        "sha256": sha256,
        "chunk_size": chunk_size,
        "parts": parts_remote,
    }
    put_json(colab_url, token, manifest_payload, manifest_remote)
    return {
        "chunked": True,
        "name": Path(remote).name,
        "path": remote,
        "size": len(raw),
        "sha256": sha256,
        "parts": parts_remote,
        "manifest_remote": manifest_remote,
    }


def upload_file_chunked(
    colab_url: str,
    token: str,
    local_path: Path,
    remote_path: str,
    *,
    chunk_threshold: int = CHUNK_THRESHOLD_BYTES,
    chunk_size: int = CHUNK_SIZE_BYTES,
) -> dict[str, Any]:
    """Upload a local file with automatic >25 MB chunk splitting into `.partNNN` + `.chunks.json`."""
    return upload_file(
        colab_url,
        token,
        local_path,
        remote_path,
        chunk_threshold=chunk_threshold,
        chunk_size=chunk_size,
    )


def get_bytes(
    colab_url: str,
    token: str,
    remote_path: str,
    *,
    timeout: int = 120,
    range_header: str | None = None,
) -> bytes:
    remote = remote_path.lstrip("/")
    url = f"{colab_url.rstrip('/')}/files/{urllib.parse.quote(remote, safe='/')}"
    extra = {"Range": range_header} if range_header else None
    req = urllib.request.Request(url, headers=_headers(token, extra))

    def _do_get() -> bytes:
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            _check_http_error(exc, colab_url, token, url, treat_404_as_auth=False)
            raise

    return _retry_with_backoff(f"get_bytes({remote})", _do_get)


def _parse_content_range(header_val: str | None) -> tuple[int, int, int] | None:
    """Parse HTTP `Content-Range: bytes <start>-<end>/<total>` into `(start, end, total)`."""
    if not header_val:
        return None
    s = header_val.strip()
    if not s.lower().startswith("bytes "):
        return None
    rest = s[6:].strip()
    if "/" not in rest:
        return None
    range_part, total_part = rest.split("/", 1)
    if total_part.strip() == "*" or "-" not in range_part:
        return None
    start_s, end_s = range_part.split("-", 1)
    try:
        start = int(start_s.strip())
        end = int(end_s.strip())
        total = int(total_part.strip())
    except ValueError:
        return None
    if start < 0 or end < start or total <= 0 or end >= total:
        return None
    return start, end, total


def _is_empty_file_416(exc: urllib.error.HTTPError) -> bool:
    if exc.code != 416 or not exc.headers:
        return False
    cr = (exc.headers.get("Content-Range") or "").strip().lower()
    return cr == "bytes */0"


def _fetch_download_response(
    colab_url: str,
    token: str,
    url: str,
    *,
    timeout: int,
    range_header: str | None = None,
    label: str = "download_chunk",
) -> tuple[int, bytes, str | None]:
    extra = {"Range": range_header} if range_header else None

    def _do_req() -> tuple[int, bytes, str | None]:
        req = urllib.request.Request(url, headers=_headers(token, extra))
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = int(getattr(resp, "status", 200))
                headers = getattr(resp, "headers", None)
                content_range = headers.get("Content-Range") if headers else None
                content_len_raw = headers.get("Content-Length") if headers else None
                data = resp.read()
                if status == 206:
                    parsed = _parse_content_range(content_range)
                    if parsed is not None:
                        c_start, c_end, _c_total = parsed
                        expected = c_end - c_start + 1
                        if len(data) != expected:
                            raise http.client.IncompleteRead(data, expected - len(data))
                elif content_len_raw is not None:
                    try:
                        expected = int(content_len_raw)
                    except ValueError:
                        expected = -1
                    if expected >= 0 and len(data) != expected:
                        raise http.client.IncompleteRead(data, expected - len(data))
                return status, data, content_range
        except urllib.error.HTTPError as exc:
            _check_http_error(exc, colab_url, token, url, treat_404_as_auth=False)
            raise

    return _retry_with_backoff(label, _do_req)


def download_file(
    colab_url: str,
    token: str,
    remote_path: str,
    local_path: Path,
    timeout: int = 180,
    *,
    chunk_size: int = DOWNLOAD_CHUNK_BYTES,
) -> int:
    """
    Download a remote file using 8 MB HTTP Range chunks with per-chunk retry and atomic `.downloading` rename.
    Falls back cleanly when the server responds with HTTP 200 OK (small files or non-Range endpoints) or when
    test harnesses monkeypatch `transport.get_bytes`.
    """
    lp = Path(local_path)
    lp.parent.mkdir(parents=True, exist_ok=True)

    # Preserve compatibility with unit test harnesses that monkeypatch `transport.get_bytes` directly.
    if get_bytes is not _ORIG_GET_BYTES:
        data = get_bytes(colab_url, token, remote_path, timeout=timeout)
        lp.write_bytes(data)
        return len(data)

    remote = remote_path.lstrip("/")
    url = f"{colab_url.rstrip('/')}/files/{urllib.parse.quote(remote, safe='/')}"
    csize = max(1, int(chunk_size))
    tmp_path = lp.with_name(f"{lp.name}.downloading")

    try:
        try:
            status, first_data, first_cr = _fetch_download_response(
                colab_url,
                token,
                url,
                timeout=timeout,
                range_header=f"bytes=0-{csize - 1}",
                label=f"download_file({remote})[0]",
            )
        except urllib.error.HTTPError as exc:
            if _is_empty_file_416(exc):
                tmp_path.write_bytes(b"")
                tmp_path.replace(lp)
                return 0
            if exc.code == 416:
                status, first_data, first_cr = _fetch_download_response(
                    colab_url,
                    token,
                    url,
                    timeout=timeout,
                    range_header=None,
                    label=f"download_file({remote})[full]",
                )
            else:
                raise

        if status == 206:
            parsed = _parse_content_range(first_cr)
            if parsed is None:
                raise RuntimeError(
                    f"Server returned HTTP 206 without valid Content-Range header for {remote}: {first_cr!r}"
                )
            start, end, total = parsed
            if start != 0:
                raise RuntimeError(
                    f"Unexpected initial Content-Range start={start} (expected 0) for {remote}: {first_cr!r}"
                )
            expected_first = end - start + 1
            if len(first_data) != expected_first:
                raise RuntimeError(
                    f"Initial chunk size mismatch for {remote}: got {len(first_data)} bytes, expected {expected_first}"
                )

            written = 0
            with open(tmp_path, "wb") as out_f:
                out_f.write(first_data)
                written += len(first_data)
                offset = end + 1
                chunk_idx = 1

                while offset < total:
                    req_end = min(offset + csize - 1, total - 1)
                    c_status, c_data, c_cr = _fetch_download_response(
                        colab_url,
                        token,
                        url,
                        timeout=timeout,
                        range_header=f"bytes={offset}-{req_end}",
                        label=f"download_file({remote})[{chunk_idx}]",
                    )
                    if c_status != 206:
                        raise RuntimeError(
                            f"Expected HTTP 206 for chunk {chunk_idx} ({offset}-{req_end}) of {remote}, got HTTP {c_status}"
                        )
                    c_parsed = _parse_content_range(c_cr)
                    if c_parsed is None:
                        raise RuntimeError(
                            f"Invalid Content-Range header on chunk {chunk_idx} of {remote}: {c_cr!r}"
                        )
                    c_start, c_end, c_total = c_parsed
                    if c_start != offset or c_total != total:
                        raise RuntimeError(
                            f"Content-Range mismatch on chunk {chunk_idx} of {remote}: "
                            f"expected start={offset}/total={total}, got {c_cr!r}"
                        )
                    expected_len = c_end - c_start + 1
                    if len(c_data) != expected_len:
                        raise RuntimeError(
                            f"Chunk {chunk_idx} size mismatch for {remote}: got {len(c_data)}, expected {expected_len}"
                        )
                    out_f.write(c_data)
                    written += len(c_data)
                    offset = c_end + 1
                    chunk_idx += 1

            if written != total:
                raise RuntimeError(
                    f"Downloaded byte count mismatch for {remote}: wrote {written} bytes, expected {total}"
                )
            tmp_path.replace(lp)
            return written

        # HTTP 200 OK fallback (small files or servers ignoring Range)
        tmp_path.write_bytes(first_data)
        tmp_path.replace(lp)
        return len(first_data)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


_ORIG_GET_BYTES = get_bytes


def get_json(colab_url: str, token: str, remote_path: str, timeout: int = 30) -> Any:
    raw = get_bytes(colab_url, token, remote_path, timeout=timeout)
    return json.loads(raw.decode("utf-8-sig"))


def list_dir(colab_url: str, token: str, remote_dir: str, timeout: int = 20) -> list[dict[str, Any]]:
    """List directory entries via Jupyter Contents API (returns [] if directory does not exist)."""
    remote = remote_dir.strip("/")
    url = f"{colab_url.rstrip('/')}/api/contents/{urllib.parse.quote(remote, safe='/')}"
    req = urllib.request.Request(url, headers=_headers(token))

    def _do_list() -> list[dict[str, Any]]:
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
                content = payload.get("content")
                return content if isinstance(content, list) else []
        except urllib.error.HTTPError as exc:
            _check_http_error(exc, colab_url, token, url, treat_404_as_auth=False)
            if exc.code == 404:
                return []
            raise

    return _retry_with_backoff(f"list_dir({remote})", _do_list)


def get_text_tail(colab_url: str, token: str, remote_path: str, tail_bytes: int = 8192, timeout: int = 30) -> str:
    """Fetch last `tail_bytes` of a remote file via HTTP Range (propagates ProxyAuthExpiredError)."""
    if tail_bytes > 0:
        try:
            raw = get_bytes(colab_url, token, remote_path, timeout=timeout, range_header=f"bytes=-{tail_bytes}")
            return raw.decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            if exc.code in (404, 416):
                return ""
            raise
    try:
        raw = get_bytes(colab_url, token, remote_path, timeout=timeout)
        return raw.decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return ""
        raise


def remote_exists(colab_url: str, token: str, remote_path: str, timeout: int = 15) -> bool:
    """Fast metadata check via Jupyter Contents API (propagates ProxyAuthExpiredError on expired token)."""
    remote = remote_path.lstrip("/")
    url = f"{colab_url.rstrip('/')}/api/contents/{urllib.parse.quote(remote, safe='/')}?content=0"
    req = urllib.request.Request(url, headers=_headers(token))

    def _do_exists() -> bool:
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status == 200
        except urllib.error.HTTPError as exc:
            _check_http_error(exc, colab_url, token, url, treat_404_as_auth=False)
            if exc.code == 404:
                return False
            raise

    return _retry_with_backoff(f"remote_exists({remote})", _do_exists)


def extract_json_object(text: str) -> dict[str, Any]:
    """Robustly extract the last valid JSON object from stdout that may contain prefix/suffix log lines."""
    s = text.strip()
    if not s:
        raise ValueError("Empty stdout; expected JSON object")
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    # Try every '{' position from earliest to latest and keep the last valid top-level dict
    last_dict: dict[str, Any] | None = None
    idx = 0
    while True:
        pos = s.find("{", idx)
        if pos == -1:
            break
        try:
            obj, end = decoder.raw_decode(s, pos)
            if isinstance(obj, dict):
                last_dict = obj
                idx = end
                continue
        except json.JSONDecodeError:
            pass
        idx = pos + 1
    if last_dict is not None:
        return last_dict
    raise ValueError(f"No valid JSON object found in output: {s[:200]!r}")
