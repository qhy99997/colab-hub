"""Core HubManager: pool isolation, runtime adoption, token refresh, FIFO queues, heartbeat watchdog, and idle TTL reaper."""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import comfy3d_adapter, remote_runner, rig_adapter, sfx_adapter, transport
from .backend import ColabBackend, ExecResult, RemoteRuntime
from .config import HubConfig, PoolSpec, gpu_can_host

logger = logging.getLogger("colab_hub.scheduler")

TERMINAL_STATES = frozenset({"succeeded", "failed", "cancelled"})
_SENSITIVE_KEY_MARKERS = ("token", "secret", "password", "passwd", "api_key", "apikey", "authorization")


class PoolBusyError(RuntimeError):
    """Raised when a synchronous operation (exec/upload/download/non-forced release) targets a busy pool."""


def _sanitize_for_persistence(obj: Any) -> Any:
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            kl = str(k).lower()
            if kl == "env":
                out[k] = "<redacted>"
            elif kl != "hf_token_file" and any(m in kl for m in _SENSITIVE_KEY_MARKERS):
                out[k] = "<redacted>"
            else:
                out[k] = _sanitize_for_persistence(v)
        return out
    if isinstance(obj, list):
        return [_sanitize_for_persistence(x) for x in obj]
    return obj


@dataclass
class JobRecord:
    job_id: str
    pool: str
    kind: str  # "script" | "comfy3d" | "sfx" | "rig" | "reattached"
    state: str = "queued"  # queued | preparing | running | downloading | succeeded | failed | cancelled
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    progress_msg: str = "Queued"
    caller_tag: str | None = None
    remote_job_dir: str | None = None
    remote_pgid: int | None = None
    remote_wrapper_pid: int | None = None
    runtime_endpoint: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    result: dict[str, Any] | None = None
    error: str | None = None
    cancel_requested: bool = False
    done_event: threading.Event = field(default_factory=threading.Event, repr=False)

    def to_public_dict(self, queue_position: int | None = None) -> dict[str, Any]:
        now = time.time()
        elapsed = None
        if self.started_at is not None:
            end_t = self.finished_at if self.finished_at is not None else now
            elapsed = round(max(0.0, end_t - self.started_at), 2)
        d: dict[str, Any] = {
            "job_id": self.job_id,
            "pool": self.pool,
            "kind": self.kind,
            "state": self.state,
            "progress_msg": self.progress_msg,
            "caller_tag": self.caller_tag,
            "runtime_endpoint": self.runtime_endpoint,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "elapsed_s": elapsed,
            "result": self.result,
            "error": self.error,
        }
        if queue_position is not None:
            d["queue_position"] = queue_position
        return d


@dataclass
class PoolState:
    spec: PoolSpec
    runtime: RemoteRuntime | None = None
    adopted: bool = False
    last_active_at: float = field(default_factory=time.time)
    last_refresh_mono: float = 0.0
    synced_digests: dict[str, tuple[str, str]] = field(default_factory=dict)  # key -> (endpoint, digest)
    active_job_id: str | None = None
    queue: deque[str] = field(default_factory=deque)
    recent_remote_job_dirs: deque[str] = field(default_factory=lambda: deque(maxlen=10))
    gpu_slot_reserved: bool = False
    exec_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    wakeup: threading.Event = field(default_factory=threading.Event, repr=False)
    worker_thread: threading.Thread | None = field(default=None, repr=False)


class HubManager:
    """Thread-safe unified coordinator for all Colab runtimes, pools, queues, and detached jobs."""

    def __init__(self, config: HubConfig, backend: ColabBackend, *, auto_reconcile: bool = True) -> None:
        self.config = config
        self.backend = backend
        self.state_dir = Path(config.state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)

        self._global_lock = threading.RLock()
        self._gpu_cond = threading.Condition(self._global_lock)
        self._reconcile_lock = threading.Lock()
        self._persist_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._reconciling = False

        self._pools: dict[str, PoolState] = {}
        self._jobs: dict[str, JobRecord] = {}
        self._job_order: deque[str] = deque()
        self._ephemeral_secrets: dict[str, dict[str, Any]] = {}
        self._external_runtimes: dict[str, dict[str, Any]] = {}

        for pname, spec in config.pools.items():
            self._init_pool(pname, spec)

        self._reaper_thread = threading.Thread(target=self._reaper_loop, name="colab-hub-reaper", daemon=True)
        self._reaper_thread.start()

        if auto_reconcile:
            try:
                self.reconcile_runtimes()
            except Exception as exc:
                logger.warning("Initial runtime reconciliation skipped/failed: %s", exc)

    def _init_pool(self, pname: str, spec: PoolSpec) -> PoolState:
        ps = PoolState(spec=spec)
        self._pools[pname] = ps
        t = threading.Thread(target=self._pool_worker_loop, args=(pname,), name=f"pool-{pname}", daemon=True)
        ps.worker_thread = t
        t.start()
        return ps

    def _get_or_create_pool(self, pname: str, spec_if_missing: PoolSpec | None = None) -> PoolState:
        with self._global_lock:
            if pname in self._pools:
                return self._pools[pname]
            if pname in self.config.pools:
                return self._init_pool(pname, self.config.pools[pname])
            if spec_if_missing is not None:
                self.config.pools[pname] = spec_if_missing
                return self._init_pool(pname, spec_if_missing)
            raise KeyError(f"Unknown pool: {pname!r}. Available: {sorted(self._pools.keys())}")

    def _select_compatible_gpu_pool(self, desired: PoolState) -> PoolState:
        """
        On single-GPU Colab accounts (`max_concurrent_gpus == 1`), reuse an already-warm/active GPU pool
        whose accelerator is >= the requested GPU (e.g., run SFX T4 or general T4/L4 jobs on the warm
        `comfy3d` L4 machine instead of tearing down L4 and re-downloading 3D weights!).
        """
        if not desired.spec.is_accelerator or self.config.max_concurrent_gpus != 1:
            return desired
        with self._global_lock:
            if desired.runtime is not None:
                return desired
            # Prefer a pool with a live runtime first, then a pool actively booting/queued with >= GPU capability
            warm_match: PoolState | None = None
            queued_match: PoolState | None = None
            for cand in self._pools.values():
                if cand is desired or not cand.spec.is_accelerator:
                    continue
                if cand.runtime is not None and gpu_can_host(
                    cand.runtime.accelerator, cand.runtime.variant, desired.spec.accelerator, desired.spec.variant
                ):
                    warm_match = cand
                    break
                if (cand.active_job_id is not None or len(cand.queue) > 0 or cand.gpu_slot_reserved) and gpu_can_host(
                    cand.spec.accelerator, cand.spec.variant, desired.spec.accelerator, desired.spec.variant
                ):
                    queued_match = cand
            chosen = warm_match or queued_match
            if chosen is not None:
                logger.info(
                    "Co-hosting %s (%s) workload on shared warm/active %s (%s) runtime",
                    desired.spec.name,
                    desired.spec.accelerator,
                    chosen.spec.name,
                    chosen.spec.accelerator,
                )
                return chosen
        return desired

    def _resolve_target_pool(self, pool: str | None, accelerator: str | None, *, allow_cohost: bool = True) -> PoolState:
        if pool:
            if pool == "general" and accelerator and accelerator.strip().upper() not in ("", "NONE", "CPU"):
                pname, spec = self.config.spec_for_general_accelerator(accelerator)
                ps = self._get_or_create_pool(pname, spec)
            else:
                ps = self._get_or_create_pool(pool)
        else:
            pname, spec = self.config.spec_for_general_accelerator(accelerator)
            ps = self._get_or_create_pool(pname, spec)
        return self._select_compatible_gpu_pool(ps) if allow_cohost else ps

    def _flush_comfy_vram_if_present(self, ps: PoolState) -> None:
        """Best-effort unload ComfyUI models from VRAM (leaving NVMe cache intact) before running SFX/general GPU jobs on the same machine."""
        if not ps.spec.is_accelerator:
            return
        with self._global_lock:
            rt = ps.runtime
            might_have_comfy = (ps.spec.name == "comfy3d") or ("comfy3d" in ps.synced_digests)
        if rt is None or not might_have_comfy:
            return
        try:
            self.backend.execute_ws(rt, remote_runner.build_free_comfy_vram_snippet(), timeout=15.0, reuse_kernel=False)
        except Exception as exc:
            logger.debug("Optional ComfyUI /free VRAM flush skipped: %s", exc)

    def shutdown(self, join_timeout: float = 5.0) -> None:
        self._stop_event.set()
        with self._global_lock:
            threads = [ps.worker_thread for ps in self._pools.values() if ps.worker_thread is not None]
            for ps in self._pools.values():
                ps.wakeup.set()
            self._gpu_cond.notify_all()
        self._reaper_thread.join(timeout=min(2.0, join_timeout))
        per_t = max(0.2, join_timeout / max(1, len(threads)))
        for t in threads:
            t.join(timeout=per_t)
        self._persist_snapshot()

    def _evict_old_jobs_locked(self) -> None:
        limit = max(20, int(self.config.max_retained_jobs))
        while len(self._jobs) > limit and self._job_order:
            oldest = self._job_order[0]
            rec = self._jobs.get(oldest)
            if rec is None:
                self._job_order.popleft()
                continue
            if rec.state not in TERMINAL_STATES:
                break
            self._job_order.popleft()
            self._jobs.pop(oldest, None)
            self._ephemeral_secrets.pop(oldest, None)

    def _persist_snapshot(self) -> None:
        with self._global_lock:
            snap = {
                "updated_at": time.time(),
                "pools": {
                    name: {
                        "accelerator": ps.spec.accelerator,
                        "idle_ttl_sec": ps.spec.idle_ttl_sec,
                        "active_job_id": ps.active_job_id,
                        "queued_jobs": list(ps.queue),
                        "runtime": ps.runtime.public_summary() if ps.runtime else None,
                    }
                    for name, ps in self._pools.items()
                },
                "jobs": [
                    _sanitize_for_persistence(self._jobs[jid].to_public_dict())
                    for jid in list(self._job_order)[-50:]
                    if jid in self._jobs
                ],
            }
        with self._persist_lock:
            try:
                p = self.state_dir / "hub_state.json"
                tmp = self.state_dir / f"hub_state.{uuid.uuid4().hex[:8]}.tmp"
                tmp.write_text(json.dumps(snap, indent=2, ensure_ascii=False), encoding="utf-8")
                tmp.replace(p)
            except Exception as exc:
                logger.warning("Failed to persist hub_state.json: %s", exc)

    # ------------------------------------------------------------------
    # Runtime discovery, adoption, re-attachment & token refresh
    # ------------------------------------------------------------------

    def _probe_runtime_pool(self, rt: RemoteRuntime) -> str | None:
        """Identify which pool a live Colab runtime belongs to via lightweight metadata HTTP probes."""
        try:
            if transport.remote_exists(rt.url, rt.token, remote_runner.POOL_META_REMOTE, timeout=8):
                meta = transport.get_json(rt.url, rt.token, remote_runner.POOL_META_REMOTE, timeout=8)
                pool_name = meta.get("pool")
                if pool_name and pool_name in self._pools:
                    spec = self._pools[pool_name].spec
                    if rt.accelerator == spec.accelerator:
                        return str(pool_name)
        except Exception:
            pass

        try:
            if (
                rt.accelerator == self._pools["comfy3d"].spec.accelerator
                and (
                    transport.remote_exists(rt.url, rt.token, "content/colab-comfy3d/colab/colab_job_runner.py", timeout=8)
                    or transport.remote_exists(rt.url, rt.token, "content/ComfyUI/main.py", timeout=8)
                )
            ):
                return "comfy3d"
        except Exception:
            pass

        try:
            if (
                rt.accelerator == self._pools["sfx"].spec.accelerator
                and transport.remote_exists(rt.url, rt.token, "content/colab-sfx/colab/sfx_job_runner.py", timeout=8)
            ):
                return "sfx"
        except Exception:
            pass

        try:
            if (
                "rig" in self._pools
                and rt.accelerator == self._pools["rig"].spec.accelerator
                and transport.remote_exists(rt.url, rt.token, "content/colab-rig/colab/rig_job_runner.py", timeout=8)
            ):
                return "rig"
        except Exception:
            pass

        if self.config.adopt_blank_external_gpus and rt.variant == "GPU":
            preferred = ["comfy3d", "rig", "sfx", "sfx_t4", "general_l4", "general_t4", "general_a100"]
            for pname in preferred:
                ps = self._pools.get(pname)
                if ps is not None and ps.runtime is None and ps.spec.accelerator == rt.accelerator:
                    return pname
            for pname, ps in self._pools.items():
                if ps.runtime is None and ps.spec.is_accelerator and ps.spec.accelerator == rt.accelerator:
                    return pname

        return None

    def _tag_runtime_pool(self, rt: RemoteRuntime, pool_name: str) -> None:
        try:
            transport.put_json(
                rt.url,
                rt.token,
                {"pool": pool_name, "endpoint": rt.endpoint, "tagged_at": time.time()},
                remote_runner.POOL_META_REMOTE,
                timeout=15,
            )
        except Exception as exc:
            logger.debug("Failed to tag pool_meta on %s: %s", rt.endpoint, exc)

    def _discover_live_remote_jobs(self, rt: RemoteRuntime) -> list[tuple[str, dict[str, Any]]]:
        """Find any detached `run_wrapper.py` jobs still running on an adopted Colab VM (prevents restart collisions)."""
        found: list[tuple[str, dict[str, Any]]] = []
        try:
            entries = transport.list_dir(rt.url, rt.token, remote_runner.JOBS_REMOTE_ROOT, timeout=10)
        except Exception:
            return found

        now = time.time()
        for item in entries:
            if item.get("type") != "directory":
                continue
            name = item.get("name")
            if not name:
                continue
            rel_dir = f"{remote_runner.JOBS_REMOTE_ROOT}/{name}"
            try:
                st = transport.get_json(rt.url, rt.token, f"{rel_dir}/status.json", timeout=8)
            except Exception:
                continue
            if st.get("state") == "running":
                hb = float(st.get("heartbeat_at") or st.get("started_at") or 0)
                if hb <= 0 or (now - hb) < max(60.0, self.config.heartbeat_stale_sec * 2):
                    found.append((rel_dir, st))
        return found

    def _reattach_remote_job(self, ps: PoolState, rt: RemoteRuntime, rel_dir: str, st: dict[str, Any]) -> None:
        job_id = str(st.get("hub_job_id") or st.get("job_id") or Path(rel_dir).name)
        with self._global_lock:
            if job_id in self._jobs:
                return
            job = JobRecord(
                job_id=job_id,
                pool=ps.spec.name,
                kind="reattached",
                state="queued",
                progress_msg="Re-attached running remote job after daemon restart",
                remote_job_dir=rel_dir,
                remote_pgid=st.get("pgid"),
                remote_wrapper_pid=st.get("wrapper_pid"),
                runtime_endpoint=rt.endpoint,
                params={"remote_status_dir": rel_dir},
            )
            self._jobs[job_id] = job
            self._job_order.append(job_id)
            ps.queue.appendleft(job_id)
            ps.wakeup.set()
            logger.info("Re-attached running remote job %s on pool=%s (%s)", job_id, ps.spec.name, rt.endpoint)

    def reconcile_runtimes(self) -> dict[str, Any]:
        """Sync live Colab runtimes into pools (serialized, race-safe against concurrent assign_runtime)."""
        with self._reconcile_lock:
            self._reconciling = True
            try:
                snapshot_started_at = time.monotonic()
                live = self.backend.list_assignments()
                live_by_ep = {rt.endpoint: rt for rt in live}
                adopted: list[dict[str, str]] = []
                cleared: list[str] = []

                with self._global_lock:
                    tracked_eps: set[str] = set()
                    now_mono = time.monotonic()
                    for pname, ps in self._pools.items():
                        if ps.runtime is None:
                            continue
                        ep = ps.runtime.endpoint
                        if ep in live_by_ep:
                            fresh = live_by_ep[ep]
                            ps.runtime = ps.runtime.with_refreshed(fresh.url, fresh.token, fresh.expires_at)
                            ps.last_refresh_mono = now_mono
                            tracked_eps.add(ep)
                        elif ps.runtime.assigned_at >= snapshot_started_at:
                            # Provisioned concurrently AFTER this snapshot started — keep it!
                            tracked_eps.add(ep)
                        else:
                            ps.runtime = None
                            ps.adopted = False
                            ps.synced_digests.clear()
                            cleared.append(f"{pname}:{ep}")

                untracked = [rt for ep, rt in live_by_ep.items() if ep not in tracked_eps]
                new_external: dict[str, dict[str, Any]] = {}
                for rt in untracked:
                    detected_pool = self._probe_runtime_pool(rt)
                    placed = False
                    if detected_pool:
                        live_jobs = self._discover_live_remote_jobs(rt)
                        with self._global_lock:
                            ps = self._pools.get(detected_pool)
                            if ps is not None and ps.runtime is None:
                                ps.runtime = rt
                                ps.adopted = True
                                ps.last_active_at = time.time()
                                ps.last_refresh_mono = time.monotonic()
                                placed = True
                                adopted.append({"pool": detected_pool, "endpoint": rt.endpoint, "accelerator": rt.accelerator})
                        if placed:
                            self._tag_runtime_pool(rt, detected_pool)
                            for rel_dir, st in live_jobs:
                                self._reattach_remote_job(self._pools[detected_pool], rt, rel_dir, st)
                    if not placed:
                        new_external[rt.endpoint] = rt.public_summary()

                with self._global_lock:
                    self._external_runtimes = new_external
                    if cleared:
                        self._gpu_cond.notify_all()

                self._persist_snapshot()
                return {
                    "ok": True,
                    "live_count": len(live),
                    "adopted": adopted,
                    "cleared": cleared,
                    "external_runtimes": list(new_external.values()),
                }
            finally:
                self._reconciling = False

    def _acquire_gpu_slot(
        self,
        ps: PoolState,
        job: JobRecord | None = None,
        *,
        wait_timeout: float | None = None,
    ) -> bool:
        """Enforce global `max_concurrent_gpus` across all GPU/TPU pools (auto-evicts idle GPUs, waits for busy ones)."""
        max_gpus = int(self.config.max_concurrent_gpus)
        if not ps.spec.is_accelerator or max_gpus <= 0:
            return True

        deadline = (time.monotonic() + wait_timeout) if wait_timeout is not None else None
        while not self._stop_event.is_set():
            victim: PoolState | None = None
            victim_ep: str | None = None

            with self._gpu_cond:
                if job is not None and job.cancel_requested:
                    return False
                if ps.runtime is not None:
                    return True

                other_holders = [
                    o
                    for o in self._pools.values()
                    if o is not ps and o.spec.is_accelerator and (o.runtime is not None or o.gpu_slot_reserved)
                ]
                if len(other_holders) < max_gpus:
                    ps.gpu_slot_reserved = True
                    return True

                # Try to evict the least-recently-active IDLE GPU pool (never evicts busy/queued pools!)
                idle_candidates = [
                    o
                    for o in other_holders
                    if o.runtime is not None
                    and o.active_job_id is None
                    and len(o.queue) == 0
                    and not o.gpu_slot_reserved
                ]
                idle_candidates.sort(key=lambda o: o.last_active_at)
                for cand in idle_candidates:
                    if cand.exec_lock.acquire(blocking=False):
                        if (
                            cand.runtime is not None
                            and cand.active_job_id is None
                            and len(cand.queue) == 0
                            and not cand.gpu_slot_reserved
                        ):
                            victim = cand
                            victim_ep = cand.runtime.endpoint
                            cand.gpu_slot_reserved = True
                            break
                        cand.exec_lock.release()

                if victim is None:
                    busy_names = [o.spec.name for o in other_holders]
                    if job is None:
                        if deadline is None or time.monotonic() >= deadline:
                            raise PoolBusyError(
                                f"All {max_gpus} Colab GPU slot(s) are busy on {busy_names}. "
                                "Submit an async job to queue automatically, or use CPU (`accelerator='NONE'`)."
                            )
                        rem = max(0.05, min(1.0, deadline - time.monotonic()))
                        self._gpu_cond.wait(timeout=rem)
                    else:
                        msg = f"Waiting for GPU slot (held by {', '.join(busy_names)})..."
                        if job.progress_msg != msg:
                            job.progress_msg = msg
                            self._persist_snapshot()
                        self._gpu_cond.wait(timeout=1.0)
                    continue

            # Evict chosen idle GPU outside _global_lock (while holding victim.exec_lock)
            assert victim is not None and victim_ep is not None
            try:
                logger.info(
                    "Auto-evicting idle GPU pool=%s (%s) to free slot for pool=%s (max_concurrent_gpus=%d)",
                    victim.spec.name,
                    victim_ep,
                    ps.spec.name,
                    max_gpus,
                )
                if job is not None:
                    job.progress_msg = f"Releasing idle GPU on {victim.spec.name} before starting {ps.spec.name}..."
                self.backend.unassign_runtime(victim_ep)
                with self._gpu_cond:
                    if victim.runtime and victim.runtime.endpoint == victim_ep:
                        victim.runtime = None
                        victim.adopted = False
                        victim.synced_digests.clear()
                    victim.gpu_slot_reserved = False
                    self._gpu_cond.notify_all()
                self._persist_snapshot()
            except Exception:
                with self._gpu_cond:
                    victim.gpu_slot_reserved = False
                    self._gpu_cond.notify_all()
                raise
            finally:
                victim.exec_lock.release()

        return False

    def _release_gpu_reservation(self, ps: PoolState) -> None:
        with self._gpu_cond:
            if ps.gpu_slot_reserved:
                ps.gpu_slot_reserved = False
                self._gpu_cond.notify_all()

    def _ensure_fresh_runtime(
        self,
        ps: PoolState,
        *,
        allow_assign: bool = True,
        expected_endpoint: str | None = None,
    ) -> RemoteRuntime:
        """Return a live runtime with fresh proxy token for `ps` (caller holds `ps.exec_lock`)."""
        with self._global_lock:
            rt = ps.runtime
            last_ref = ps.last_refresh_mono

        if rt is not None:
            if expected_endpoint and rt.endpoint != expected_endpoint:
                raise RuntimeError(f"Colab runtime {expected_endpoint} was replaced by {rt.endpoint} mid-job")
            if rt.seconds_until_expiry() > self.config.token_refresh_margin_sec:
                return rt
            if (time.monotonic() - last_ref) < 30.0 and rt.seconds_until_expiry() > 30:
                return rt
            self.reconcile_runtimes()
            with self._global_lock:
                rt = ps.runtime
            if rt is not None:
                if expected_endpoint and rt.endpoint != expected_endpoint:
                    raise RuntimeError(f"Colab runtime {expected_endpoint} died mid-job (replaced by {rt.endpoint})")
                return rt

        if expected_endpoint:
            raise RuntimeError(f"Colab runtime {expected_endpoint} died mid-job")

        # Before provisioning a brand new VM, reconcile once in case a warm compatible VM exists
        self.reconcile_runtimes()
        with self._global_lock:
            if ps.runtime is not None:
                ps.gpu_slot_reserved = False
                self._gpu_cond.notify_all()
                return ps.runtime

        if not allow_assign:
            raise RuntimeError(f"Pool {ps.spec.name!r} has no active runtime.")

        logger.info("Provisioning Colab runtime for pool=%s (%s/%s)", ps.spec.name, ps.spec.variant, ps.spec.accelerator)
        try:
            new_rt = self.backend.assign_runtime(ps.spec.accelerator, ps.spec.variant, ps.spec.high_mem)
        except Exception as exc:
            if type(exc).__name__ == "TooManyAssignmentsError":
                try:
                    self.reconcile_runtimes()
                except Exception:
                    pass
                with self._global_lock:
                    ext = [f"{r['endpoint']}({r['accelerator']})" for r in self._external_runtimes.values()]
                ext_hint = f" Unmanaged external runtime(s): {ext}." if ext else ""
                raise RuntimeError(
                    f"Colab GPU concurrency quota reached (HTTP 412 TooManyAssignmentsError) while provisioning {ps.spec.name}."
                    f"{ext_hint} Close the external Colab GPU runtime or run SFX on CPU (`accelerator='NONE'`)."
                ) from exc
            raise
        finally:
            self._release_gpu_reservation(ps)

        self._tag_runtime_pool(new_rt, ps.spec.name)
        with self._gpu_cond:
            ps.runtime = new_rt
            ps.adopted = False
            ps.synced_digests.clear()
            ps.last_active_at = time.time()
            ps.last_refresh_mono = time.monotonic()
            ps.gpu_slot_reserved = False
            self._gpu_cond.notify_all()
        self._persist_snapshot()
        return new_rt

    def _with_token_retry(
        self,
        ps: PoolState,
        fn,
        *,
        allow_assign: bool = True,
        expected_endpoint: str | None = None,
    ):
        """Run `fn(rt)` with one automatic proxy-token refresh retry on ProxyAuthExpiredError."""
        rt = self._ensure_fresh_runtime(ps, allow_assign=allow_assign, expected_endpoint=expected_endpoint)
        try:
            return fn(rt)
        except transport.ProxyAuthExpiredError:
            self.reconcile_runtimes()
            rt = self._ensure_fresh_runtime(ps, allow_assign=allow_assign, expected_endpoint=expected_endpoint)
            return fn(rt)

    def _ensure_synced(self, ps: PoolState, key: str, digest: str, sync_fn) -> None:
        """Ensure scripts for `key` are synced onto the *current* runtime endpoint (handles VM failover!)."""
        def _do(rt: RemoteRuntime) -> None:
            if ps.synced_digests.get(key) == (rt.endpoint, digest):
                return
            sync_fn(rt)
            ps.synced_digests[key] = (rt.endpoint, digest)

        self._with_token_retry(ps, _do)

    # ------------------------------------------------------------------
    # Status, pool management & direct file/exec APIs
    # ------------------------------------------------------------------

    def get_status(self, include_ccu: bool = True) -> dict[str, Any]:
        ccu = None
        ccu_error = None
        if include_ccu:
            try:
                ccu = self.backend.get_ccu_info()
            except Exception as exc:
                ccu_error = f"{type(exc).__name__}: {exc}"

        now = time.time()
        with self._global_lock:
            pools_out: dict[str, Any] = {}
            for pname, ps in self._pools.items():
                rt = ps.runtime
                idle_sec = round(max(0.0, now - ps.last_active_at), 1) if rt else None
                ttl_rem = (
                    round(max(0.0, ps.spec.idle_ttl_sec - (now - ps.last_active_at)), 1)
                    if (rt and ps.spec.idle_ttl_sec > 0 and ps.active_job_id is None and not ps.queue)
                    else None
                )
                pools_out[pname] = {
                    "accelerator": ps.spec.accelerator,
                    "variant": ps.spec.variant,
                    "high_mem": ps.spec.high_mem,
                    "idle_ttl_sec": ps.spec.idle_ttl_sec,
                    "description": ps.spec.description,
                    "runtime": rt.public_summary() if rt else None,
                    "adopted": ps.adopted if rt else False,
                    "active_job_id": ps.active_job_id,
                    "queued_count": len(ps.queue),
                    "queued_job_ids": list(ps.queue),
                    "idle_sec": idle_sec,
                    "auto_release_in_sec": ttl_rem,
                }

            recent_jobs = [
                self._jobs[jid].to_public_dict(queue_position=self._queue_pos(jid))
                for jid in list(self._job_order)[-25:]
                if jid in self._jobs
            ]
            external = list(self._external_runtimes.values())
            active_gpu_pools = [
                pname for pname, ps in self._pools.items()
                if ps.spec.is_accelerator and (ps.runtime is not None or ps.gpu_slot_reserved)
            ]

        return {
            "ok": True,
            "reconciling": self._reconciling,
            "max_concurrent_gpus": self.config.max_concurrent_gpus,
            "active_gpu_pools": active_gpu_pools,
            "ccu": ccu,
            "ccu_error": ccu_error,
            "pools": pools_out,
            "external_runtimes": external,
            "recent_jobs": recent_jobs,
        }

    def _queue_pos(self, job_id: str) -> int | None:
        job = self._jobs.get(job_id)
        if not job or job.state != "queued":
            return None
        ps = self._pools.get(job.pool)
        if not ps:
            return None
        try:
            return list(ps.queue).index(job_id) + 1
        except ValueError:
            return None

    def update_pool_config(self, pool_name: str, *, idle_ttl_sec: int | None = None) -> dict[str, Any]:
        ps = self._get_or_create_pool(pool_name)
        with self._global_lock:
            if idle_ttl_sec is not None:
                ps.spec.idle_ttl_sec = max(0, int(idle_ttl_sec))
        self._persist_snapshot()
        return {"ok": True, "pool": pool_name, "idle_ttl_sec": ps.spec.idle_ttl_sec}

    def release_pool(self, pool_name: str, *, force: bool = False) -> dict[str, Any]:
        ps = self._get_or_create_pool(pool_name)
        if not force:
            with self._global_lock:
                if ps.active_job_id is not None or len(ps.queue) > 0:
                    return {
                        "ok": False,
                        "error": f"Pool {pool_name!r} is busy (active={ps.active_job_id}, queued={len(ps.queue)}). Pass force=True to override.",
                    }
                if ps.runtime is None:
                    return {"ok": True, "pool": pool_name, "released": False, "message": "Pool has no active runtime."}

            if not ps.exec_lock.acquire(timeout=2.0):
                return {"ok": False, "error": f"Pool {pool_name!r} is currently busy executing an operation."}
            try:
                # Re-check under both locks to close TOCTOU window
                with self._global_lock:
                    if ps.active_job_id is not None or len(ps.queue) > 0:
                        return {
                            "ok": False,
                            "error": f"Pool {pool_name!r} became busy (active={ps.active_job_id}, queued={len(ps.queue)}).",
                        }
                    rt = ps.runtime
                    if rt is None:
                        return {"ok": True, "pool": pool_name, "released": False}
                    ep = rt.endpoint
                self.backend.unassign_runtime(ep)
                with self._global_lock:
                    ps.runtime = None
                    ps.adopted = False
                    ps.synced_digests.clear()
                    self._gpu_cond.notify_all()
            finally:
                ps.exec_lock.release()
            self._persist_snapshot()
            return {"ok": True, "pool": pool_name, "released": True, "endpoint": ep}

        # force=True: cancel queued/active jobs and unassign immediately without blocking hours on ps.exec_lock!
        with self._global_lock:
            queued_ids = list(ps.queue)
            active_id = ps.active_job_id
            rt = ps.runtime

        for qid in queued_ids:
            try:
                self.cancel_job(qid)
            except Exception:
                pass
        if active_id:
            try:
                self.cancel_job(active_id)
            except Exception:
                pass

        if rt is None:
            return {"ok": True, "pool": pool_name, "released": False, "message": "Pool has no active runtime."}

        ep = rt.endpoint
        self.backend.unassign_runtime(ep)
        with self._global_lock:
            if ps.runtime and ps.runtime.endpoint == ep:
                ps.runtime = None
                ps.adopted = False
                ps.synced_digests.clear()
            self._gpu_cond.notify_all()
        self._persist_snapshot()
        return {"ok": True, "pool": pool_name, "released": True, "forced": True, "endpoint": ep}

    def _acquire_sync_lock_or_raise(self, ps: PoolState, wait_s: float = 5.0) -> None:
        with self._global_lock:
            if ps.active_job_id is not None:
                raise PoolBusyError(
                    f"Pool {ps.spec.name!r} is busy running job {ps.active_job_id}. "
                    "Submit a queued job or wait for the active job to finish."
                )
        if not ps.exec_lock.acquire(timeout=wait_s):
            raise PoolBusyError(f"Pool {ps.spec.name!r} is busy; try again shortly or submit an async job.")

    def exec_sync(
        self,
        code: str,
        *,
        pool: str | None = None,
        accelerator: str | None = None,
        timeout_s: float = 120.0,
        reset_kernel: bool = False,
    ) -> dict[str, Any]:
        """Run short synchronous Python code directly via Jupyter WebSocket (with token refresh retry)."""
        ps = self._resolve_target_pool(pool, accelerator)
        capped_timeout = max(5.0, min(float(timeout_s), 600.0))

        self._acquire_gpu_slot(ps, job=None, wait_timeout=5.0)
        try:
            self._acquire_sync_lock_or_raise(ps)
        except Exception:
            self._release_gpu_reservation(ps)
            raise
        try:
            def _do_exec(rt: RemoteRuntime) -> tuple[ExecResult, str]:
                ps.last_active_at = time.time()
                if ps.spec.name == "comfy3d" and (pool != "comfy3d"):
                    self._flush_comfy_vram_if_present(ps)
                if reset_kernel:
                    try:
                        self.backend.restart_kernel(rt)
                    except transport.ProxyAuthExpiredError:
                        raise
                    except Exception:
                        rt.kernel_id = None
                        rt.session_id = None
                res = self.backend.execute_ws(rt, code, timeout=capped_timeout, reuse_kernel=True)
                ps.last_active_at = time.time()
                return res, rt.endpoint

            res, endpoint = self._with_token_retry(ps, _do_exec)
            return {
                **res.to_dict(),
                "pool": ps.spec.name,
                "runtime_endpoint": endpoint,
            }
        finally:
            self._release_gpu_reservation(ps)
            ps.exec_lock.release()

    def upload_file(
        self,
        local_path: str,
        remote_path: str,
        *,
        pool: str = "general",
        accelerator: str | None = None,
    ) -> dict[str, Any]:
        ps = self._resolve_target_pool(pool, accelerator)
        self._acquire_gpu_slot(ps, job=None, wait_timeout=5.0)
        try:
            self._acquire_sync_lock_or_raise(ps)
        except Exception:
            self._release_gpu_reservation(ps)
            raise
        try:
            def _do_upload(rt: RemoteRuntime) -> tuple[dict[str, Any], str]:
                res = transport.upload_file(rt.url, rt.token, Path(local_path), remote_path)
                if res.get("chunked"):
                    remote_abs = "/" + remote_path.lstrip("/")
                    reasm = self.backend.execute_ws(
                        rt,
                        remote_runner.build_reassemble_snippet(remote_abs),
                        timeout=120.0,
                        reuse_kernel=False,
                    )
                    if not reasm.ok:
                        raise RuntimeError(f"Uploaded chunks but failed to reassemble {remote_abs}: {reasm.error}")
                    res["reassembled"] = True
                return res, rt.endpoint

            res, endpoint = self._with_token_retry(ps, _do_upload)
            ps.last_active_at = time.time()
            return {"ok": True, "pool": ps.spec.name, "runtime_endpoint": endpoint, **res}
        finally:
            self._release_gpu_reservation(ps)
            ps.exec_lock.release()

    def download_file(
        self,
        remote_path: str,
        local_path: str,
        *,
        pool: str = "general",
        accelerator: str | None = None,
    ) -> dict[str, Any]:
        ps = self._resolve_target_pool(pool, accelerator)
        self._acquire_sync_lock_or_raise(ps)
        try:
            nbytes = self._with_token_retry(
                ps, lambda rt: transport.download_file(rt.url, rt.token, remote_path, Path(local_path))
            )
            ps.last_active_at = time.time()
            return {
                "ok": True,
                "pool": ps.spec.name,
                "remote": remote_path,
                "local": local_path,
                "bytes": nbytes,
            }
        finally:
            ps.exec_lock.release()

    # ------------------------------------------------------------------
    # Async job submission, inspection, waiting & cancellation
    # ------------------------------------------------------------------

    def submit_script(self, params: dict[str, Any]) -> dict[str, Any]:
        ps = self._resolve_target_pool(params.get("pool"), params.get("accelerator"))
        if not params.get("code") and not params.get("script_path"):
            raise ValueError("Specify either `code` or `script_path`.")
        env_secret = params.get("env")
        return self._enqueue_job(ps, "script", params, ephemeral={"env": env_secret} if env_secret else None)

    def submit_comfy3d(self, params: dict[str, Any]) -> dict[str, Any]:
        ps = self._get_or_create_pool(str(params.get("pool") or "comfy3d"))
        if not params.get("pool"):
            ps = self._select_compatible_gpu_pool(ps)
        if not params.get("out_dir"):
            raise ValueError("`out_dir` is required for comfy3d jobs.")
        if params.get("prefix") is not None:
            comfy3d_adapter.sanitize_prefix(str(params["prefix"]))
        if params.get("split_2x2") and not params.get("image"):
            raise ValueError("`split_2x2=True` requires `image`.")
        extra_views = params.get("extra_views")
        has_front_extra = isinstance(extra_views, dict) and bool(extra_views.get("front"))
        if not params.get("image") and not params.get("mesh") and not params.get("workflow_json") and not has_front_extra:
            raise ValueError("Specify at least one of `image`, `mesh`, `workflow_json`, or `extra_views.front`.")
        # Validate pack/param syntax early before taking GPU queue slot
        comfy3d_adapter.infer_required_packs(Path(self.config.comfy3d_root), params)
        return self._enqueue_job(ps, "comfy3d", params)

    def submit_sfx(self, params: dict[str, Any]) -> dict[str, Any]:
        req_pool = params.get("pool")
        if not req_pool:
            acc = str(params.get("accelerator") or "L4").strip().upper()
            if acc in ("NONE", "CPU"):
                req_pool = "sfx_cpu"
            elif acc == "T4":
                req_pool = "sfx_t4"
            else:
                req_pool = "sfx"
        ps = self._get_or_create_pool(str(req_pool))
        if not params.get("pool") and ps.spec.is_accelerator:
            ps = self._select_compatible_gpu_pool(ps)
        if not params.get("manifest_path") or not params.get("raw_dir"):
            raise ValueError("`manifest_path` and `raw_dir` are required for sfx jobs.")
        # Validate explicit hf_token_file early before provisioning T4 GPU
        if params.get("hf_token_file"):
            sfx_adapter.resolve_hf_token(params)
        transient_tok = params.get("hf_token")
        return self._enqueue_job(ps, "sfx", params, ephemeral={"hf_token": transient_tok} if transient_tok else None)

    def submit_rig(self, params: dict[str, Any]) -> dict[str, Any]:
        req_pool = params.get("pool") or "rig"
        ps = self._get_or_create_pool(str(req_pool))
        if not params.get("pool") and ps.spec.is_accelerator:
            ps = self._select_compatible_gpu_pool(ps)
        norm = rig_adapter.validate_rig_params(params)
        return self._enqueue_job(ps, "rig", norm)

    def _enqueue_job(
        self,
        ps: PoolState,
        kind: str,
        params: dict[str, Any],
        *,
        ephemeral: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        prefix_map = {"comfy3d": "c3d", "sfx": "sfx", "rig": "rig", "script": "py"}
        ts = time.strftime("%Y%m%d_%H%M%S")
        job_id = f"{prefix_map.get(kind, 'job')}_{ts}_{uuid.uuid4().hex[:6]}"
        safe_params = _sanitize_for_persistence(
            {k: v for k, v in params.items() if k not in ("hf_token", "env")}
        )
        job = JobRecord(
            job_id=job_id,
            pool=ps.spec.name,
            kind=kind,
            caller_tag=params.get("caller_tag"),
            params=safe_params,
        )
        with self._global_lock:
            self._jobs[job_id] = job
            self._job_order.append(job_id)
            if ephemeral:
                self._ephemeral_secrets[job_id] = ephemeral
            ps.queue.append(job_id)
            qpos = len(ps.queue)
            self._evict_old_jobs_locked()
            ps.wakeup.set()
        self._persist_snapshot()
        return {"ok": True, **job.to_public_dict(queue_position=qpos)}

    def _safe_get_logs(self, ps: PoolState, job: JobRecord, tail_bytes: int = 8192) -> tuple[str, str]:
        """Best-effort log tail fetch that never fails a completed job."""
        remote_dir = job.remote_job_dir
        if not remote_dir or tail_bytes <= 0:
            return "", ""
        try:
            def _read(rt: RemoteRuntime) -> tuple[str, str]:
                if job.runtime_endpoint and rt.endpoint != job.runtime_endpoint:
                    return "", ""
                out_t = transport.get_text_tail(rt.url, rt.token, f"{remote_dir}/stdout.log", tail_bytes=tail_bytes)
                err_t = transport.get_text_tail(rt.url, rt.token, f"{remote_dir}/stderr.log", tail_bytes=min(tail_bytes, 4096))
                return out_t, err_t

            return self._with_token_retry(ps, _read, allow_assign=False)
        except Exception as exc:
            logger.debug("Best-effort log fetch skipped for %s: %s", job.job_id, exc)
            return "", ""

    def get_job_status(self, job_id: str, *, tail_bytes: int = 8192) -> dict[str, Any]:
        with self._global_lock:
            job = self._jobs.get(job_id)
            if not job:
                raise KeyError(f"Unknown job_id: {job_id!r}")
            out = job.to_public_dict(queue_position=self._queue_pos(job_id))
            ps = self._pools.get(job.pool)
            rt = ps.runtime if ps else None
            remote_dir = job.remote_job_dir

        if tail_bytes > 0 and rt is not None and remote_dir and job.runtime_endpoint == rt.endpoint:
            try:
                out["stdout_tail"] = transport.get_text_tail(rt.url, rt.token, f"{remote_dir}/stdout.log", tail_bytes=tail_bytes)
                out["stderr_tail"] = transport.get_text_tail(rt.url, rt.token, f"{remote_dir}/stderr.log", tail_bytes=min(tail_bytes, 4096))
            except Exception:
                pass
        return {"ok": True, **out}

    def wait_job(self, job_id: str, *, timeout_s: float = 90.0, tail_bytes: int = 8192) -> dict[str, Any]:
        with self._global_lock:
            job = self._jobs.get(job_id)
            if not job:
                raise KeyError(f"Unknown job_id: {job_id!r}")
        wait_limit = max(1.0, min(float(timeout_s), 120.0))
        completed = job.done_event.wait(timeout=wait_limit)
        status = self.get_job_status(job_id, tail_bytes=tail_bytes)
        status["completed"] = completed or (status.get("state") in TERMINAL_STATES)
        return status

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        with self._global_lock:
            job = self._jobs.get(job_id)
            if not job:
                raise KeyError(f"Unknown job_id: {job_id!r}")
            if job.state in TERMINAL_STATES:
                return {"ok": True, "cancelled": False, "message": f"Job already {job.state}.", **job.to_public_dict()}
            job.cancel_requested = True
            ps = self._pools[job.pool]
            if job.state == "queued":
                try:
                    ps.queue.remove(job_id)
                except ValueError:
                    pass
                job.state = "cancelled"
                job.progress_msg = "Cancelled while queued"
                job.finished_at = time.time()
                self._ephemeral_secrets.pop(job_id, None)
                job.done_event.set()
                self._gpu_cond.notify_all()
                self._persist_snapshot()
                return {"ok": True, "cancelled": True, **job.to_public_dict()}
            pgid = job.remote_pgid
            wpid = job.remote_wrapper_pid
            kind = job.kind
            rt = ps.runtime
            self._gpu_cond.notify_all()

        # Running job: issue killpg (+ ComfyUI /interrupt for comfy3d) with token-refresh resilience
        if rt is not None and (pgid or wpid or kind == "comfy3d"):
            interrupt_url = "http://127.0.0.1:8188" if kind == "comfy3d" else None
            snippet = remote_runner.build_cancel_snippet(pgid, wpid, interrupt_comfy_url=interrupt_url)
            try:
                self.backend.execute_ws(rt, snippet, timeout=20.0, reuse_kernel=False)
            except transport.ProxyAuthExpiredError:
                try:
                    self.reconcile_runtimes()
                    with self._global_lock:
                        rt2 = ps.runtime
                    if rt2 and rt2.endpoint == rt.endpoint:
                        self.backend.execute_ws(rt2, snippet, timeout=20.0, reuse_kernel=False)
                except Exception as exc2:
                    logger.warning("Cancel retry on %s failed: %s", job_id, exc2)
            except Exception as exc:
                logger.warning("Cancel killpg on %s failed: %s", job_id, exc)
        return {"ok": True, "cancelled": True, "message": "Cancellation signal sent.", **job.to_public_dict()}

    # ------------------------------------------------------------------
    # Detached remote job execution & heartbeat-monitored polling engine
    # ------------------------------------------------------------------

    def _poll_existing_detached(
        self,
        ps: PoolState,
        job: JobRecord,
        remote_dir_rel: str,
    ) -> dict[str, Any]:
        """Poll `status.json` via HTTP until terminal state, cancellation, dead VM, or stale heartbeat."""
        status_rel = f"{remote_dir_rel}/status.json"
        expected_ep = job.runtime_endpoint
        missing_streak = 0
        auth_streak = 0
        last_hb_val: Any = None
        last_hb_change_mono = time.monotonic()

        while not self._stop_event.is_set():
            if job.cancel_requested:
                with self._global_lock:
                    cur_rt = ps.runtime
                if cur_rt and (not expected_ep or cur_rt.endpoint == expected_ep):
                    try:
                        interrupt_url = "http://127.0.0.1:8188" if job.kind == "comfy3d" else None
                        self.backend.execute_ws(
                            cur_rt,
                            remote_runner.build_cancel_snippet(
                                job.remote_pgid, job.remote_wrapper_pid, interrupt_comfy_url=interrupt_url
                            ),
                            timeout=20.0,
                            reuse_kernel=False,
                        )
                    except Exception:
                        pass
                return {"state": "cancelled", "exit_code": -15, "error": "Cancelled by user"}

            ps.last_active_at = time.time()
            rt = self._ensure_fresh_runtime(ps, allow_assign=False, expected_endpoint=expected_ep)

            try:
                st = transport.get_json(rt.url, rt.token, status_rel, timeout=20)
                missing_streak = 0
                auth_streak = 0
            except transport.ProxyAuthExpiredError:
                auth_streak += 1
                if auth_streak > 5:
                    raise RuntimeError(f"Repeated proxy authentication failures polling {expected_ep}")
                time.sleep(min(2.0 ** (auth_streak - 1), 16.0))
                self.reconcile_runtimes()
                with self._global_lock:
                    if ps.runtime is None or (expected_ep and ps.runtime.endpoint != expected_ep):
                        raise RuntimeError(f"Colab runtime {expected_ep} died mid-job")
                continue
            except Exception as poll_exc:
                missing_streak += 1
                if missing_streak in (4, 15, 30):
                    try:
                        self.reconcile_runtimes()
                    except Exception:
                        pass
                    with self._global_lock:
                        if ps.runtime is None or (expected_ep and ps.runtime.endpoint != expected_ep):
                            raise RuntimeError(f"Colab runtime {expected_ep} died mid-job") from poll_exc
                if missing_streak > 45:
                    raise RuntimeError(f"Remote job status file unavailable at /{status_rel}: {poll_exc}") from poll_exc
                time.sleep(self.config.job_poll_interval_sec)
                continue

            job.remote_pgid = st.get("pgid")
            job.remote_wrapper_pid = st.get("wrapper_pid")
            remote_state = st.get("state")

            # Cancellation takes precedence over non-zero exit reported by SIGTERM
            if job.cancel_requested and remote_state != "succeeded":
                return {"state": "cancelled", "exit_code": st.get("exit_code", -15), "error": "Cancelled by user"}

            if remote_state in ("succeeded", "failed", "cancelled"):
                return st

            # Watchdog: verify remote heartbeat_at keeps advancing (detects OOM-kill / SIGKILL)
            hb_val = st.get("heartbeat_at")
            if hb_val != last_hb_val:
                last_hb_val = hb_val
                last_hb_change_mono = time.monotonic()
            elif (time.monotonic() - last_hb_change_mono) >= self.config.heartbeat_stale_sec:
                alive = False
                if job.remote_wrapper_pid:
                    try:
                        chk = self.backend.execute_ws(
                            rt,
                            remote_runner.build_pid_alive_snippet(int(job.remote_wrapper_pid)),
                            timeout=20.0,
                            reuse_kernel=False,
                        )
                        alive = chk.ok and "PID_ALIVE=1" in chk.stdout
                    except Exception:
                        alive = False
                if alive:
                    # Process still alive (e.g. heavy I/O stall) — reset watchdog window once
                    last_hb_change_mono = time.monotonic()
                else:
                    return {
                        "state": "failed",
                        "exit_code": -9,
                        "error": f"Remote job wrapper (pid={job.remote_wrapper_pid}) stopped heartbeating (likely OOM-killed).",
                    }

            time.sleep(self.config.job_poll_interval_sec)

        return {"state": "cancelled", "exit_code": -1, "error": "Daemon shutting down"}

    def _run_detached_command(
        self,
        ps: PoolState,
        job: JobRecord,
        *,
        sub_tag: str,
        cmd: list[str],
        cwd: str = "/content",
        env_extra: dict[str, str] | None = None,
        reassemble_paths: list[str] | None = None,
        chmod_600_files: list[str] | None = None,
        cleanup_files: list[str] | None = None,
        result_file: str | None = None,
    ) -> dict[str, Any]:
        """Launch a command via remote `run_wrapper.py` and poll `status.json` via HTTP until completion."""
        if job.cancel_requested:
            return {"state": "cancelled", "exit_code": -15, "error": "Cancelled before launch"}

        dir_name = f"{job.job_id}_{sub_tag}"
        remote_dir_rel = f"{remote_runner.JOBS_REMOTE_ROOT}/{dir_name}"
        remote_dir_abs = f"/{remote_dir_rel}"
        wrapper_rel = f"{remote_dir_rel}/run_wrapper.py"
        spec_rel = f"{remote_dir_rel}/job_spec.json"

        job.remote_job_dir = remote_dir_rel
        ps.recent_remote_job_dirs.append(dir_name)

        spec_payload = {
            "job_id": dir_name,
            "hub_job_id": job.job_id,
            "cmd": cmd,
            "cwd": cwd,
            "env": env_extra or {},
            "reassemble_paths": reassemble_paths or [],
            "chmod_600_files": chmod_600_files or [],
            "cleanup_files": cleanup_files or [],
            "result_file": result_file,
        }

        def _upload_and_launch(rt: RemoteRuntime) -> str:
            transport.put_text(rt.url, rt.token, remote_runner.REMOTE_WRAPPER_PY, wrapper_rel)
            transport.put_json(rt.url, rt.token, spec_payload, spec_rel)
            launch_code = remote_runner.build_launch_snippet(f"/{wrapper_rel}", remote_dir_abs)
            res = self.backend.execute_ws(rt, launch_code, timeout=45.0, reuse_kernel=False)
            if not res.ok:
                raise RuntimeError(f"Failed to launch detached wrapper: {res.error}")
            return rt.endpoint

        launched_ep = self._with_token_retry(ps, _upload_and_launch)
        job.runtime_endpoint = launched_ep

        return self._poll_existing_detached(ps, job, remote_dir_rel)

    def _best_effort_prune_remote(self, ps: PoolState, completed_comfy_job_id: str | None = None) -> None:
        with self._global_lock:
            rt = ps.runtime
            keep = list(ps.recent_remote_job_dirs)
        if rt is None:
            return
        prefixes = [f"{completed_comfy_job_id}_"] if completed_comfy_job_id else []
        try:
            self.backend.execute_ws(
                rt,
                remote_runner.build_prune_snippet(keep, prefixes),
                timeout=20.0,
                reuse_kernel=False,
            )
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Pool worker loop & task executors
    # ------------------------------------------------------------------

    def _pool_worker_loop(self, pool_name: str) -> None:
        ps = self._pools[pool_name]
        while not self._stop_event.is_set():
            job_id: str | None = None
            with self._global_lock:
                while ps.queue:
                    cand_id = ps.queue.popleft()
                    cand = self._jobs.get(cand_id)
                    if cand is None:
                        continue
                    if cand.cancel_requested:
                        cand.state = "cancelled"
                        cand.progress_msg = "Cancelled before start"
                        cand.finished_at = time.time()
                        self._ephemeral_secrets.pop(cand_id, None)
                        cand.done_event.set()
                        continue
                    # Transition state INSIDE _global_lock so cancel_job never sees a stale "queued" state!
                    cand.state = "preparing"
                    cand.started_at = time.time()
                    cand.progress_msg = f"Acquiring {ps.spec.name} runtime..."
                    ps.active_job_id = cand_id
                    job_id = cand_id
                    break
                if job_id is None:
                    ps.wakeup.clear()

            if job_id is None:
                ps.wakeup.wait(timeout=2.0)
                continue

            job = self._jobs[job_id]
            try:
                self._execute_job(ps, job)
            except Exception as exc:
                logger.exception("Job %s crashed unexpectedly", job_id)
                job.state = "cancelled" if job.cancel_requested else "failed"
                job.error = f"{type(exc).__name__}: {exc}"
                job.progress_msg = f"Failed: {job.error[:160]}"
                job.finished_at = time.time()
            finally:
                with self._global_lock:
                    ps.active_job_id = None
                    ps.gpu_slot_reserved = False
                    ps.last_active_at = time.time()
                    self._ephemeral_secrets.pop(job_id, None)
                    job.done_event.set()
                    self._evict_old_jobs_locked()
                    self._gpu_cond.notify_all()
                self._persist_snapshot()

    def _execute_job(self, ps: PoolState, job: JobRecord) -> None:
        self._persist_snapshot()
        if job.kind != "reattached" and ps.spec.is_accelerator:
            acquired = self._acquire_gpu_slot(ps, job=job)
            if not acquired:
                job.state = "cancelled"
                job.progress_msg = "Cancelled while waiting for GPU slot"
                job.finished_at = time.time()
                return

        try:
            with ps.exec_lock:
                if job.cancel_requested:
                    job.state = "cancelled"
                    job.progress_msg = "Cancelled before start"
                    job.finished_at = time.time()
                    return

                rt = self._ensure_fresh_runtime(ps, allow_assign=(job.kind != "reattached"))
                job.runtime_endpoint = rt.endpoint
                ps.last_active_at = time.time()

                if job.kind == "reattached":
                    self._run_reattached_job(ps, job)
                elif job.kind == "script":
                    self._run_script_job(ps, job)
                elif job.kind == "comfy3d":
                    self._run_comfy3d_job(ps, job)
                elif job.kind == "sfx":
                    self._run_sfx_job(ps, job)
                elif job.kind == "rig":
                    self._run_rig_job(ps, job)
                else:
                    raise ValueError(f"Unsupported job kind: {job.kind!r}")
        finally:
            self._release_gpu_reservation(ps)

    def _run_reattached_job(self, ps: PoolState, job: JobRecord) -> None:
        rel_dir = str(job.remote_job_dir or job.params.get("remote_status_dir") or "")
        job.state = "running"
        job.progress_msg = "Monitoring re-attached remote job..."
        self._persist_snapshot()
        st = self._poll_existing_detached(ps, job, rel_dir)
        stdout_tail, stderr_tail = self._safe_get_logs(ps, job)
        job.finished_at = time.time()
        rstate = st.get("state")
        if rstate == "succeeded":
            job.state = "succeeded"
            job.progress_msg = "Re-attached job completed"
            job.result = {"exit_code": 0, "result_file": st.get("result_file"), "stdout_tail": stdout_tail, "stderr_tail": stderr_tail}
        elif rstate == "cancelled":
            job.state = "cancelled"
            job.progress_msg = "Cancelled"
            job.result = {"stdout_tail": stdout_tail, "stderr_tail": stderr_tail}
        else:
            job.state = "failed"
            job.error = st.get("error") or f"Re-attached job failed (exit={st.get('exit_code')})"
            job.progress_msg = "Failed"
            job.result = {"exit_code": st.get("exit_code"), "stdout_tail": stdout_tail, "stderr_tail": stderr_tail}

    def _run_script_job(self, ps: PoolState, job: JobRecord) -> None:
        p = job.params
        ephemeral = self._ephemeral_secrets.pop(job.job_id, {})
        remote_dir_rel = f"{remote_runner.JOBS_REMOTE_ROOT}/{job.job_id}_main"
        script_remote_rel = f"{remote_dir_rel}/user_script.py"
        reassemble: list[str] = []

        if p.get("script_path"):
            sp = Path(str(p["script_path"]))
            res = self._with_token_retry(ps, lambda rt: transport.upload_file(rt.url, rt.token, sp, script_remote_rel))
            if res.get("chunked"):
                reassemble.append(f"/{script_remote_rel}")
        else:
            self._with_token_retry(ps, lambda rt: transport.put_text(rt.url, rt.token, str(p["code"]), script_remote_rel))

        for item in p.get("upload_files") or []:
            lp = Path(str(item["local"]))
            rp = str(item["remote"]).lstrip("/")
            ures = self._with_token_retry(ps, lambda rt, _lp=lp, _rp=rp: transport.upload_file(rt.url, rt.token, _lp, _rp))
            if ures.get("chunked"):
                reassemble.append(f"/{rp}")

        cmd = ["python3", f"/{script_remote_rel}"] + [str(a) for a in (p.get("args") or [])]
        cwd = str(p.get("cwd") or "/content")
        env_extra = {str(k): str(v) for k, v in (ephemeral.get("env") or {}).items()}

        job.state = "running"
        job.progress_msg = "Running detached Python script on Colab..."
        self._persist_snapshot()
        self._flush_comfy_vram_if_present(ps)

        st = self._run_detached_command(
            ps, job, sub_tag="main", cmd=cmd, cwd=cwd, env_extra=env_extra, reassemble_paths=reassemble
        )

        stdout_tail, stderr_tail = self._safe_get_logs(ps, job, tail_bytes=16384)

        if st.get("state") == "cancelled":
            job.state = "cancelled"
            job.progress_msg = "Cancelled"
            job.finished_at = time.time()
            job.result = {"stdout_tail": stdout_tail, "stderr_tail": stderr_tail}
            return

        if st.get("state") != "succeeded":
            job.state = "failed"
            job.error = st.get("error") or f"Script exited with code {st.get('exit_code')}"
            job.progress_msg = "Script failed"
            job.finished_at = time.time()
            job.result = {"exit_code": st.get("exit_code"), "stdout_tail": stdout_tail, "stderr_tail": stderr_tail}
            return

        downloaded: list[dict[str, Any]] = []
        dl_list = p.get("download_files") or []
        if dl_list and not job.cancel_requested:
            job.state = "downloading"
            job.progress_msg = f"Downloading {len(dl_list)} output file(s)..."
            self._persist_snapshot()
            for item in dl_list:
                rp = str(item["remote"])
                lp = Path(str(item["local"]))
                nbytes = self._with_token_retry(
                    ps,
                    lambda r, _rp=rp, _lp=lp: transport.download_file(r.url, r.token, _rp, _lp),
                    allow_assign=False,
                    expected_endpoint=job.runtime_endpoint,
                )
                downloaded.append({"remote": rp, "local": str(lp), "bytes": nbytes})

        job.state = "succeeded"
        job.progress_msg = "Completed"
        job.finished_at = time.time()
        job.result = {
            "exit_code": 0,
            "elapsed_remote_s": st.get("elapsed_s"),
            "stdout_tail": stdout_tail,
            "stderr_tail": stderr_tail,
            "downloaded": downloaded,
        }
        self._best_effort_prune_remote(ps)

    def _run_comfy3d_job(self, ps: PoolState, job: JobRecord) -> None:
        p = job.params
        comfy3d_root = Path(self.config.comfy3d_root)
        required_packs = comfy3d_adapter.infer_required_packs(comfy3d_root, p)
        digest = comfy3d_adapter.compute_sync_digest(comfy3d_root)

        def _sync_comfy(rt: RemoteRuntime) -> None:
            job.progress_msg = "Syncing colab-comfy3d scripts to runtime..."
            self._persist_snapshot()
            comfy3d_adapter.sync_scripts(rt.url, rt.token, comfy3d_root)

        # 1) Sync scripts (keyed on endpoint + digest)
        self._ensure_synced(ps, "comfy3d", digest, _sync_comfy)
        if job.cancel_requested:
            job.state = "cancelled"
            job.progress_msg = "Cancelled"
            job.finished_at = time.time()
            return

        # 2) Doctor check (handles non-zero exit + prefix warnings safely)
        job.progress_msg = "Checking ComfyUI health & installed model packs..."
        self._persist_snapshot()
        doctor_code = (
            "import subprocess; "
            "p = subprocess.run(['python3', '/content/colab-comfy3d/colab/colab_job_runner.py', 'doctor'], "
            "capture_output=True, text=True); "
            "print(p.stdout)"
        )
        doc_res = self._with_token_retry(
            ps, lambda rt: self.backend.execute_ws(rt, doctor_code, timeout=45.0, reuse_kernel=False)
        )
        # Re-ensure scripts if doctor triggered failover to a fresh VM
        self._ensure_synced(ps, "comfy3d", digest, _sync_comfy)

        need_bootstrap = True
        missing_packs: list[str] = list(required_packs)
        if doc_res.ok and doc_res.stdout.strip():
            try:
                doc = transport.extract_json_object(doc_res.stdout)
                packs_info = doc.get("packs") or {}
                missing_packs = [pk for pk in required_packs if not packs_info.get(pk, {}).get("ready")]
                need_bootstrap = (not doc.get("comfyui_alive")) or bool(missing_packs)
            except Exception as exc:
                logger.warning("Failed to parse comfy3d doctor output: %s", exc)
                need_bootstrap = True

        ui_tunnel = bool(p.get("ui_tunnel", False))
        ui_tunnel_url: str | None = None
        if need_bootstrap or ui_tunnel:
            packs_arg = ",".join(missing_packs) if missing_packs else (
                str(p["bootstrap_packs"]) if p.get("bootstrap_packs") else "core"
            )
            job.progress_msg = (
                f"Opening ComfyUI UI tunnel / bootstrapping (packs={packs_arg})..."
                if ui_tunnel
                else f"Bootstrapping ComfyUI 3D (packs={packs_arg})..."
            )
            self._persist_snapshot()
            boot_cmd = [
                "python3",
                "/content/colab-comfy3d/colab/bootstrap_comfy3d.py",
                "--packs",
                packs_arg,
                "--port",
                "8188",
            ]
            if self.config.comfy3d_pin_verified:
                boot_cmd.append("--pin-verified")
            if ui_tunnel:
                boot_cmd.append("--ui-tunnel")
            boot_st = self._run_detached_command(
                ps,
                job,
                sub_tag="bootstrap",
                cmd=boot_cmd,
            )
            if boot_st.get("state") != "succeeded":
                out_tail, err_tail = self._safe_get_logs(ps, job, tail_bytes=4096)
                job.state = "cancelled" if boot_st.get("state") == "cancelled" else "failed"
                job.error = f"bootstrap_comfy3d failed: {boot_st.get('error')}"
                job.progress_msg = "Cancelled" if job.state == "cancelled" else "Bootstrap failed"
                job.result = {"stdout_tail": out_tail, "stderr_tail": err_tail}
                job.finished_at = time.time()
                return
            if ui_tunnel:
                boot_out, _ = self._safe_get_logs(ps, job, tail_bytes=4096)
                try:
                    boot_json = transport.extract_json_object(boot_out)
                    if boot_json.get("ui_tunnel_url"):
                        ui_tunnel_url = str(boot_json["ui_tunnel_url"])
                except Exception:
                    pass

        if job.cancel_requested:
            job.state = "cancelled"
            job.progress_msg = "Cancelled"
            job.finished_at = time.time()
            return

        is_batch = comfy3d_adapter.is_batch_request(p)

        # 3) Upload isolated inputs & compose runner command (single or batch)
        job.progress_msg = "Uploading inputs to ComfyUI..."
        self._persist_snapshot()
        if is_batch:
            cmd, remote_manifest, reassemble_paths = self._with_token_retry(
                ps,
                lambda rt: comfy3d_adapter.prepare_and_upload_batch(rt.url, rt.token, comfy3d_root, job.job_id, p),
            )
        else:
            cmd, remote_manifest, reassemble_paths = self._with_token_retry(
                ps,
                lambda rt: comfy3d_adapter.prepare_and_upload_inputs(rt.url, rt.token, comfy3d_root, job.job_id, p),
            )
        # Re-ensure scripts synced in case upload triggered failover
        self._ensure_synced(ps, "comfy3d", digest, _sync_comfy)

        # 4) Execute detached ComfyUI 3D job (unlimited duration)
        job.state = "running"
        job.progress_msg = "Running ComfyUI 3D batch sampling on L4..." if is_batch else "Running ComfyUI 3D pipeline on L4..."
        self._persist_snapshot()
        run_st = self._run_detached_command(
            ps,
            job,
            sub_tag="batch" if is_batch else "run",
            cmd=cmd,
            reassemble_paths=reassemble_paths,
            result_file=f"/{remote_manifest}",
        )

        stdout_tail, stderr_tail = self._safe_get_logs(ps, job, tail_bytes=8192)

        if run_st.get("state") == "cancelled":
            job.state = "cancelled"
            job.progress_msg = "Cancelled"
            job.finished_at = time.time()
            job.result = {"stdout_tail": stdout_tail, "stderr_tail": stderr_tail}
            return

        if run_st.get("state") != "succeeded":
            job.state = "failed"
            job.error = run_st.get("error") or f"colab_job_runner failed (exit={run_st.get('exit_code')})"
            job.progress_msg = "ComfyUI 3D job failed"
            job.finished_at = time.time()
            job.result = {"stdout_tail": stdout_tail, "stderr_tail": stderr_tail}
            return

        # 5) Auto-download manifest, GLBs, maps & QA/compare sheets
        job.state = "downloading"
        job.progress_msg = (
            "Downloading batch compare sheet, manifests, and candidate GLBs..."
            if is_batch
            else "Downloading GLB, QA sheet, and manifest..."
        )
        self._persist_snapshot()
        if is_batch:
            dl = self._with_token_retry(
                ps,
                lambda r: comfy3d_adapter.download_batch_outputs(
                    r.url,
                    r.token,
                    remote_manifest,
                    Path(str(p["out_dir"])),
                    include_all_glbs=bool(p.get("all_glbs", False)),
                ),
                allow_assign=False,
                expected_endpoint=job.runtime_endpoint,
            )
            job.finished_at = time.time()
            if dl.get("succeeded", 0) == 0 and dl.get("total", 0) > 0:
                job.state = "failed"
                job.error = "All batch candidates failed."
                job.progress_msg = "All batch candidates failed"
            else:
                job.state = "succeeded"
                job.progress_msg = f"Completed ({dl.get('succeeded', 0)}/{dl.get('total', 0)} succeeded)"
            res_dict: dict[str, Any] = {
                **dl,
                "remote_batch_manifest": remote_manifest,
                "required_packs": required_packs,
            }
            if ui_tunnel_url:
                res_dict["ui_tunnel_url"] = ui_tunnel_url
            job.result = res_dict
        else:
            dl = self._with_token_retry(
                ps,
                lambda r: comfy3d_adapter.download_manifest_outputs(
                    r.url,
                    r.token,
                    remote_manifest,
                    Path(str(p["out_dir"])),
                    include_all_glbs=bool(p.get("all_glbs", False)),
                ),
                allow_assign=False,
                expected_endpoint=job.runtime_endpoint,
            )
            job.state = "succeeded"
            job.progress_msg = "Completed"
            job.finished_at = time.time()
            res_dict = {
                **dl,
                "remote_manifest": remote_manifest,
                "required_packs": required_packs,
            }
            if ui_tunnel_url:
                res_dict["ui_tunnel_url"] = ui_tunnel_url
            job.result = res_dict
        self._best_effort_prune_remote(ps, completed_comfy_job_id=job.job_id)

    def _run_sfx_job(self, ps: PoolState, job: JobRecord) -> None:
        p = job.params
        ephemeral = self._ephemeral_secrets.pop(job.job_id, {})
        sfx_root = Path(self.config.sfx_root)
        digest = sfx_adapter.compute_sync_digest(sfx_root)

        def _sync_sfx(rt: RemoteRuntime) -> None:
            job.progress_msg = "Syncing colab-sfx scripts to runtime..."
            self._persist_snapshot()
            sfx_adapter.sync_scripts(rt.url, rt.token, sfx_root)

        self._ensure_synced(ps, "sfx", digest, _sync_sfx)
        if job.cancel_requested:
            job.state = "cancelled"
            job.progress_msg = "Cancelled"
            job.finished_at = time.time()
            return

        # Flush ComfyUI VRAM (keeps models on local disk) & ensure isolated `/content/colab-sfx/.venv` for zero pip conflicts!
        self._flush_comfy_vram_if_present(ps)
        job.progress_msg = "Ensuring isolated SFX venv & checking dependencies..."
        self._persist_snapshot()
        self._with_token_retry(
            ps,
            lambda rt: self.backend.execute_ws(
                rt, remote_runner.build_ensure_sfx_venv_snippet(sfx_adapter.SFX_REMOTE_VENV_DIR), timeout=90.0, reuse_kernel=False
            ),
        )
        self._ensure_synced(ps, "sfx", digest, _sync_sfx)

        # Doctor: NOTE sfx_job_runner.py doctor exits 1 when HF_TOKEN is absent, so use subprocess.run (NOT check_output)!
        doctor_code = (
            "import subprocess; "
            f"p = subprocess.run([{sfx_adapter.SFX_REMOTE_PYTHON!r}, '/content/colab-sfx/colab/sfx_job_runner.py', 'doctor'], "
            "capture_output=True, text=True); "
            "print(p.stdout)"
        )
        doc_res = self._with_token_retry(
            ps, lambda rt: self.backend.execute_ws(rt, doctor_code, timeout=45.0, reuse_kernel=False)
        )
        self._ensure_synced(ps, "sfx", digest, _sync_sfx)

        deps_ready = False
        if doc_res.ok and doc_res.stdout.strip():
            try:
                doc = transport.extract_json_object(doc_res.stdout)
                deps_ready = bool(doc.get("deps_ready"))
            except Exception as exc:
                logger.warning("Failed to parse sfx doctor output: %s", exc)
                deps_ready = False

        if not deps_ready:
            job.progress_msg = "Bootstrapping stable-audio-tools inside isolated SFX venv..."
            self._persist_snapshot()
            boot_st = self._run_detached_command(
                ps,
                job,
                sub_tag="bootstrap",
                cmd=[sfx_adapter.SFX_REMOTE_PYTHON, "/content/colab-sfx/colab/bootstrap_sfx.py"],
            )
            if boot_st.get("state") != "succeeded":
                out_tail, err_tail = self._safe_get_logs(ps, job, tail_bytes=4096)
                job.state = "cancelled" if boot_st.get("state") == "cancelled" else "failed"
                job.error = f"bootstrap_sfx failed: {boot_st.get('error')}"
                job.progress_msg = "Cancelled" if job.state == "cancelled" else "Bootstrap failed"
                job.result = {"stdout_tail": out_tail, "stderr_tail": err_tail}
                job.finished_at = time.time()
                return

        if job.cancel_requested:
            job.state = "cancelled"
            job.progress_msg = "Cancelled"
            job.finished_at = time.time()
            return

        job.progress_msg = "Uploading SFX manifest..."
        self._persist_snapshot()
        transient_hf = ephemeral.get("hf_token")
        cmd, remote_raw_manifest, chmod_600_files, cleanup_files = self._with_token_retry(
            ps,
            lambda rt: sfx_adapter.prepare_and_upload_manifest(
                rt.url, rt.token, job.job_id, p, transient_hf_token=transient_hf
            ),
        )
        self._ensure_synced(ps, "sfx", digest, _sync_sfx)

        job.state = "running"
        job.progress_msg = "Generating SFX batch on isolated runtime..."
        self._persist_snapshot()
        run_st = self._run_detached_command(
            ps,
            job,
            sub_tag="batch",
            cmd=cmd,
            chmod_600_files=chmod_600_files,
            cleanup_files=cleanup_files,
            result_file=f"/{remote_raw_manifest}",
        )

        stdout_tail, stderr_tail = self._safe_get_logs(ps, job, tail_bytes=8192)

        if run_st.get("state") == "cancelled":
            job.state = "cancelled"
            job.progress_msg = "Cancelled"
            job.finished_at = time.time()
            job.result = {"stdout_tail": stdout_tail, "stderr_tail": stderr_tail}
            return

        if run_st.get("state") != "succeeded":
            job.state = "failed"
            job.error = run_st.get("error") or f"sfx_job_runner failed (exit={run_st.get('exit_code')})"
            job.progress_msg = "SFX batch failed"
            job.finished_at = time.time()
            job.result = {"stdout_tail": stdout_tail, "stderr_tail": stderr_tail}
            return

        job.state = "downloading"
        job.progress_msg = "Downloading raw WAVs & running local Godot WAV cleanup..."
        self._persist_snapshot()
        out_dir = Path(str(p["out_dir"])) if p.get("out_dir") else None
        dl = self._with_token_retry(
            ps,
            lambda r: sfx_adapter.download_and_optional_process(
                r.url,
                r.token,
                sfx_root,
                remote_raw_manifest,
                Path(str(p["raw_dir"])),
                out_dir=out_dir,
                profile=str(p.get("profile") or "sfx_3d"),
                sample_rate=int(p.get("sample_rate") or 48000),
                keep_sample_rate=bool(p.get("keep_sample_rate", False)),
                force_profile=bool(p.get("force_profile", False)),
            ),
            allow_assign=False,
            expected_endpoint=job.runtime_endpoint,
        )
        job.state = "succeeded"
        job.progress_msg = "Completed"
        job.finished_at = time.time()
        job.result = {**dl, "remote_raw_manifest": remote_raw_manifest}
        self._best_effort_prune_remote(ps)

    def _run_rig_job(self, ps: PoolState, job: JobRecord) -> None:
        p = job.params
        rig_root = Path(self.config.rig_root)
        digest = rig_adapter.compute_sync_digest(rig_root)

        def _sync_rig(rt: RemoteRuntime) -> None:
            job.progress_msg = "Syncing colab-rig scripts to runtime..."
            self._persist_snapshot()
            rig_adapter.sync_scripts(rt.url, rt.token, rig_root)

        # 1) Sync scripts (keyed on endpoint + digest)
        self._ensure_synced(ps, "rig", digest, _sync_rig)
        if job.cancel_requested:
            job.state = "cancelled"
            job.progress_msg = "Cancelled"
            job.finished_at = time.time()
            return

        # 2) Flush ComfyUI VRAM (preserving NVMe model cache) & ensure isolated Python 3.11 venv
        self._flush_comfy_vram_if_present(ps)
        job.progress_msg = "Ensuring isolated Python 3.11 rig venv & checking SkinTokens..."
        self._persist_snapshot()
        self._with_token_retry(
            ps,
            lambda rt: self.backend.execute_ws(
                rt,
                remote_runner.build_ensure_rig_venv_snippet(rig_adapter.RIG_REMOTE_VENV_DIR, python_version="3.11"),
                timeout=120.0,
                reuse_kernel=False,
            ),
        )
        self._ensure_synced(ps, "rig", digest, _sync_rig)

        # 3) Doctor check
        doctor_code = (
            "import subprocess; "
            f"p = subprocess.run([{rig_adapter.RIG_REMOTE_PYTHON!r}, '/content/colab-rig/colab/rig_job_runner.py', 'doctor'], "
            "capture_output=True, text=True); "
            "print(p.stdout)"
        )
        doc_res = self._with_token_retry(
            ps, lambda rt: self.backend.execute_ws(rt, doctor_code, timeout=60.0, reuse_kernel=False)
        )
        self._ensure_synced(ps, "rig", digest, _sync_rig)

        rig_ready = False
        if doc_res.ok and doc_res.stdout.strip():
            try:
                doc = transport.extract_json_object(doc_res.stdout)
                rig_ready = bool(doc.get("ready"))
            except Exception as exc:
                logger.warning("Failed to parse rig doctor output: %s", exc)
                rig_ready = False

        # 4) Cold bootstrap inside isolated venv if needed
        if not rig_ready:
            job.progress_msg = "Bootstrapping SkinTokens (TokenRig) inside isolated Python 3.11 venv..."
            self._persist_snapshot()
            boot_st = self._run_detached_command(
                ps,
                job,
                sub_tag="bootstrap",
                cmd=[rig_adapter.RIG_REMOTE_PYTHON, "/content/colab-rig/colab/bootstrap_rig.py"],
            )
            if boot_st.get("state") != "succeeded":
                out_tail, err_tail = self._safe_get_logs(ps, job, tail_bytes=4096)
                job.state = "cancelled" if boot_st.get("state") == "cancelled" else "failed"
                job.error = f"bootstrap_rig failed: {boot_st.get('error')}"
                job.progress_msg = "Cancelled" if job.state == "cancelled" else "Bootstrap failed"
                job.result = {"stdout_tail": out_tail, "stderr_tail": err_tail}
                job.finished_at = time.time()
                return

        if job.cancel_requested:
            job.state = "cancelled"
            job.progress_msg = "Cancelled"
            job.finished_at = time.time()
            return

        # 5) Upload isolated mesh (>25 MB auto-chunked) & build runner argv
        job.progress_msg = "Uploading mesh for cloud auto-rigging..."
        self._persist_snapshot()
        cmd, remote_manifest, reassemble_paths = self._with_token_retry(
            ps,
            lambda rt: rig_adapter.prepare_and_upload_rig_job(rt.url, rt.token, job.job_id, p),
        )
        self._ensure_synced(ps, "rig", digest, _sync_rig)

        # 6) Execute detached SkinTokens rigging job
        job.state = "running"
        job.progress_msg = f"Running cloud auto-rigging (mode={p.get('mode', 'full')}) on L4..."
        self._persist_snapshot()
        run_st = self._run_detached_command(
            ps,
            job,
            sub_tag="run",
            cmd=cmd,
            reassemble_paths=reassemble_paths,
            result_file=f"/{remote_manifest}",
        )

        stdout_tail, stderr_tail = self._safe_get_logs(ps, job, tail_bytes=8192)

        if run_st.get("state") == "cancelled":
            job.state = "cancelled"
            job.progress_msg = "Cancelled"
            job.finished_at = time.time()
            job.result = {"stdout_tail": stdout_tail, "stderr_tail": stderr_tail}
            return

        if run_st.get("state") != "succeeded":
            job.state = "failed"
            job.error = run_st.get("error") or f"rig_job_runner failed (exit={run_st.get('exit_code')})"
            job.progress_msg = "Rigging job failed"
            job.finished_at = time.time()
            job.result = {"stdout_tail": stdout_tail, "stderr_tail": stderr_tail}
            return

        # 7) Range-chunked download of rigged GLB, optional FBX, and manifest
        job.state = "downloading"
        job.progress_msg = "Downloading rigged GLB and manifest..."
        self._persist_snapshot()
        dl = self._with_token_retry(
            ps,
            lambda r: rig_adapter.download_rig_outputs(
                r.url,
                r.token,
                remote_manifest,
                Path(str(p["out_dir"])),
            ),
            allow_assign=False,
            expected_endpoint=job.runtime_endpoint,
        )
        job.state = "succeeded"
        job.progress_msg = "Completed"
        job.finished_at = time.time()
        job.result = {**dl, "remote_manifest": remote_manifest}
        self._best_effort_prune_remote(ps)

    # ------------------------------------------------------------------
    # Idle TTL reaper (auto-releases idle pools to save Compute Units)
    # ------------------------------------------------------------------

    def _reaper_loop(self) -> None:
        while not self._stop_event.wait(timeout=self.config.reaper_interval_sec):
            self.reap_idle_pools()

    def reap_idle_pools(self) -> list[str]:
        """Release any pool whose runtime has been idle beyond `idle_ttl_sec` (never touches external_runtimes)."""
        now = time.time()
        candidates: list[str] = []
        with self._global_lock:
            for pname, ps in self._pools.items():
                if (
                    ps.runtime is not None
                    and ps.spec.idle_ttl_sec > 0
                    and ps.active_job_id is None
                    and len(ps.queue) == 0
                    and (now - ps.last_active_at) >= ps.spec.idle_ttl_sec
                ):
                    candidates.append(pname)

        reaped: list[str] = []
        for pname in candidates:
            ps = self._pools[pname]
            if not ps.exec_lock.acquire(blocking=False):
                continue
            try:
                with self._global_lock:
                    if (
                        ps.runtime is None
                        or ps.active_job_id is not None
                        or len(ps.queue) > 0
                        or (time.time() - ps.last_active_at) < ps.spec.idle_ttl_sec
                    ):
                        continue
                    ep = ps.runtime.endpoint
                logger.info("Idle TTL reached for pool=%s (%ds); unassigning %s", pname, ps.spec.idle_ttl_sec, ep)
                self.backend.unassign_runtime(ep)
                with self._global_lock:
                    ps.runtime = None
                    ps.adopted = False
                    ps.synced_digests.clear()
                    self._gpu_cond.notify_all()
                reaped.append(f"{pname}:{ep}")
            except Exception as exc:
                logger.warning("Failed to reap idle pool %s: %s", pname, exc)
            finally:
                ps.exec_lock.release()

        if reaped:
            self._persist_snapshot()
        return reaped
