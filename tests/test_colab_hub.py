"""Comprehensive deterministic unit, security, contract, and protocol tests for colab-hub."""

from __future__ import annotations

import io
import json
import logging
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from colab_hub import cli, comfy3d_adapter, remote_runner, rig_adapter, sfx_adapter, transport
from colab_hub.backend import ExecResult, RemoteRuntime
from colab_hub.client import HubClient, HubClientError
from colab_hub.config import HubConfig, normalize_accelerator, variant_for_accelerator
from colab_hub.daemon import HubHTTPServer, RedactingFormatter
from colab_hub.scheduler import HubManager, PoolBusyError


class FakeRemoteFS:
    """In-memory virtual Colab filesystem per endpoint."""

    def __init__(self) -> None:
        self.files: dict[str, dict[str, bytes]] = {}  # url -> {rel_path: bytes}
        self.expired_tokens: set[str] = set()
        self.fail_tail_once: bool = False

    def _check_token(self, token: str) -> None:
        if token in self.expired_tokens:
            raise transport.ProxyAuthExpiredError("Simulated expired token")

    def put_bytes(self, url: str, token: str, raw: bytes, remote_path: str, timeout: int = 180) -> dict[str, Any]:
        self._check_token(token)
        rel = remote_path.lstrip("/")
        self.files.setdefault(url, {})[rel] = raw
        return {"name": Path(rel).name, "path": rel}

    def get_bytes(self, url: str, token: str, remote_path: str, *, timeout: int = 120, range_header: str | None = None) -> bytes:
        self._check_token(token)
        rel = remote_path.lstrip("/")
        if self.fail_tail_once and rel.endswith((".log",)):
            self.fail_tail_once = False
            raise transport.ProxyAuthExpiredError("Transient tail auth error")
        store = self.files.get(url, {})
        if rel not in store:
            raise urllib.error.HTTPError(url, 404, "Not Found", {"Content-Type": "application/json"}, io.BytesIO(b'{"message":"No such file"}'))
        data = store[rel]
        if range_header and range_header.startswith("bytes=-"):
            n = int(range_header.split("-", 1)[1])
            return data[-n:]
        return data

    def exists(self, url: str, token: str, remote_path: str, timeout: int = 15) -> bool:
        self._check_token(token)
        rel = remote_path.lstrip("/")
        return rel in self.files.get(url, {})

    def list_dir(self, url: str, token: str, remote_dir: str, timeout: int = 20) -> list[dict[str, Any]]:
        self._check_token(token)
        prefix = remote_dir.strip("/") + "/"
        dirs: set[str] = set()
        for k in self.files.get(url, {}):
            if k.startswith(prefix):
                rest = k[len(prefix):]
                first = rest.split("/", 1)[0]
                if "/" in rest:
                    dirs.add(first)
        return [{"name": d, "type": "directory"} for d in sorted(dirs)]


class FakeColabBackend:
    """Deterministic in-memory mock of OfficialColabBackend."""

    def __init__(self, fs: FakeRemoteFS) -> None:
        self.fs = fs
        self.lock = threading.Lock()
        self.live: dict[str, RemoteRuntime] = {}
        self.assign_calls: list[tuple[str, str, bool]] = []
        self.unassign_calls: list[str] = []
        self.peak_concurrent_gpus: int = 0
        self.exec_order: list[str] = []
        self.ws_calls: list[dict[str, Any]] = []
        self.launched_cmds: list[list[str]] = []
        self.cancel_snippets: list[str] = []
        self.job_delay_s: float = 0.05
        self.comfy_doctor_stdout: str = ""
        self.sfx_doctor_stdout: str = ""
        self.rig_doctor_stdout: str = ""
        self.launched_specs: list[dict[str, Any]] = []
        self.simulate_batch_fail_index: int | None = None
        self.simulate_oom_stall: bool = False
        self.simulate_cancel_exit_neg15: bool = False
        self.simulate_ws_auth_expired_once: bool = False
        self.on_before_list_assignments = None
        self._counter = 0

    def seed_runtime(self, endpoint: str, accelerator: str, variant: str = "GPU", token: str = "tok-init") -> RemoteRuntime:
        rt = RemoteRuntime(
            endpoint=endpoint,
            accelerator=accelerator,
            variant=variant,
            high_mem=False,
            url=f"https://fake-{endpoint}.colab.test",
            token=token,
            expires_at=time.time() + 3600,
        )
        self.live[endpoint] = rt
        return rt

    def get_ccu_info(self) -> dict[str, Any]:
        return {"paid_compute_units_balance": 100.0, "consumption_rate_hourly": 2.0, "assignments_count": len(self.live)}

    def list_assignments(self) -> list[RemoteRuntime]:
        if self.on_before_list_assignments:
            cb = self.on_before_list_assignments
            self.on_before_list_assignments = None
            cb()
        with self.lock:
            out = []
            for rt in self.live.values():
                self._counter += 1
                fresh_tok = f"tok-fresh-{self._counter}"
                out.append(
                    RemoteRuntime(
                        endpoint=rt.endpoint,
                        accelerator=rt.accelerator,
                        variant=rt.variant,
                        high_mem=rt.high_mem,
                        url=rt.url,
                        token=fresh_tok,
                        expires_at=time.time() + 3600,
                    )
                )
            return out

    def assign_runtime(self, accelerator: str, variant: str, high_mem: bool = False) -> RemoteRuntime:
        with self.lock:
            self._counter += 1
            self.assign_calls.append((accelerator, variant, high_mem))
            ep = f"fake-{accelerator.lower()}-{self._counter}"
            rt = RemoteRuntime(
                endpoint=ep,
                accelerator=accelerator,
                variant=variant,
                high_mem=high_mem,
                url=f"https://fake-{ep}.colab.test",
                token=f"tok-{self._counter}",
                expires_at=time.time() + 3600,
            )
            self.live[ep] = rt
            gpu_cnt = sum(1 for x in self.live.values() if x.accelerator != "NONE")
            if gpu_cnt > self.peak_concurrent_gpus:
                self.peak_concurrent_gpus = gpu_cnt
            return rt

    def unassign_runtime(self, endpoint: str) -> None:
        with self.lock:
            self.unassign_calls.append(endpoint)
            self.live.pop(endpoint, None)

    def execute_ws(
        self,
        rt: RemoteRuntime,
        code: str,
        *,
        timeout: float = 120.0,
        reuse_kernel: bool = True,
    ) -> ExecResult:
        self.ws_calls.append({"endpoint": rt.endpoint, "reuse_kernel": reuse_kernel, "code": code})
        if self.simulate_ws_auth_expired_once:
            self.simulate_ws_auth_expired_once = False
            raise transport.ProxyAuthExpiredError("Simulated WS 404 expired token")

        if "colab_job_runner.py', 'doctor'" in code:
            stdout = self.comfy_doctor_stdout or json.dumps(
                {
                    "ok": True,
                    "comfyui_alive": True,
                    "packs": {pk: {"ready": True, "missing": []} for pk in comfy3d_adapter.ALL_MODEL_PACKS},
                },
                indent=2,
            )
            return ExecResult(ok=True, stdout=stdout, elapsed_s=0.01)

        if "sfx_job_runner.py', 'doctor'" in code:
            stdout = self.sfx_doctor_stdout or json.dumps(
                {"ok": False, "deps_ready": True, "hf_auth_ready": False},
                indent=2,
            )
            return ExecResult(ok=True, stdout=stdout, elapsed_s=0.01)

        if "rig_job_runner.py', 'doctor'" in code:
            stdout = self.rig_doctor_stdout or json.dumps(
                {
                    "ok": True,
                    "ready": True,
                    "deps_ready": True,
                    "weights_ready": True,
                    "attention_backend": "sdpa_shim",
                    "supported_cls": ["articulation", "vroid"],
                },
                indent=2,
            )
            return ExecResult(ok=True, stdout=stdout, elapsed_s=0.01)

        if "PID_ALIVE=" in code:
            return ExecResult(ok=True, stdout="PID_ALIVE=0\n", elapsed_s=0.01)

        if "PRUNED=" in code:
            return ExecResult(ok=True, stdout="PRUNED=0\n", elapsed_s=0.01)

        if "chunks.json" in code and "os.replace(tmp, p)" in code:
            # Simulate standalone upload chunk reassembly on Colab
            return ExecResult(ok=True, stdout='{"ok": true, "bytes": 100}\n', elapsed_s=0.01)

        if "run_wrapper.py" in code and "COLAB_HUB_LAUNCHED" in code:
            import re
            m = re.search(r"job_dir\s*=\s*'([^']+)'", code)
            assert m, f"Unexpected launch snippet: {code}"
            job_dir_rel = m.group(1).lstrip("/")
            spec = json.loads(self.fs.files[rt.url][f"{job_dir_rel}/job_spec.json"].decode("utf-8"))
            job_id = spec["job_id"]
            cmd = spec["cmd"]
            self.launched_cmds.append(list(cmd))
            self.launched_specs.append(dict(spec))

            def _sim_worker() -> None:
                self.exec_order.append(f"start:{job_id}")
                st_path = f"{job_dir_rel}/status.json"
                self.fs.files[rt.url][st_path] = json.dumps(
                    {
                        "job_id": job_id,
                        "state": "running",
                        "pgid": 1234,
                        "wrapper_pid": 1233,
                        "heartbeat_at": 1000.0,
                        "elapsed_s": 0.01,
                    }
                ).encode("utf-8")
                if self.simulate_oom_stall:
                    # Freeze heartbeat forever to simulate OOM-kill of wrapper
                    return
                time.sleep(self.job_delay_s)
                if self.simulate_cancel_exit_neg15:
                    self.fs.files[rt.url][f"{job_dir_rel}/stdout.log"] = b"partial\n"
                    self.fs.files[rt.url][f"{job_dir_rel}/stderr.log"] = b""
                    self.fs.files[rt.url][st_path] = json.dumps(
                        {"job_id": job_id, "state": "failed", "pgid": 1234, "wrapper_pid": 1233, "exit_code": -15, "elapsed_s": self.job_delay_s}
                    ).encode("utf-8")
                    self.exec_order.append(f"end:{job_id}")
                    return

                # Produce expected outputs when simulating comfy3d, bootstrap, or sfx jobs
                stdout_extra = ""
                if "bootstrap_comfy3d.py" in " ".join(cmd):
                    boot_out = {"ok": True, "port": 8188}
                    if "--ui-tunnel" in cmd:
                        boot_out["ui_tunnel_url"] = "https://fake-ui.trycloudflare.com"
                    stdout_extra = json.dumps(boot_out) + "\n"
                elif "colab_job_runner.py" in " ".join(cmd) and "batch" in cmd:
                    man_in_abs = cmd[cmd.index("--manifest") + 1].lstrip("/")
                    cmp_out_abs = cmd[cmd.index("--compare-out") + 1].lstrip("/") if "--compare-out" in cmd else None
                    sum_out_abs = cmd[cmd.index("--summary-out") + 1].lstrip("/")
                    jobs_list = json.loads(self.fs.files[rt.url][man_in_abs].decode("utf-8"))
                    batch_results = []
                    for bidx, bj in enumerate(jobs_list):
                        pref = bj["prefix"]
                        if self.simulate_batch_fail_index is not None and bidx == self.simulate_batch_fail_index:
                            batch_results.append({
                                "ok": False,
                                "index": bidx,
                                "variant_index": bj.get("variant_index", bidx + 1),
                                "prefix": pref,
                                "seed": bj.get("seed"),
                                "error": "Simulated candidate failure",
                            })
                            continue
                        glb_rel = f"content/ComfyUI/output/3d/{pref}_00001_.glb"
                        qa_rel = f"content/ComfyUI/output/3d/{pref}_qa_sheet.png"
                        man_rel = f"content/ComfyUI/output/3d/{pref}_manifest.json"
                        self.fs.files[rt.url][glb_rel] = f"glTF-{pref}".encode("utf-8")
                        self.fs.files[rt.url][qa_rel] = b"\x89PNG\r\n\x1a\nqa"
                        cand_manifest = {
                            "ok": True,
                            "prefix": pref,
                            "seed": bj.get("seed"),
                            "variant_index": bj.get("variant_index", bidx + 1),
                            "variant_label": bj.get("variant_label"),
                            "variant_overrides": bj.get("variant_overrides"),
                            "primary_glb_remote": glb_rel,
                            "highpoly_glb_remote": None,
                            "qa_sheet_remote": qa_rel,
                            "manifest_remote": man_rel,
                            "maps_remote": {},
                            "metrics": {"faces": 15000},
                            "effective_params": {"seed": bj.get("seed"), "geom": bj.get("geom", "trellis2")},
                        }
                        self.fs.files[rt.url][man_rel] = json.dumps(cand_manifest).encode("utf-8")
                        batch_results.append(cand_manifest)
                    if cmp_out_abs:
                        self.fs.files[rt.url][cmp_out_abs] = b"\x89PNG\r\n\x1a\ncompare"
                    summary_payload = {
                        "ok": all(r.get("ok") for r in batch_results),
                        "total": len(batch_results),
                        "succeeded": sum(1 for r in batch_results if r.get("ok")),
                        "failed": sum(1 for r in batch_results if not r.get("ok")),
                        "compare_sheet_remote": cmp_out_abs,
                        "batch_manifest_remote": sum_out_abs,
                        "results": batch_results,
                    }
                    self.fs.files[rt.url][sum_out_abs] = json.dumps(summary_payload).encode("utf-8")
                elif "colab_job_runner.py" in " ".join(cmd) and "run" in cmd:
                    pref = cmd[cmd.index("--prefix") + 1]
                    glb_rel = f"content/ComfyUI/output/3d/{pref}_00001_.glb"
                    qa_rel = f"content/ComfyUI/output/3d/{pref}_qa_sheet.png"
                    man_rel = f"content/ComfyUI/output/3d/{pref}_manifest.json"
                    self.fs.files[rt.url][glb_rel] = b"glTF-binary"
                    self.fs.files[rt.url][qa_rel] = b"\x89PNG\r\n\x1a\nqa"
                    self.fs.files[rt.url][man_rel] = json.dumps(
                        {
                            "ok": True,
                            "prefix": pref,
                            "primary_glb_remote": glb_rel,
                            "highpoly_glb_remote": None,
                            "qa_sheet_remote": qa_rel,
                            "maps_remote": {},
                            "metrics": {"faces": 20000},
                            "effective_params": {"geom": "trellis2"},
                        }
                    ).encode("utf-8")
                elif "bootstrap_rig.py" in " ".join(cmd):
                    stdout_extra = json.dumps({"ok": True, "actions": ["installed_core_rig_deps"]}) + "\n"
                elif "rig_job_runner.py" in " ".join(cmd) and "run" in cmd:
                    out_dir_abs = cmd[cmd.index("--out-dir") + 1].lstrip("/")
                    pref = cmd[cmd.index("--prefix") + 1]
                    mode = cmd[cmd.index("--mode") + 1] if "--mode" in cmd else "full"
                    skel_cls = cmd[cmd.index("--skeleton-cls") + 1] if "--skeleton-cls" in cmd else "auto"
                    export_fbx = "--export-fbx" in cmd
                    seeds_list = (
                        [int(s) for s in cmd[cmd.index("--seeds") + 1].split(",") if s.strip()]
                        if "--seeds" in cmd
                        else [int(cmd[cmd.index("--seed") + 1]) if "--seed" in cmd else 42]
                    )
                    glb_rel = f"{out_dir_abs}/{pref}_rigged.glb"
                    fbx_rel = f"{out_dir_abs}/{pref}_skeleton.fbx" if export_fbx else None
                    man_rel = f"{out_dir_abs}/{pref}_rig_manifest.json"
                    self.fs.files[rt.url][glb_rel] = b"glTF-rigged-binary"
                    if fbx_rel:
                        self.fs.files[rt.url][fbx_rel] = b"Kaydara FBX Binary"
                    cands = None
                    if len(seeds_list) > 1:
                        cands = []
                        for cidx, cseed in enumerate(seeds_list):
                            c_glb = f"{out_dir_abs}/{pref}_s{cseed}_rigged.glb"
                            c_fbx = f"{out_dir_abs}/{pref}_s{cseed}_skeleton.fbx" if export_fbx else None
                            self.fs.files[rt.url][c_glb] = f"glTF-seed-{cseed}".encode("utf-8")
                            if c_fbx:
                                self.fs.files[rt.url][c_fbx] = f"FBX-seed-{cseed}".encode("utf-8")
                            cands.append(
                                {
                                    "index": cidx,
                                    "seed": cseed,
                                    "output_glb": f"/{c_glb}",
                                    "output_glb_remote": c_glb,
                                    "output_fbx": f"/{c_fbx}" if c_fbx else None,
                                    "output_fbx_remote": c_fbx,
                                    "joint_count": 52,
                                }
                            )
                    man_payload: dict[str, Any] = {
                        "ok": True,
                        "engine": "skintokens",
                        "mode": mode,
                        "skeleton_cls": skel_cls,
                        "attention_backend": "sdpa_shim",
                        "output_glb": f"/{glb_rel}",
                        "output_glb_remote": glb_rel,
                        "output_fbx": f"/{fbx_rel}" if fbx_rel else None,
                        "output_fbx_remote": fbx_rel,
                        "joint_count": 52,
                        "bone_names": ["J_Bip_C_Hips", "J_Bip_C_Spine"],
                        "has_textures": True,
                        "warnings": [],
                    }
                    if cands is not None:
                        man_payload["candidates"] = cands
                    self.fs.files[rt.url][man_rel] = json.dumps(man_payload).encode("utf-8")
                elif "sfx_job_runner.py" in " ".join(cmd) and "batch" in cmd:
                    man_in_abs = cmd[cmd.index("--manifest") + 1].lstrip("/")
                    out_dir_abs = cmd[cmd.index("--out-dir") + 1].lstrip("/")
                    in_data = json.loads(self.fs.files[rt.url][man_in_abs].decode("utf-8-sig"))
                    batch_name = (
                        str(in_data.get("batch_name") or Path(man_in_abs).stem)
                        if isinstance(in_data, dict)
                        else Path(man_in_abs).stem
                    )
                    clip_rel = f"{out_dir_abs}/hit_v01.wav"
                    raw_man_rel = f"{out_dir_abs}/{batch_name}_raw_manifest.json"
                    self.fs.files[rt.url][clip_rel] = b"RIFFfakewav"
                    self.fs.files[rt.url][raw_man_rel] = json.dumps(
                        {"ok": True, "batch_name": batch_name, "clips": [{"id": "hit", "remote_path": clip_rel}]}
                    ).encode("utf-8")

                self.fs.files[rt.url][f"{job_dir_rel}/stdout.log"] = f"{stdout_extra}DONE {job_id}\n".encode("utf-8")
                self.fs.files[rt.url][f"{job_dir_rel}/stderr.log"] = b""
                self.fs.files[rt.url][st_path] = json.dumps(
                    {"job_id": job_id, "state": "succeeded", "pgid": 1234, "wrapper_pid": 1233, "exit_code": 0, "elapsed_s": self.job_delay_s}
                ).encode("utf-8")
                self.exec_order.append(f"end:{job_id}")

            threading.Thread(target=_sim_worker, daemon=True).start()
            return ExecResult(ok=True, stdout="COLAB_HUB_LAUNCHED pid=1233\n", elapsed_s=0.01)

        if "COLAB_HUB_CANCELLED" in code:
            self.cancel_snippets.append(code)
            return ExecResult(ok=True, stdout="COLAB_HUB_CANCELLED\n", elapsed_s=0.01)

        self.exec_order.append(f"sync:{rt.endpoint}:{code.strip()}")
        return ExecResult(ok=True, stdout=f"EXEC_OK:{code.strip()}\n", kernel_id="k-1", session_id="s-1", elapsed_s=0.01)

    def restart_kernel(self, rt: RemoteRuntime) -> None:
        rt.kernel_id = None
        rt.session_id = None


@pytest.fixture
def patched_env(monkeypatch, tmp_path):
    fs = FakeRemoteFS()
    backend = FakeColabBackend(fs)

    monkeypatch.setattr(transport, "put_bytes", fs.put_bytes)
    monkeypatch.setattr(transport, "get_bytes", fs.get_bytes)
    monkeypatch.setattr(transport, "remote_exists", fs.exists)
    monkeypatch.setattr(transport, "list_dir", fs.list_dir)
    monkeypatch.setattr(transport, "ensure_dir", lambda *a, **kw: None)

    cfg = HubConfig(
        port=0,
        reaper_interval_sec=60.0,
        job_poll_interval_sec=0.02,
        heartbeat_stale_sec=0.25,
        state_dir=str(tmp_path / "state"),
    )
    return cfg, backend, fs


# ======================================================================
# 1. Runtime adoption, external isolation, snapshot race & re-attachment
# ======================================================================

def test_adoption_accelerator_guard_and_external_isolation(patched_env):
    cfg, backend, fs = patched_env
    l4 = backend.seed_runtime("gpu-l4-existing", "L4", "GPU")
    fs.files.setdefault(l4.url, {})["content/ComfyUI/main.py"] = b"# comfyui"
    # Wrong-accelerator T4 with ComfyUI files must NOT be adopted into L4 comfy3d pool
    wrong_t4 = backend.seed_runtime("gpu-t4-rogue", "T4", "GPU")
    fs.files.setdefault(wrong_t4.url, {})["content/ComfyUI/main.py"] = b"# wrong acc"
    manual = backend.seed_runtime("cpu-manual-notebook", "NONE", "DEFAULT")

    mgr = HubManager(cfg, backend, auto_reconcile=True)
    try:
        st = mgr.get_status()
        assert st["pools"]["comfy3d"]["runtime"]["endpoint"] == "gpu-l4-existing"
        assert st["pools"]["comfy3d"]["adopted"] is True
        ext_eps = {r["endpoint"] for r in st["external_runtimes"]}
        assert "cpu-manual-notebook" in ext_eps
        assert "gpu-t4-rogue" in ext_eps

        mgr.reap_idle_pools()
        assert manual.endpoint in backend.live
    finally:
        mgr.shutdown()


def test_reconcile_does_not_wipe_concurrently_assigned_runtime(patched_env):
    cfg, backend, _fs = patched_env
    mgr = HubManager(cfg, backend, auto_reconcile=False)
    try:
        # Simulate another thread assigning a brand-new runtime AFTER reconcile's snapshot starts
        def _inject_new_vm():
            new_rt = backend.assign_runtime("NONE", "DEFAULT")
            with mgr._global_lock:
                mgr._pools["general"].runtime = new_rt

        backend.on_before_list_assignments = _inject_new_vm
        # list_assignments sees snapshot BEFORE new_rt if we pop it from live? Wait: assign_runtime adds to live,
        # so simulate an older empty snapshot by injecting *inside* reconcile with assigned_at > snapshot_started_at:
        orig_list = backend.list_assignments

        def _stale_list():
            snap = orig_list()  # empty right now
            new_rt = backend.assign_runtime("NONE", "DEFAULT")
            with mgr._global_lock:
                mgr._pools["general"].runtime = new_rt
            return snap

        backend.on_before_list_assignments = None
        backend.list_assignments = _stale_list  # type: ignore[method-assign]
        mgr.reconcile_runtimes()
        assert mgr._pools["general"].runtime is not None
    finally:
        mgr.shutdown()


def test_reattach_running_remote_job_on_daemon_restart(patched_env):
    cfg, backend, fs = patched_env
    l4 = backend.seed_runtime("gpu-l4-warm", "L4", "GPU")
    fs.files.setdefault(l4.url, {})["content/ComfyUI/main.py"] = b"# comfy"
    st_rel = "content/colab-hub/jobs/c3d_prev_run/status.json"
    fs.files[l4.url][st_rel] = json.dumps(
        {"job_id": "c3d_prev_run", "hub_job_id": "c3d_prev", "state": "running", "heartbeat_at": time.time(), "pgid": 77, "wrapper_pid": 76}
    ).encode("utf-8")

    mgr = HubManager(cfg, backend, auto_reconcile=True)
    try:
        assert "c3d_prev" in mgr._jobs
        # Complete the re-attached job remotely
        time.sleep(0.05)
        fs.files[l4.url][st_rel] = json.dumps(
            {"job_id": "c3d_prev_run", "hub_job_id": "c3d_prev", "state": "succeeded", "exit_code": 0, "heartbeat_at": time.time()}
        ).encode("utf-8")
        done = mgr.wait_job("c3d_prev", timeout_s=5.0)
        assert done["state"] == "succeeded"
    finally:
        mgr.shutdown()


# ======================================================================
# 2. Serialization, heartbeat watchdog, token refresh, cancellation, locks
# ======================================================================

def test_concurrent_sessions_serialize_on_single_runtime(patched_env):
    cfg, backend, _fs = patched_env
    backend.job_delay_s = 0.08
    mgr = HubManager(cfg, backend, auto_reconcile=False)
    try:
        j1 = mgr.submit_script({"code": "print('session A')", "caller_tag": "session_a"})
        j2 = mgr.submit_script({"code": "print('session B')", "caller_tag": "session_b"})
        r1 = mgr.wait_job(j1["job_id"], timeout_s=10.0)
        r2 = mgr.wait_job(j2["job_id"], timeout_s=10.0)

        assert r1["state"] == "succeeded"
        assert r2["state"] == "succeeded"
        assert len(backend.assign_calls) == 1
        assert r1["runtime_endpoint"] == r2["runtime_endpoint"]
        starts_ends = [e for e in backend.exec_order if e.startswith(("start:", "end:"))]
        assert starts_ends[0].startswith(f"start:{j1['job_id']}")
        assert starts_ends[1].startswith(f"end:{j1['job_id']}")
        assert starts_ends[2].startswith(f"start:{j2['job_id']}")
        assert starts_ends[3].startswith(f"end:{j2['job_id']}")
    finally:
        mgr.shutdown()


def test_heartbeat_watchdog_detects_oom_killed_wrapper(patched_env):
    cfg, backend, _fs = patched_env
    backend.simulate_oom_stall = True
    mgr = HubManager(cfg, backend, auto_reconcile=False)
    try:
        j = mgr.submit_script({"code": "print('will oom')"})
        done = mgr.wait_job(j["job_id"], timeout_s=5.0)
        assert done["state"] == "failed"
        assert "stopped heartbeating" in (done["error"] or "")
    finally:
        mgr.shutdown()


def test_ws_auth_expired_auto_refreshes_on_exec_sync(patched_env):
    cfg, backend, _fs = patched_env
    mgr = HubManager(cfg, backend, auto_reconcile=False)
    try:
        mgr.exec_sync("print('warm')")
        old_tok = mgr._pools["general"].runtime.token
        backend.simulate_ws_auth_expired_once = True
        res = mgr.exec_sync("print('after-refresh')")
        assert res["ok"] is True
        assert "EXEC_OK:print('after-refresh')" in res["stdout"]
        assert mgr._pools["general"].runtime.token != old_tok
    finally:
        mgr.shutdown()


def test_running_comfy3d_cancel_reports_cancelled_and_interrupts_comfyui(patched_env, tmp_path):
    cfg, backend, _fs = patched_env
    backend.job_delay_s = 0.25
    backend.simulate_cancel_exit_neg15 = True
    img = tmp_path / "c.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    mgr = HubManager(cfg, backend, auto_reconcile=False)
    try:
        j = mgr.submit_comfy3d({"prefix": "hero", "out_dir": str(tmp_path / "out"), "image": str(img), "tier": "draft"})
        # Wait until running
        for _ in range(50):
            if mgr._jobs[j["job_id"]].state == "running":
                break
            time.sleep(0.02)
        mgr.cancel_job(j["job_id"])
        done = mgr.wait_job(j["job_id"], timeout_s=5.0)
        assert done["state"] == "cancelled"
        assert any("http://127.0.0.1:8188" in s and "/interrupt" in s for s in backend.cancel_snippets)
    finally:
        mgr.shutdown()


def test_force_release_unblocks_busy_pool_and_exec_returns_busy_error(patched_env):
    cfg, backend, _fs = patched_env
    backend.job_delay_s = 0.6
    mgr = HubManager(cfg, backend, auto_reconcile=False)
    try:
        j = mgr.submit_script({"code": "print('long')"})
        for _ in range(50):
            if mgr._jobs[j["job_id"]].state == "running":
                break
            time.sleep(0.02)
        # Sync exec on busy pool fails fast instead of hanging
        with pytest.raises(PoolBusyError):
            mgr.exec_sync("print('collide')", pool="general")
        # Non-forced release refused
        assert mgr.release_pool("general", force=False)["ok"] is False
        # Forced release succeeds immediately without waiting for job_delay_s
        t0 = time.monotonic()
        rel = mgr.release_pool("general", force=True)
        assert rel["ok"] is True and rel["released"] is True
        assert (time.monotonic() - t0) < 0.4
    finally:
        mgr.shutdown()


def test_idle_ttl_reaper_and_queued_cancel(patched_env):
    cfg, backend, _fs = patched_env
    cfg.pools["general"].idle_ttl_sec = 2
    backend.job_delay_s = 0.2
    mgr = HubManager(cfg, backend, auto_reconcile=False)
    try:
        j1 = mgr.submit_script({"code": "print('first')"})
        j2 = mgr.submit_script({"code": "print('second')"})
        c2 = mgr.cancel_job(j2["job_id"])
        assert c2["cancelled"] is True and c2["state"] == "cancelled"
        assert mgr.wait_job(j1["job_id"], timeout_s=5.0)["state"] == "succeeded"

        assert mgr.reap_idle_pools() == []
        mgr._pools["general"].last_active_at = time.time() - 10
        assert len(mgr.reap_idle_pools()) == 1
        assert mgr._pools["general"].runtime is None
    finally:
        mgr.shutdown()


# ======================================================================
# 3. Comfy3D & SFX end-to-end adapters + upstream CLI contract tests
# ======================================================================

def test_comfy3d_end_to_end_with_multiline_doctor_and_tail_resilience(patched_env, tmp_path):
    cfg, backend, fs = patched_env
    # Prefix warning line before multiline JSON doctor output!
    backend.comfy_doctor_stdout = (
        "WARNING: harmless startup notice\n"
        + json.dumps(
            {
                "ok": True,
                "comfyui_alive": True,
                "packs": {pk: {"ready": True, "missing": []} for pk in comfy3d_adapter.ALL_MODEL_PACKS},
            },
            indent=2,
        )
    )
    fs.fail_tail_once = True  # Even if post-job log tail hits transient auth error, job must still succeed!
    img = tmp_path / "sword.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    out_dir = tmp_path / "out_sword"

    mgr = HubManager(cfg, backend, auto_reconcile=False)
    try:
        j = mgr.submit_comfy3d({"prefix": "sword", "out_dir": str(out_dir), "image": str(img), "tier": "draft"})
        done = mgr.wait_job(j["job_id"], timeout_s=10.0)
        assert done["state"] == "succeeded", done
        assert Path(done["result"]["primary_glb"]).is_file()
        assert Path(done["result"]["qa_sheet"]).is_file()
        assert Path(done["result"]["manifest"]).is_file()
        # No bootstrap should have run because multiline doctor parsed cleanly!
        assert not any("bootstrap" in e for e in backend.exec_order)
    finally:
        mgr.shutdown()


def test_comfy3d_adapter_contract_split2x2_bom_precedence_bootstrap_packs(patched_env, tmp_path):
    cfg, _backend, fs = patched_env
    comfy_root = Path(cfg.comfy3d_root)
    url = "https://fake-l4.colab.test"

    # 1) split_2x2=True without explicit geom/pipeline auto-enables multiview & infers multiview pack
    packs_mv = comfy3d_adapter.infer_required_packs(comfy_root, {"prefix": "hero", "image": "grid.png", "split_2x2": True})
    assert "multiview" in packs_mv

    # 2) bootstrap_packs="all" expands all 5 packs even for external workflow_json
    packs_all = comfy3d_adapter.infer_required_packs(comfy_root, {"prefix": "ext", "workflow_json": "wf.json", "bootstrap_packs": "all"})
    assert set(packs_all) == set(comfy3d_adapter.ALL_MODEL_PACKS)

    # 3) UTF-8 BOM params_json + explicit arg precedence (explicit tex="ultratex" beats params_json tex="none")
    bom_json = tmp_path / "params_bom.json"
    bom_json.write_bytes(b"\xef\xbb\xbf" + json.dumps({"tex": "none", "faces": 30000}).encode("utf-8"))
    packs_prec = comfy3d_adapter.infer_required_packs(
        comfy_root,
        {"prefix": "hero", "image": "a.png", "params_json": str(bom_json), "tex": "ultratex", "remesh_res": 0, "faces": 0},
    )
    assert "ultratex" in packs_prec

    # 4) remesh_qef="false" string, normal, timeout, and split_2x2 -> real upstream argparse check
    from PIL import Image
    grid_img = tmp_path / "grid.png"
    Image.new("RGB", (64, 64), (255, 255, 255)).save(grid_img)
    norm_img = tmp_path / "normal.png"
    Image.new("RGB", (32, 32), (128, 128, 255)).save(norm_img)

    cmd, man, _ = comfy3d_adapter.prepare_and_upload_inputs(
        url,
        "tok",
        comfy_root,
        "c3d_test",
        {
            "prefix": "bust",
            "image": str(grid_img),
            "split_2x2": True,
            "normal": str(norm_img),
            "remesh_qef": "false",
            "faces": 0,
            "timeout": 2400,
        },
    )
    assert "--multiview" in cmd
    assert "--normal" in cmd
    assert cmd[cmd.index("--timeout") + 1] == "2400"
    assert cmd[cmd.index("--remesh-qef") + 1] == "false"
    assert cmd[cmd.index("--faces") + 1] == "0"
    assert "c3d_test_bust" in man

    # 5) Prefix path traversal rejected
    with pytest.raises(ValueError):
        comfy3d_adapter.sanitize_prefix("../escape")


def test_sfx_end_to_end_doctor_exit1_and_array_manifest_no_404(patched_env, tmp_path):
    cfg, backend, fs = patched_env
    # Manifest is a JSON ARRAY (no batch_name) — previously caused HTTP 404 after GPU run!
    man_local = tmp_path / "combat_hits.json"
    man_local.write_text(json.dumps([{"id": "hit", "prompt": "metallic sword clash", "seconds_total": 1.5, "variants": 1}]), encoding="utf-8")
    raw_dir = tmp_path / "sfx_raw"

    mgr = HubManager(cfg, backend, auto_reconcile=False)
    try:
        # Invalid hf_token_file fails fast before queuing
        with pytest.raises(FileNotFoundError):
            mgr.submit_sfx({"manifest_path": str(man_local), "raw_dir": str(raw_dir), "hf_token_file": str(tmp_path / "nope.txt")})

        j = mgr.submit_sfx({"manifest_path": str(man_local), "raw_dir": str(raw_dir), "hf_token": "hf_secret_test_token_12345"})
        # Secret must NOT be persisted in JobRecord.params
        assert "hf_token" not in mgr._jobs[j["job_id"]].params
        done = mgr.wait_job(j["job_id"], timeout_s=10.0)
        assert done["state"] == "succeeded", done
        assert done["result"]["downloaded_count"] == 1
        assert Path(done["result"]["raw_files"][0]).is_file()
        # Because doctor returned deps_ready=True (even with ok=False / exit 1), bootstrap must NOT have run!
        assert not any("bootstrap" in e for e in backend.exec_order)
    finally:
        mgr.shutdown()


def test_sfx_missing_venv_raises_when_out_dir_requested(patched_env, tmp_path):
    _cfg, _backend, fs = patched_env
    url = "https://fake-sfx.colab.test"
    fs.files[url] = {
        "content/colab-sfx/output/j1/m_raw_manifest.json": json.dumps({"clips": []}).encode("utf-8"),
    }
    with pytest.raises(FileNotFoundError):
        sfx_adapter.download_and_optional_process(
            url, "tok", tmp_path / "nonexistent_sfx_root", "content/colab-sfx/output/j1/m_raw_manifest.json", tmp_path / "raw", out_dir=tmp_path / "out"
        )


# ======================================================================
# 4. Chunked uploads (>25 MB) & overwrite reassembly
# ======================================================================

def test_standalone_chunked_upload_reassembles_and_remote_overwrite(patched_env, tmp_path, monkeypatch):
    cfg, backend, _fs = patched_env
    # Lower chunk threshold temporarily to test chunking without allocating 30 MB
    monkeypatch.setattr(transport, "CHUNK_THRESHOLD_BYTES", 100)
    monkeypatch.setattr(transport, "CHUNK_SIZE_BYTES", 40)
    # Also ensure upload_file default args pick up small threshold by monkeypatching upload_file wrapper
    orig_upload = transport.upload_file
    monkeypatch.setattr(
        transport,
        "upload_file",
        lambda u, t, lp, rp, **kw: orig_upload(u, t, lp, rp, chunk_threshold=100, chunk_size=40),
    )

    big = tmp_path / "big.bin"
    big.write_bytes(b"A" * 150)
    mgr = HubManager(cfg, backend, auto_reconcile=False)
    try:
        res = mgr.upload_file(str(big), "content/big.bin", pool="general")
        assert res["chunked"] is True
        assert res["reassembled"] is True
    finally:
        mgr.shutdown()

    # Verify remote_runner.py reassemble_if_chunks overwrites an existing stale file cleanly
    ns: dict[str, Any] = {"__file__": str(tmp_path / "run_wrapper.py")}
    exec(compile(remote_runner.REMOTE_WRAPPER_PY, "run_wrapper.py", "exec"), ns)
    target = tmp_path / "model.glb"
    target.write_bytes(b"STALE_OLD_CONTENT")
    p0 = tmp_path / "model.glb.part000"
    p1 = tmp_path / "model.glb.part001"
    p0.write_bytes(b"NEW_DATA_")
    p1.write_bytes(b"FRESH_V2")
    import hashlib
    expected_bytes = b"NEW_DATA_FRESH_V2"
    manifest = tmp_path / "model.glb.chunks.json"
    # Use absolute paths without leading slash quirk by running on local paths
    manifest.write_text(
        json.dumps(
            {
                "target_remote": str(target),
                "total_bytes": len(expected_bytes),
                "sha256": hashlib.sha256(expected_bytes).hexdigest(),
                "parts": [str(p0), str(p1)],
            }
        ),
        encoding="utf-8",
    )
    # Actually execute reassemble_if_chunks and verify stale file is atomically overwritten and chunks cleaned up!
    ns["reassemble_if_chunks"](str(target))
    assert target.read_bytes() == expected_bytes
    assert not p0.exists() and not p1.exists() and not manifest.exists()


# ======================================================================
# 5. HTTP Daemon Security (Bearer Auth, CSRF Origin, Host, Content-Type, Redaction)
# ======================================================================

def test_http_daemon_security_guards_and_authenticated_roundtrip(patched_env):
    cfg, backend, _fs = patched_env
    mgr = HubManager(cfg, backend, auto_reconcile=False)
    server = HubHTTPServer(("127.0.0.1", 0), mgr, auth_token="test-secret-bearer-token")
    t = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
    t.start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        # 1) /health works without auth
        with opener.open(f"{base}/health", timeout=5) as r:
            assert json.loads(r.read())["ok"] is True

        # 2) Unauthenticated /status -> 401
        with pytest.raises(urllib.error.HTTPError) as e_unauth:
            opener.open(f"{base}/status", timeout=5)
        assert e_unauth.value.code == 401

        # 3) Browser CSRF Origin header -> 403 even with token
        req_origin = urllib.request.Request(
            f"{base}/status",
            headers={"Authorization": "Bearer test-secret-bearer-token", "Origin": "https://evil.example"},
        )
        with pytest.raises(urllib.error.HTTPError) as e_orig:
            opener.open(req_origin, timeout=5)
        assert e_orig.value.code == 403

        # 4) DNS rebinding Host header -> 403
        req_host = urllib.request.Request(
            f"{base}/status",
            headers={"Authorization": "Bearer test-secret-bearer-token", "Host": "evil.rebind.example:18790"},
        )
        with pytest.raises(urllib.error.HTTPError) as e_host:
            opener.open(req_host, timeout=5)
        assert e_host.value.code == 403

        # 5) CORS-safelisted text/plain POST -> 415
        req_ct = urllib.request.Request(
            f"{base}/exec",
            data=b'{"code":"print(1)"}',
            method="POST",
            headers={"Authorization": "Bearer test-secret-bearer-token", "Content-Type": "text/plain"},
        )
        with pytest.raises(urllib.error.HTTPError) as e_ct:
            opener.open(req_ct, timeout=5)
        assert e_ct.value.code == 415

        # 6) Missing required field -> 400 (NOT 404) & non-dict JSON -> 400
        req_bad = urllib.request.Request(
            f"{base}/exec",
            data=b"{}",
            method="POST",
            headers={"Authorization": "Bearer test-secret-bearer-token", "Content-Type": "application/json"},
        )
        with pytest.raises(urllib.error.HTTPError) as e_400:
            opener.open(req_bad, timeout=5)
        assert e_400.value.code == 400

        # 7) Authenticated HubClient round-trip succeeds cleanly
        cfg.port = server.server_port
        hc = HubClient(cfg, auto_start=False, auth_token="test-secret-bearer-token")
        ex = hc.exec_sync("print(1+1)")
        assert ex["ok"] is True and "EXEC_OK:print(1+1)" in ex["stdout"]
        sub = hc.submit_script({"code": "print('async')"})
        waited = hc.wait_job(sub["job_id"], timeout_s=5.0)
        assert waited["completed"] is True and waited["state"] == "succeeded"
        assert hc.release_pool("general")["released"] is True
    finally:
        server.shutdown()
        mgr.shutdown()
        server.server_close()


def test_config_validation_redaction_and_cli_helpers():
    # Config validation: non-loopback host, unknown accelerator, TPU variant
    with pytest.raises(ValueError):
        HubConfig(host="0.0.0.0")
    with pytest.raises(ValueError):
        normalize_accelerator("A1000")
    assert variant_for_accelerator("V5E1") == "TPU"
    assert variant_for_accelerator("L4") == "GPU"

    # Log redaction strips proxy tokens, bearer tokens, HF tokens
    fmt = RedactingFormatter("%(message)s")
    rec = logging.LogRecord(
        "test", logging.ERROR, "", 1,
        "WS failed wss://x.colab.dev/api/kernels?token=SECRET123 Authorization: Bearer MYBEARER hf_AbCdEfGhIjKlMnOp",
        (), None,
    )
    rendered = fmt.format(rec)
    assert "SECRET123" not in rendered
    assert "MYBEARER" not in rendered
    assert "hf_AbCdEfGhIjKlMnOp" not in rendered

    # CLI validation & exit codes
    with pytest.raises(ValueError):
        cli._parse_pair_list(["missing_separator"], "--upload", "local", "remote")
    assert cli._exit_code_for_result({"ok": True, "state": "failed"}, waited_job=True) == 1
    assert cli._exit_code_for_result({"ok": False}, waited_job=False) == 1
    assert cli._exit_code_for_result({"ok": True, "state": "succeeded"}, waited_job=True) == 0

    # Transport 404 distinction: JSON 404 -> normal missing file; non-JSON 404 with dead proxy -> ProxyAuthExpiredError
    err_json = urllib.error.HTTPError("https://x", 404, "Not Found", {"Content-Type": "application/json"}, io.BytesIO(b'{"message":"No such file"}'))
    assert transport._is_jupyter_missing_file_404(err_json) is True
    err_html = urllib.error.HTTPError("https://x", 404, "Not Found", {"Content-Type": "text/html"}, io.BytesIO(b"<html>Error 404</html>"))
    assert transport._is_jupyter_missing_file_404(err_html) is False


def test_mcp_stdio_handshake_and_tools_list():
    """Spawn real colab-hub-mcp stdio server and verify clean MCP initialize + tools/list."""
    proc = subprocess.Popen(
        [sys.executable, "-m", "colab_hub.mcp_server"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        msgs = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "pytest", "version": "0.1"}}},
            {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        ]
        assert proc.stdin and proc.stdout
        for m in msgs:
            proc.stdin.write(json.dumps(m) + "\n")
        proc.stdin.flush()

        resp1 = json.loads(proc.stdout.readline())
        resp2 = json.loads(proc.stdout.readline())

        assert resp1["id"] == 1 and "result" in resp1
        assert resp2["id"] == 2
        tools = {t["name"]: t for t in resp2["result"]["tools"]}
        expected = {
            "colab_status",
            "colab_reconcile",
            "colab_exec",
            "colab_submit_script",
            "colab_submit_comfy3d",
            "colab_submit_rig",
            "colab_submit_sfx",
            "colab_job_status",
            "colab_job_wait",
            "colab_job_cancel",
            "colab_upload",
            "colab_download",
            "colab_release_pool",
            "colab_set_pool_ttl",
        }
        assert expected.issubset(tools.keys()), f"Missing MCP tools: {expected - set(tools.keys())}"
        c3d_props = tools["colab_submit_comfy3d"]["inputSchema"]["properties"]
        assert "normal" in c3d_props and "timeout" in c3d_props
        sfx_props = tools["colab_submit_sfx"]["inputSchema"]["properties"]
        assert "accelerator" in sfx_props
        rig_props = tools["colab_submit_rig"]["inputSchema"]["properties"]
        assert {"input_path", "out_dir", "prefix", "mode", "skeleton_cls", "preserve_textures", "voxel_postprocess", "max_influences", "seeds", "export_fbx"}.issubset(rig_props.keys())
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


# ======================================================================
# 6. Global single-GPU slot coordination (`max_concurrent_gpus = 1`)
# ======================================================================

def test_single_gpu_cohosts_sfx_on_warm_l4_without_teardown_and_cpu_runs_parallel(patched_env, tmp_path):
    cfg, backend, _fs = patched_env
    cfg.max_concurrent_gpus = 1
    backend.job_delay_s = 0.12

    img = tmp_path / "c.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    man = tmp_path / "hits.json"
    man.write_text(json.dumps([{"id": "hit", "prompt": "clash", "seconds_total": 1.0, "variants": 1}]), encoding="utf-8")

    mgr = HubManager(cfg, backend, auto_reconcile=False)
    try:
        # 1) Start comfy3d L4 job, then immediately submit sfx (default T4) + general CPU exec
        j_3d = mgr.submit_comfy3d({"prefix": "hero", "out_dir": str(tmp_path / "out3d"), "image": str(img), "tier": "draft"})
        for _ in range(50):
            if mgr._jobs[j_3d["job_id"]].state in ("preparing", "running"):
                break
            time.sleep(0.01)

        j_sfx = mgr.submit_sfx({"manifest_path": str(man), "raw_dir": str(tmp_path / "raw_sfx")})
        # CPU general exec runs concurrently without waiting for the busy L4 GPU!
        cpu_res = mgr.exec_sync("print('cpu_ok')", accelerator="NONE")
        assert cpu_res["ok"] is True

        r_3d = mgr.wait_job(j_3d["job_id"], timeout_s=10.0)
        r_sfx = mgr.wait_job(j_sfx["job_id"], timeout_s=10.0)
        assert r_3d["state"] == "succeeded", r_3d
        assert r_sfx["state"] == "succeeded", r_sfx

        # SFX co-hosted directly on the SAME warm L4 machine: ZERO L4 teardown, ONLY 1 GPU ever assigned!
        assert r_sfx["runtime_endpoint"] == r_3d["runtime_endpoint"]
        assert backend.peak_concurrent_gpus == 1
        assert len(backend.unassign_calls) == 0
        assert mgr._pools["comfy3d"].runtime is not None
        # Verify ComfyUI VRAM flush (/free) and isolated SFX venv creation ran before SFX!
        ws_codes = [c["code"] for c in backend.ws_calls]
        assert any("/free" in c and "unload_models" in c for c in ws_codes)
        assert any("/content/colab-sfx/.venv" in c for c in ws_codes)
    finally:
        mgr.shutdown()


def test_cold_sfx_defaults_to_l4_and_comfy3d_reuses_same_l4_bidirectionally(patched_env, tmp_path):
    cfg, backend, _fs = patched_env
    cfg.max_concurrent_gpus = 1
    backend.job_delay_s = 0.05

    img = tmp_path / "c.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    man = tmp_path / "hits.json"
    man.write_text(json.dumps([{"id": "hit", "prompt": "clash", "seconds_total": 1.0, "variants": 1}]), encoding="utf-8")

    mgr = HubManager(cfg, backend, auto_reconcile=False)
    try:
        # Cold start SFX -> defaults to L4
        j_sfx = mgr.submit_sfx({"manifest_path": str(man), "raw_dir": str(tmp_path / "raw_sfx")})
        r_sfx = mgr.wait_job(j_sfx["job_id"], timeout_s=10.0)
        assert r_sfx["state"] == "succeeded"
        assert mgr._pools["sfx"].runtime.accelerator == "L4"

        # 3D arrives -> directly reuses the SAME warm L4 (ZERO teardown!)
        j_3d = mgr.submit_comfy3d({"prefix": "hero", "out_dir": str(tmp_path / "out3d"), "image": str(img), "tier": "draft"})
        r_3d = mgr.wait_job(j_3d["job_id"], timeout_s=10.0)
        assert r_3d["state"] == "succeeded"
        assert r_3d["runtime_endpoint"] == r_sfx["runtime_endpoint"]
        assert backend.peak_concurrent_gpus == 1
        assert len(backend.unassign_calls) == 0
    finally:
        mgr.shutdown()


def test_explicit_sfx_t4_upgrades_cleanly_to_l4_when_comfy3d_arrives(patched_env, tmp_path):
    cfg, backend, _fs = patched_env
    cfg.max_concurrent_gpus = 1
    backend.job_delay_s = 0.05

    img = tmp_path / "c.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    man = tmp_path / "hits.json"
    man.write_text(json.dumps([{"id": "hit", "prompt": "clash", "seconds_total": 1.0, "variants": 1}]), encoding="utf-8")

    mgr = HubManager(cfg, backend, auto_reconcile=False)
    try:
        # Explicit T4 override
        j_sfx = mgr.submit_sfx({"manifest_path": str(man), "raw_dir": str(tmp_path / "raw_sfx"), "accelerator": "T4"})
        r_sfx = mgr.wait_job(j_sfx["job_id"], timeout_s=10.0)
        assert r_sfx["state"] == "succeeded"
        assert mgr._pools["sfx_t4"].runtime.accelerator == "T4"

        # Now 3D arrives (needs L4 > T4) -> automatically releases idle T4 and upgrades to L4 (peak GPUs == 1)
        j_3d = mgr.submit_comfy3d({"prefix": "hero", "out_dir": str(tmp_path / "out3d"), "image": str(img), "tier": "draft"})
        r_3d = mgr.wait_job(j_3d["job_id"], timeout_s=10.0)
        assert r_3d["state"] == "succeeded"
        assert backend.peak_concurrent_gpus == 1
        assert mgr._pools["sfx_t4"].runtime is None
        assert mgr._pools["comfy3d"].runtime.accelerator == "L4"
    finally:
        mgr.shutdown()


def test_sfx_cpu_mode_preserves_warm_comfy3d_l4(patched_env, tmp_path):
    cfg, backend, _fs = patched_env
    cfg.max_concurrent_gpus = 1
    img = tmp_path / "c.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    man = tmp_path / "ui.json"
    man.write_text(json.dumps([{"id": "click", "prompt": "ui click", "seconds_total": 0.5, "variants": 1}]), encoding="utf-8")

    mgr = HubManager(cfg, backend, auto_reconcile=False)
    try:
        # Warm up comfy3d L4
        j_3d = mgr.submit_comfy3d({"prefix": "prop", "out_dir": str(tmp_path / "out3d"), "image": str(img), "tier": "draft"})
        assert mgr.wait_job(j_3d["job_id"], timeout_s=10.0)["state"] == "succeeded"
        l4_ep = mgr._pools["comfy3d"].runtime.endpoint

        # Run SFX in CPU mode -> must NOT evict warm L4!
        j_sfx = mgr.submit_sfx({"manifest_path": str(man), "raw_dir": str(tmp_path / "raw_ui"), "accelerator": "NONE"})
        r_sfx = mgr.wait_job(j_sfx["job_id"], timeout_s=10.0)
        assert r_sfx["state"] == "succeeded", r_sfx
        assert r_sfx["pool"] == "sfx_cpu"
        assert mgr._pools["comfy3d"].runtime is not None
        assert mgr._pools["comfy3d"].runtime.endpoint == l4_ep
    finally:
        mgr.shutdown()


def test_too_many_assignments_gives_actionable_external_hint(patched_env):
    cfg, backend, _fs = patched_env
    backend.seed_runtime("gpu-l4-external-tab", "L4", "GPU")

    class TooManyAssignmentsError(Exception):
        pass

    def _fail_412(*a, **kw):
        raise TooManyAssignmentsError("412 Precondition Failed")

    backend.assign_runtime = _fail_412  # type: ignore[method-assign]
    mgr = HubManager(cfg, backend, auto_reconcile=True)
    try:
        with pytest.raises(RuntimeError, match="TooManyAssignmentsError.*gpu-l4-external-tab"):
            mgr.exec_sync("print('gpu')", accelerator="T4")
    finally:
        mgr.shutdown()


def test_adopt_blank_external_gpu_when_enabled(patched_env):
    cfg, backend, _fs = patched_env
    cfg.adopt_blank_external_gpus = True
    backend.seed_runtime("gpu-l4-user-preopened", "L4", "GPU")
    mgr = HubManager(cfg, backend, auto_reconcile=True)
    try:
        st = mgr.get_status(include_ccu=False)
        assert st["external_runtimes"] == []
        assert st["pools"]["comfy3d"]["adopted"] is True
        assert st["pools"]["comfy3d"]["runtime"]["endpoint"] == "gpu-l4-user-preopened"
    finally:
        mgr.shutdown()


def test_transport_retries_transient_timeout_incomplete_read_and_503(monkeypatch):
    import http.client
    import urllib.error

    from colab_hub import transport

    sleeps: list[float] = []
    monkeypatch.setattr(transport.time, "sleep", lambda d: sleeps.append(d))

    class _FakeResp:
        def __init__(self, body: bytes, status: int = 200, fail_read: Exception | None = None):
            self._body = body
            self.status = status
            self._fail_read = fail_read

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self) -> bytes:
            if self._fail_read is not None:
                raise self._fail_read
            return self._body

    # 1. ensure_dir retries TimeoutError then succeeds
    calls = {"n": 0}

    def _fake_mkdir(req, timeout=30):
        calls["n"] += 1
        if calls["n"] < 3:
            raise TimeoutError("The read operation timed out")
        return _FakeResp(b"{}")

    monkeypatch.setattr(transport.urllib.request, "urlopen", _fake_mkdir)
    transport.ensure_dir("https://example.colab", "tok", "content/job1")
    assert calls["n"] == 4  # 2 fails + 1 ok on 'content', + 1 ok on 'content/job1'
    assert sleeps == [1.0, 2.0]

    # 2. get_bytes retries IncompleteRead then succeeds
    sleeps.clear()
    calls["n"] = 0

    def _fake_get(req, timeout=120):
        calls["n"] += 1
        if calls["n"] == 1:
            return _FakeResp(b"", fail_read=http.client.IncompleteRead(b"abc", 10))
        return _FakeResp(b"ok-bytes")

    monkeypatch.setattr(transport.urllib.request, "urlopen", _fake_get)
    assert transport.get_bytes("https://example.colab", "tok", "a.glb") == b"ok-bytes"
    assert calls["n"] == 2
    assert sleeps == [1.0]

    # 3. put_bytes retries HTTP 503 then succeeds (no parent dir)
    sleeps.clear()
    calls["n"] = 0

    def _fake_put(req, timeout=180):
        calls["n"] += 1
        if calls["n"] == 1:
            raise urllib.error.HTTPError(req.full_url, 503, "Service Unavailable", hdrs=None, fp=None)
        return _FakeResp(b'{"name":"x.json"}')

    monkeypatch.setattr(transport.urllib.request, "urlopen", _fake_put)
    assert transport.put_bytes("https://example.colab", "tok", b"{}", "x.json") == {"name": "x.json"}
    assert calls["n"] == 2
    assert sleeps == [1.0]

    # 4. ProxyAuthExpiredError (401/403/404) is NEVER retried
    sleeps.clear()
    calls["n"] = 0

    def _fake_401(req, timeout=30):
        calls["n"] += 1
        raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", hdrs=None, fp=None)

    monkeypatch.setattr(transport.urllib.request, "urlopen", _fake_401)
    with pytest.raises(transport.ProxyAuthExpiredError):
        transport.ensure_dir("https://example.colab", "tok", "content")
    assert calls["n"] == 1
    assert sleeps == []


def test_transport_download_file_range_chunking_retry_fallback_and_cleanup(monkeypatch, tmp_path):
    import http.client
    import urllib.error

    from colab_hub import transport

    sleeps: list[float] = []
    monkeypatch.setattr(transport.time, "sleep", lambda d: sleeps.append(d))

    class _ChunkResp:
        def __init__(self, body: bytes, status: int = 200, headers: dict[str, str] | None = None, fail_read: Exception | None = None):
            self._body = body
            self.status = status
            self.headers = headers or {}
            self._fail_read = fail_read

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self) -> bytes:
            if self._fail_read is not None:
                raise self._fail_read
            return self._body

    # 1. Multi-chunk HTTP 206 Range download with mid-transfer IncompleteRead retry on chunk #2 only
    payload = bytes((i * 37) % 256 for i in range(3500))
    seen_ranges: list[str | None] = []
    failed_once = {"done": False}

    def _fake_range_open(req, timeout=180):
        rng = req.get_header("Range")
        seen_ranges.append(rng)
        assert rng and rng.startswith("bytes=")
        s_str, e_str = rng[6:].split("-", 1)
        start, req_end = int(s_str), int(e_str)
        end = min(req_end, len(payload) - 1)
        if start == 1024 and not failed_once["done"]:
            failed_once["done"] = True
            return _ChunkResp(
                b"",
                status=206,
                headers={"Content-Range": f"bytes {start}-{end}/{len(payload)}"},
                fail_read=http.client.IncompleteRead(b"partial", 500),
            )
        chunk = payload[start : end + 1]
        return _ChunkResp(
            chunk,
            status=206,
            headers={"Content-Range": f"bytes {start}-{end}/{len(payload)}"},
        )

    monkeypatch.setattr(transport.urllib.request, "urlopen", _fake_range_open)
    dst1 = tmp_path / "model.glb"
    nbytes = transport.download_file("https://example.colab", "tok", "content/model.glb", dst1, chunk_size=1024)
    assert nbytes == len(payload)
    assert dst1.read_bytes() == payload
    assert not dst1.with_name("model.glb.downloading").exists()
    assert seen_ranges == [
        "bytes=0-1023",
        "bytes=1024-2047",
        "bytes=1024-2047",  # only chunk 2 retried!
        "bytes=2048-3071",
        "bytes=3072-3499",
    ]
    assert sleeps == [1.0]

    # 2. HTTP 200 OK fallback (server ignores Range)
    sleeps.clear()

    def _fake_200_open(req, timeout=180):
        return _ChunkResp(b"small-file-200", status=200, headers={"Content-Length": "14"})

    monkeypatch.setattr(transport.urllib.request, "urlopen", _fake_200_open)
    dst2 = tmp_path / "small.bin"
    assert transport.download_file("https://example.colab", "tok", "content/small.bin", dst2, chunk_size=1024) == 14
    assert dst2.read_bytes() == b"small-file-200"
    assert not dst2.with_name("small.bin.downloading").exists()

    # 3. Empty file HTTP 416 Content-Range: bytes */0
    def _fake_416_empty(req, timeout=180):
        raise urllib.error.HTTPError(req.full_url, 416, "Range Not Satisfiable", {"Content-Range": "bytes */0"}, None)

    monkeypatch.setattr(transport.urllib.request, "urlopen", _fake_416_empty)
    dst_empty = tmp_path / "empty.txt"
    assert transport.download_file("https://example.colab", "tok", "content/empty.txt", dst_empty, chunk_size=1024) == 0
    assert dst_empty.read_bytes() == b""

    # 4. Mid-download mismatched Content-Range cleans up .downloading temp file
    def _fake_corrupt_second_chunk(req, timeout=180):
        rng = req.get_header("Range")
        if rng == "bytes=0-1023":
            return _ChunkResp(b"A" * 1024, status=206, headers={"Content-Range": "bytes 0-1023/2048"})
        return _ChunkResp(b"B" * 1024, status=206, headers={"Content-Range": "bytes 1024-2047/9999"})

    monkeypatch.setattr(transport.urllib.request, "urlopen", _fake_corrupt_second_chunk)
    dst_bad = tmp_path / "corrupt.glb"
    with pytest.raises(RuntimeError, match="Content-Range mismatch"):
        transport.download_file("https://example.colab", "tok", "content/corrupt.glb", dst_bad, chunk_size=1024)
    assert not dst_bad.exists()
    assert not dst_bad.with_name("corrupt.glb.downloading").exists()

    # 5. Auth expiry (401) raises ProxyAuthExpiredError without retrying and cleans up .downloading
    sleeps.clear()
    auth_calls = {"n": 0}

    def _fake_auth_fail(req, timeout=180):
        auth_calls["n"] += 1
        raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, None)

    monkeypatch.setattr(transport.urllib.request, "urlopen", _fake_auth_fail)
    dst_auth = tmp_path / "auth.glb"
    with pytest.raises(transport.ProxyAuthExpiredError):
        transport.download_file("https://example.colab", "tok", "content/auth.glb", dst_auth, chunk_size=1024)
    assert auth_calls["n"] == 1
    assert sleeps == []
    assert not dst_auth.with_name("auth.glb.downloading").exists()


def test_comfy3d_high_freq_params_passthrough_adapter_cli_and_mcp(patched_env, tmp_path, monkeypatch):
    import argparse
    from colab_hub import mcp_server

    cfg, _backend, _fs = patched_env
    comfy_root = Path(cfg.comfy3d_root)
    img = tmp_path / "hero.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\nfake")

    all_new_params = {
        "prefix": "full_passthrough",
        "image": str(img),
        "geom": "pixal3d",
        "tex": "ultratex",
        "decimate_mode": "midpoint",
        "bg_res": 2048,
        "pad_factor": 1.15,
        "grow_mask": -2,
        "crease_angle": 65.0,
        "uv_segmenter": "xatlas",
        "uv_padding": 6,
        "ultratex_mr_lora": 0.72,
        "ultratex_albedo_lora": 0.95,
        "ultratex_steps": "4,8",
        "ultratex_blend_exp": 2.5,
        "ao_strength": 0.45,
        "ao_max_dist": 0.2,
        "ao_samples": 64,
        "view_convention": "anatomical",
        "material_preset": "skin_matte",
        "alpha_hygiene": "auto",
        "alpha_threshold": 28,
        "alpha_min_component_ratio": 0.0,
        "qa_normal_panel": False,
        "remesh_qef": False,
    }

    # 1. Adapter emits every flag and upstream workflow_composer argparse parses them cleanly with zero unknown args!
    cmd, _man, _reasm = comfy3d_adapter.prepare_and_upload_inputs(
        "https://fake.colab.test", "tok", comfy_root, "c3d_all", all_new_params
    )
    run_args = cmd[cmd.index("run") + 1 :]
    wc = comfy3d_adapter._load_workflow_composer(comfy_root)
    p = argparse.ArgumentParser()
    wc.add_composer_arguments(p, require_prefix=True)
    p.add_argument("--timeout", type=int, default=600)
    parsed = p.parse_args(run_args)
    spec = wc.spec_from_dict(wc.namespace_to_spec_dict(parsed))
    assert spec.geom == "pixal3d"
    assert spec.decimate_mode == "midpoint"
    assert spec.bg_res == 2048
    assert spec.pad_factor == 1.15
    assert spec.grow_mask == -2
    assert spec.crease_angle == 65.0
    assert spec.uv_segmenter == "xatlas"
    assert spec.uv_padding == 6
    assert spec.ultratex_mr_lora == 0.72
    assert spec.ultratex_albedo_lora == 0.95
    assert spec.ultratex_steps == (4, 8)
    assert spec.ultratex_blend_exp == 2.5
    assert spec.ao_strength == 0.45
    assert spec.ao_max_dist == 0.2
    assert spec.ao_samples == 64
    assert spec.view_convention == "anatomical"
    assert spec.material_preset == "skin_matte"
    assert spec.alpha_hygiene == "auto"
    assert spec.alpha_threshold == 28
    assert spec.alpha_min_component_ratio == 0.0
    assert spec.qa_normal_panel is False
    assert spec.remesh_qef is False

    # 2. MCP tool preserves explicit False booleans (qa_normal_panel=False, remesh_qef=False) and all new fields
    captured: dict[str, Any] = {}

    class _FakeHub:
        def submit_comfy3d(self, payload: dict[str, Any]) -> dict[str, Any]:
            captured.update(payload)
            return {"ok": True, "job_id": "c3d_mcp_check"}

    monkeypatch.setattr(mcp_server, "_hub", lambda: _FakeHub())
    out = json.loads(
        mcp_server.colab_submit_comfy3d(
            out_dir=str(tmp_path / "out"),
            ui_tunnel=True,
            seeds=[42, 101],
            **all_new_params,
        )
    )
    assert out["ok"] is True
    assert captured["qa_normal_panel"] is False
    assert captured["remesh_qef"] is False
    assert captured["ui_tunnel"] is True
    assert captured["seeds"] == [42, 101]
    assert captured["material_preset"] == "skin_matte"
    assert captured["view_convention"] == "anatomical"
    assert captured["decimate_mode"] == "midpoint"


def test_comfy3d_batch_seeds_and_variants_single_upload_and_partial_failure(patched_env, tmp_path):
    cfg, backend, fs = patched_env
    img = tmp_path / "concept.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\nfake-concept")
    out_dir = tmp_path / "batch_out"

    # Simulate candidate #1 failing while #0 and #2 succeed
    backend.simulate_batch_fail_index = 1

    variants = [
        {"label": "p3d_matte", "geom": "pixal3d", "material_preset": "skin_matte", "seed": 42},
        {"label": "t2_mid", "geom": "trellis2", "ultratex_mr_lora": 0.80, "seed": 101},
        {"label": "t2_hard", "geom": "trellis2", "material_preset": "hard_surface", "seed": 202},
    ]
    # Pack union across variants must include pixal3d + core + ultratex
    packs = comfy3d_adapter.infer_required_packs(
        Path(cfg.comfy3d_root),
        {"prefix": "sweep", "image": str(img), "tex": "ultratex", "variants": variants},
    )
    assert "pixal3d" in packs and "core" in packs and "ultratex" in packs

    mgr = HubManager(cfg, backend, auto_reconcile=False)
    try:
        j = mgr.submit_comfy3d({
            "prefix": "sweep",
            "out_dir": str(out_dir),
            "image": str(img),
            "tex": "ultratex",
            "variants": variants,
        })
        done = mgr.wait_job(j["job_id"], timeout_s=10.0)
        assert done["state"] == "succeeded", done
        res = done["result"]
        assert res["batch"] is True
        assert res["total"] == 3
        assert res["succeeded"] == 2
        assert res["failed"] == 1
        assert Path(res["compare_sheet"]).is_file()
        assert Path(res["batch_manifest"]).is_file()

        # Verify shared input image uploaded ONLY ONCE to content/ComfyUI/input/
        l4_url = mgr._pools["comfy3d"].runtime.url
        uploaded_inputs = [k for k in fs.files[l4_url] if k.startswith("content/ComfyUI/input/")]
        assert len(uploaded_inputs) == 1

        # Verify batch CLI invocation included --compare-out and --summary-out
        batch_cmds = [c for c in backend.launched_cmds if "batch" in c and "colab_job_runner.py" in " ".join(c)]
        assert len(batch_cmds) == 1
        assert "--compare-out" in batch_cmds[0]
        assert "--summary-out" in batch_cmds[0]

        # Verify the 2 succeeded candidates downloaded local GLBs and the 1 failed candidate recorded error cleanly
        ok_cands = [c for c in res["candidates"] if c["ok"]]
        fail_cands = [c for c in res["candidates"] if not c["ok"]]
        assert len(ok_cands) == 2 and len(fail_cands) == 1
        for c in ok_cands:
            assert Path(c["primary_glb"]).is_file()
            assert Path(c["qa_sheet"]).is_file()
    finally:
        mgr.shutdown()


def test_comfy3d_pin_verified_and_ui_tunnel_bootstrap_flags(patched_env, tmp_path):
    cfg, backend, _fs = patched_env
    img = tmp_path / "prop.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\nfake")

    # 1. Cold ComfyUI + default comfy3d_pin_verified=True -> passes --pin-verified (and --ui-tunnel when requested)
    assert cfg.comfy3d_pin_verified is True
    backend.comfy_doctor_stdout = json.dumps({"ok": False, "comfyui_alive": False, "packs": {}})
    mgr = HubManager(cfg, backend, auto_reconcile=False)
    try:
        j1 = mgr.submit_comfy3d({
            "prefix": "pinned",
            "out_dir": str(tmp_path / "out1"),
            "image": str(img),
            "tier": "draft",
            "ui_tunnel": True,
        })
        done1 = mgr.wait_job(j1["job_id"], timeout_s=10.0)
        assert done1["state"] == "succeeded", done1
        boot_cmds = [c for c in backend.launched_cmds if "bootstrap_comfy3d.py" in " ".join(c)]
        assert len(boot_cmds) == 1
        assert "--pin-verified" in boot_cmds[0]
        assert "--ui-tunnel" in boot_cmds[0]
        assert done1["result"].get("ui_tunnel_url") == "https://fake-ui.trycloudflare.com"

        # 2. comfy3d_pin_verified=False -> omits --pin-verified
        cfg.comfy3d_pin_verified = False
        backend.launched_cmds.clear()
        j2 = mgr.submit_comfy3d({
            "prefix": "unpinned",
            "out_dir": str(tmp_path / "out2"),
            "image": str(img),
            "tier": "draft",
        })
        done2 = mgr.wait_job(j2["job_id"], timeout_s=10.0)
        assert done2["state"] == "succeeded", done2
        boot_cmds2 = [c for c in backend.launched_cmds if "bootstrap_comfy3d.py" in " ".join(c)]
        assert len(boot_cmds2) == 1
        assert "--pin-verified" not in boot_cmds2[0]
        assert "--ui-tunnel" not in boot_cmds2[0]
    finally:
        mgr.shutdown()


# ======================================================================
# 7. Cloud Auto-Rigging (`colab-rig`): L4 Co-Hosting, Chunked Upload, Bootstrap, MCP
# ======================================================================

def test_single_gpu_cohosts_rig_on_warm_comfy3d_l4_with_vram_flush_and_isolated_venv(patched_env, tmp_path):
    cfg, backend, _fs = patched_env
    cfg.max_concurrent_gpus = 1
    backend.job_delay_s = 0.06

    img = tmp_path / "hero.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    mesh = tmp_path / "hero.glb"
    mesh.write_bytes(b"glTF-input-mesh")

    mgr = HubManager(cfg, backend, auto_reconcile=False)
    try:
        # 1) Warm up comfy3d L4
        j_3d = mgr.submit_comfy3d({"prefix": "hero", "out_dir": str(tmp_path / "out3d"), "image": str(img), "tier": "draft"})
        r_3d = mgr.wait_job(j_3d["job_id"], timeout_s=10.0)
        assert r_3d["state"] == "succeeded", r_3d

        # 2) Submit rig job -> co-hosts directly on the SAME warm L4 (ZERO teardown!)
        j_rig = mgr.submit_rig(
            {
                "input_path": str(mesh),
                "out_dir": str(tmp_path / "rig_out"),
                "prefix": "hero",
                "mode": "full",
                "skeleton_cls": "vroid",
            }
        )
        r_rig = mgr.wait_job(j_rig["job_id"], timeout_s=10.0)
        assert r_rig["state"] == "succeeded", r_rig
        assert r_rig["runtime_endpoint"] == r_3d["runtime_endpoint"]
        assert backend.peak_concurrent_gpus == 1
        assert len(backend.unassign_calls) == 0

        # Verify ComfyUI VRAM flush (/free) & isolated Python 3.11 venv snippet ran before rig
        ws_codes = [c["code"] for c in backend.ws_calls]
        assert any("/free" in c and "unload_models" in c for c in ws_codes)
        assert any("/content/colab-rig/.venv" in c and "3.11" in c for c in ws_codes)

        # Verify outputs downloaded cleanly
        assert Path(r_rig["result"]["rigged_glb"]).is_file()
        assert Path(r_rig["result"]["manifest"]).is_file()
        assert r_rig["result"]["joint_count"] == 52
        assert r_rig["result"]["attention_backend"] == "sdpa_shim"
        # Doctor reported ready=True -> bootstrap_rig must NOT have run
        assert not any("bootstrap_rig.py" in " ".join(c) for c in backend.launched_cmds)
    finally:
        mgr.shutdown()


def test_rig_cold_bootstrap_chunked_upload_multiseed_and_bidirectional_l4_cohost(patched_env, tmp_path, monkeypatch):
    cfg, backend, _fs = patched_env
    cfg.max_concurrent_gpus = 1
    backend.job_delay_s = 0.05
    # Cold rig runtime: doctor reports ready=False so bootstrap_rig.py must run detached
    backend.rig_doctor_stdout = json.dumps({"ok": False, "ready": False, "deps_ready": False, "weights_ready": False})

    # Trigger chunked upload path (>threshold) without allocating 30 MB
    orig_upload = transport.upload_file
    monkeypatch.setattr(
        transport,
        "upload_file",
        lambda u, t, lp, rp, **kw: orig_upload(u, t, lp, rp, chunk_threshold=100, chunk_size=40),
    )

    big_mesh = tmp_path / "character_hi.glb"
    big_mesh.write_bytes(b"G" * 180)
    img = tmp_path / "c.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\nfake")

    mgr = HubManager(cfg, backend, auto_reconcile=False)
    try:
        j_rig = mgr.submit_rig(
            {
                "input_path": str(big_mesh),
                "out_dir": str(tmp_path / "rig_out"),
                "prefix": "knight",
                "mode": "skin_only",
                "skeleton_cls": "auto",
                "preserve_textures": False,
                "voxel_postprocess": False,
                "max_influences": 4,
                "seeds": [42, 101],
                "export_fbx": True,
            }
        )
        r_rig = mgr.wait_job(j_rig["job_id"], timeout_s=10.0)
        assert r_rig["state"] == "succeeded", r_rig

        # Verify bootstrap ran inside isolated rig venv
        boot_cmds = [c for c in backend.launched_cmds if "bootstrap_rig.py" in " ".join(c)]
        assert len(boot_cmds) == 1
        assert boot_cmds[0][0] == rig_adapter.RIG_REMOTE_PYTHON

        # Verify run spec received chunked reassemble_paths and all flags
        run_specs = [s for s in backend.launched_specs if "rig_job_runner.py" in " ".join(s["cmd"])]
        assert len(run_specs) == 1
        assert len(run_specs[0]["reassemble_paths"]) == 1
        assert run_specs[0]["reassemble_paths"][0].endswith("/character_hi.glb")
        run_cmd = run_specs[0]["cmd"]
        assert "--mode" in run_cmd and run_cmd[run_cmd.index("--mode") + 1] == "skin_only"
        assert "--no-preserve-textures" in run_cmd
        assert "--no-voxel-postprocess" in run_cmd
        assert "--export-fbx" in run_cmd
        assert "--seeds" in run_cmd and run_cmd[run_cmd.index("--seeds") + 1] == "42,101"

        # Verify primary GLB, FBX, manifest, and both seed candidates downloaded
        res = r_rig["result"]
        assert Path(res["rigged_glb"]).is_file()
        assert Path(res["skeleton_fbx"]).is_file()
        assert Path(res["manifest"]).is_file()
        assert len(res["candidates"]) == 2
        for cand in res["candidates"]:
            assert Path(cand["rigged_glb"]).is_file()
            assert Path(cand["skeleton_fbx"]).is_file()

        # Bidirectional co-host: subsequent comfy3d job reuses the SAME warm rig L4 with zero teardown
        j_3d = mgr.submit_comfy3d({"prefix": "prop", "out_dir": str(tmp_path / "out3d"), "image": str(img), "tier": "draft"})
        r_3d = mgr.wait_job(j_3d["job_id"], timeout_s=10.0)
        assert r_3d["state"] == "succeeded", r_3d
        assert r_3d["runtime_endpoint"] == r_rig["runtime_endpoint"]
        assert backend.peak_concurrent_gpus == 1
        assert len(backend.unassign_calls) == 0
    finally:
        mgr.shutdown()


def test_rig_daemon_route_mcp_passthrough_and_runtime_adoption(patched_env, tmp_path, monkeypatch):
    from colab_hub import mcp_server

    cfg, backend, fs = patched_env
    mesh = tmp_path / "beast.glb"
    mesh.write_bytes(b"glTF-beast")

    # 1. Runtime adoption identifies a warm L4 with colab-rig installed
    l4 = backend.seed_runtime("gpu-l4-rig-warm", "L4", "GPU")
    fs.files.setdefault(l4.url, {})["content/colab-rig/colab/rig_job_runner.py"] = b"# rig runner"

    mgr = HubManager(cfg, backend, auto_reconcile=True)
    server = HubHTTPServer(("127.0.0.1", 0), mgr, auth_token="rig-test-token")
    t = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
    t.start()
    try:
        st = mgr.get_status(include_ccu=False)
        assert st["pools"]["rig"]["adopted"] is True
        assert st["pools"]["rig"]["runtime"]["endpoint"] == "gpu-l4-rig-warm"

        # 2. HTTP daemon POST /jobs/rig via HubClient round-trip
        cfg.port = server.server_port
        hc = HubClient(cfg, auto_start=False, auth_token="rig-test-token")
        sub = hc.submit_rig(
            {
                "input_path": str(mesh),
                "out_dir": str(tmp_path / "http_out"),
                "prefix": "beast",
                "mode": "full",
                "skeleton_cls": "articulation",
            }
        )
        assert sub["ok"] is True and sub["job_id"].startswith("rig_")
        waited = hc.wait_job(sub["job_id"], timeout_s=10.0)
        assert waited["completed"] is True and waited["state"] == "succeeded"
        assert Path(waited["result"]["rigged_glb"]).is_file()

        # 3. MCP tool preserves explicit False booleans & passes all fields to submit_rig
        captured: dict[str, Any] = {}

        class _FakeHub:
            def submit_rig(self, payload: dict[str, Any]) -> dict[str, Any]:
                captured.update(payload)
                return {"ok": True, "job_id": "rig_mcp_test"}

        monkeypatch.setattr(mcp_server, "_hub", lambda: _FakeHub())
        out = json.loads(
            mcp_server.colab_submit_rig(
                input_path=str(mesh),
                out_dir=str(tmp_path / "mcp_out"),
                prefix="beast",
                mode="skin_only",
                skeleton_cls="vroid",
                preserve_textures=False,
                voxel_postprocess=False,
                max_influences=4,
                seeds=[7, 9],
                export_fbx=True,
            )
        )
        assert out["ok"] is True
        assert captured["mode"] == "skin_only"
        assert captured["skeleton_cls"] == "vroid"
        assert captured["preserve_textures"] is False
        assert captured["voxel_postprocess"] is False
        assert captured["seeds"] == [7, 9]
        assert captured["export_fbx"] is True
    finally:
        server.shutdown()
        mgr.shutdown()
        server.server_close()
