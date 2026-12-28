"""Configuration and pool definitions for colab-hub."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

HUB_ROOT = Path(__file__).resolve().parent.parent
STATE_DIR = HUB_ROOT / "state"
CONFIG_PATH = HUB_ROOT / "config.json"

DEFAULT_COMFY3D_ROOT = HUB_ROOT / "toolkits" / "colab-comfy3d"
DEFAULT_SFX_ROOT = HUB_ROOT / "toolkits" / "colab-sfx"
DEFAULT_RIG_ROOT = HUB_ROOT / "toolkits" / "colab-rig"

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
TPU_ACCELERATORS = frozenset({"V5E1", "V6E1"})
VALID_ACCELERATORS = frozenset({"NONE", "CPU", "T4", "L4", "G4", "A100", "H100", "V5E1", "V6E1"})
GPU_TIER_RANK: dict[str, int] = {
    "NONE": 0,
    "T4": 1,
    "G4": 2,
    "L4": 2,
    "A100": 3,
    "H100": 4,
}


def gpu_can_host(host_accelerator: str, host_variant: str, req_accelerator: str, req_variant: str) -> bool:
    """Return True if a warm runtime of `(host_accelerator, host_variant)` can run a job requiring `(req_accelerator, req_variant)`."""
    if host_variant != req_variant or host_variant != "GPU":
        return False
    return GPU_TIER_RANK.get(host_accelerator.upper(), 0) >= GPU_TIER_RANK.get(req_accelerator.upper(), 0)


def normalize_accelerator(accelerator: str | None) -> str:
    acc = (accelerator or "NONE").strip().upper()
    if acc in ("", "CPU"):
        return "NONE"
    if acc not in VALID_ACCELERATORS:
        raise ValueError(
            f"Unsupported accelerator {accelerator!r}. Allowed: {sorted(VALID_ACCELERATORS - {'CPU'})}"
        )
    return acc


def variant_for_accelerator(accelerator: str) -> str:
    acc = normalize_accelerator(accelerator)
    if acc == "NONE":
        return "DEFAULT"
    if acc in TPU_ACCELERATORS:
        return "TPU"
    return "GPU"


@dataclass
class PoolSpec:
    name: str
    accelerator: str = "NONE"      # NONE | T4 | L4 | G4 | A100 | H100 | V5E1 | V6E1
    variant: str = "DEFAULT"       # DEFAULT | GPU | TPU
    high_mem: bool = False
    max_runtimes: int = 1
    idle_ttl_sec: int = 900        # 0 disables automatic idle teardown
    description: str = ""

    @property
    def is_accelerator(self) -> bool:
        return self.accelerator != "NONE"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PoolSpec":
        acc = normalize_accelerator(data.get("accelerator", "NONE"))
        raw_var = data.get("variant")
        var = str(raw_var).upper() if raw_var else variant_for_accelerator(acc)
        return cls(
            name=str(data["name"]),
            accelerator=acc,
            variant=var,
            high_mem=bool(data.get("high_mem", False)),
            max_runtimes=max(1, int(data.get("max_runtimes", 1))),
            idle_ttl_sec=max(0, int(data.get("idle_ttl_sec", 900))),
            description=str(data.get("description", "")),
        )


def default_pools() -> dict[str, PoolSpec]:
    return {
        "comfy3d": PoolSpec(
            name="comfy3d",
            accelerator="L4",
            variant="GPU",
            high_mem=False,
            max_runtimes=1,
            idle_ttl_sec=3600,  # 60 min
            description="Dedicated L4 GPU pool for ComfyUI 3D workflows (TRELLIS.2 / Direct3D-v3 / UltraTex / Pixal3D).",
        ),
        "sfx": PoolSpec(
            name="sfx",
            accelerator="L4",
            variant="GPU",
            high_mem=False,
            max_runtimes=1,
            idle_ttl_sec=3600,  # 60 min
            description="L4 GPU pool for colab-sfx (stable-audio-open-small / 1.0); bidirectionally co-hosts with comfy3d on a single L4.",
        ),
        "rig": PoolSpec(
            name="rig",
            accelerator="L4",
            variant="GPU",
            high_mem=False,
            max_runtimes=1,
            idle_ttl_sec=3600,  # 60 min
            description="L4 GPU pool for colab-rig (SkinTokens / TokenRig isolated Python 3.11 venv); co-hosts with comfy3d and sfx on a single L4.",
        ),
        "sfx_t4": PoolSpec(
            name="sfx_t4",
            accelerator="T4",
            variant="GPU",
            high_mem=False,
            max_runtimes=1,
            idle_ttl_sec=900,
            description="Optional T4 GPU pool for colab-sfx when explicitly requested via accelerator='T4'.",
        ),
        "sfx_cpu": PoolSpec(
            name="sfx_cpu",
            accelerator="NONE",
            variant="DEFAULT",
            high_mem=False,
            max_runtimes=1,
            idle_ttl_sec=900,
            description="CPU pool for colab-sfx when running alongside a warm GPU runtime without evicting it.",
        ),
        "general": PoolSpec(
            name="general",
            accelerator="NONE",
            variant="DEFAULT",
            high_mem=False,
            max_runtimes=1,
            idle_ttl_sec=900,  # 15 min
            description="General-purpose CPU pool for ad-hoc Python execution and long scripts.",
        ),
        "general_t4": PoolSpec(
            name="general_t4",
            accelerator="T4",
            variant="GPU",
            high_mem=False,
            max_runtimes=1,
            idle_ttl_sec=900,
            description="On-demand T4 GPU pool for general Python workloads.",
        ),
        "general_l4": PoolSpec(
            name="general_l4",
            accelerator="L4",
            variant="GPU",
            high_mem=False,
            max_runtimes=1,
            idle_ttl_sec=3600,  # 60 min
            description="On-demand L4 GPU pool for general Python workloads (isolated from comfy3d).",
        ),
        "general_a100": PoolSpec(
            name="general_a100",
            accelerator="A100",
            variant="GPU",
            high_mem=False,
            max_runtimes=1,
            idle_ttl_sec=900,
            description="On-demand A100 GPU pool for heavy general Python workloads.",
        ),
    }


@dataclass
class HubConfig:
    host: str = "127.0.0.1"
    port: int = 18790
    max_concurrent_gpus: int = 1   # Colab single-GPU concurrency budget across all GPU/TPU pools (0 = unlimited)
    adopt_blank_external_gpus: bool = False  # When True, adopt user-preopened blank GPU runtimes automatically
    comfy3d_pin_verified: bool = True  # Pin ComfyUI checkout to VERIFIED_COMFY_COMMIT on cold bootstrap
    token_refresh_margin_sec: int = 600
    reaper_interval_sec: float = 15.0
    job_poll_interval_sec: float = 2.0
    heartbeat_stale_sec: float = 120.0
    max_retained_jobs: int = 200
    proxy: str | None = None
    comfy3d_root: str = str(DEFAULT_COMFY3D_ROOT)
    sfx_root: str = str(DEFAULT_SFX_ROOT)
    rig_root: str = str(DEFAULT_RIG_ROOT)
    state_dir: str = str(STATE_DIR)
    config_path: str = str(CONFIG_PATH)
    pools: dict[str, PoolSpec] = field(default_factory=default_pools)

    def __post_init__(self) -> None:
        if self.host not in LOOPBACK_HOSTS:
            raise ValueError(
                f"colab-hub only binds to loopback addresses ({sorted(LOOPBACK_HOSTS)}), got host={self.host!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "host": self.host,
            "port": self.port,
            "max_concurrent_gpus": self.max_concurrent_gpus,
            "adopt_blank_external_gpus": self.adopt_blank_external_gpus,
            "comfy3d_pin_verified": self.comfy3d_pin_verified,
            "token_refresh_margin_sec": self.token_refresh_margin_sec,
            "reaper_interval_sec": self.reaper_interval_sec,
            "job_poll_interval_sec": self.job_poll_interval_sec,
            "heartbeat_stale_sec": self.heartbeat_stale_sec,
            "max_retained_jobs": self.max_retained_jobs,
            "proxy": self.proxy,
            "comfy3d_root": self.comfy3d_root,
            "sfx_root": self.sfx_root,
            "rig_root": self.rig_root,
            "pools": {k: v.to_dict() for k, v in self.pools.items()},
        }

    @classmethod
    def load(cls, config_path: Path | None = None, state_dir: Path | None = None) -> "HubConfig":
        path = config_path or Path(os.environ.get("COLAB_HUB_CONFIG", str(CONFIG_PATH)))
        cfg = cls(config_path=str(path))
        if state_dir is not None:
            cfg.state_dir = str(state_dir)
        elif os.environ.get("COLAB_HUB_STATE_DIR"):
            cfg.state_dir = os.environ["COLAB_HUB_STATE_DIR"]

        if path.is_file():
            raw = json.loads(path.read_text(encoding="utf-8-sig"))
            for k in (
                "host",
                "port",
                "max_concurrent_gpus",
                "adopt_blank_external_gpus",
                "comfy3d_pin_verified",
                "token_refresh_margin_sec",
                "reaper_interval_sec",
                "job_poll_interval_sec",
                "heartbeat_stale_sec",
                "max_retained_jobs",
                "proxy",
                "comfy3d_root",
                "sfx_root",
                "rig_root",
            ):
                if k in raw and raw[k] is not None:
                    setattr(cfg, k, raw[k])
            if cfg.host not in LOOPBACK_HOSTS:
                raise ValueError(
                    f"Refusing non-loopback host {cfg.host!r} in {path}. Only {sorted(LOOPBACK_HOSTS)} allowed."
                )
            if isinstance(raw.get("pools"), dict):
                merged = default_pools()
                for pname, pdata in raw["pools"].items():
                    if isinstance(pdata, dict):
                        entry = dict(pdata)
                        entry.setdefault("name", pname)
                        merged[pname] = PoolSpec.from_dict(entry)
                cfg.pools = merged
        else:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(cfg.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
            except OSError:
                pass

        if os.environ.get("COLAB_HUB_PORT"):
            cfg.port = int(os.environ["COLAB_HUB_PORT"])
        if os.environ.get("COLAB_HUB_PROXY"):
            cfg.proxy = os.environ["COLAB_HUB_PROXY"]
        if os.environ.get("COLAB_HUB_COMFY3D_ROOT"):
            cfg.comfy3d_root = os.environ["COLAB_HUB_COMFY3D_ROOT"]
        if os.environ.get("COLAB_HUB_SFX_ROOT"):
            cfg.sfx_root = os.environ["COLAB_HUB_SFX_ROOT"]
        if os.environ.get("COLAB_HUB_RIG_ROOT"):
            cfg.rig_root = os.environ["COLAB_HUB_RIG_ROOT"]

        for attr in ("comfy3d_root", "sfx_root", "rig_root"):
            p = Path(getattr(cfg, attr))
            if not p.is_absolute():
                setattr(cfg, attr, str((HUB_ROOT / p).resolve()))
        return cfg

    def spec_for_general_accelerator(self, accelerator: str | None = None) -> tuple[str, PoolSpec]:
        """Return `(pool_name, PoolSpec)` for a validated accelerator without mutating `self.pools`."""
        acc = normalize_accelerator(accelerator)
        if acc == "NONE":
            return "general", self.pools["general"]
        pname = f"general_{acc.lower()}"
        if pname in self.pools:
            return pname, self.pools[pname]
        var = variant_for_accelerator(acc)
        return pname, PoolSpec(
            name=pname,
            accelerator=acc,
            variant=var,
            high_mem=False,
            max_runtimes=1,
            idle_ttl_sec=900,
            description=f"On-demand {acc} ({var}) pool for general Python workloads.",
        )

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"
