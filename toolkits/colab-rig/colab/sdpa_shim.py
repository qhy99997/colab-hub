"""Zero-compile PyTorch SDPA compatibility shim for SkinTokens / TokenRig.

When `flash_attn` / `flash_attn_interface` prebuilt wheels are unavailable for the current
Python/PyTorch/CUDA ABI, this module:
1. Registers lightweight `flash_attn_interface` (FA3 `(out, None)` contract) and
   `flash_attn.flash_attn_interface` (FA2 tensor contract) shims backed by
   `torch.nn.functional.scaled_dot_product_attention`, handling `(B, L, H, D)` layout
   and GQA head-count expansion.
2. Safely intercepts `attn_implementation="flash_attention_2"` (and
   `_attn_implementation="flash_attention_2"`) in Hugging Face `transformers` model
   constructors so `TokenRig` falls back cleanly to `"sdpa"` without modifying tracked
   upstream repository files.
"""

from __future__ import annotations

import importlib
import importlib.machinery
import importlib.util
import sys
import types
from contextlib import contextmanager
from typing import Any, Iterator

_SHIM_ATTR = "__colab_rig_sdpa_shim__"
_ORIG_TRANSFORMERS_HOOKS: dict[str, Any] = {}


def _is_real_module_present(mod_name: str) -> bool:
    existing = sys.modules.get(mod_name)
    if existing is not None:
        return not bool(getattr(existing, _SHIM_ATTR, False))
    try:
        spec = importlib.util.find_spec(mod_name)
    except (ImportError, ValueError, ModuleNotFoundError):
        return False
    return spec is not None


def is_real_flash_attn_available() -> tuple[bool, str | None]:
    """Check whether a real (non-shim) flash-attn v3 or v2 package can be imported."""
    if _is_real_module_present("flash_attn_interface"):
        try:
            mod = importlib.import_module("flash_attn_interface")
            if not getattr(mod, _SHIM_ATTR, False) and hasattr(mod, "flash_attn_func"):
                return True, "flash_attention_3"
        except Exception:
            pass

    if _is_real_module_present("flash_attn.flash_attn_interface"):
        try:
            mod = importlib.import_module("flash_attn.flash_attn_interface")
            if not getattr(mod, _SHIM_ATTR, False) and hasattr(mod, "flash_attn_func"):
                return True, "flash_attention_2"
        except Exception:
            pass

    return False, None


def is_transformers_flash_attn_2_ready() -> bool:
    """Return True when Hugging Face transformers can construct a `flash_attention_2` model."""
    real_ok, _ = is_real_flash_attn_available()
    if not real_ok:
        return False
    try:
        from transformers.utils.import_utils import is_flash_attn_2_available  # type: ignore

        return bool(is_flash_attn_2_available())
    except Exception:
        return False


def sdpa_flash_attn_func(
    q: Any,
    k: Any,
    v: Any,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    alibi_slopes: Any = None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
    **kwargs: Any,
) -> tuple[Any, None]:
    """
    SDPA drop-in matching `flash_attn_interface.flash_attn_func` (FA3 signature).

    Expects `(B, L, H, D)` tensors, expands K/V heads for GQA when `Hq != Hk`,
    executes `torch.nn.functional.scaled_dot_product_attention`, and returns `(out, None)`
    with `out` shaped `(B, Lq, Hq, D)`.
    """
    del window_size, softcap, alibi_slopes, deterministic, return_attn_probs, kwargs
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore

    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            f"Expected 4D (B, L, H, D) tensors for q/k/v, got shapes {tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}"
        )

    # (B, L, H, D) -> (B, H, L, D)
    q_bhl = q.permute(0, 2, 1, 3)
    k_bhl = k.permute(0, 2, 1, 3)
    v_bhl = v.permute(0, 2, 1, 3)

    hq = int(q_bhl.shape[1])
    hk = int(k_bhl.shape[1])
    hv = int(v_bhl.shape[1])
    if hq != hk:
        if hk <= 0 or hq % hk != 0:
            raise ValueError(f"Query heads ({hq}) must be a positive multiple of key heads ({hk}) for GQA.")
        k_bhl = k_bhl.repeat_interleave(hq // hk, dim=1)
    if hq != hv:
        if hv <= 0 or hq % hv != 0:
            raise ValueError(f"Query heads ({hq}) must be a positive multiple of value heads ({hv}) for GQA.")
        v_bhl = v_bhl.repeat_interleave(hq // hv, dim=1)

    sdpa_kwargs: dict[str, Any] = {
        "dropout_p": float(dropout_p),
        "is_causal": bool(causal),
    }
    if softmax_scale is not None:
        sdpa_kwargs["scale"] = float(softmax_scale)

    out_bhl = F.scaled_dot_product_attention(q_bhl, k_bhl, v_bhl, **sdpa_kwargs)
    out = out_bhl.permute(0, 2, 1, 3)
    return out, None


def sdpa_flash_attn2_func(
    q: Any,
    k: Any,
    v: Any,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    alibi_slopes: Any = None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
    **kwargs: Any,
) -> Any:
    """
    SDPA drop-in matching `flash_attn.flash_attn_interface.flash_attn_func` (FA2 signature).

    Returns `out` directly when `return_attn_probs=False`, or `(out, None, None)` when True,
    so callers wrapping FA2 into `(res, None)` (e.g. `TokenRig`) never double-nest tuples.
    """
    out, _ = sdpa_flash_attn_func(
        q,
        k,
        v,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        softcap=softcap,
        alibi_slopes=alibi_slopes,
        deterministic=deterministic,
        return_attn_probs=return_attn_probs,
        **kwargs,
    )
    if return_attn_probs:
        return out, None, None
    return out


def install_sdpa_shim(*, force: bool = False) -> dict[str, Any]:
    """Register `flash_attn_interface` and `flash_attn.flash_attn_interface` SDPA shims in `sys.modules`."""
    if not force:
        real_ok, backend_name = is_real_flash_attn_available()
        if real_ok and backend_name:
            return {
                "backend": backend_name,
                "shimmed": False,
                "registered_modules": [],
            }

    registered: list[str] = []

    fa3_mod = types.ModuleType("flash_attn_interface")
    fa3_mod.__spec__ = importlib.machinery.ModuleSpec("flash_attn_interface", loader=None, is_package=False)
    setattr(fa3_mod, _SHIM_ATTR, True)
    fa3_mod.flash_attn_func = sdpa_flash_attn_func  # type: ignore[attr-defined]
    sys.modules["flash_attn_interface"] = fa3_mod
    registered.append("flash_attn_interface")

    fa2_pkg = types.ModuleType("flash_attn")
    fa2_pkg.__spec__ = importlib.machinery.ModuleSpec("flash_attn", loader=None, is_package=True)
    setattr(fa2_pkg, _SHIM_ATTR, True)
    fa2_pkg.__path__ = []  # type: ignore[attr-defined]
    fa2_pkg.flash_attn_func = sdpa_flash_attn2_func  # type: ignore[attr-defined]

    fa2_iface = types.ModuleType("flash_attn.flash_attn_interface")
    fa2_iface.__spec__ = importlib.machinery.ModuleSpec(
        "flash_attn.flash_attn_interface", loader=None, is_package=False
    )
    setattr(fa2_iface, _SHIM_ATTR, True)
    fa2_iface.flash_attn_func = sdpa_flash_attn2_func  # type: ignore[attr-defined]
    fa2_pkg.flash_attn_interface = fa2_iface  # type: ignore[attr-defined]

    sys.modules["flash_attn"] = fa2_pkg
    sys.modules["flash_attn.flash_attn_interface"] = fa2_iface
    registered.extend(["flash_attn", "flash_attn.flash_attn_interface"])

    return {
        "backend": "sdpa_shim",
        "shimmed": True,
        "registered_modules": registered,
    }


def uninstall_sdpa_shim() -> list[str]:
    """Remove only shim-registered modules from `sys.modules` (never removes real installs)."""
    removed: list[str] = []
    for mod_name in ("flash_attn.flash_attn_interface", "flash_attn", "flash_attn_interface"):
        mod = sys.modules.get(mod_name)
        if mod is not None and getattr(mod, _SHIM_ATTR, False):
            sys.modules.pop(mod_name, None)
            removed.append(mod_name)
    return removed


def _rewrite_attn_kwargs(kwargs: dict[str, Any], target_impl: str) -> dict[str, Any]:
    patched = dict(kwargs)
    for key in ("attn_implementation", "_attn_implementation"):
        val = patched.get(key)
        if isinstance(val, str) and val.lower().startswith("flash_attention"):
            patched[key] = target_impl
    cfg = patched.get("config")
    if cfg is not None:
        cur = getattr(cfg, "_attn_implementation", None)
        if isinstance(cur, str) and cur.lower().startswith("flash_attention"):
            setattr(cfg, "_attn_implementation", target_impl)
    return patched


def patch_transformers_attn_fallback(target_impl: str = "sdpa") -> dict[str, Any]:
    """
    Idempotently wrap `transformers.AutoModelForCausalLM.from_config` and
    `transformers.AutoModel.from_pretrained` so `flash_attention_2` falls back to `target_impl`.
    """
    try:
        import transformers  # type: ignore
    except ImportError:
        return {"patched": False, "reason": "transformers_not_installed", "target_impl": target_impl}

    patched_targets: list[str] = []

    causal_cls = getattr(transformers, "AutoModelForCausalLM", None)
    if causal_cls is not None and hasattr(causal_cls, "from_config"):
        orig_fc = _ORIG_TRANSFORMERS_HOOKS.get("AutoModelForCausalLM.from_config")
        if orig_fc is None:
            orig_fc = causal_cls.from_config
            _ORIG_TRANSFORMERS_HOOKS["AutoModelForCausalLM.from_config"] = orig_fc

        def _wrapped_from_config(config: Any, **kwargs: Any) -> Any:
            new_kw = _rewrite_attn_kwargs({"config": config, **kwargs}, target_impl)
            cfg_obj = new_kw.pop("config")
            return orig_fc(cfg_obj, **new_kw)

        causal_cls.from_config = _wrapped_from_config  # type: ignore[assignment]
        patched_targets.append("AutoModelForCausalLM.from_config")

    auto_cls = getattr(transformers, "AutoModel", None)
    if auto_cls is not None and hasattr(auto_cls, "from_pretrained"):
        orig_fp = _ORIG_TRANSFORMERS_HOOKS.get("AutoModel.from_pretrained")
        if orig_fp is None:
            orig_fp = auto_cls.from_pretrained
            _ORIG_TRANSFORMERS_HOOKS["AutoModel.from_pretrained"] = orig_fp

        def _wrapped_from_pretrained(*args: Any, **kwargs: Any) -> Any:
            new_kw = _rewrite_attn_kwargs(kwargs, target_impl)
            return orig_fp(*args, **new_kw)

        auto_cls.from_pretrained = _wrapped_from_pretrained  # type: ignore[assignment]
        patched_targets.append("AutoModel.from_pretrained")

    return {
        "patched": bool(patched_targets),
        "targets": patched_targets,
        "target_impl": target_impl,
    }


def unpatch_transformers_attn_fallback() -> None:
    """Restore original `transformers` constructors if previously patched."""
    if not _ORIG_TRANSFORMERS_HOOKS:
        return
    try:
        import transformers  # type: ignore
    except ImportError:
        _ORIG_TRANSFORMERS_HOOKS.clear()
        return

    if "AutoModelForCausalLM.from_config" in _ORIG_TRANSFORMERS_HOOKS:
        causal_cls = getattr(transformers, "AutoModelForCausalLM", None)
        if causal_cls is not None:
            causal_cls.from_config = _ORIG_TRANSFORMERS_HOOKS.pop("AutoModelForCausalLM.from_config")
    if "AutoModel.from_pretrained" in _ORIG_TRANSFORMERS_HOOKS:
        auto_cls = getattr(transformers, "AutoModel", None)
        if auto_cls is not None:
            auto_cls.from_pretrained = _ORIG_TRANSFORMERS_HOOKS.pop("AutoModel.from_pretrained")


@contextmanager
def transformers_sdpa_fallback(target_impl: str = "sdpa") -> Iterator[dict[str, Any]]:
    """Scoped context manager applying `patch_transformers_attn_fallback` and restoring on exit."""
    info = patch_transformers_attn_fallback(target_impl=target_impl)
    try:
        yield info
    finally:
        unpatch_transformers_attn_fallback()


def ensure_attention_backend(*, prefer_flash: bool = True) -> dict[str, Any]:
    """
    Configure the active attention backend before importing SkinTokens modules.

    Uses real `flash_attention_2` / `flash_attention_3` when both the kernel package and
    `transformers` support are available and `prefer_flash=True`; otherwise installs the
    SDPA shim and patches `transformers` constructors to fall back to `"sdpa"`.
    """
    if prefer_flash:
        real_ok, backend_name = is_real_flash_attn_available()
        if real_ok and backend_name and is_transformers_flash_attn_2_ready():
            return {
                "backend": backend_name,
                "shimmed": False,
                "transformers_attn_implementation": "flash_attention_2",
            }

    shim_info = install_sdpa_shim(force=True)
    tf_info = patch_transformers_attn_fallback(target_impl="sdpa")
    return {
        "backend": "sdpa_shim",
        "shimmed": True,
        "registered_modules": shim_info["registered_modules"],
        "transformers_attn_implementation": "sdpa",
        "transformers_patched": tf_info.get("patched", False),
    }
