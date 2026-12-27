"""Offline deterministic unit tests for toolkits/colab-rig (SDPA shim, bootstrap, and runner)."""

from __future__ import annotations

import importlib
import json
import math
import re
import struct
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

COLAB_DIR = Path(__file__).resolve().parent.parent / "colab"
if str(COLAB_DIR) not in sys.path:
    sys.path.insert(0, str(COLAB_DIR))

import bootstrap_rig  # noqa: E402
import rig_job_runner  # noqa: E402
import sdpa_shim  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers: lightweight NumPy fake torch & synthetic GLB/Asset builders
# ---------------------------------------------------------------------------

class _FakeTensor:
    """Minimal NumPy-backed tensor implementing permute/repeat_interleave for offline SDPA testing."""

    def __init__(self, arr: np.ndarray) -> None:
        self.arr = np.asarray(arr, dtype=np.float64)

    @property
    def shape(self) -> tuple[int, ...]:
        return self.arr.shape

    @property
    def ndim(self) -> int:
        return self.arr.ndim

    def permute(self, *dims: int) -> "_FakeTensor":
        return _FakeTensor(np.transpose(self.arr, dims))

    def repeat_interleave(self, repeats: int, dim: int) -> "_FakeTensor":
        return _FakeTensor(np.repeat(self.arr, repeats, axis=dim))


def _numpy_sdpa(
    q: _FakeTensor,
    k: _FakeTensor,
    v: _FakeTensor,
    *,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: float | None = None,
) -> _FakeTensor:
    del dropout_p
    d = q.shape[-1]
    sc = float(scale) if scale is not None else (1.0 / math.sqrt(d))
    scores = np.matmul(q.arr, np.swapaxes(k.arr, -1, -2)) * sc
    if is_causal:
        lq, lk = q.shape[-2], k.shape[-2]
        mask = np.triu(np.ones((lq, lk), dtype=bool), k=1)
        scores = np.where(mask, -1e9, scores)
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs = probs / np.sum(probs, axis=-1, keepdims=True)
    return _FakeTensor(np.matmul(probs, v.arr))


def _make_fake_torch_modules() -> dict[str, types.ModuleType]:
    torch_mod = types.ModuleType("torch")
    nn_mod = types.ModuleType("torch.nn")
    f_mod = types.ModuleType("torch.nn.functional")
    f_mod.scaled_dot_product_attention = _numpy_sdpa  # type: ignore[attr-defined]
    nn_mod.functional = f_mod  # type: ignore[attr-defined]
    torch_mod.nn = nn_mod  # type: ignore[attr-defined]
    return {"torch": torch_mod, "torch.nn": nn_mod, "torch.nn.functional": f_mod}


def _reference_attention_blhd(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    causal: bool = False,
    scale: float | None = None,
) -> np.ndarray:
    """Direct brute-force attention in (B, L, H, D) layout with GQA support."""
    b, lq, hq, d = q.shape
    _, lk, hk, _ = k.shape
    sc = scale if scale is not None else (1.0 / math.sqrt(d))
    out = np.zeros((b, lq, hq, d), dtype=np.float64)
    ratio = hq // hk
    for bi in range(b):
        for hi in range(hq):
            k_h = k[bi, :, hi // ratio, :]
            v_h = v[bi, :, hi // ratio, :]
            q_h = q[bi, :, hi, :]
            logits = (q_h @ k_h.T) * sc
            if causal:
                for i in range(lq):
                    for j in range(i + 1, lk):
                        logits[i, j] = -1e9
            logits -= np.max(logits, axis=-1, keepdims=True)
            w = np.exp(logits)
            w /= np.sum(w, axis=-1, keepdims=True)
            out[bi, :, hi, :] = w @ v_h
    return out


def _write_minimal_glb(path: Path, gltf_dict: dict[str, Any]) -> None:
    json_bytes = json.dumps(gltf_dict, separators=(",", ":")).encode("utf-8")
    pad_len = (4 - (len(json_bytes) % 4)) % 4
    json_bytes += b" " * pad_len
    total_len = 12 + 8 + len(json_bytes)
    header = struct.pack("<4sII", b"glTF", 2, total_len)
    chunk_hdr = struct.pack("<II", len(json_bytes), 0x4E4F534A)
    path.write_bytes(header + chunk_hdr + json_bytes)


@dataclass
class _FakeAsset:
    vertices: np.ndarray
    faces: np.ndarray
    parents: np.ndarray
    joint_names: list[str] | None
    lengths: np.ndarray | None
    matrix_world: np.ndarray | None
    matrix_local: np.ndarray | None
    matrix_basis: np.ndarray | None
    armature_name: str | None
    skin: np.ndarray | None

    @property
    def J(self) -> int:
        return int(len(self.parents)) if self.parents is not None else 0

    def copy(self) -> "_FakeAsset":
        return _FakeAsset(
            vertices=self.vertices.copy(),
            faces=self.faces.copy(),
            parents=self.parents.copy(),
            joint_names=list(self.joint_names) if self.joint_names is not None else None,
            lengths=self.lengths.copy() if self.lengths is not None else None,
            matrix_world=self.matrix_world.copy() if self.matrix_world is not None else None,
            matrix_local=self.matrix_local.copy() if self.matrix_local is not None else None,
            matrix_basis=self.matrix_basis.copy() if self.matrix_basis is not None else None,
            armature_name=self.armature_name,
            skin=self.skin.copy() if self.skin is not None else None,
        )


# ---------------------------------------------------------------------------
# 1. SDPA shim numerical equivalence, GQA, import fallback & transformers hook
# ---------------------------------------------------------------------------

def test_sdpa_shim_numerical_equivalence_mha_gqa_causal_and_scale(monkeypatch):
    rng = np.random.default_rng(42)
    fake_mods = _make_fake_torch_modules()
    for name, mod in fake_mods.items():
        monkeypatch.setitem(sys.modules, name, mod)

    # Standard MHA (B=2, L=6, H=4, D=8)
    q = rng.standard_normal((2, 6, 4, 8))
    k = rng.standard_normal((2, 6, 4, 8))
    v = rng.standard_normal((2, 6, 4, 8))
    out, lse = sdpa_shim.sdpa_flash_attn_func(_FakeTensor(q), _FakeTensor(k), _FakeTensor(v))
    assert lse is None
    assert out.shape == (2, 6, 4, 8)
    np.testing.assert_allclose(out.arr, _reference_attention_blhd(q, k, v), atol=1e-6)

    # GQA (Hq=8, Hk=Hv=2) + causal + custom softmax_scale
    qg = rng.standard_normal((1, 5, 8, 4))
    kg = rng.standard_normal((1, 5, 2, 4))
    vg = rng.standard_normal((1, 5, 2, 4))
    out_g, lse_g = sdpa_shim.sdpa_flash_attn_func(
        _FakeTensor(qg), _FakeTensor(kg), _FakeTensor(vg), causal=True, softmax_scale=0.35
    )
    assert lse_g is None
    np.testing.assert_allclose(
        out_g.arr, _reference_attention_blhd(qg, kg, vg, causal=True, scale=0.35), atol=1e-6
    )

    # FA2 wrapper returns tensor directly (no double-tuple nesting when wrapped by TokenRig)
    out_fa2 = sdpa_shim.sdpa_flash_attn2_func(_FakeTensor(qg), _FakeTensor(kg), _FakeTensor(vg), causal=True)
    assert isinstance(out_fa2, _FakeTensor)
    np.testing.assert_allclose(out_fa2.arr, _reference_attention_blhd(qg, kg, vg, causal=True), atol=1e-6)


def test_sdpa_shim_module_registration_and_transformers_fallback(monkeypatch):
    fake_mods = _make_fake_torch_modules()
    for name, mod in fake_mods.items():
        monkeypatch.setitem(sys.modules, name, mod)

    # Simulate transformers without flash_attn installed
    captured_fc: dict[str, Any] = {}
    captured_fp: dict[str, Any] = {}

    class _FakeCausalLM:
        @staticmethod
        def from_config(config, **kwargs):
            captured_fc["config"] = config
            captured_fc["kwargs"] = kwargs
            return "causal_model"

    class _FakeAutoModel:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            captured_fp["args"] = args
            captured_fp["kwargs"] = kwargs
            return "auto_model"

    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoModelForCausalLM = _FakeCausalLM  # type: ignore[attr-defined]
    fake_tf.AutoModel = _FakeAutoModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setattr(sdpa_shim, "is_real_flash_attn_available", lambda: (False, None))

    try:
        info = sdpa_shim.ensure_attention_backend(prefer_flash=True)
        assert info["backend"] == "sdpa_shim"
        assert info["shimmed"] is True
        assert info["transformers_attn_implementation"] == "sdpa"

        # Verify both upstream import paths work, expose valid ModuleSpec (for diffusers/transformers find_spec),
        # and follow expected return signatures
        assert importlib.util.find_spec("flash_attn") is not None
        assert importlib.util.find_spec("flash_attn_interface") is not None
        assert importlib.util.find_spec("flash_attn.flash_attn_interface") is not None
        fa3 = importlib.import_module("flash_attn_interface")
        fa2 = importlib.import_module("flash_attn.flash_attn_interface")
        t = _FakeTensor(np.ones((1, 3, 2, 4)))
        out3, none3 = fa3.flash_attn_func(t, t, t)
        assert out3.shape == (1, 3, 2, 4) and none3 is None
        out2 = fa2.flash_attn_func(t, t, t)
        assert isinstance(out2, _FakeTensor) and out2.shape == (1, 3, 2, 4)

        # Verify TokenRig's flash_attention_2 call is safely redirected to sdpa
        cfg_obj = types.SimpleNamespace(_attn_implementation="flash_attention_2")
        res_c = fake_tf.AutoModelForCausalLM.from_config(config=cfg_obj, attn_implementation="flash_attention_2")
        assert res_c == "causal_model"
        assert captured_fc["kwargs"]["attn_implementation"] == "sdpa"
        assert cfg_obj._attn_implementation == "sdpa"

        res_a = fake_tf.AutoModel.from_pretrained("models/Qwen3-0.6B", _attn_implementation="flash_attention_2")
        assert res_a == "auto_model"
        assert captured_fp["kwargs"]["_attn_implementation"] == "sdpa"
    finally:
        sdpa_shim.unpatch_transformers_attn_fallback()
        sdpa_shim.uninstall_sdpa_shim()


# ---------------------------------------------------------------------------
# 2. Upstream patches: joint_names backfill & skin_only exact skeleton retention
# ---------------------------------------------------------------------------

def test_apply_joint_names_patch_backfills_vroid_names_and_fallback():
    asset = _FakeAsset(
        vertices=np.zeros((4, 3), dtype=np.float32),
        faces=np.array([[0, 1, 2]], dtype=np.int32),
        parents=np.array([-1, 0, 1], dtype=np.int32),
        joint_names=None,
        lengths=None,
        matrix_world=np.eye(4, dtype=np.float32),
        matrix_local=np.broadcast_to(np.eye(4, dtype=np.float32), (3, 4, 4)).copy(),
        matrix_basis=None,
        armature_name="Armature",
        skin=None,
    )
    detok = types.SimpleNamespace(joint_names=["J_Bip_C_Hips", "J_Bip_C_Spine", "J_Bip_C_Head"])
    names = rig_job_runner.apply_joint_names_patch(asset, detok)
    assert names == ["J_Bip_C_Hips", "J_Bip_C_Spine", "J_Bip_C_Head"]
    assert asset.joint_names == names

    # Fallback when detokenize_output lacks names
    asset.joint_names = None
    fallback = rig_job_runner.apply_joint_names_patch(asset, types.SimpleNamespace(joint_names=None))
    assert fallback == ["bone_0", "bone_1", "bone_2"]


def test_skin_only_preserves_exact_skeleton_and_handles_reordered_columns():
    # Exact input skeleton with non-trivial bone rolls, lengths, and matrix_basis
    exact_ml = np.zeros((3, 4, 4), dtype=np.float32)
    for i in range(3):
        exact_ml[i] = np.eye(4, dtype=np.float32)
        exact_ml[i, :3, 3] = [0.123456 * i, -0.04321, 0.987654 * i]
        exact_ml[i, 0, 1] = 0.05  # non-identity rotation roll
    exact_lengths = np.array([0.221, 0.317, 0.189], dtype=np.float32)
    exact_basis = np.broadcast_to(np.eye(4, dtype=np.float32), (2, 3, 4, 4)).copy()
    exact_basis[1, 2, 0, 3] = 0.015

    original = _FakeAsset(
        vertices=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32),
        faces=np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32),
        parents=np.array([-1, 0, 1], dtype=np.int32),
        joint_names=["pelvis", "spine_01", "head"],
        lengths=exact_lengths,
        matrix_world=np.eye(4, dtype=np.float32),
        matrix_local=exact_ml,
        matrix_basis=exact_basis,
        armature_name="HeroRig53",
        skin=np.ones((4, 3), dtype=np.float32) / 3.0,
    )

    # Model input had bones reordered by Transform.order: ["head", "pelvis", "spine_01"]
    model_input_asset = original.copy()
    model_input_asset.joint_names = ["head", "pelvis", "spine_01"]

    # Predicted asset has quantized noisy matrix_local (MUST be ignored) & new skin in model_input order
    quantized_ml = exact_ml + 0.012
    pred_skin = np.array(
        [
            [0.05, 0.85, 0.10],  # mostly pelvis (col 1 in model_input -> col 0 in original)
            [0.10, 0.10, 0.80],  # mostly spine_01 (col 2 -> col 1)
            [0.90, 0.05, 0.05],  # mostly head (col 0 -> col 2)
            [0.00, 0.00, 0.00],  # zero-weight edge case -> safely recovered
        ],
        dtype=np.float32,
    )
    predicted = _FakeAsset(
        vertices=original.vertices * 0.5,
        faces=original.faces.copy(),
        parents=np.array([-1, 0, 1], dtype=np.int32),
        joint_names=None,
        lengths=None,
        matrix_world=None,
        matrix_local=quantized_ml,
        matrix_basis=None,
        armature_name=None,
        skin=pred_skin,
    )

    preserved, meta = rig_job_runner.align_predicted_skin_to_original_skeleton(
        original, predicted, model_input_asset=model_input_asset, max_influences=4
    )
    assert meta["skeleton_preserved"] is True
    assert meta["reordered_columns"] is True
    assert preserved.joint_names == ["pelvis", "spine_01", "head"]
    assert preserved.armature_name == "HeroRig53"
    np.testing.assert_array_equal(preserved.parents, original.parents)
    np.testing.assert_array_equal(preserved.lengths, exact_lengths)
    np.testing.assert_array_equal(preserved.matrix_local, exact_ml)
    np.testing.assert_array_equal(preserved.matrix_basis, exact_basis)

    # Verify predicted skin columns were accurately permuted back to original bone order!
    assert preserved.skin[0, 0] == pytest.approx(0.85, abs=1e-5)  # pelvis
    assert preserved.skin[1, 1] == pytest.approx(0.80, abs=1e-5)  # spine_01
    assert preserved.skin[2, 2] == pytest.approx(0.90, abs=1e-5)  # head
    np.testing.assert_allclose(preserved.skin.sum(axis=1), np.ones(4), atol=1e-5)


def test_limit_and_normalize_skin_top4_enforcement():
    raw = np.array(
        [
            [0.5, 0.2, 0.15, 0.1, 0.04, 0.01],  # 6 non-zero -> truncate to top 4
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],     # all-zero -> fallback single weight 1.0
        ],
        dtype=np.float32,
    )
    out = rig_job_runner.limit_and_normalize_skin(raw, max_influences=4)
    assert int(np.count_nonzero(out[0])) == 4
    assert out[0, 4] == 0.0 and out[0, 5] == 0.0
    np.testing.assert_allclose(out.sum(axis=1), [1.0, 1.0], atol=1e-6)


# ---------------------------------------------------------------------------
# 3. bootstrap_rig verification: commit pin, zero native compile, check-only
# ---------------------------------------------------------------------------

def test_bootstrap_commit_pin_forbidden_packages_and_no_source_build(monkeypatch, tmp_path):
    assert re.fullmatch(r"[0-9a-f]{40}", bootstrap_rig.VERIFIED_SKINTOKENS_COMMIT)

    reqs_lower = " ".join(bootstrap_rig.CORE_REQUIREMENTS).lower()
    for banned in ("spconv", "torch_scatter", "torch_cluster", "pyrender"):
        assert banned not in reqs_lower

    fa_cmd_uv = bootstrap_rig.build_flash_attn_wheel_cmd(python_exe="/venv/bin/python", uv_bin="/usr/bin/uv")
    assert "--only-binary=flash-attn" in fa_cmd_uv

    fa_cmd_pip = bootstrap_rig.build_flash_attn_wheel_cmd(python_exe="/venv/bin/python", uv_bin=None)
    assert "--only-binary=flash-attn" in fa_cmd_pip

    # Simulate flash-attn prebuilt wheel missing -> writes sdpa_shim marker cleanly without raising
    ran_cmds: list[list[str]] = []
    monkeypatch.setattr(bootstrap_rig, "_find_uv_binary", lambda: "/usr/bin/uv")
    monkeypatch.setattr(bootstrap_rig.importlib.util, "find_spec", lambda name: object() if name == "torch" else None)
    monkeypatch.setattr(sdpa_shim, "is_real_flash_attn_available", lambda: (False, None))

    def _fake_run(cmd, cwd=None, timeout=None):
        ran_cmds.append(list(cmd))
        return types.SimpleNamespace(returncode=0)

    def _fake_subprocess_run(cmd, **kwargs):
        ran_cmds.append(list(cmd))
        raise RuntimeError("No matching binary wheel for flash-attn")

    monkeypatch.setattr(bootstrap_rig, "_run", _fake_run)
    monkeypatch.setattr(bootstrap_rig.subprocess, "run", _fake_subprocess_run)

    marker = tmp_path / "attention_backend.json"
    actions = bootstrap_rig.install_python_dependencies(python_exe="/venv/bin/python", backend_marker=marker)
    assert "fallback_sdpa_shim:no_prebuilt_wheel" in actions
    marker_data = json.loads(marker.read_text(encoding="utf-8"))
    assert marker_data["backend"] == "sdpa_shim"
    assert marker_data["shimmed"] is True
    # Confirm no command ever installed banned packages
    flat_cmds = " ".join(" ".join(c) for c in ran_cmds).lower()
    for banned in ("spconv", "torch_scatter", "torch_cluster", "pyrender"):
        assert banned not in flat_cmds


def test_bootstrap_download_weights_public_no_token_and_ignores_llm_bins(monkeypatch, tmp_path):
    hub_calls: list[dict[str, Any]] = []
    snap_calls: list[dict[str, Any]] = []

    fake_hf = types.ModuleType("huggingface_hub")

    def _fake_hf_download(**kwargs):
        hub_calls.append(kwargs)
        dst = Path(kwargs["local_dir"]) / kwargs["filename"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"ckpt-data")
        return str(dst)

    def _fake_snapshot(**kwargs):
        snap_calls.append(kwargs)
        dst = Path(kwargs["local_dir"])
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "config.json").write_text('{"model_type":"qwen3"}', encoding="utf-8")
        return str(dst)

    fake_hf.hf_hub_download = _fake_hf_download  # type: ignore[attr-defined]
    fake_hf.snapshot_download = _fake_snapshot  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    actions = bootstrap_rig.download_weights(tmp_path)
    assert len(hub_calls) == 2
    assert all(c["repo_id"] == "VAST-AI/SkinTokens" and "token" not in c for c in hub_calls)
    assert len(snap_calls) == 1
    assert snap_calls[0]["repo_id"] == "Qwen/Qwen3-0.6B"
    assert "*.bin" in snap_calls[0]["ignore_patterns"]
    assert "*.safetensors" in snap_calls[0]["ignore_patterns"]
    assert len(actions) == 3

    # Second run is a no-op (idempotent)
    hub_calls.clear()
    snap_calls.clear()
    assert bootstrap_rig.download_weights(tmp_path) == []
    assert hub_calls == [] and snap_calls == []


def test_bootstrap_check_only_outputs_structured_json(tmp_path, capsys):
    rc = bootstrap_rig.main(["--check-only", "--repo-dir", str(tmp_path), "--backend-marker", str(tmp_path / "m.json")])
    out = json.loads(capsys.readouterr().out)
    assert rc == 1  # empty tmp_path is not bootstrapped
    assert out["check_only"] is True
    assert out["ok"] is False
    assert out["environment"]["verified_commit"] == bootstrap_rig.VERIFIED_SKINTOKENS_COMMIT
    assert out["environment"]["weights_ready"] is False


# ---------------------------------------------------------------------------
# 4. rig_job_runner: checkpoint cls introspection, GLB integrity, CLI & manifest
# ---------------------------------------------------------------------------

def test_introspect_checkpoint_cls_and_resolution(monkeypatch, tmp_path):
    ckpt = tmp_path / "grpo_1400.ckpt"
    ckpt.write_bytes(b"fake-ckpt-bytes")

    fake_torch = types.ModuleType("torch")
    load_count = {"n": 0}

    def _fake_load(path, map_location="cpu", weights_only=False):
        load_count["n"] += 1
        return {
            "hyper_parameters": {
                "tokenizer_config": {
                    "cls_token_id": {"articulation": 0, "vroid": 1},
                }
            }
        }

    fake_torch.load = _fake_load  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    meta1 = rig_job_runner.introspect_checkpoint_cls(ckpt)
    assert meta1["available"] is True
    assert meta1["source"] == "checkpoint"
    assert meta1["supported_cls"] == ["articulation", "vroid"]
    assert load_count["n"] == 1

    # Second call uses sidecar cache without torch.load
    meta2 = rig_job_runner.introspect_checkpoint_cls(ckpt)
    assert meta2["source"] == "cache"
    assert meta2["supported_cls"] == ["articulation", "vroid"]
    assert load_count["n"] == 1

    # Resolution rules
    eff_auto, w_auto = rig_job_runner.resolve_skeleton_cls("auto", meta1["supported_cls"])
    assert eff_auto == "articulation" and w_auto == []

    eff_vr, w_vr = rig_job_runner.resolve_skeleton_cls("vroid", meta1["supported_cls"])
    assert eff_vr == "vroid" and w_vr == []

    eff_mx, w_mx = rig_job_runner.resolve_skeleton_cls("mixamo", meta1["supported_cls"])
    assert eff_mx == "articulation"
    assert len(w_mx) == 1 and "mixamo" in w_mx[0]


def test_glb_integrity_audit_and_manifest_construction(tmp_path):
    in_glb = tmp_path / "hero_in.glb"
    out_glb = tmp_path / "hero_rigged.glb"

    _write_minimal_glb(
        in_glb,
        {
            "asset": {"version": "2.0"},
            "materials": [{"name": "SkinMat"}],
            "textures": [{"source": 0}],
            "images": [{"mimeType": "image/png"}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}}]}],
        },
    )
    _write_minimal_glb(
        out_glb,
        {
            "asset": {"version": "2.0"},
            "materials": [{"name": "SkinMat"}],
            "textures": [],  # simulated texture drop!
            "images": [],
            "meshes": [
                {"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1, "JOINTS_0": 2, "WEIGHTS_0": 3}}]}
            ],
            "nodes": [{"name": "J_Bip_C_Hips"}, {"name": "J_Bip_C_Spine"}],
            "skins": [{"joints": [0, 1]}],
        },
    )

    before = rig_job_runner.inspect_glb_integrity(in_glb)
    after = rig_job_runner.inspect_glb_integrity(out_glb)
    assert before["ok"] and before["materials_count"] == 1 and before["textures_count"] == 1 and before["uv_layers_count"] == 1
    assert after["ok"] and after["joint_count"] == 2 and after["bone_names"] == ["J_Bip_C_Hips", "J_Bip_C_Spine"]
    assert after["has_skin_attributes"] is True

    warns = rig_job_runner.compare_integrity(before, after, preserve_textures=True)
    assert any("textures" in w for w in warns)
    assert any("images" in w for w in warns)

    manifest = rig_job_runner.build_rig_manifest(
        engine="skintokens",
        mode="full",
        requested_skeleton_cls="vroid",
        effective_skeleton_cls="vroid",
        attention_backend="sdpa_shim",
        preserve_textures=True,
        voxel_postprocess=True,
        max_influences=4,
        seed=42,
        input_path=in_glb,
        output_glb=out_glb,
        output_fbx=None,
        bone_names=after["bone_names"],
        integrity_before=before,
        integrity_after=after,
        elapsed_s=12.34,
        peak_vram_mib=14200.5,
        warnings=warns,
    )
    assert manifest["ok"] is True
    assert manifest["joint_count"] == 2
    assert manifest["attention_backend"] == "sdpa_shim"
    assert manifest["has_textures"] is False
    assert len(manifest["warnings"]) == 2


def test_rig_runner_cli_parsing():
    p = rig_job_runner.build_arg_parser()
    doc_args = p.parse_args(["doctor"])
    assert doc_args.command == "doctor"

    run_args = p.parse_args(
        [
            "run",
            "--input",
            "hero.glb",
            "--out-dir",
            "out",
            "--prefix",
            "hero",
            "--mode",
            "skin_only",
            "--skeleton-cls",
            "vroid",
            "--no-preserve-textures",
            "--no-voxel-postprocess",
            "--max-influences",
            "4",
            "--seeds",
            "42,101,202",
            "--num-beams",
            "6",
            "--top-k",
            "8",
            "--top-p",
            "0.9",
            "--temperature",
            "0.8",
            "--repetition-penalty",
            "1.5",
            "--export-fbx",
        ]
    )
    assert run_args.mode == "skin_only"
    assert run_args.skeleton_cls == "vroid"
    assert run_args.preserve_textures is False
    assert run_args.voxel_postprocess is False
    assert run_args.export_fbx is True
    assert rig_job_runner.parse_seeds(run_args.seed, run_args.seeds) == [42, 101, 202]


# ---------------------------------------------------------------------------
# 5. Live-L4 hardening regression tests: subset skin_only, seam weld & voxel_pc,
#    bpy_server sdpa_shim bootstrap, and version caps
# ---------------------------------------------------------------------------

def test_bootstrap_pins_compatible_transformers_and_diffusers_caps():
    reqs = " ".join(bootstrap_rig.CORE_REQUIREMENTS)
    assert "transformers>=4.57.0,<5.0.0" in reqs
    assert "diffusers>=0.35.0,<0.37.0" in reqs


def test_bpy_server_launch_cmd_installs_sdpa_shim_before_import(tmp_path):
    mgr = rig_job_runner.BpyServerManager(tmp_path, prefer_flash=False)
    cmd = mgr.build_launch_cmd()
    assert cmd[0] == sys.executable and cmd[1] == "-c"
    code = cmd[2]
    assert "sdpa_shim.ensure_attention_backend(prefer_flash=False)" in code
    assert code.index("sdpa_shim.ensure_attention_backend") < code.index("from src.server.bpy_server import run")


def test_skin_only_subset_and_spatial_fallback_alignment():
    # Original 4-bone rig includes non-deform Root at origin + 3 body bones
    exact_ml = np.broadcast_to(np.eye(4, dtype=np.float32), (4, 4, 4)).copy()
    exact_ml[0, :3, 3] = [0.0, 0.0, 0.0]   # Root
    exact_ml[1, :3, 3] = [0.0, 0.0, 0.9]   # pelvis
    exact_ml[2, :3, 3] = [0.0, 0.0, 1.3]   # spine_01
    exact_ml[3, :3, 3] = [0.0, 0.0, 1.65]  # head

    original = _FakeAsset(
        vertices=np.array([[0, 0, 0.85], [0, 0, 1.25], [0, 0, 1.60]], dtype=np.float32),
        faces=np.array([[0, 1, 2]], dtype=np.int32),
        parents=np.array([-1, 0, 1, 2], dtype=np.int32),
        joint_names=["Root", "pelvis", "spine_01", "head"],
        lengths=np.array([0.1, 0.2, 0.2, 0.2], dtype=np.float32),
        matrix_world=np.eye(4, dtype=np.float32),
        matrix_local=exact_ml,
        matrix_basis=None,
        armature_name="Hero53",
        skin=np.zeros((3, 4), dtype=np.float32),
    )

    # Case A: model_input_asset trimmed Root -> 3 joints named ["pelvis", "spine_01", "head"]
    model_input = original.copy()
    model_input.joint_names = ["pelvis", "spine_01", "head"]
    pred_skin = np.array([[0.9, 0.1, 0.0], [0.1, 0.8, 0.1], [0.0, 0.1, 0.9]], dtype=np.float32)
    predicted = _FakeAsset(
        vertices=original.vertices.copy(),
        faces=original.faces.copy(),
        parents=np.array([-1, 0, 1], dtype=np.int32),
        joint_names=None,
        lengths=None,
        matrix_world=None,
        matrix_local=exact_ml[1:].copy(),
        matrix_basis=None,
        armature_name=None,
        skin=pred_skin,
    )
    preserved, meta = rig_job_runner.align_predicted_skin_to_original_skeleton(
        original, predicted, model_input_asset=model_input, max_influences=4
    )
    assert meta["column_mapping"] == "name_subset"
    assert meta["unmatched_original_bones"] == ["Root"]
    assert preserved.skin.shape == (3, 4)
    np.testing.assert_allclose(preserved.skin[:, 0], 0.0, atol=1e-6)  # Root stays zero
    assert preserved.skin[0, 1] == pytest.approx(0.9, abs=1e-5)
    assert preserved.skin[2, 3] == pytest.approx(0.9, abs=1e-5)

    # Case B: spatial_nearest fallback when model_input_asset has no joint_names
    predicted.joints = exact_ml[1:, :3, 3].copy()  # type: ignore[attr-defined]
    original.joints = exact_ml[:, :3, 3].copy()    # type: ignore[attr-defined]
    preserved_sp, meta_sp = rig_job_runner.align_predicted_skin_to_original_skeleton(
        original, predicted, model_input_asset=None, max_influences=4
    )
    assert meta_sp["column_mapping"] == "spatial_nearest"
    assert preserved_sp.skin.shape == (3, 4)
    np.testing.assert_allclose(preserved_sp.skin.sum(axis=1), np.ones(3), atol=1e-5)


def test_weld_and_welded_voxel_postprocess_eliminates_uv_seam_tearing_and_is_scale_invariant():
    # Two adjacent triangles split along a UV seam: v1 & v3 coincide at (1,0,0), v2 & v4 coincide at (1,1,0)
    verts = np.array(
        [
            [0.0, 0.0, 0.0],  # 0
            [1.0, 0.0, 0.0],  # 1 (seam A)
            [1.0, 1.0, 0.0],  # 2 (seam B)
            [1.0, 0.0, 0.0],  # 3 (exact duplicate of 1, dist==0.0)
            [1.0, 1.0, 0.0],  # 4 (exact duplicate of 2, dist==0.0)
            [2.0, 0.5, 0.0],  # 5
        ],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 2], [3, 5, 4]], dtype=np.int32)
    joints = np.array([[0.2, 0.5, 0.0], [1.8, 0.5, 0.0]], dtype=np.float32)

    w_verts, w_faces, inv, n_groups = rig_job_runner.weld_coincident_vertices(verts, faces)
    assert n_groups == 2
    assert len(w_verts) == 4
    assert inv[1] == inv[3] and inv[2] == inv[4]
    assert w_faces is not None and len(w_faces) == 2
    # Both welded triangles now share the seam edge (inv[1], inv[2])!
    assert set(w_faces[0]).intersection(set(w_faces[1])) == {int(inv[1]), int(inv[2])}

    # Sync weights across coincident seam vertices
    divergent = np.array(
        [
            [1.0, 0.0],
            [0.9, 0.1],  # seam A left
            [0.8, 0.2],  # seam B left
            [0.1, 0.9],  # seam A right (divergent!)
            [0.2, 0.8],  # seam B right (divergent!)
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )
    synced, synced_groups = rig_job_runner.sync_coincident_vertex_weights(verts, divergent)
    assert synced_groups == 2
    np.testing.assert_allclose(synced[1], synced[3], atol=1e-6)
    np.testing.assert_allclose(synced[2], synced[4], atol=1e-6)
    np.testing.assert_allclose(synced[1], [0.5, 0.5], atol=1e-6)

    # Welded voxel postprocess: verify normalized [-1, 1] grid_coords, identical seam outputs, and 100x scale invariance
    captured: list[dict[str, Any]] = []

    def _fake_voxel_builder(norm_v, w_f, resolution=196):
        return norm_v.copy(), 2.0 / resolution

    def _fake_voxel_skin(grid, grid_coords, joints, vertices, faces, mode, voxel_size):
        captured.append({"grid_coords": grid_coords.copy(), "vertices": vertices.copy(), "joints": joints.copy()})
        # Smooth inverse-distance weight on welded vertices (in normalized [-1, 1] space)
        d = np.linalg.norm(vertices[:, None, :] - joints[None, :, :], axis=2)
        w = 1.0 / np.maximum(0.5 * d + 0.5 * d**2, 1e-4) ** 2
        return w / w.sum(axis=1, keepdims=True)

    raw_skin = np.full((6, 2), 0.5, dtype=np.float32)

    a1 = _FakeAsset(
        vertices=verts.copy(),
        faces=faces.copy(),
        parents=np.array([-1, 0], dtype=np.int32),
        joint_names=["b0", "b1"],
        lengths=None,
        matrix_world=None,
        matrix_local=None,
        matrix_basis=None,
        armature_name=None,
        skin=raw_skin.copy(),
    )
    a1.joints = joints.copy()  # type: ignore[attr-defined]
    meta1 = rig_job_runner.apply_welded_voxel_postprocess(
        a1, _fake_voxel_skin, resolution=64, voxel_builder=_fake_voxel_builder
    )
    assert meta1["applied"] is True
    assert meta1["welded_verts"] == 4
    assert meta1["welded_seam_groups"] == 2
    # Grid coords passed to voxel_skin MUST lie in [-1, 1] (not integer voxel indices!)
    assert float(np.max(np.abs(captured[0]["grid_coords"]))) <= 1.0001
    # Coincident seam vertices receive bit-for-bit identical weights
    np.testing.assert_array_equal(a1.skin[1], a1.skin[3])
    np.testing.assert_array_equal(a1.skin[2], a1.skin[4])

    # 100x scaled asset produces identical post-processed skin weights (scale invariance!)
    a2 = a1.copy()
    a2.vertices = verts * 100.0 + np.array([50.0, -30.0, 10.0], dtype=np.float32)
    a2.skin = raw_skin.copy()
    a2.joints = joints * 100.0 + np.array([50.0, -30.0, 10.0], dtype=np.float32)  # type: ignore[attr-defined]
    rig_job_runner.apply_welded_voxel_postprocess(
        a2, _fake_voxel_skin, resolution=64, voxel_builder=_fake_voxel_builder
    )
    np.testing.assert_allclose(a1.skin, a2.skin, atol=1e-5)
