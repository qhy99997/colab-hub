"""Google Colab cloud auto-rigging & neural skinning runner (`SkinTokens / TokenRig`).

Subcommands:
  doctor  Inspect venv, GPU/VRAM, core dependencies, `bpy`, weights, attention backend, and checkpoint `cls_token_id`.
  run     Execute full auto-rigging or skin-only neural skinning with upstream bone-name backfill,
          exact skeleton preservation in `skin_only` mode, texture/UV integrity checks, and reliable
          `bpy_server` / CUDA cleanup.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import bootstrap_rig  # noqa: E402
import sdpa_shim  # noqa: E402

DEFAULT_ENGINE = "skintokens"
DEFAULT_REPO_DIR = bootstrap_rig.DEFAULT_REPO_DIR
DEFAULT_MODEL_CKPT = "experiments/articulation_xl_quantization_256_token_4/grpo_1400.ckpt"
VALID_ENGINES = ("skintokens",)
VALID_MODES = ("full", "skin_only")
VALID_SKELETON_CLS = ("auto", "articulation", "vroid", "mixamo")
SAFE_PREFIX_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]{0,95}$")


# ---------------------------------------------------------------------------
# Pure helper functions (directly unit-tested offline without GPU/Blender)
# ---------------------------------------------------------------------------

def parse_seeds(seed: int, seeds_raw: str | None) -> list[int]:
    """Resolve single `--seed` or comma-separated `--seeds` into a deduplicated int list."""
    if not seeds_raw or not str(seeds_raw).strip():
        return [int(seed)]
    out: list[int] = []
    seen: set[int] = set()
    for part in str(seeds_raw).split(","):
        tok = part.strip()
        if not tok:
            continue
        val = int(tok)
        if val not in seen:
            seen.add(val)
            out.append(val)
    if not out:
        raise ValueError(f"Empty --seeds specification: {seeds_raw!r}")
    return out


def introspect_checkpoint_cls(
    ckpt_path: Path,
    *,
    cache_path: Path | None = None,
) -> dict[str, Any]:
    """
    Read supported `cls_token_id` keys from a SkinTokens Lightning checkpoint without moving tensors to GPU.
    Caches the extracted metadata beside the checkpoint keyed by file size + mtime_ns.
    """
    p = Path(ckpt_path)
    if not p.is_file():
        return {
            "available": False,
            "supported_cls": [],
            "cls_token_id": {},
            "source": "missing",
            "error": f"Checkpoint not found: {p}",
        }

    st = p.stat()
    cpath = cache_path or p.with_name(f"{p.stem}.cls_meta.json")
    if cpath.is_file():
        try:
            cached = json.loads(cpath.read_text(encoding="utf-8-sig"))
            if cached.get("size") == st.st_size and cached.get("mtime_ns") == st.st_mtime_ns:
                return {
                    "available": True,
                    "supported_cls": list(cached.get("supported_cls") or []),
                    "cls_token_id": dict(cached.get("cls_token_id") or {}),
                    "source": "cache",
                }
        except Exception:
            pass

    try:
        import torch  # type: ignore

        ckpt = torch.load(str(p), map_location="cpu", weights_only=False)
        hparams = ckpt.get("hyper_parameters") if isinstance(ckpt, dict) else None
        cls_map: dict[str, Any] = {}
        if isinstance(hparams, dict):
            tok_cfg = hparams.get("tokenizer_config")
            if isinstance(tok_cfg, dict) and isinstance(tok_cfg.get("cls_token_id"), dict):
                cls_map = dict(tok_cfg["cls_token_id"])
            elif isinstance(hparams.get("cls_token_id"), dict):
                cls_map = dict(hparams["cls_token_id"])

        clean_map = {str(k): int(v) for k, v in cls_map.items()}
        supported = sorted(clean_map.keys())
        meta = {
            "size": st.st_size,
            "mtime_ns": st.st_mtime_ns,
            "supported_cls": supported,
            "cls_token_id": clean_map,
        }
        try:
            cpath.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass
        return {
            "available": True,
            "supported_cls": supported,
            "cls_token_id": clean_map,
            "source": "checkpoint",
        }
    except Exception as exc:
        return {
            "available": False,
            "supported_cls": [],
            "cls_token_id": {},
            "source": "error",
            "error": f"{type(exc).__name__}: {exc}",
        }


def resolve_skeleton_cls(
    requested: str,
    supported_cls: list[str] | None,
) -> tuple[str | None, list[str]]:
    """
    Resolve `--skeleton-cls` against checkpoint-supported classes.

    Returns `(effective_cls, warnings)`. Falls back safely to `"articulation"` (or `None`)
    with a warning when an explicitly requested class is not present in the checkpoint.
    """
    req = (requested or "auto").strip().lower()
    if req not in VALID_SKELETON_CLS:
        raise ValueError(f"Unsupported skeleton_cls {requested!r}; expected one of {VALID_SKELETON_CLS}")

    warnings: list[str] = []
    supported = [str(x).strip() for x in (supported_cls or []) if str(x).strip()]
    supported_lower = {s.lower(): s for s in supported}

    if req == "auto":
        if "articulation" in supported_lower:
            return supported_lower["articulation"], warnings
        if supported:
            return supported[0], warnings
        return "articulation", warnings

    if not supported:
        # Checkpoint metadata unavailable; forward requested class directly
        return req, warnings

    if req in supported_lower:
        return supported_lower[req], warnings

    fallback = supported_lower.get("articulation") if "articulation" in supported_lower else None
    warnings.append(
        f"Requested skeleton_cls={req!r} is not in checkpoint supported_cls={supported}; "
        f"falling back to {fallback!r}."
    )
    return fallback, warnings


def apply_joint_names_patch(asset: Any, detokenize_output: Any) -> list[str]:
    """
    Patch #1: Upstream `TokenRig.predict_step()` omits `joint_names` when constructing `Asset.from_data(...)`
    (and upstream `Asset.from_data` has a `joints_names` typo). Backfill bone names from
    `detokenize_output.joint_names` so VRoid (`J_Bip_*`) and Mixamo bone names are preserved.
    """
    j_count = int(getattr(asset, "J", 0) or 0)
    if j_count <= 0 and getattr(asset, "parents", None) is not None:
        j_count = int(len(asset.parents))

    raw_names = getattr(detokenize_output, "joint_names", None) if detokenize_output is not None else None
    if raw_names is not None and len(raw_names) == j_count and j_count > 0:
        names = [str(n) for n in raw_names]
    else:
        existing = getattr(asset, "joint_names", None)
        if existing is not None and len(existing) == j_count and j_count > 0:
            names = [str(n) for n in existing]
        else:
            names = [f"bone_{i}" for i in range(j_count)]

    asset.joint_names = names
    return names


def limit_and_normalize_skin(
    skin: np.ndarray,
    *,
    max_influences: int = 4,
    min_weight: float = 1e-6,
) -> np.ndarray:
    """Clamp negative weights, keep top-K influences per vertex, drop noise, and renormalize rows."""
    arr = np.asarray(skin, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D skin array (N, J), got shape {arr.shape}")
    n_verts, n_joints = arr.shape
    if n_verts == 0 or n_joints == 0:
        return arr.copy()

    cleaned = np.where(np.isfinite(arr), np.maximum(arr, 0.0), 0.0)
    k = max(1, min(int(max_influences), n_joints)) if max_influences > 0 else n_joints

    if k < n_joints:
        # Zero out all influences outside top-k per vertex
        out = np.zeros_like(cleaned)
        top_idx = np.argpartition(-cleaned, kth=k - 1, axis=1)[:, :k]
        row_idx = np.arange(n_verts)[:, None]
        out[row_idx, top_idx] = cleaned[row_idx, top_idx]
        cleaned = out

    if min_weight > 0.0:
        cleaned = np.where(cleaned >= float(min_weight), cleaned, 0.0)

    row_sums = cleaned.sum(axis=1, keepdims=True)
    nonzero = row_sums[:, 0] > 1e-8
    out_norm = np.zeros_like(cleaned)
    out_norm[nonzero] = cleaned[nonzero] / row_sums[nonzero]

    # Fallback for any completely zero-weight vertex: assign 1.0 to its highest raw weight bone (or root 0)
    if not np.all(nonzero):
        zero_rows = np.where(~nonzero)[0]
        raw_best = np.argmax(np.where(np.isfinite(arr[zero_rows]), arr[zero_rows], -1.0), axis=1)
        out_norm[zero_rows, raw_best] = 1.0

    return out_norm


def _normalize_points_unit(pts: np.ndarray) -> np.ndarray:
    p = np.asarray(pts, dtype=np.float64)
    p_min = p.min(axis=0)
    p_max = p.max(axis=0)
    span = float(np.max(p_max - p_min))
    if span < 1e-9:
        return p - p_min
    return (p - p_min) / span


def weld_coincident_vertices(
    vertices: np.ndarray,
    faces: np.ndarray | None = None,
    *,
    tol_ratio: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, int]:
    """
    Weld coincident vertices (e.g., glTF UV/normal seam splits at distance ~0) into unique
    spatial clusters via cKDTree + union-find (falling back to quantized hashing if scipy is absent).

    Returns `(welded_vertices, welded_faces, inverse_map, num_welded_groups)`.
    """
    verts = np.asarray(vertices, dtype=np.float64)
    n_verts = int(verts.shape[0])
    if n_verts == 0:
        return (
            verts.astype(np.float32),
            faces.copy() if faces is not None else None,
            np.zeros((0,), dtype=np.int64),
            0,
        )

    span = max(float(np.max(verts.max(axis=0) - verts.min(axis=0))), 1e-6)
    tol = span * float(tol_ratio)

    try:
        from scipy.spatial import cKDTree

        pairs = cKDTree(verts).query_pairs(r=tol)
        if not pairs:
            inv = np.arange(n_verts, dtype=np.int64)
            return verts.astype(np.float32), (faces.copy() if faces is not None else None), inv, 0

        parent = list(range(n_verts))

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for i, j in pairs:
            ri, rj = _find(int(i)), _find(int(j))
            if ri != rj:
                if ri < rj:
                    parent[rj] = ri
                else:
                    parent[ri] = rj

        roots = np.array([_find(i) for i in range(n_verts)], dtype=np.int64)
        _, inverse_map, counts = np.unique(roots, return_inverse=True, return_counts=True)
    except ImportError:
        quant = np.round(verts / max(tol, 1e-12)).astype(np.int64)
        _, inverse_map, counts = np.unique(quant, axis=0, return_inverse=True, return_counts=True)

    n_unique = int(len(counts))
    num_welded_groups = int(np.count_nonzero(counts > 1))
    if num_welded_groups == 0:
        inv = np.arange(n_verts, dtype=np.int64)
        return verts.astype(np.float32), (faces.copy() if faces is not None else None), inv, 0

    welded_sum = np.zeros((n_unique, 3), dtype=np.float64)
    np.add.at(welded_sum, inverse_map, verts)
    welded_verts = (welded_sum / counts[:, None]).astype(np.float32)

    welded_faces: np.ndarray | None = None
    if faces is not None:
        f_arr = np.asarray(faces, dtype=np.int64)
        if f_arr.size > 0:
            mapped = inverse_map[f_arr]
            non_degen = (mapped[:, 0] != mapped[:, 1]) & (mapped[:, 1] != mapped[:, 2]) & (mapped[:, 0] != mapped[:, 2])
            welded_faces = mapped[non_degen].astype(np.int32)
        else:
            welded_faces = f_arr.astype(np.int32)

    return welded_verts, welded_faces, inverse_map.astype(np.int64), num_welded_groups


def sync_coincident_vertex_weights(
    vertices: np.ndarray,
    skin: np.ndarray,
    *,
    tol_ratio: float = 1e-5,
) -> tuple[np.ndarray, int]:
    """
    Average skinning weights across coincident seam vertices so UV/normal-split duplicates
    never diverge and tear the mesh open during animation.
    """
    skin_arr = np.asarray(skin, dtype=np.float32)
    if skin_arr.ndim != 2 or skin_arr.shape[0] == 0:
        return skin_arr.copy(), 0

    _, _, inverse_map, num_groups = weld_coincident_vertices(vertices, None, tol_ratio=tol_ratio)
    if num_groups == 0:
        return skin_arr.copy(), 0

    n_unique = int(inverse_map.max()) + 1
    counts = np.bincount(inverse_map, minlength=n_unique).astype(np.float64)
    sum_skin = np.zeros((n_unique, skin_arr.shape[1]), dtype=np.float64)
    np.add.at(sum_skin, inverse_map, skin_arr)
    mean_skin = (sum_skin / np.maximum(counts[:, None], 1.0)).astype(np.float32)
    return mean_skin[inverse_map], num_groups


def _build_open3d_voxel_pc(
    norm_verts: np.ndarray,
    welded_faces: np.ndarray,
    *,
    resolution: int = 196,
) -> tuple[np.ndarray, float]:
    """Build world-space voxel centers (`voxel.pc`, not integer `voxel.coords`) via Open3D."""
    import open3d as o3d  # type: ignore

    max_d = float(np.max(norm_verts.max(axis=0) - norm_verts.min(axis=0)))
    voxel_size = max(max_d / max(int(resolution), 16), 1e-4)
    mesh_o3d = o3d.geometry.TriangleMesh()
    mesh_o3d.vertices = o3d.utility.Vector3dVector(np.asarray(norm_verts, dtype=np.float64))
    mesh_o3d.triangles = o3d.utility.Vector3iVector(np.asarray(welded_faces, dtype=np.int32))
    vgrid = o3d.geometry.VoxelGrid.create_from_triangle_mesh(mesh_o3d, voxel_size=voxel_size)
    coords = np.array([pt.grid_index for pt in vgrid.get_voxels()], dtype=np.float64)
    if coords.size == 0:
        return np.asarray(norm_verts, dtype=np.float32).copy(), float(voxel_size)
    voxel_pc = (np.asarray(vgrid.origin, dtype=np.float64) + (coords + 0.5) * voxel_size).astype(np.float32)
    return voxel_pc, float(voxel_size)


def apply_welded_voxel_postprocess(
    asset: Any,
    voxel_skin_fn: Any,
    *,
    resolution: int = 196,
    tol_ratio: float = 1e-5,
    voxel_builder: Any | None = None,
) -> dict[str, Any]:
    """
    Apply scale-invariant, seam-welded `voxel_skin` anti-bleed filtering:
      1. Welds coincident UV/normal-split seam vertices so upstream `voxel_skin`'s `0 < dist`
         check cannot leave seam duplicates disconnected on separate UV islands.
      2. Jointly normalizes welded vertices and joints into `[-1, 1]` so `mode='square'` distance
         falloff is independent of asset world scale (meters vs normalized space).
      3. Uses world-space voxel centers (`origin + (grid_index + 0.5) * voxel_size`) with proper
         per-axis bounding extent (`axis=0`), fixing upstream's integer `voxel.coords` bug.
    """
    raw_skin = np.asarray(asset.skin, dtype=np.float32)
    orig_verts = np.asarray(asset.vertices, dtype=np.float32)
    orig_faces = np.asarray(asset.faces, dtype=np.int32)
    joints = np.asarray(asset.joints, dtype=np.float32)

    welded_verts, welded_faces, inverse_map, num_groups = weld_coincident_vertices(
        orig_verts, orig_faces, tol_ratio=tol_ratio
    )
    if welded_faces is None or len(welded_faces) == 0:
        return {
            "applied": False,
            "reason": "no_valid_faces_after_weld",
            "orig_verts": int(len(orig_verts)),
            "welded_verts": int(len(welded_verts)),
            "welded_seam_groups": num_groups,
        }

    # Jointly normalize welded vertices and joints into [-1, 1] using mesh bounding box
    v_min = welded_verts.min(axis=0).astype(np.float64)
    v_max = welded_verts.max(axis=0).astype(np.float64)
    center = 0.5 * (v_min + v_max)
    half_span = max(0.5 * float(np.max(v_max - v_min)), 1e-6)
    norm_verts = ((welded_verts.astype(np.float64) - center) / half_span).astype(np.float32)
    norm_joints = ((joints.astype(np.float64) - center) / half_span).astype(np.float32)

    builder = voxel_builder or _build_open3d_voxel_pc
    grid_pc, voxel_size = builder(norm_verts, welded_faces, resolution=resolution)

    welded_vskin = np.asarray(
        voxel_skin_fn(
            grid=0,
            grid_coords=grid_pc,
            joints=norm_joints,
            vertices=norm_verts,
            faces=welded_faces,
            mode="square",
            voxel_size=voxel_size,
        ),
        dtype=np.float32,
    )
    unpacked_vskin = welded_vskin[inverse_map]

    combined = raw_skin * unpacked_vskin
    row_sums = combined.sum(axis=1, keepdims=True)
    valid_rows = row_sums[:, 0] > 1e-12
    normalized = np.empty_like(combined)
    normalized[valid_rows] = combined[valid_rows] / row_sums[valid_rows]
    if not np.all(valid_rows):
        raw_sums = raw_skin[~valid_rows].sum(axis=1, keepdims=True)
        normalized[~valid_rows] = np.where(raw_sums > 1e-12, raw_skin[~valid_rows] / np.maximum(raw_sums, 1e-12), unpacked_vskin[~valid_rows])

    asset.skin = normalized
    return {
        "applied": True,
        "orig_verts": int(len(orig_verts)),
        "welded_verts": int(len(welded_verts)),
        "welded_seam_groups": num_groups,
        "voxel_count": int(len(grid_pc)),
        "voxel_size_norm": round(float(voxel_size), 6),
    }


def align_predicted_skin_to_original_skeleton(
    original_asset: Any,
    predicted_asset: Any,
    *,
    model_input_asset: Any | None = None,
    max_influences: int = 4,
) -> tuple[Any, dict[str, Any]]:
    """
    Patch #2 (`mode="skin_only"`): Preserve 100% of the input asset's exact skeleton
    (`joint_names`, `parents`, `lengths`, `matrix_local`, `matrix_basis`, `matrix_world`,
    `armature_name`) without 256-level quantization drift, transferring only the predicted
    skin weights aligned to original joint column order.
    """
    if getattr(original_asset, "parents", None) is None or getattr(original_asset, "matrix_local", None) is None:
        raise ValueError("skin_only mode requires an input asset with an existing skeleton (parents and matrix_local).")
    if getattr(predicted_asset, "skin", None) is None:
        raise ValueError("Predicted asset contains no skinning weights.")

    preserved = original_asset.copy()
    orig_j = int(len(preserved.parents))
    orig_names = list(preserved.joint_names) if preserved.joint_names is not None else [f"bone_{i}" for i in range(orig_j)]
    preserved.joint_names = orig_names

    pred_skin = np.asarray(predicted_asset.skin, dtype=np.float32)
    pred_j = int(pred_skin.shape[1])

    # Align vertex rows (direct 1:1 if vertex count matches; k-NN in normalized space otherwise)
    orig_verts = np.asarray(preserved.vertices, dtype=np.float32)
    n_orig = int(orig_verts.shape[0])
    if pred_skin.shape[0] == n_orig:
        vert_aligned_skin = pred_skin.copy()
        vertex_mapping = "direct"
    else:
        from scipy.spatial import cKDTree

        pred_verts = np.asarray(predicted_asset.vertices, dtype=np.float32)
        tree = cKDTree(_normalize_points_unit(pred_verts))
        _, nn_idx = tree.query(_normalize_points_unit(orig_verts), k=1)
        vert_aligned_skin = pred_skin[nn_idx]
        vertex_mapping = "knn_fallback"

    # Align joint columns by name (exact or subset, e.g. 52 deform bones -> 53-bone rig with non-deform Root)
    # or fall back to normalized joint-position matching when counts differ / names are unavailable.
    model_names = (
        list(model_input_asset.joint_names)
        if (model_input_asset is not None and getattr(model_input_asset, "joint_names", None) is not None)
        else None
    )
    orig_index_by_name = {name: idx for idx, name in enumerate(orig_names)}
    reordered = False
    column_mapping = "direct"
    unmatched_orig_bones: list[str] = []

    if model_names is not None and len(model_names) == pred_j and all(n in orig_index_by_name for n in model_names):
        if pred_j == orig_j and model_names == orig_names:
            aligned_skin = vert_aligned_skin
        else:
            aligned_skin = np.zeros((n_orig, orig_j), dtype=np.float32)
            mapped_orig_indices: set[int] = set()
            for pred_col, bname in enumerate(model_names):
                dst_col = orig_index_by_name[bname]
                aligned_skin[:, dst_col] += vert_aligned_skin[:, pred_col]
                mapped_orig_indices.add(dst_col)
            reordered = True
            column_mapping = "name_subset" if pred_j != orig_j else "name_reorder"
            unmatched_orig_bones = [orig_names[i] for i in range(orig_j) if i not in mapped_orig_indices]
    elif pred_j == orig_j:
        aligned_skin = vert_aligned_skin
    else:
        # Spatial joint-head fallback (e.g. model dropped root/helper bone during tokenization)
        pred_joints = getattr(predicted_asset, "joints", None)
        orig_joints = getattr(preserved, "joints", None)
        if orig_joints is None and getattr(preserved, "matrix_local", None) is not None:
            orig_joints = np.asarray(preserved.matrix_local, dtype=np.float32)[:, :3, 3]
        if pred_joints is None or orig_joints is None or len(pred_joints) != pred_j or len(orig_joints) != orig_j:
            raise ValueError(
                f"skin_only joint count mismatch: predicted skin has {pred_j} joints, "
                f"original skeleton has {orig_j} joints (and joint names/coordinates could not be aligned)."
            )
        p_norm = _normalize_points_unit(np.asarray(pred_joints, dtype=np.float32))
        o_norm = _normalize_points_unit(np.asarray(orig_joints, dtype=np.float32))
        # Greedy closest-pair 1-to-1 matching in normalized joint space
        dists = np.linalg.norm(p_norm[:, None, :] - o_norm[None, :, :], axis=2)  # (pred_j, orig_j)
        aligned_skin = np.zeros((n_orig, orig_j), dtype=np.float32)
        used_orig: set[int] = set()
        # Sort all (dist, pred_col, orig_col) pairs
        order_pairs = np.argsort(dists, axis=None)
        matched_pred: set[int] = set()
        for flat_idx in order_pairs:
            p_col = int(flat_idx // orig_j)
            o_col = int(flat_idx % orig_j)
            if p_col in matched_pred or o_col in used_orig:
                continue
            aligned_skin[:, o_col] += vert_aligned_skin[:, p_col]
            matched_pred.add(p_col)
            used_orig.add(o_col)
            if len(matched_pred) == pred_j:
                break
        # Any remaining predicted column (if pred_j > orig_j) merges into its closest original joint
        for p_col in range(pred_j):
            if p_col not in matched_pred:
                o_col = int(np.argmin(dists[p_col]))
                aligned_skin[:, o_col] += vert_aligned_skin[:, p_col]
        reordered = True
        column_mapping = "spatial_nearest"
        unmatched_orig_bones = [orig_names[i] for i in range(orig_j) if i not in used_orig]

    preserved.skin = limit_and_normalize_skin(aligned_skin, max_influences=max_influences)

    return preserved, {
        "skeleton_preserved": True,
        "joint_count": orig_j,
        "predicted_joint_count": pred_j,
        "reordered_columns": reordered,
        "column_mapping": column_mapping,
        "unmatched_original_bones": unmatched_orig_bones,
        "vertex_mapping": vertex_mapping,
    }


def inspect_glb_integrity(filepath: Path) -> dict[str, Any]:
    """
    Parse a binary `.glb` JSON chunk directly (zero Blender dependency) to count
    materials, textures, images, UV layers (`TEXCOORD_*`), skins, joints, and bone names.
    """
    p = Path(filepath)
    if not p.is_file():
        return {"ok": False, "error": f"File not found: {p}"}
    if p.suffix.lower() != ".glb":
        return {"ok": False, "skipped": True, "reason": f"Non-GLB format: {p.suffix}"}

    raw = p.read_bytes()
    if len(raw) < 20:
        return {"ok": False, "error": "GLB file too small"}

    magic, version, _total_len = struct.unpack_from("<4sII", raw, 0)
    if magic != b"glTF":
        return {"ok": False, "error": f"Invalid GLB magic: {magic!r}"}

    chunk_len, chunk_type = struct.unpack_from("<II", raw, 12)
    if chunk_type != 0x4E4F534A:  # b"JSON"
        return {"ok": False, "error": f"First GLB chunk is not JSON (type=0x{chunk_type:08x})"}

    gltf = json.loads(raw[20 : 20 + chunk_len].decode("utf-8"))
    materials = gltf.get("materials") or []
    textures = gltf.get("textures") or []
    images = gltf.get("images") or []
    meshes = gltf.get("meshes") or []
    skins = gltf.get("skins") or []
    nodes = gltf.get("nodes") or []

    uv_sets: set[str] = set()
    has_joints_attr = False
    has_weights_attr = False
    for mesh in meshes:
        for prim in mesh.get("primitives") or []:
            attrs = prim.get("attributes") or {}
            for attr_name in attrs:
                if attr_name.startswith("TEXCOORD_"):
                    uv_sets.add(attr_name)
                elif attr_name.startswith("JOINTS_"):
                    has_joints_attr = True
                elif attr_name.startswith("WEIGHTS_"):
                    has_weights_attr = True

    bone_names: list[str] = []
    joint_count = 0
    if skins:
        joint_indices = skins[0].get("joints") or []
        joint_count = len(joint_indices)
        for jidx in joint_indices:
            if 0 <= int(jidx) < len(nodes):
                bone_names.append(str(nodes[int(jidx)].get("name") or f"node_{jidx}"))

    return {
        "ok": True,
        "gltf_version": int(version),
        "materials_count": len(materials),
        "textures_count": len(textures),
        "images_count": len(images),
        "uv_layers_count": len(uv_sets),
        "uv_layers": sorted(uv_sets),
        "mesh_count": len(meshes),
        "skin_count": len(skins),
        "joint_count": joint_count,
        "bone_names": bone_names,
        "has_skin_attributes": bool(has_joints_attr and has_weights_attr),
    }


def compare_integrity(before: dict[str, Any], after: dict[str, Any], *, preserve_textures: bool) -> list[str]:
    """Compare pre/post GLB integrity metrics and emit warnings if materials, textures, or UVs dropped."""
    warnings: list[str] = []
    if not preserve_textures or not before.get("ok") or not after.get("ok"):
        return warnings

    for key, label in (
        ("materials_count", "materials"),
        ("textures_count", "textures"),
        ("images_count", "images"),
        ("uv_layers_count", "UV layers"),
    ):
        b_val = int(before.get(key) or 0)
        a_val = int(after.get(key) or 0)
        if b_val > 0 and a_val < b_val:
            warnings.append(
                f"Exported GLB lost {label}: before={b_val}, after={a_val} (preserve_textures=True)."
            )
    return warnings


def build_rig_manifest(
    *,
    engine: str,
    mode: str,
    requested_skeleton_cls: str,
    effective_skeleton_cls: str | None,
    attention_backend: str,
    preserve_textures: bool,
    voxel_postprocess: bool,
    max_influences: int,
    seed: int,
    input_path: Path,
    output_glb: Path,
    output_fbx: Path | None,
    bone_names: list[str],
    integrity_before: dict[str, Any],
    integrity_after: dict[str, Any],
    elapsed_s: float,
    peak_vram_mib: float | None,
    warnings: list[str],
    candidates: list[dict[str, Any]] | None = None,
    skin_only_meta: dict[str, Any] | None = None,
    postprocess_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build structured `<prefix>_rig_manifest.json` payload."""
    has_textures = bool(
        (integrity_after.get("textures_count") or 0) > 0
        or (integrity_after.get("images_count") or 0) > 0
    )
    payload: dict[str, Any] = {
        "ok": True,
        "engine": engine,
        "mode": mode,
        "skeleton_cls": effective_skeleton_cls,
        "requested_skeleton_cls": requested_skeleton_cls,
        "attention_backend": attention_backend,
        "preserve_textures": bool(preserve_textures),
        "voxel_postprocess": bool(voxel_postprocess),
        "max_influences": int(max_influences),
        "seed": int(seed),
        "input_path": str(input_path),
        "output_glb": str(output_glb),
        "output_glb_remote": str(output_glb).lstrip("/"),
        "output_fbx": str(output_fbx) if output_fbx else None,
        "output_fbx_remote": str(output_fbx).lstrip("/") if output_fbx else None,
        "joint_count": len(bone_names),
        "bone_names": list(bone_names),
        "has_textures": has_textures,
        "integrity": {
            "before": integrity_before,
            "after": integrity_after,
        },
        "elapsed_s": round(float(elapsed_s), 3),
        "peak_vram_mib": round(float(peak_vram_mib), 2) if peak_vram_mib is not None else None,
        "warnings": list(warnings),
    }
    if candidates is not None:
        payload["candidates"] = candidates
    if skin_only_meta is not None:
        payload["skin_only_meta"] = skin_only_meta
    if postprocess_meta is not None:
        payload["postprocess_meta"] = postprocess_meta
    return payload


# ---------------------------------------------------------------------------
# Runtime helpers (executed on Colab GPU host)
# ---------------------------------------------------------------------------

class BpyServerManager:
    """Context manager managing `SkinTokens/bpy_server.py` lifecycle with guaranteed process-group cleanup."""

    def __init__(
        self,
        repo_dir: Path,
        *,
        port: int = 59876,
        startup_timeout_s: float = 45.0,
        prefer_flash: bool = True,
    ) -> None:
        self.repo_dir = Path(repo_dir)
        self.port = int(port)
        self.startup_timeout_s = float(startup_timeout_s)
        self.prefer_flash = bool(prefer_flash)
        self.proc: subprocess.Popen[bytes] | None = None

    def build_launch_cmd(self) -> list[str]:
        """Launch `src.server.bpy_server.run()` with `sdpa_shim` installed before SkinTokens imports."""
        boot_code = (
            f"import sys; "
            f"sys.path.insert(0, {str(SCRIPT_DIR)!r}); "
            f"sys.path.insert(0, {str(self.repo_dir)!r}); "
            f"import sdpa_shim; "
            f"sdpa_shim.ensure_attention_backend(prefer_flash={self.prefer_flash!r}); "
            f"from src.server.bpy_server import run; "
            f"run()"
        )
        return [sys.executable, "-c", boot_code]

    def __enter__(self) -> "BpyServerManager":
        import requests

        script = self.repo_dir / "bpy_server.py"
        if not script.is_file():
            raise FileNotFoundError(f"SkinTokens bpy_server.py not found: {script}")

        popen_kwargs: dict[str, Any] = {
            "args": self.build_launch_cmd(),
            "cwd": str(self.repo_dir),
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.PIPE,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            popen_kwargs["start_new_session"] = True

        self.proc = subprocess.Popen(**popen_kwargs)
        deadline = time.monotonic() + self.startup_timeout_s
        url = f"http://127.0.0.1:{self.port}/ping"
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                err_txt = ""
                if self.proc.stderr is not None:
                    err_txt = self.proc.stderr.read().decode("utf-8", errors="replace")[-1000:]
                raise RuntimeError(f"bpy_server.py exited prematurely (rc={self.proc.returncode}): {err_txt}")
            try:
                r = requests.get(url, timeout=1.5)
                if r.status_code == 200:
                    return self
            except Exception:
                pass
            time.sleep(0.4)

        self.close()
        raise RuntimeError(f"bpy_server.py did not become ready on port {self.port} within {self.startup_timeout_s}s.")

    def close(self) -> None:
        proc = self.proc
        self.proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                if os.name == "nt":
                    proc.terminate()
                else:
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    if os.name == "nt":
                        proc.kill()
                    else:
                        try:
                            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    proc.wait(timeout=2.0)
        except Exception:
            pass
        finally:
            if proc.stderr is not None:
                try:
                    proc.stderr.close()
                except Exception:
                    pass

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _post_bpy_payload(endpoint: str, payload: Any, *, server_url: str = "http://127.0.0.1:59876") -> Any:
    import requests
    from src.server.spec import bytes_to_object, object_to_bytes  # type: ignore

    payload_path = None
    try:
        with tempfile.NamedTemporaryFile(prefix=f"colab_rig_{endpoint}_", suffix=".pt", delete=False) as f:
            f.write(object_to_bytes(payload))
            payload_path = f.name
        resp = requests.post(
            f"{server_url.rstrip('/')}/{endpoint.lstrip('/')}",
            data=object_to_bytes({"payload_path": payload_path}),
            timeout=300,
        )
        resp.raise_for_status()
        res = bytes_to_object(resp.content)
        if isinstance(res, dict) and res.get("error") is not None:
            raise RuntimeError(res.get("traceback") or res["error"])
        return res
    finally:
        if payload_path is not None:
            try:
                os.remove(payload_path)
            except OSError:
                pass


def _load_original_asset_via_bpy_server(input_path: Path, *, server_url: str = "http://127.0.0.1:59876") -> Any:
    import requests
    from src.server.spec import bytes_to_object, object_to_bytes  # type: ignore

    resp = requests.get(
        f"{server_url.rstrip('/')}/load",
        data=object_to_bytes(str(input_path)),
        timeout=180,
    )
    resp.raise_for_status()
    res = bytes_to_object(resp.content)
    if isinstance(res, dict) and res.get("error") is not None:
        raise RuntimeError(res.get("traceback") or res["error"])
    if isinstance(res, str):
        raise RuntimeError(f"bpy_server /load failed: {res}")
    return res


def export_skin_only_preserving_original_rig(
    target_path: Path,
    preserved_asset: Any,
    export_glb_path: Path,
    *,
    export_fbx_path: Path | None = None,
    max_influences: int = 4,
) -> None:
    """
    Export a `skin_only` result directly via `bpy`, keeping the exact original Armature
    (bone heads, tails, rolls, hierarchy, matrix_local), meshes, materials, packed PBR
    textures, and UVs untouched while cleanly replacing all vertex groups with top-K
    normalized AI skinning weights.
    """
    import bpy  # type: ignore
    from src.rig_package.parser.bpy import clean_bpy, get_armature, load as bpy_load  # type: ignore

    clean_bpy()
    bpy_load(filepath=str(target_path))
    gltf_unused = bpy.data.collections.get("glTF_not_exported")
    if gltf_unused is not None:
        for obj in list(gltf_unused.objects):
            bpy.data.objects.remove(obj, do_unlink=True)

    armature = get_armature()
    if armature is None:
        raise RuntimeError(f"Expected armature in {target_path} for skin_only export, found none.")

    mesh_objs = [obj for obj in bpy.data.objects if obj.type == "MESH"]
    if not mesh_objs:
        raise RuntimeError(f"No mesh objects found in {target_path}.")

    joint_names = list(preserved_asset.joint_names or [b.name for b in armature.pose.bones])
    skin_full = limit_and_normalize_skin(preserved_asset.skin, max_influences=max_influences)

    v_offset = 0
    for ob in mesh_objs:
        n_v = len(ob.data.vertices)
        v_slice = skin_full[v_offset : v_offset + n_v]
        v_offset += n_v

        # Clear every existing vertex group completely (fixes upstream range(990) bug)
        ob.vertex_groups.clear()
        vgroups = [ob.vertex_groups.new(name=bname) for bname in joint_names]

        for v_idx in range(n_v):
            row = v_slice[v_idx]
            nz = np.nonzero(row > 0.0)[0]
            for j_idx in nz:
                vgroups[int(j_idx)].add([v_idx], float(row[j_idx]), "REPLACE")

        # Ensure armature modifier is linked cleanly to the preserved armature
        arm_mod = next((m for m in ob.modifiers if m.type == "ARMATURE"), None)
        if arm_mod is None:
            arm_mod = ob.modifiers.new(name="Armature", type="ARMATURE")
        arm_mod.object = armature
        if ob.parent is None:
            ob.parent = armature

    export_glb_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=str(export_glb_path), export_format="GLB")
    if export_fbx_path is not None:
        export_fbx_path.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.export_scene.fbx(
            filepath=str(export_fbx_path),
            check_existing=False,
            add_leaf_bones=False,
            path_mode="COPY",
            embed_textures=True,
            mesh_smooth_type="FACE",
        )
    clean_bpy()


def _release_cuda_memory() -> None:
    gc.collect()
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except Exception:
        pass


def cmd_doctor(args: argparse.Namespace) -> dict[str, Any]:
    env = bootstrap_rig.check_environment(repo_dir=args.repo_dir)
    ckpt_path = args.repo_dir / args.model_ckpt
    cls_info = introspect_checkpoint_cls(ckpt_path) if env["weights_ready"] else {
        "available": False,
        "supported_cls": [],
        "cls_token_id": {},
        "source": "weights_missing",
    }
    disk = shutil.disk_usage("/content" if Path("/content").exists() else ".")
    return {
        "ok": bool(env["ready"]),
        "ready": bool(env["ready"]),
        "deps_ready": bool(env["deps_ready"]),
        "repo_ready": bool(env["repo_ready"]),
        "weights_ready": bool(env["weights_ready"]),
        "engine": DEFAULT_ENGINE,
        "python": env["python"],
        "executable": env["executable"],
        "disk_free_gb": round(disk.free / (1024**3), 2),
        "gpu": env["gpu"],
        "attention_backend": env["attention_backend"],
        "flash_attn_installed": env["flash_attn_installed"],
        "packages": env["packages"],
        "missing_packages": env["missing_packages"],
        "checkpoint_cls": cls_info,
        "supported_cls": cls_info.get("supported_cls", []),
    }


def _seed_everything(seed: int) -> None:
    import random
    import torch  # type: ignore

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cmd_run(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    input_path = Path(args.input).resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input mesh not found: {input_path}")
    if not SAFE_PREFIX_RE.match(args.prefix):
        raise ValueError(f"Invalid --prefix {args.prefix!r}; must match {SAFE_PREFIX_RE.pattern}")

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_dir = Path(args.repo_dir).resolve()
    ckpt_path = repo_dir / args.model_ckpt
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"SkinTokens checkpoint not found: {ckpt_path}")

    seeds = parse_seeds(args.seed, args.seeds)
    integrity_before = inspect_glb_integrity(input_path)

    # Configure attention backend BEFORE importing SkinTokens modules
    attn_info = sdpa_shim.ensure_attention_backend(prefer_flash=not args.no_flash_attn)
    attention_backend = str(attn_info["backend"])

    cls_meta = introspect_checkpoint_cls(ckpt_path)
    effective_cls, warnings = resolve_skeleton_cls(args.skeleton_cls, cls_meta.get("supported_cls"))

    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))

    orig_cwd = os.getcwd()
    os.chdir(str(repo_dir))
    model = None
    peak_vram_mib: float | None = None
    candidates_out: list[dict[str, Any]] = []

    try:
        import torch  # type: ignore
        from torch import Tensor  # type: ignore
        from src.data.dataset import DatasetConfig, RigDatasetModule  # type: ignore
        from src.data.transform import Transform  # type: ignore
        from src.data.vertex_group import voxel_skin  # type: ignore
        from src.server.spec import get_model  # type: ignore
        from src.tokenizer.parse import get_tokenizer  # type: ignore

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        model = get_model(str(ckpt_path), hf_path=None)
        tokenizer = get_tokenizer(**model.tokenizer_config)
        transform = Transform.parse(**model.transform_config["predict_transform"])

        cls_key = effective_cls or "articulation"
        datapath = {
            "data_name": None,
            "loader": "bpy_server",
            "filepaths": {cls_key: [str(input_path)]},
        }
        dataset_config = DatasetConfig.parse(
            shuffle=False,
            batch_size=1,
            num_workers=0,
            pin_memory=False,
            persistent_workers=False,
            datapath=datapath,
        ).split_by_cls()

        module = RigDatasetModule(
            predict_dataset_config=dataset_config,
            predict_transform=transform,
            tokenizer=tokenizer,
            process_fn=model._process_fn,
        )

        # Load data & run inference under guaranteed BpyServerManager cleanup
        preserved_export_queue: list[tuple[Any, Path, Path | None]] = []
        primary_skin_only_meta: dict[str, Any] | None = None
        primary_postprocess_meta: dict[str, Any] | None = None
        with BpyServerManager(repo_dir, prefer_flash=not args.no_flash_attn) as _srv:
            original_asset = None
            if args.mode == "skin_only":
                original_asset = _load_original_asset_via_bpy_server(input_path)
                if original_asset.parents is None or original_asset.matrix_local is None:
                    raise ValueError(
                        f"Input asset {input_path.name} has no skeleton; mode='skin_only' requires an existing armature."
                    )

            dataloader = module.predict_dataloader()[cls_key]
            batches = list(dataloader)
            if not batches:
                raise RuntimeError(f"Failed to load input mesh via SkinTokens dataloader: {input_path}")
            base_batch = batches[0]

            for idx, cur_seed in enumerate(seeds):
                _seed_everything(cur_seed)
                device = "cuda" if torch.cuda.is_available() else "cpu"
                batch = {
                    k: v.to(device) if isinstance(v, Tensor) else v
                    for k, v in base_batch.items()
                }
                if args.mode == "full":
                    batch.pop("skeleton_tokens", None)
                    batch.pop("skeleton_mask", None)

                batch["generate_kwargs"] = dict(
                    max_length=2048,
                    top_k=int(args.top_k),
                    top_p=float(args.top_p),
                    temperature=float(args.temperature),
                    repetition_penalty=float(args.repetition_penalty),
                    num_return_sequences=1,
                    num_beams=int(args.num_beams),
                    do_sample=True,
                )

                if args.mode == "skin_only" and "skeleton_tokens" in batch and "skeleton_mask" in batch:
                    mask = batch["skeleton_mask"][0] == 1
                    skeleton_tokens = batch["skeleton_tokens"][0][mask].cpu().numpy()
                else:
                    skeleton_tokens = None

                preds = model.predict_step(
                    batch,
                    no_cls=(effective_cls is None),
                    skeleton_tokens=[skeleton_tokens] if skeleton_tokens is not None else None,
                    make_asset=True,
                )["results"]
                pred_res = preds[0]
                asset = pred_res.asset
                if asset is None:
                    raise RuntimeError(f"TokenRig returned no asset for seed={cur_seed}")

                cur_skin_meta: dict[str, Any] | None = None
                if args.mode == "skin_only":
                    model_input_asset = batch["model_input"][0].asset
                    asset, cur_skin_meta = align_predicted_skin_to_original_skeleton(
                        original_asset,
                        asset,
                        model_input_asset=model_input_asset,
                        max_influences=0 if args.voxel_postprocess else args.max_influences,
                    )
                    if idx == 0:
                        primary_skin_only_meta = cur_skin_meta
                else:
                    # Patch #1: backfill joint_names from detokenize_output
                    apply_joint_names_patch(asset, pred_res.detokenize_output)

                cur_post_meta: dict[str, Any] = {"voxel_postprocess": bool(args.voxel_postprocess)}
                if args.voxel_postprocess:
                    cur_post_meta.update(
                        apply_welded_voxel_postprocess(
                            asset,
                            voxel_skin,
                            resolution=196,
                        )
                    )

                asset.skin, synced_groups = sync_coincident_vertex_weights(asset.vertices, asset.skin)
                cur_post_meta["synced_coincident_groups"] = synced_groups
                if idx == 0:
                    primary_postprocess_meta = cur_post_meta

                asset.skin = limit_and_normalize_skin(asset.skin, max_influences=args.max_influences)

                stem_suffix = f"_s{cur_seed}" if len(seeds) > 1 else ""
                out_glb = out_dir / f"{args.prefix}{stem_suffix}_rigged.glb"
                out_fbx = (out_dir / f"{args.prefix}{stem_suffix}_skeleton.fbx") if args.export_fbx else None

                if args.mode == "skin_only" and args.preserve_textures:
                    preserved_export_queue.append((asset, out_glb, out_fbx))
                elif args.preserve_textures:
                    res_tr = _post_bpy_payload(
                        "transfer",
                        dict(
                            source_asset=asset,
                            target_path=str(input_path),
                            export_path=str(out_glb),
                            group_per_vertex=int(args.max_influences),
                        ),
                    )
                    if res_tr != "ok":
                        raise RuntimeError(f"bpy_server /transfer failed: {res_tr}")
                    if out_fbx is not None:
                        res_fbx = _post_bpy_payload(
                            "export",
                            dict(asset=asset, filepath=str(out_fbx), group_per_vertex=int(args.max_influences)),
                        )
                        if res_fbx != "ok":
                            raise RuntimeError(f"bpy_server FBX export failed: {res_fbx}")
                else:
                    res_ex = _post_bpy_payload(
                        "export",
                        dict(asset=asset, filepath=str(out_glb), group_per_vertex=int(args.max_influences)),
                    )
                    if res_ex != "ok":
                        raise RuntimeError(f"bpy_server /export failed: {res_ex}")
                    if out_fbx is not None:
                        res_fbx = _post_bpy_payload(
                            "export",
                            dict(asset=asset, filepath=str(out_fbx), group_per_vertex=int(args.max_influences)),
                        )
                        if res_fbx != "ok":
                            raise RuntimeError(f"bpy_server FBX export failed: {res_fbx}")

                candidates_out.append(
                    {
                        "index": idx,
                        "seed": cur_seed,
                        "output_glb": str(out_glb),
                        "output_glb_remote": str(out_glb).lstrip("/"),
                        "output_fbx": str(out_fbx) if out_fbx else None,
                        "output_fbx_remote": str(out_fbx).lstrip("/") if out_fbx else None,
                        "joint_count": int(asset.J),
                        "bone_names": list(asset.joint_names or []),
                    }
                )

        # Perform direct in-process `bpy` exports for `skin_only` + `preserve_textures` AFTER bpy_server closes
        for asset_item, glb_path, fbx_path in preserved_export_queue:
            export_skin_only_preserving_original_rig(
                input_path,
                asset_item,
                glb_path,
                export_fbx_path=fbx_path,
                max_influences=args.max_influences,
            )

        # For multi-seed runs, also copy candidate #0 to the canonical `<prefix>_rigged.glb`
        primary_glb = out_dir / f"{args.prefix}_rigged.glb"
        primary_fbx = (out_dir / f"{args.prefix}_skeleton.fbx") if args.export_fbx else None
        if len(seeds) > 1 and candidates_out:
            shutil.copy2(candidates_out[0]["output_glb"], primary_glb)
            if primary_fbx is not None and candidates_out[0].get("output_fbx"):
                shutil.copy2(candidates_out[0]["output_fbx"], primary_fbx)

        if torch.cuda.is_available():
            peak_vram_mib = torch.cuda.max_memory_allocated() / (1024 * 1024)

        integrity_after = inspect_glb_integrity(primary_glb)
        warnings.extend(compare_integrity(integrity_before, integrity_after, preserve_textures=args.preserve_textures))

        primary_bones = candidates_out[0]["bone_names"] if candidates_out else integrity_after.get("bone_names", [])
        elapsed_s = time.perf_counter() - t0

        manifest = build_rig_manifest(
            engine=args.engine,
            mode=args.mode,
            requested_skeleton_cls=args.skeleton_cls,
            effective_skeleton_cls=effective_cls,
            attention_backend=attention_backend,
            preserve_textures=args.preserve_textures,
            voxel_postprocess=args.voxel_postprocess,
            max_influences=args.max_influences,
            seed=seeds[0],
            input_path=input_path,
            output_glb=primary_glb,
            output_fbx=primary_fbx,
            bone_names=primary_bones,
            integrity_before=integrity_before,
            integrity_after=integrity_after,
            elapsed_s=elapsed_s,
            peak_vram_mib=peak_vram_mib,
            warnings=warnings,
            candidates=candidates_out if len(seeds) > 1 else None,
            skin_only_meta=primary_skin_only_meta,
            postprocess_meta=primary_postprocess_meta,
        )
        manifest_path = out_dir / f"{args.prefix}_rig_manifest.json"
        manifest["manifest_remote"] = str(manifest_path).lstrip("/")
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        return manifest
    finally:
        os.chdir(orig_cwd)
        del model
        _release_cuda_memory()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Colab cloud auto-rigging & neural skinning runner (SkinTokens).")
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Inspect runtime venv, GPU/VRAM, dependencies, weights, and checkpoint cls.")
    p_doc.add_argument("--repo-dir", type=Path, default=DEFAULT_REPO_DIR)
    p_doc.add_argument("--model-ckpt", type=str, default=DEFAULT_MODEL_CKPT)

    p_run = sub.add_parser("run", help="Run auto-rigging or skin-only neural skinning on a 3D mesh.")
    p_run.add_argument("--input", type=Path, required=True, help="Input .glb/.fbx/.obj mesh path.")
    p_run.add_argument("--out-dir", type=Path, required=True, help="Output directory for rigged GLB and manifest.")
    p_run.add_argument("--prefix", type=str, required=True, help="Output filename prefix.")
    p_run.add_argument("--engine", choices=VALID_ENGINES, default=DEFAULT_ENGINE)
    p_run.add_argument("--mode", choices=VALID_MODES, default="full")
    p_run.add_argument("--skeleton-cls", choices=VALID_SKELETON_CLS, default="auto")
    p_run.add_argument(
        "--preserve-textures",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Transfer rig back to original mesh to preserve UV and PBR textures (default: True).",
    )
    p_run.add_argument(
        "--voxel-postprocess",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply voxel_skin anti-bleed filtering (default: True).",
    )
    p_run.add_argument("--max-influences", type=int, default=4, help="Max bone weights per vertex (default: 4).")
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--seeds", type=str, default=None, help="Optional comma-separated seed list, e.g. '42,101,202'.")
    p_run.add_argument("--num-beams", type=int, default=10)
    p_run.add_argument("--top-k", type=int, default=5)
    p_run.add_argument("--top-p", type=float, default=0.95)
    p_run.add_argument("--temperature", type=float, default=1.0)
    p_run.add_argument("--repetition-penalty", type=float, default=2.0)
    p_run.add_argument("--export-fbx", action="store_true", help="Also export <prefix>_skeleton.fbx.")
    p_run.add_argument("--repo-dir", type=Path, default=DEFAULT_REPO_DIR)
    p_run.add_argument("--model-ckpt", type=str, default=DEFAULT_MODEL_CKPT)
    p_run.add_argument("--no-flash-attn", action="store_true", help="Force PyTorch SDPA shim backend.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.command == "doctor":
        out = cmd_doctor(args)
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0 if out["ok"] else 1
    if args.command == "run":
        out = cmd_run(args)
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
