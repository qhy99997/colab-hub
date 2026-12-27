"""
Pure-CPU transparent PNG hygiene (Alpha Hygiene) and 4-view turnaround preflight inspection.

Uses Pillow + NumPy with optional SciPy acceleration (`scipy.ndimage`) and an exact pure-NumPy
fallback so it works identically on both local Windows hosts and Colab runtimes with zero new
PyPI dependencies and zero GPU VRAM overhead.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image

try:
    from scipy import ndimage as _scipy_ndimage  # type: ignore
except Exception:  # pragma: no cover - optional acceleration
    _scipy_ndimage = None


def has_real_alpha(path: Path | str, *, opaque_cutoff: int = 250) -> bool:
    """Return True if a PNG file has an alpha channel with transparent pixels (< opaque_cutoff)."""
    p = Path(path)
    if p.suffix.lower() != ".png" or not p.exists():
        return False
    with Image.open(p) as im:
        if "A" not in im.getbands():
            return False
        lo, _hi = im.getchannel("A").getextrema()
        return int(lo) < int(opaque_cutoff)


def _label_components_8_numpy(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """
    Exact 8-connected component labeling using row Run-Length Encoding + Union-Find.
    Fast even on 2048x2048 masks without SciPy.
    """
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    if not mask.any():
        return labels, 0

    parent: list[int] = [0]
    next_id = 1

    def _find(x: int) -> int:
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            nxt = parent[x]
            parent[x] = root
            x = nxt
        return root

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    prev_runs: list[tuple[int, int, int]] = []  # (start_col, end_col_excl, label)
    row_runs_all: list[list[tuple[int, int, int]]] = []

    for y in range(h):
        row = mask[y]
        if not row.any():
            prev_runs = []
            row_runs_all.append([])
            continue
        padded = np.empty(w + 2, dtype=np.int8)
        padded[0] = 0
        padded[1 : w + 1] = row.view(np.int8)
        padded[w + 1] = 0
        diffs = np.diff(padded)
        starts = np.flatnonzero(diffs == 1)
        ends = np.flatnonzero(diffs == -1)

        cur_runs: list[tuple[int, int, int]] = []
        p_idx = 0
        n_prev = len(prev_runs)
        for s_np, e_np in zip(starts, ends):
            s, e = int(s_np), int(e_np)
            # 8-connectivity overlaps previous run if [ps, pe) intersects [s - 1, e + 1), i.e., pe > s - 1 and ps < e + 1
            while p_idx < n_prev and prev_runs[p_idx][1] <= s - 1:
                p_idx += 1
            j = p_idx
            assigned = 0
            while j < n_prev and prev_runs[j][0] < e + 1:
                plab = prev_runs[j][2]
                if assigned == 0:
                    assigned = _find(plab)
                else:
                    _union(assigned, plab)
                j += 1
            if assigned == 0:
                assigned = next_id
                parent.append(next_id)
                next_id += 1
            cur_runs.append((s, e, assigned))
            # Backtrack p_idx slightly because next run might also touch the last overlapping prev_run
            if j > p_idx:
                p_idx = j - 1

        prev_runs = cur_runs
        row_runs_all.append(cur_runs)

    # Flatten Union-Find into contiguous 1..K IDs
    remap = np.zeros(next_id, dtype=np.int32)
    cur_final = 0
    for i in range(1, next_id):
        r = _find(i)
        if remap[r] == 0:
            cur_final += 1
            remap[r] = cur_final
        remap[i] = remap[r]

    for y, runs in enumerate(row_runs_all):
        for s, e, lab in runs:
            labels[y, s:e] = int(remap[lab])

    return labels, cur_final


def _label_components_8(mask: np.ndarray, *, backend: str = "auto") -> tuple[np.ndarray, int, str]:
    use_scipy = (backend == "scipy") or (backend == "auto" and _scipy_ndimage is not None)
    if use_scipy and _scipy_ndimage is not None:
        structure = np.ones((3, 3), dtype=np.int32)
        labeled, count = _scipy_ndimage.label(mask, structure=structure)
        return labeled.astype(np.int32, copy=False), int(count), "scipy"
    labeled, count = _label_components_8_numpy(mask)
    return labeled, count, "numpy"


def _decontaminate_edges_numpy(rgb: np.ndarray, opaque: np.ndarray, edge: np.ndarray, max_iters: int = 48) -> np.ndarray:
    """
    Propagate nearest opaque foreground RGB colors outward into semi-transparent edge pixels using
    vectorized 3x3 neighborhood dilation (pure NumPy fallback when SciPy is unavailable).
    """
    out = rgb.copy()
    filled = opaque.copy()
    remaining = edge.copy()
    h, w = filled.shape

    for _ in range(max_iters):
        if not remaining.any():
            break
        # Pad filled & out by 1 pixel on each side
        f_pad = np.pad(filled, ((1, 1), (1, 1)), mode="constant", constant_values=False)
        rgb_pad = np.pad(out.astype(np.float32), ((1, 1), (1, 1), (0, 0)), mode="constant", constant_values=0.0)

        acc = np.zeros((h, w, 3), dtype=np.float32)
        cnt = np.zeros((h, w), dtype=np.float32)
        # Prefer 4-neighbors first via slightly higher weight so cardinal distance stays tighter
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                weight = 1.4 if (dy == 0 or dx == 0) else 1.0
                nb_f = f_pad[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
                if not nb_f.any():
                    continue
                nb_rgb = rgb_pad[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
                w_mask = nb_f.astype(np.float32) * weight
                acc += nb_rgb * w_mask[:, :, None]
                cnt += w_mask

        newly = remaining & (cnt > 0)
        if not newly.any():
            break
        out[newly] = np.clip(np.rint(acc[newly] / cnt[newly, None]), 0, 255).astype(np.uint8)
        filled |= newly
        remaining &= ~newly

    # Fallback for any extremely isolated semi-transparent pixels beyond max_iters
    if remaining.any() and opaque.any():
        mean_rgb = np.rint(rgb[opaque].mean(axis=0)).astype(np.uint8)
        out[remaining] = mean_rgb

    return out


def _decontaminate_edges(
    rgb: np.ndarray,
    opaque: np.ndarray,
    edge: np.ndarray,
    *,
    backend: str = "auto",
) -> tuple[np.ndarray, str]:
    if not opaque.any() or not edge.any():
        return rgb.copy(), ("scipy" if backend != "numpy" and _scipy_ndimage is not None else "numpy")

    use_scipy = (backend == "scipy") or (backend == "auto" and _scipy_ndimage is not None)
    if use_scipy and _scipy_ndimage is not None:
        indices = _scipy_ndimage.distance_transform_edt(~opaque, return_distances=False, return_indices=True)
        out = rgb.copy()
        ny = indices[0][edge]
        nx = indices[1][edge]
        out[edge] = rgb[ny, nx]
        return out, "scipy"

    return _decontaminate_edges_numpy(rgb, opaque, edge), "numpy"


def _bbox_from_mask(mask: np.ndarray) -> list[int] | None:
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def _rgb_mean(rgb: np.ndarray, mask: np.ndarray) -> list[float] | None:
    if not mask.any():
        return None
    vals = rgb[mask].mean(axis=0)
    return [round(float(vals[0]), 2), round(float(vals[1]), 2), round(float(vals[2]), 2)]


def sanitize_transparent_png(
    src_path: Path | str,
    dst_path: Path | str,
    *,
    alpha_threshold: int = 24,
    min_component_ratio: float = 0.015,
    decontaminate: bool = True,
    backend: str = "auto",
) -> dict[str, Any]:
    """
    Clean a transparent RGBA PNG before ComfyUI ingestion:
      1. Zero out low-alpha ghost noise pixels (`0 < alpha < alpha_threshold`).
      2. Remove small isolated connected components whose area < `largest_area * min_component_ratio`
         (e.g. stray dust or turnaround text captions). Set `min_component_ratio=0.0` to retain all parts.
      3. Decontaminate semi-transparent transition edges (`alpha_threshold <= alpha < 250`) by replacing
         blended fringe RGB with the nearest opaque foreground RGB (`alpha >= 250`), and zero RGB on
         fully transparent pixels (`alpha == 0`).
    """
    src = Path(src_path)
    dst = Path(dst_path)
    if not src.exists():
        raise FileNotFoundError(f"Source PNG not found: {src}")

    th = max(1, min(249, int(alpha_threshold)))
    ratio = max(0.0, float(min_component_ratio))

    with Image.open(src) as im:
        rgba = np.array(im.convert("RGBA"), dtype=np.uint8)

    h, w, _ = rgba.shape
    rgb = rgba[:, :, :3].copy()
    alpha = rgba[:, :, 3].copy()

    bbox_before = _bbox_from_mask(alpha > 0)
    ghost_before = int(((alpha > 0) & (alpha < th)).sum())
    edge_before_mask = (alpha >= th) & (alpha < 250)
    opaque_before_mask = alpha >= 250
    edge_rgb_before = _rgb_mean(rgb, edge_before_mask)
    fg_rgb_mean = _rgb_mean(rgb, opaque_before_mask)

    # Step 1: Clear low-alpha ghost pixels
    alpha[alpha < th] = 0

    # Step 2: Filter tiny isolated connected components (floating specks, caption letters)
    fg_mask = alpha >= th
    labeled, comp_before, used_backend = _label_components_8(fg_mask, backend=backend)
    comp_removed = 0
    comp_removed_pixels = 0
    comp_after = comp_before

    if comp_before > 1 and ratio > 0.0:
        counts = np.bincount(labeled.ravel())[1:]
        largest_area = int(counts.max())
        cutoff = largest_area * ratio
        keep_ids = np.flatnonzero(counts >= cutoff) + 1
        keep_lut = np.zeros(comp_before + 1, dtype=bool)
        keep_lut[keep_ids] = True
        drop_mask = fg_mask & (~keep_lut[labeled])
        if drop_mask.any():
            comp_removed_pixels = int(drop_mask.sum())
            alpha[drop_mask] = 0
        comp_after = int(len(keep_ids))
        comp_removed = comp_before - comp_after

    # Step 3: Edge color decontamination & transparent RGB zeroing
    opaque_after = alpha >= 250
    edge_after = (alpha >= th) & (alpha < 250)
    edge_count = int(edge_after.sum())

    if decontaminate and edge_count > 0:
        if opaque_after.any():
            rgb, used_backend = _decontaminate_edges(rgb, opaque_after, edge_after, backend=backend)
        else:
            # No pixel >= 250; keep original RGB on remaining semi-transparent foreground
            pass

    # Zero RGB on fully transparent pixels to prevent bilinear resampling fringes
    rgb[alpha == 0] = 0

    edge_rgb_after = _rgb_mean(rgb, edge_after)
    ghost_after = int(((alpha > 0) & (alpha < th)).sum())
    bbox_after = _bbox_from_mask(alpha > 0)

    out_rgba = np.empty_like(rgba)
    out_rgba[:, :, :3] = rgb
    out_rgba[:, :, 3] = alpha
    dst.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out_rgba, mode="RGBA").save(dst, format="PNG")

    return {
        "src": str(src),
        "dst": str(dst),
        "size": [w, h],
        "alpha_threshold": th,
        "min_component_ratio": ratio,
        "decontaminate": bool(decontaminate),
        "backend": used_backend,
        "ghost_pixels_before": ghost_before,
        "ghost_pixels_after": ghost_after,
        "components_before": comp_before,
        "components_removed": comp_removed,
        "components_removed_pixels": comp_removed_pixels,
        "components_after": comp_after,
        "edge_pixels_decontaminated": edge_count if (decontaminate and opaque_after.any()) else 0,
        "bbox_before": bbox_before,
        "bbox_after": bbox_after,
        "edge_rgb_mean_before": edge_rgb_before,
        "edge_rgb_mean_after": edge_rgb_after,
        "fg_rgb_mean": fg_rgb_mean,
    }


def _foreground_mask_for_inspection(im: Image.Image, alpha_threshold: int) -> tuple[np.ndarray, bool]:
    """Compute foreground boolean mask from alpha channel (if transparent) or corner-color delta (if opaque)."""
    rgba = np.array(im.convert("RGBA"), dtype=np.uint8)
    alpha = rgba[:, :, 3]
    if int(alpha.min()) < 250:
        return alpha >= alpha_threshold, True
    rgb = rgba[:, :, :3].astype(np.int16)
    h, w, _ = rgb.shape
    patch = max(2, min(12, h // 32, w // 32))
    corners = np.concatenate(
        [
            rgb[:patch, :patch].reshape(-1, 3),
            rgb[:patch, -patch:].reshape(-1, 3),
            rgb[-patch:, :patch].reshape(-1, 3),
            rgb[-patch:, -patch:].reshape(-1, 3),
        ],
        axis=0,
    )
    bg = np.median(corners, axis=0)
    diff = np.max(np.abs(rgb - bg[None, None, :]), axis=2)
    return diff > 18, False


def inspect_turnaround_views(
    view_paths: Mapping[str, Path | str] | Sequence[Path | str],
    *,
    alpha_threshold: int = 24,
    edge_margin_px: int = 4,
    height_spread_warn: float = 0.12,
    min_component_ratio: float = 0.015,
    backend: str = "auto",
) -> dict[str, Any]:
    """
    Preflight quality inspection for multi-view / split-2x2 turnaround views.
    Produces non-blocking `warnings` for:
      - Subject height ratio spread > `height_spread_warn` (default 12%) across views.
      - Foreground touching canvas border (`< edge_margin_px`, default 4 px) indicating clipping risk.
      - Lingering tiny isolated connected components (caption letters / dust).
      - Empty views with no detected foreground.
    """
    if isinstance(view_paths, Mapping):
        items = [(str(k), Path(v)) for k, v in view_paths.items() if v]
    else:
        items = [(f"view_{idx}", Path(v)) for idx, v in enumerate(view_paths) if v]

    views_report: dict[str, dict[str, Any]] = {}
    warnings: list[str] = []
    height_ratios: dict[str, float] = {}

    for vname, vpath in items:
        if not vpath.exists():
            warnings.append(f"View '{vname}' missing on disk: {vpath}")
            views_report[vname] = {"exists": False, "path": str(vpath)}
            continue

        with Image.open(vpath) as im:
            w, h = im.size
            fg_mask, used_alpha = _foreground_mask_for_inspection(im, alpha_threshold)

        bbox = _bbox_from_mask(fg_mask)
        if bbox is None:
            warnings.append(f"View '{vname}' has no detectable foreground pixels.")
            views_report[vname] = {
                "exists": True,
                "path": str(vpath),
                "size": [w, h],
                "used_alpha": used_alpha,
                "bbox": None,
                "fg_height_ratio": 0.0,
                "fg_width_ratio": 0.0,
                "clipped_edges": [],
                "small_components_count": 0,
            }
            continue

        x0, y0, x1, y1 = bbox
        fg_h_ratio = (y1 - y0) / max(1, h)
        fg_w_ratio = (x1 - x0) / max(1, w)
        height_ratios[vname] = fg_h_ratio

        margins = {
            "left": x0,
            "top": y0,
            "right": w - x1,
            "bottom": h - y1,
        }
        clipped_edges = [edge for edge, m in margins.items() if m < edge_margin_px]
        if clipped_edges:
            warnings.append(
                f"View '{vname}' foreground touches canvas border ({', '.join(clipped_edges)} margin < {edge_margin_px}px); "
                "silhouette clipping risk."
            )

        labeled, comp_count, _used_backend = _label_components_8(fg_mask, backend=backend)
        small_count = 0
        if comp_count > 1 and min_component_ratio > 0.0:
            counts = np.bincount(labeled.ravel())[1:]
            largest_area = int(counts.max())
            cutoff = largest_area * float(min_component_ratio)
            small_count = int((counts < cutoff).sum())
            if small_count > 0:
                warnings.append(
                    f"View '{vname}' contains {small_count} small isolated component(s) "
                    "(possible stray text captions or background specks)."
                )

        views_report[vname] = {
            "exists": True,
            "path": str(vpath),
            "size": [w, h],
            "used_alpha": used_alpha,
            "bbox": bbox,
            "fg_height_ratio": round(fg_h_ratio, 4),
            "fg_width_ratio": round(fg_w_ratio, 4),
            "margins_px": margins,
            "clipped_edges": clipped_edges,
            "components_total": comp_count,
            "small_components_count": small_count,
        }

    height_spread_abs = 0.0
    height_spread_rel = 0.0
    if len(height_ratios) >= 2:
        vals = list(height_ratios.values())
        max_r = max(vals)
        min_r = min(vals)
        height_spread_abs = round(max_r - min_r, 4)
        height_spread_rel = round((max_r - min_r) / max(max_r, 1e-6), 4)
        if height_spread_rel > height_spread_warn or height_spread_abs > height_spread_warn:
            detail = ", ".join(f"{k}={v:.1%}" for k, v in height_ratios.items())
            warnings.append(
                f"Turnaround view height inconsistency: spread={height_spread_rel:.1%} "
                f"(abs={height_spread_abs:.1%}, threshold={height_spread_warn:.0%}) across [{detail}]."
            )

    return {
        "views": views_report,
        "height_spread_abs": height_spread_abs,
        "height_spread_rel": height_spread_rel,
        "warnings": warnings,
    }
