from __future__ import annotations

import argparse
import copy
from datetime import datetime
import json
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence

import numpy as np
from tqdm.auto import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

try:
    from .progress import StageProgress, timed_action
except ImportError:
    from progress import StageProgress, timed_action

try:
    import cv2
except Exception:
    cv2 = None

try:
    from .average_tag_graph import (
        _chaikin,
        _clean_mask,
        _compute_distance_matrix,
        _edge_path_array,
        _ensure_dir,
        _graph_json_payload,
        _load_binary_mask,
        _merge_close_nodes,
        _normalize_graph_ids_inplace,
        _path_length,
        _prepare_spline_graph,
        _prune_short_skeleton_spurs,
        _refresh_graph_degrees,
        _remove_short_terminal_edges,
        _remove_small_components,
        _remove_weak_graph_components,
        _render_final_average_tag,
        _render_graph_basic,
        _resample_curve_to_points,
        _resolve_current_run_dir,
        _safe_stem,
        _save_distance_outputs,
        _save_json,
        _save_u8_png,
        _simplify_edge_paths,
        _trace_embedded_graph_from_skeleton,
        collect_tag_masks,
    )
    from .skeleton import SkeletonizationStage
    from .tag_mask_filter import evaluate_tag_mask_quality
    from .io_utils import save_rgb_png
except ImportError:
    from average_tag_graph import (
        _chaikin,
        _clean_mask,
        _compute_distance_matrix,
        _edge_path_array,
        _ensure_dir,
        _graph_json_payload,
        _load_binary_mask,
        _merge_close_nodes,
        _normalize_graph_ids_inplace,
        _path_length,
        _prepare_spline_graph,
        _prune_short_skeleton_spurs,
        _refresh_graph_degrees,
        _remove_short_terminal_edges,
        _remove_small_components,
        _remove_weak_graph_components,
        _render_final_average_tag,
        _render_graph_basic,
        _resample_curve_to_points,
        _resolve_current_run_dir,
        _safe_stem,
        _save_distance_outputs,
        _save_json,
        _save_u8_png,
        _simplify_edge_paths,
        _trace_embedded_graph_from_skeleton,
        collect_tag_masks,
    )
    from skeleton import SkeletonizationStage
    from tag_mask_filter import evaluate_tag_mask_quality
    from io_utils import save_rgb_png


logger = logging.getLogger(__name__)


def _median_tag_style(masks: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Use measurements for exactly the tags that made it into the graph set."""
    widths: List[float] = []
    colors: List[List[int]] = []
    summaries: Dict[Path, Dict[int, Dict[str, Any]]] = {}
    for mask in masks:
        path = Path(mask["path"])
        stem = path.name.removesuffix("__05_tag_normalized_mask.png")
        summary_path = path.parents[2] / f"{stem}__05_tags_summary.json"
        if summary_path not in summaries:
            try:
                payload = json.loads(summary_path.read_text(encoding="utf-8"))
                summaries[summary_path] = {int(tag["index"]): tag for tag in payload["tags"]}
            except (OSError, ValueError, KeyError, TypeError):
                summaries[summary_path] = {}
        try:
            tag_index = int(path.parent.name.removeprefix("tag_"))
        except ValueError:
            continue
        tag = summaries[summary_path].get(tag_index, {})
        if tag.get("rejected"):
            continue
        width = tag.get("average_stroke_width_px")
        if isinstance(width, (int, float)) and np.isfinite(width) and width > 0:
            widths.append(float(width))
        color = tag.get("dominant_color_rgb")
        if (isinstance(color, (tuple, list)) and len(color) == 3
                and all(isinstance(c, (int, float)) and np.isfinite(c) and 0 <= c <= 255 for c in color)):
            colors.append([int(c) for c in color])
    median_width = float(np.median(widths)) if widths else None
    try:
        from .tag_metrics import representative_color
    except ImportError:
        from tag_metrics import representative_color
    median_rgb = representative_color(colors)
    return {
        "median_stroke_width_px": median_width,
        "median_color_rgb": median_rgb,
        "median_color_hex": "#{:02X}{:02X}{:02X}".format(*median_rgb) if median_rgb else None,
        "width_sample_count": len(widths),
        "color_sample_count": len(colors),
    }


def _colorize_sketch(ink_mask: np.ndarray, color_rgb: Sequence[int]) -> np.ndarray:
    """Render anti-aliased colored ink on a white background."""
    alpha = ink_mask.astype(np.float32)[:, :, None] / 255.0
    color = np.asarray(color_rgb, dtype=np.float32)
    return np.rint(255.0 * (1.0 - alpha) + color * alpha).astype(np.uint8)


def _render_snake_snapshot(snakes: Dict[int, Dict[str, Any]], canvas_size: int) -> np.ndarray:
    canvas = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
    for snake in snakes.values():
        points = np.asarray(snake["points"], dtype=np.float32)
        if len(points) >= 2:
            cv2.polylines(canvas, [np.rint(points).astype(np.int32).reshape(-1, 1, 2)],
                          False, 255, thickness=2, lineType=cv2.LINE_AA)
    return canvas


def _incident_edge_ids(graph: Dict[str, Any]) -> Dict[int, List[int]]:
    inc: Dict[int, List[int]] = {int(n["id"]): [] for n in graph["nodes"]}
    for idx, edge in enumerate(graph["edges"]):
        inc.setdefault(int(edge["u"]), []).append(int(idx))
        inc.setdefault(int(edge["v"]), []).append(int(idx))
    return inc


def _edge_other_node(edge: Dict[str, Any], node_id: int) -> int:
    if int(edge["u"]) == int(node_id):
        return int(edge["v"])
    return int(edge["u"])


def _edge_path_oriented(edge: Dict[str, Any], src: int, dst: int) -> np.ndarray:
    pts = _edge_path_array(edge)
    if int(edge["u"]) == int(src) and int(edge["v"]) == int(dst):
        return pts
    if int(edge["u"]) == int(dst) and int(edge["v"]) == int(src):
        return pts[::-1].copy()
    return pts


def _collapse_degree2_chains(graph: Dict[str, Any], max_passes: int = 4096) -> Dict[str, Any]:
    g = copy.deepcopy(graph)
    for _ in range(max(1, int(max_passes))):
        _refresh_graph_degrees(g)
        node_map = {int(n["id"]): n for n in g["nodes"]}
        inc = _incident_edge_ids(g)
        target = -1
        for node in g["nodes"]:
            nid = int(node["id"])
            if int(node.get("degree", 0)) != 2:
                continue
            if len(inc.get(nid, [])) != 2:
                continue
            if str(node.get("kind", "bend")) not in ("bend", "endpoint"):
                continue
            target = nid
            break
        if target < 0:
            break

        edge_ids = inc.get(target, [])
        if len(edge_ids) != 2:
            continue
        e1 = g["edges"][edge_ids[0]]
        e2 = g["edges"][edge_ids[1]]
        a = _edge_other_node(e1, target)
        b = _edge_other_node(e2, target)
        if a == b:
            node_map[target]["kind"] = "junction"
            continue
        p1 = _edge_path_oriented(e1, src=a, dst=target)
        p2 = _edge_path_oriented(e2, src=target, dst=b)
        merged = np.concatenate([p1, p2[1:]], axis=0).astype(np.float32)
        if merged.shape[0] < 2:
            continue

        new_edges: List[Dict[str, Any]] = []
        for idx, edge in enumerate(g["edges"]):
            if idx in edge_ids:
                continue
            new_edges.append(copy.deepcopy(edge))
        new_edges.append(
            {
                "id": 0,
                "u": int(a),
                "v": int(b),
                "path_xy": [[float(p[0]), float(p[1])] for p in merged.tolist()],
                "length_px": float(_path_length(merged)),
            }
        )
        g["edges"] = new_edges
        g["nodes"] = [copy.deepcopy(n) for n in g["nodes"] if int(n["id"]) != int(target)]
        _normalize_graph_ids_inplace(g)
    _refresh_graph_degrees(g)
    return g


def _merge_collinear_degree2_nodes(graph: Dict[str, Any], angle_tol_deg: float = 12.0, max_passes: int = 1024) -> Dict[str, Any]:
    g = copy.deepcopy(graph)
    cos_thr = float(np.cos(np.deg2rad(max(0.1, float(angle_tol_deg)))))
    for _ in range(max(1, int(max_passes))):
        _refresh_graph_degrees(g)
        inc = _incident_edge_ids(g)
        target = -1
        for node in g["nodes"]:
            nid = int(node["id"])
            if int(node.get("degree", 0)) != 2:
                continue
            edge_ids = inc.get(nid, [])
            if len(edge_ids) != 2:
                continue
            e1 = g["edges"][edge_ids[0]]
            e2 = g["edges"][edge_ids[1]]
            p1 = _edge_path_array(e1)
            p2 = _edge_path_array(e2)
            if p1.shape[0] < 2 or p2.shape[0] < 2:
                continue
            center = np.asarray([float(node["x"]), float(node["y"])], dtype=np.float32)
            t1 = _edge_path_oriented(e1, src=nid, dst=_edge_other_node(e1, nid))[1] - center
            t2 = _edge_path_oriented(e2, src=nid, dst=_edge_other_node(e2, nid))[1] - center
            n1 = float(np.linalg.norm(t1))
            n2 = float(np.linalg.norm(t2))
            if n1 <= 1e-6 or n2 <= 1e-6:
                continue
            c = float(np.dot(t1 / n1, t2 / n2))
            if c <= -cos_thr:
                target = nid
                break
        if target < 0:
            break
        g = _collapse_degree2_chains(g, max_passes=1)
    _refresh_graph_degrees(g)
    return g


def _simplify_graph_hard(graph: Dict[str, Any]) -> Dict[str, Any]:
    g = copy.deepcopy(graph)
    g = _merge_close_nodes(g, max_dist=4.0)
    g = _remove_short_terminal_edges(g, min_length=12.0, max_passes=8)
    g = _collapse_degree2_chains(g)
    g = _simplify_edge_paths(g, epsilon=1.55, smooth_iterations=2)
    g = _remove_weak_graph_components(g, min_total_length=36.0)
    g = _remove_short_terminal_edges(g, min_length=10.0, max_passes=4)
    _refresh_graph_degrees(g)
    return g


def _gaussian_blur_f32(img: np.ndarray, sigma: float) -> np.ndarray:
    if cv2 is None:
        return np.asarray(img, dtype=np.float32)
    return cv2.GaussianBlur(np.asarray(img, dtype=np.float32), (0, 0), sigmaX=float(sigma), sigmaY=float(sigma))


def _apply_norm_transform_to_mask(mask_bool: np.ndarray, tr: Dict[str, Any], canvas_size: int) -> np.ndarray:
    ys, xs = np.nonzero(mask_bool)
    out = np.zeros((int(canvas_size), int(canvas_size)), dtype=bool)
    if ys.size <= 0:
        return out
    pts = np.stack([xs.astype(np.float32), ys.astype(np.float32)], axis=1)
    centroid = np.asarray(tr.get("centroid_xy", [0.0, 0.0]), dtype=np.float32)
    scale = float(tr.get("scale", 1.0))
    rot = float(tr.get("rotation_rad", 0.0))
    shear_x = float(tr.get("shear_x", 0.0))
    target = np.asarray(tr.get("target_center_xy", [float(canvas_size - 1) / 2.0, float(canvas_size - 1) / 2.0]), dtype=np.float32)

    pts = pts - centroid[None, :]
    pts *= scale
    c = float(np.cos(rot))
    s = float(np.sin(rot))
    r = np.asarray([[c, -s], [s, c]], dtype=np.float32)
    pts = pts @ r.T
    pts[:, 0] = pts[:, 0] + shear_x * pts[:, 1] + target[0]
    pts[:, 1] = pts[:, 1] + target[1]

    xi = np.rint(pts[:, 0]).astype(np.int32)
    yi = np.rint(pts[:, 1]).astype(np.int32)
    keep = (xi >= 0) & (yi >= 0) & (xi < int(canvas_size)) & (yi < int(canvas_size))
    if bool(keep.any()):
        out[yi[keep], xi[keep]] = True
    if cv2 is not None:
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        out = (cv2.morphologyEx((out.astype(np.uint8) * 255), cv2.MORPH_CLOSE, k3, iterations=1) > 0)
    return out


def _build_density_map(
    used_masks: List[Dict[str, Any]],
    norm_meta: Dict[str, Any],
    medoid_index: int,
    canvas_size: int,
    blur_sigma: float = 4.0,
) -> tuple[np.ndarray, np.ndarray, List[np.ndarray], Dict[str, Any]]:
    by_gid = {int(t["graph_id"]): t for t in norm_meta.get("transforms", [])}
    aligned: List[np.ndarray] = []
    aligned_non_medoid: List[np.ndarray] = []
    for m in used_masks:
        gid = int(m["graph_id"])
        mask = np.asarray(m["cleaned_bool"], dtype=bool)
        tr = by_gid.get(gid)
        if tr is None:
            am = mask.copy()
        else:
            am = _apply_norm_transform_to_mask(mask, tr=tr, canvas_size=canvas_size)
        aligned.append(am)
        if gid != int(medoid_index):
            aligned_non_medoid.append(am)

    if not aligned_non_medoid:
        aligned_non_medoid = aligned
    stack = np.asarray([(a.astype(np.float32)) for a in aligned_non_medoid], dtype=np.float32)
    density = stack.mean(axis=0).astype(np.float32) if stack.size else np.zeros((canvas_size, canvas_size), dtype=np.float32)
    density_blur = _gaussian_blur_f32(density, sigma=float(max(0.6, blur_sigma)))
    pos = density_blur[density_blur > 1e-6]
    if pos.size > 0:
        # Use a tighter support core so deformation has a clearer attractor.
        thr = float(np.clip(np.percentile(pos, 60.0), 0.16, 0.55))
    else:
        thr = 0.20
    support = density_blur >= thr
    if not bool(support.any()):
        support = density_blur > 0.0
    dbg = {
        "aligned_mask_count": int(len(aligned)),
        "aligned_non_medoid_count": int(len(aligned_non_medoid)),
        "density_blur_sigma": float(blur_sigma),
        "support_threshold": float(thr),
        "support_area_px": int(support.sum()),
    }
    return density, density_blur, aligned, dbg


def _compute_force_field(density_blur: np.ndarray, support: np.ndarray, density_weight: float = 0.55, support_weight: float = 0.45) -> tuple[np.ndarray, Dict[str, Any]]:
    den = np.asarray(density_blur, dtype=np.float32)
    gy, gx = np.gradient(den)
    gmag = np.sqrt(gx * gx + gy * gy)
    gscale = float(np.percentile(gmag[gmag > 1e-6], 95.0)) if bool((gmag > 1e-6).any()) else 1.0
    gscale = max(1e-5, gscale)
    gx = gx / gscale
    gy = gy / gscale

    dist = np.zeros_like(den, dtype=np.float32)
    dx = np.zeros_like(den, dtype=np.float32)
    dy = np.zeros_like(den, dtype=np.float32)
    if cv2 is not None and bool((~support).any()):
        outside = (~support).astype(np.uint8)
        dist = cv2.distanceTransform(outside, cv2.DIST_L2, 5).astype(np.float32)
        ndy, ndx = np.gradient(-dist)
        dmag = np.sqrt(ndx * ndx + ndy * ndy)
        dscale = float(np.percentile(dmag[dmag > 1e-6], 95.0)) if bool((dmag > 1e-6).any()) else 1.0
        dscale = max(1e-5, dscale)
        dx = ndx / dscale
        dy = ndy / dscale

    fx = float(density_weight) * gx + float(support_weight) * dx
    fy = float(density_weight) * gy + float(support_weight) * dy
    if cv2 is not None:
        # Smooth the force field to avoid noisy local pulls.
        fx = cv2.GaussianBlur(fx.astype(np.float32), (0, 0), sigmaX=2.2, sigmaY=2.2)
        fy = cv2.GaussianBlur(fy.astype(np.float32), (0, 0), sigmaX=2.2, sigmaY=2.2)
    # Soft-cap very large vectors to keep deformation smooth and stable.
    mag = np.sqrt(fx * fx + fy * fy)
    cap = float(np.percentile(mag[mag > 1e-6], 98.0)) if bool((mag > 1e-6).any()) else 1.0
    cap = max(1e-4, cap)
    scale = np.minimum(1.0, cap / np.maximum(mag, 1e-6))
    fx = fx * scale
    fy = fy * scale
    field = np.stack([fx, fy], axis=2).astype(np.float32)
    dbg = {
        "density_force_weight": float(density_weight),
        "support_force_weight": float(support_weight),
        "density_grad_p95": float(gscale),
        "support_grad_used": bool(cv2 is not None and bool((~support).any())),
        "max_force": float(np.sqrt((field[:, :, 0] ** 2 + field[:, :, 1] ** 2)).max()),
    }
    return field, dbg


def _compute_stylized_flow_field(
    density_blur: np.ndarray,
    support: np.ndarray,
    base_field_xy: np.ndarray,
    base_gain: float = 1.0,
    curl_weight: float = 0.90,
    radial_weight: float = 0.20,
    blend: float = 0.80,
    max_force: float = 2.80,
) -> tuple[np.ndarray, Dict[str, Any]]:
    den = np.asarray(density_blur, dtype=np.float32)
    field = np.asarray(base_field_xy, dtype=np.float32).copy()
    gy, gx = np.gradient(den)
    cx = -gy
    cy = gx
    cmag = np.sqrt(cx * cx + cy * cy)
    cscale = float(np.percentile(cmag[cmag > 1e-6], 95.0)) if bool((cmag > 1e-6).any()) else 1.0
    cscale = max(1e-5, cscale)
    cx = cx / cscale
    cy = cy / cscale

    ys, xs = np.where(np.asarray(support, dtype=bool))
    if xs.size > 0:
        center_x = float(xs.mean())
        center_y = float(ys.mean())
    else:
        h, w = den.shape
        center_x = 0.5 * float(w - 1)
        center_y = 0.5 * float(h - 1)

    yy, xx = np.meshgrid(
        np.arange(den.shape[0], dtype=np.float32),
        np.arange(den.shape[1], dtype=np.float32),
        indexing="ij",
    )
    rx = xx - np.float32(center_x)
    ry = yy - np.float32(center_y)
    rmag = np.sqrt(rx * rx + ry * ry)
    rscale = np.maximum(1e-6, rmag)
    rx = rx / rscale
    ry = ry / rscale

    fx = (1.0 - float(blend)) * field[:, :, 0] + float(blend) * (
        float(base_gain) * field[:, :, 0] + float(curl_weight) * cx + float(radial_weight) * rx
    )
    fy = (1.0 - float(blend)) * field[:, :, 1] + float(blend) * (
        float(base_gain) * field[:, :, 1] + float(curl_weight) * cy + float(radial_weight) * ry
    )
    if cv2 is not None:
        fx = cv2.GaussianBlur(fx.astype(np.float32), (0, 0), sigmaX=1.8, sigmaY=1.8)
        fy = cv2.GaussianBlur(fy.astype(np.float32), (0, 0), sigmaX=1.8, sigmaY=1.8)
    mag = np.sqrt(fx * fx + fy * fy)
    cap = float(np.percentile(mag[mag > 1e-6], 99.0)) if bool((mag > 1e-6).any()) else 1.0
    cap = min(float(max_force), max(1e-4, cap))
    scale = np.minimum(1.0, cap / np.maximum(mag, 1e-6))
    fx = fx * scale
    fy = fy * scale
    out = np.stack([fx, fy], axis=2).astype(np.float32)
    dbg = {
        "base_gain": float(base_gain),
        "curl_weight": float(curl_weight),
        "radial_weight": float(radial_weight),
        "blend": float(blend),
        "center_xy": [float(center_x), float(center_y)],
        "max_force": float(np.sqrt((out[:, :, 0] ** 2 + out[:, :, 1] ** 2)).max()),
    }
    return out, dbg


def _sample_field_bilinear(field_xy: np.ndarray, points_xy: np.ndarray) -> np.ndarray:
    h, w, _ = field_xy.shape
    pts = np.asarray(points_xy, dtype=np.float32)
    x = np.clip(pts[:, 0], 0.0, float(w - 1))
    y = np.clip(pts[:, 1], 0.0, float(h - 1))
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = (x - x0.astype(np.float32))[:, None]
    wy = (y - y0.astype(np.float32))[:, None]
    f00 = field_xy[y0, x0]
    f10 = field_xy[y0, x1]
    f01 = field_xy[y1, x0]
    f11 = field_xy[y1, x1]
    top = (1.0 - wx) * f00 + wx * f10
    bot = (1.0 - wx) * f01 + wx * f11
    return (1.0 - wy) * top + wy * bot


def _sample_scalar_bilinear(field: np.ndarray, points_xy: np.ndarray) -> np.ndarray:
    h, w = field.shape
    pts = np.asarray(points_xy, dtype=np.float32)
    x = np.clip(pts[:, 0], 0.0, float(w - 1))
    y = np.clip(pts[:, 1], 0.0, float(h - 1))
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = x - x0.astype(np.float32)
    wy = y - y0.astype(np.float32)
    f00 = field[y0, x0]
    f10 = field[y0, x1]
    f01 = field[y1, x0]
    f11 = field[y1, x1]
    top = (1.0 - wx) * f00 + wx * f10
    bot = (1.0 - wx) * f01 + wx * f11
    return (1.0 - wy) * top + wy * bot


def _segment_intersects(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> bool:
    ax, ay = float(a[0]), float(a[1])
    bx, by = float(b[0]), float(b[1])
    cx, cy = float(c[0]), float(c[1])
    dx, dy = float(d[0]), float(d[1])

    def _orient(px: float, py: float, qx: float, qy: float, rx: float, ry: float) -> float:
        return (qx - px) * (ry - py) - (qy - py) * (rx - px)

    def _on_seg(px: float, py: float, qx: float, qy: float, rx: float, ry: float) -> bool:
        return min(px, rx) <= qx <= max(px, rx) and min(py, ry) <= qy <= max(py, ry)

    o1 = _orient(ax, ay, bx, by, cx, cy)
    o2 = _orient(ax, ay, bx, by, dx, dy)
    o3 = _orient(cx, cy, dx, dy, ax, ay)
    o4 = _orient(cx, cy, dx, dy, bx, by)
    eps = 1e-7
    if abs(o1) <= eps and _on_seg(ax, ay, cx, cy, bx, by):
        return True
    if abs(o2) <= eps and _on_seg(ax, ay, dx, dy, bx, by):
        return True
    if abs(o3) <= eps and _on_seg(cx, cy, ax, ay, dx, dy):
        return True
    if abs(o4) <= eps and _on_seg(cx, cy, bx, by, dx, dy):
        return True
    return (o1 > 0.0) != (o2 > 0.0) and (o3 > 0.0) != (o4 > 0.0)


def _estimate_intersection_count(snakes: Dict[int, Dict[str, Any]], sample_step: int = 3) -> int:
    segs: List[tuple[int, int, np.ndarray, np.ndarray]] = []
    for snake in snakes.values():
        eid = int(snake.get("eid", -1))
        pts = np.asarray(snake["points"], dtype=np.float32)
        if pts.shape[0] < 2:
            continue
        step = int(max(1, sample_step))
        idxs = list(range(0, int(pts.shape[0]), step))
        if idxs[-1] != int(pts.shape[0]) - 1:
            idxs.append(int(pts.shape[0]) - 1)
        for i in range(len(idxs) - 1):
            a = pts[idxs[i]]
            b = pts[idxs[i + 1]]
            segs.append((eid, i, a, b))
    n = len(segs)
    count = 0
    for i in range(n):
        e1, idx1, a1, b1 = segs[i]
        for j in range(i + 1, n):
            e2, idx2, a2, b2 = segs[j]
            if e1 == e2 and abs(idx1 - idx2) <= 1:
                continue
            if _segment_intersects(a1, b1, a2, b2):
                count += 1
    return int(count)


def _estimate_curvature_p95(snakes: Dict[int, Dict[str, Any]]) -> float:
    vals: List[float] = []
    for snake in snakes.values():
        pts = np.asarray(snake["points"], dtype=np.float32)
        if pts.shape[0] < 3:
            continue
        d2 = pts[:-2] - 2.0 * pts[1:-1] + pts[2:]
        curv = np.sqrt((d2[:, 0] ** 2) + (d2[:, 1] ** 2))
        if curv.size > 0:
            vals.extend(curv.tolist())
    if not vals:
        return 0.0
    return float(np.percentile(np.asarray(vals, dtype=np.float32), 95.0))


def _recompute_node_degrees_from_snakes(node_pos: Dict[int, np.ndarray], snakes: Dict[int, Dict[str, Any]]) -> Dict[int, int]:
    deg = {int(nid): 0 for nid in node_pos.keys()}
    for s in snakes.values():
        u = int(s["u"])
        v = int(s["v"])
        deg[u] = int(deg.get(u, 0)) + 1
        deg[v] = int(deg.get(v, 0)) + 1
    return deg


def _find_split_candidate(
    snakes: Dict[int, Dict[str, Any]],
    split_strain_thr: float,
    split_local_ratio_thr: float,
) -> tuple[int, int, float] | None:
    best_sid = -1
    best_idx = -1
    best_score = 0.0
    for sid, s in snakes.items():
        pts = np.asarray(s["points"], dtype=np.float32)
        base = np.asarray(s["base"], dtype=np.float32)
        if pts.shape[0] < 8 or base.shape[0] != pts.shape[0]:
            continue
        l_cur = float(_path_length(pts))
        l_base = float(_path_length(base))
        if l_base <= 1e-5:
            continue
        strain = l_cur / max(1e-5, l_base)
        if strain < float(split_strain_thr):
            continue
        d_cur = np.sqrt(np.sum((pts[1:] - pts[:-1]) ** 2, axis=1))
        d_base = np.sqrt(np.sum((base[1:] - base[:-1]) ** 2, axis=1))
        ratio = d_cur / np.maximum(d_base, 1e-3)
        j = int(np.argmax(ratio))
        if float(ratio[j]) < float(split_local_ratio_thr):
            continue
        idx = int(j + 1)
        if idx < 2 or idx > int(pts.shape[0]) - 3:
            continue
        score = float(strain * ratio[j])
        if score > best_score:
            best_score = score
            best_sid = int(sid)
            best_idx = int(idx)
    if best_sid < 0:
        return None
    return int(best_sid), int(best_idx), float(best_score)


def _split_snake_at_index(
    snakes: Dict[int, Dict[str, Any]],
    sid: int,
    idx: int,
    node_pos: Dict[int, np.ndarray],
    base_node_pos: Dict[int, np.ndarray],
    next_node_id: int,
    next_eid: int,
) -> tuple[int, int, int] | None:
    s = snakes.get(int(sid))
    if s is None:
        return None
    pts = np.asarray(s["points"], dtype=np.float32)
    base = np.asarray(s["base"], dtype=np.float32)
    if pts.shape[0] < 8 or base.shape[0] != pts.shape[0]:
        return None
    k = int(np.clip(int(idx), 2, int(pts.shape[0]) - 3))
    u = int(s["u"])
    v = int(s["v"])
    new_nid = int(next_node_id)
    node_pos[new_nid] = pts[k].astype(np.float32).copy()
    base_node_pos[new_nid] = base[k].astype(np.float32).copy()

    p1 = pts[: k + 1].astype(np.float32).copy()
    b1 = base[: k + 1].astype(np.float32).copy()
    p2 = pts[k:].astype(np.float32).copy()
    b2 = base[k:].astype(np.float32).copy()
    eid1 = int(next_eid)
    eid2 = int(next_eid + 1)
    del snakes[int(sid)]
    snakes[eid1] = {"eid": int(eid1), "u": int(u), "v": int(new_nid), "points": p1, "base": b1}
    snakes[eid2] = {"eid": int(eid2), "u": int(new_nid), "v": int(v), "points": p2, "base": b2}
    return int(new_nid), int(eid1), int(eid2)


def _find_bridge_candidate(
    snakes: Dict[int, Dict[str, Any]],
    proximity_dist_thr: float,
    tangent_dot_max: float = 0.92,
) -> tuple[int, int, int, int, float] | None:
    samples: List[tuple[int, int, np.ndarray, np.ndarray]] = []
    for sid, s in snakes.items():
        pts = np.asarray(s["points"], dtype=np.float32)
        if pts.shape[0] < 8:
            continue
        step = max(3, int(pts.shape[0] // 18))
        for i in range(2, int(pts.shape[0]) - 2, step):
            t = pts[i + 1] - pts[i - 1]
            tn = float(np.linalg.norm(t))
            if tn <= 1e-6:
                continue
            samples.append((int(sid), int(i), pts[i], (t / tn).astype(np.float32)))
    best: tuple[int, int, int, int, float] | None = None
    d2_thr = float(proximity_dist_thr) * float(proximity_dist_thr)
    for i in range(len(samples)):
        s1, i1, p1, t1 = samples[i]
        for j in range(i + 1, len(samples)):
            s2, i2, p2, t2 = samples[j]
            if s1 == s2:
                continue
            snake1 = snakes.get(int(s1))
            snake2 = snakes.get(int(s2))
            if snake1 is None or snake2 is None:
                continue
            end1 = {int(snake1["u"]), int(snake1["v"])}
            end2 = {int(snake2["u"]), int(snake2["v"])}
            if bool(end1.intersection(end2)):
                continue
            d2 = float(np.sum((p1 - p2) ** 2))
            if d2 > d2_thr:
                continue
            dot = float(abs(np.dot(t1, t2)))
            if dot > float(tangent_dot_max):
                continue
            d = float(np.sqrt(d2))
            if best is None or d < float(best[4]):
                best = (int(s1), int(i1), int(s2), int(i2), d)
    return best


def _edge_sample_count(length_px: float) -> int:
    n = int(np.ceil(float(length_px) / 3.0)) + 1
    return int(np.clip(n, 20, 100))


def _node_mobility_by_degree(deg: int) -> float:
    d = int(deg)
    if d >= 3:
        return 0.10
    if d <= 1:
        return 0.24
    return 0.16


def _make_deformation_schedule(profile: str, iterations: int, step_size: float) -> List[Dict[str, float | int | str]]:
    name = str(profile).strip().lower()
    if name in ("legacy", "default"):
        return [
            {
                "name": "legacy",
                "iterations": int(max(1, iterations)),
                "step_size": float(step_size),
                "node_force_gain": 0.85,
                "node_anchor_junction": 0.24,
                "node_anchor_bend": 0.18,
                "node_anchor_endpoint": 0.14,
                "edge_external_gain": 1.35,
                "edge_laplacian_gain": 0.85,
                "edge_spacing_gain": 0.28,
                "edge_anchor_gain": 0.08,
                "mobility_scale": 1.0,
                "disp_target_min": 1.0,
                "disp_target_max": 4.0,
                "intersection_limit": 999999,
                "adapt_every_iters": 80,
            }
        ]
    if name in ("aggressive_safe_v3", "aggressive_extreme_safe"):
        return [
            {
                "name": "attract_core",
                "iterations": 300,
                "step_size": 0.98,
                "node_force_gain": 1.80,
                "node_anchor_junction": 0.055,
                "node_anchor_bend": 0.045,
                "node_anchor_endpoint": 0.03,
                "edge_external_gain": 2.35,
                "edge_laplacian_gain": 1.06,
                "edge_spacing_gain": 0.20,
                "edge_anchor_gain": 0.04,
                "mobility_scale": 1.52,
                "max_node_displacement": 34.0,
                "max_point_displacement": 42.0,
                "smooth_force_blend": 0.80,
                "max_node_step": 0.70,
                "max_point_step": 0.82,
                "disp_target_min": 6.0,
                "disp_target_max": 14.0,
                "intersection_limit": 130,
                "adapt_every_iters": 22,
                "max_split_events": 0,
                "max_bridge_events": 0,
            },
            {
                "name": "flow_stretch",
                "iterations": 380,
                "step_size": 1.18,
                "node_force_gain": 2.08,
                "node_anchor_junction": 0.04,
                "node_anchor_bend": 0.032,
                "node_anchor_endpoint": 0.02,
                "edge_external_gain": 2.78,
                "edge_laplacian_gain": 1.16,
                "edge_spacing_gain": 0.16,
                "edge_anchor_gain": 0.03,
                "mobility_scale": 1.65,
                "max_node_displacement": 46.0,
                "max_point_displacement": 58.0,
                "smooth_force_blend": 0.88,
                "max_node_step": 0.84,
                "max_point_step": 0.98,
                "disp_target_min": 12.0,
                "disp_target_max": 22.0,
                "intersection_limit": 160,
                "adapt_every_iters": 20,
                "max_split_events": 1,
                "max_bridge_events": 1,
                "split_strain_thr": 1.14,
                "split_local_ratio_thr": 1.30,
                "proximity_dist_thr": 10.5,
                "proximity_persist": 2,
                "bridge_tangent_dot_max": 0.96,
            },
            {
                "name": "tag_stylize",
                "iterations": 340,
                "step_size": 1.04,
                "node_force_gain": 1.95,
                "node_anchor_junction": 0.035,
                "node_anchor_bend": 0.028,
                "node_anchor_endpoint": 0.016,
                "edge_external_gain": 2.58,
                "edge_laplacian_gain": 1.22,
                "edge_spacing_gain": 0.14,
                "edge_anchor_gain": 0.025,
                "mobility_scale": 1.58,
                "max_node_displacement": 54.0,
                "max_point_displacement": 68.0,
                "smooth_force_blend": 0.84,
                "max_node_step": 0.78,
                "max_point_step": 0.92,
                "disp_target_min": 16.0,
                "disp_target_max": 30.0,
                "intersection_limit": 180,
                "adapt_every_iters": 20,
                "max_split_events": 4,
                "max_bridge_events": 3,
                "split_strain_thr": 1.08,
                "split_local_ratio_thr": 1.22,
                "proximity_dist_thr": 12.0,
                "proximity_persist": 1,
                "bridge_tangent_dot_max": 0.98,
            },
        ]
    if name in ("aggressive_tag", "aggressive_safe_v2", "aggressive_safe"):
        return [
            {
                "name": "attract_core",
                "iterations": 260,
                "step_size": 0.86,
                "node_force_gain": 1.65,
                "node_anchor_junction": 0.07,
                "node_anchor_bend": 0.06,
                "node_anchor_endpoint": 0.04,
                "edge_external_gain": 2.15,
                "edge_laplacian_gain": 1.05,
                "edge_spacing_gain": 0.22,
                "edge_anchor_gain": 0.05,
                "mobility_scale": 1.45,
                "max_node_displacement": 28.0,
                "max_point_displacement": 34.0,
                "smooth_force_blend": 0.78,
                "max_node_step": 0.62,
                "max_point_step": 0.72,
                "disp_target_min": 4.0,
                "disp_target_max": 10.0,
                "intersection_limit": 120,
                "adapt_every_iters": 26,
            },
            {
                "name": "flow_stretch",
                "iterations": 340,
                "step_size": 1.06,
                "node_force_gain": 1.92,
                "node_anchor_junction": 0.05,
                "node_anchor_bend": 0.04,
                "node_anchor_endpoint": 0.025,
                "edge_external_gain": 2.55,
                "edge_laplacian_gain": 1.12,
                "edge_spacing_gain": 0.18,
                "edge_anchor_gain": 0.04,
                "mobility_scale": 1.56,
                "max_node_displacement": 36.0,
                "max_point_displacement": 44.0,
                "smooth_force_blend": 0.86,
                "max_node_step": 0.74,
                "max_point_step": 0.86,
                "disp_target_min": 8.0,
                "disp_target_max": 16.0,
                "intersection_limit": 140,
                "adapt_every_iters": 24,
            },
            {
                "name": "tag_stylize",
                "iterations": 300,
                "step_size": 0.92,
                "node_force_gain": 1.78,
                "node_anchor_junction": 0.045,
                "node_anchor_bend": 0.035,
                "node_anchor_endpoint": 0.02,
                "edge_external_gain": 2.35,
                "edge_laplacian_gain": 1.20,
                "edge_spacing_gain": 0.16,
                "edge_anchor_gain": 0.03,
                "mobility_scale": 1.48,
                "max_node_displacement": 42.0,
                "max_point_displacement": 52.0,
                "smooth_force_blend": 0.82,
                "max_node_step": 0.70,
                "max_point_step": 0.82,
                "disp_target_min": 10.0,
                "disp_target_max": 20.0,
                "intersection_limit": 160,
                "adapt_every_iters": 24,
            },
        ]
    return [
        {
            "name": "attract_core",
            "iterations": 240,
            "step_size": 0.72,
            "node_force_gain": 1.45,
            "node_anchor_junction": 0.08,
            "node_anchor_bend": 0.07,
            "node_anchor_endpoint": 0.05,
            "edge_external_gain": 1.90,
            "edge_laplacian_gain": 1.05,
            "edge_spacing_gain": 0.24,
            "edge_anchor_gain": 0.05,
            "mobility_scale": 1.35,
            "max_node_displacement": 20.0,
            "max_point_displacement": 24.0,
            "smooth_force_blend": 0.75,
            "max_node_step": 0.48,
            "max_point_step": 0.56,
        },
        {
            "name": "flow_stretch",
            "iterations": 300,
            "step_size": 0.92,
            "node_force_gain": 1.65,
            "node_anchor_junction": 0.07,
            "node_anchor_bend": 0.06,
            "node_anchor_endpoint": 0.04,
            "edge_external_gain": 2.25,
            "edge_laplacian_gain": 1.08,
            "edge_spacing_gain": 0.20,
            "edge_anchor_gain": 0.06,
            "mobility_scale": 1.45,
            "max_node_displacement": 28.0,
            "max_point_displacement": 36.0,
            "smooth_force_blend": 0.85,
            "max_node_step": 0.62,
            "max_point_step": 0.72,
        },
        {
            "name": "tag_stylize",
            "iterations": 260,
            "step_size": 0.72,
            "node_force_gain": 1.55,
            "node_anchor_junction": 0.06,
            "node_anchor_bend": 0.05,
            "node_anchor_endpoint": 0.03,
            "edge_external_gain": 2.10,
            "edge_laplacian_gain": 1.10,
            "edge_spacing_gain": 0.18,
            "edge_anchor_gain": 0.04,
            "mobility_scale": 1.35,
            "max_node_displacement": 24.0,
            "max_point_displacement": 30.0,
            "smooth_force_blend": 0.82,
            "max_node_step": 0.60,
            "max_point_step": 0.75,
        },
    ]


def _clip_to_base_displacement(point_xy: np.ndarray, base_xy: np.ndarray, max_disp: float) -> np.ndarray:
    p = np.asarray(point_xy, dtype=np.float32)
    b = np.asarray(base_xy, dtype=np.float32)
    md = float(max(0.2, max_disp))
    d = p - b
    n = float(np.linalg.norm(d))
    if n <= md:
        return p
    return (b + (md / max(n, 1e-6)) * d).astype(np.float32)


def _clip_step_delta(delta_xy: np.ndarray, max_step: float) -> np.ndarray:
    d = np.asarray(delta_xy, dtype=np.float32)
    ms = float(max(1e-4, max_step))
    n = float(np.linalg.norm(d))
    if n <= ms:
        return d
    return (ms / max(n, 1e-6)) * d


def _build_support_corridor_fields(support: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    supp = np.asarray(support, dtype=bool)
    dist = np.zeros(supp.shape, dtype=np.float32)
    pull = np.zeros((supp.shape[0], supp.shape[1], 2), dtype=np.float32)
    if cv2 is None or not bool((~supp).any()):
        return dist, pull
    outside = (~supp).astype(np.uint8)
    dist = cv2.distanceTransform(outside, cv2.DIST_L2, 5).astype(np.float32)
    gy, gx = np.gradient(-dist)
    mag = np.sqrt(gx * gx + gy * gy)
    scale = np.percentile(mag[mag > 1e-6], 95.0) if bool((mag > 1e-6).any()) else 1.0
    scale = max(1e-5, float(scale))
    pull[:, :, 0] = (gx / scale).astype(np.float32)
    pull[:, :, 1] = (gy / scale).astype(np.float32)
    return dist, pull


def _clip_points(points_xy: np.ndarray, canvas_size: int) -> np.ndarray:
    pts = np.asarray(points_xy, dtype=np.float32)
    pts[:, 0] = np.clip(pts[:, 0], 0.0, float(canvas_size - 1))
    pts[:, 1] = np.clip(pts[:, 1], 0.0, float(canvas_size - 1))
    return pts


def _deform_medoid_graph_with_force_field(
    medoid_graph: Dict[str, Any],
    field_xy: np.ndarray,
    canvas_size: int,
    iterations: int = 120,
    step_size: float = 0.40,
    profile: str = "aggressive_safe_v2",
    log_every_iters: int = 40,
    support_outside_dist: np.ndarray | None = None,
    support_pull_xy: np.ndarray | None = None,
    corridor_max_dist: float = 22.0,
    corridor_pull_gain: float = 0.35,
    snapshot: Callable[[int, np.ndarray], None] | None = None,
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    g = copy.deepcopy(medoid_graph)
    node_map = {int(n["id"]): n for n in g["nodes"]}
    base_node_pos = {
        int(n["id"]): np.asarray([float(n["x"]), float(n["y"])], dtype=np.float32) for n in g["nodes"]
    }
    node_pos = {k: v.copy() for k, v in base_node_pos.items()}
    node_deg = {int(n["id"]): int(n.get("degree", 0)) for n in g["nodes"]}

    snakes: Dict[int, Dict[str, Any]] = {}
    for edge in g["edges"]:
        eid = int(edge["id"])
        u = int(edge["u"])
        v = int(edge["v"])
        up = np.asarray([float(node_map[u]["x"]), float(node_map[u]["y"])], dtype=np.float32)
        vp = np.asarray([float(node_map[v]["x"]), float(node_map[v]["y"])], dtype=np.float32)
        pts = _edge_path_array(edge)
        if pts.shape[0] < 2:
            pts = np.stack([up, vp], axis=0)
        d_direct = float(np.linalg.norm(pts[0] - up) + np.linalg.norm(pts[-1] - vp))
        d_rev = float(np.linalg.norm(pts[-1] - up) + np.linalg.norm(pts[0] - vp))
        if d_rev < d_direct:
            pts = pts[::-1].copy()
        n_pts = _edge_sample_count(float(edge.get("length_px", _path_length(pts))))
        rs = _resample_curve_to_points(pts, n_points=n_pts)
        rs[0] = up
        rs[-1] = vp
        snakes[eid] = {
            "eid": int(eid),
            "u": int(u),
            "v": int(v),
            "points": rs.astype(np.float32),
            "base": rs.astype(np.float32).copy(),
        }

    schedule = _make_deformation_schedule(profile=profile, iterations=int(iterations), step_size=float(step_size))
    field_smooth = np.asarray(field_xy, dtype=np.float32)
    if cv2 is not None:
        field_smooth = np.stack(
            [
                cv2.GaussianBlur(field_xy[:, :, 0].astype(np.float32), (0, 0), sigmaX=8.0, sigmaY=8.0),
                cv2.GaussianBlur(field_xy[:, :, 1].astype(np.float32), (0, 0), sigmaX=8.0, sigmaY=8.0),
            ],
            axis=2,
        ).astype(np.float32)
    stage_debug: List[Dict[str, Any]] = []
    total_iter = 0
    metric_log: List[Dict[str, Any]] = []
    topology_events: List[Dict[str, Any]] = []
    proximity_hits: Dict[tuple[int, int], int] = {}
    next_node_id = int(max(node_pos.keys(), default=-1) + 1)
    next_eid = int(max(snakes.keys(), default=-1) + 1)
    total_split_count = 0
    total_bridge_count = 0
    for stage in schedule:
        stage_name = str(stage["name"])
        stage_iters = int(stage["iterations"])
        base_stage_step = float(stage["step_size"])
        stage_step = float(base_stage_step)
        disp_target_min = float(stage.get("disp_target_min", 0.0))
        disp_target_max = float(stage.get("disp_target_max", 1e9))
        intersection_limit = int(stage.get("intersection_limit", 10**9))
        adapt_every = int(max(8, stage.get("adapt_every_iters", max(12, int(log_every_iters)))))
        topology_enabled = bool(stage.get("enable_topology", ("aggressive" in str(profile).lower())))
        max_split_events = int(stage.get("max_split_events", 2))
        max_bridge_events = int(stage.get("max_bridge_events", 1))
        split_strain_thr = float(stage.get("split_strain_thr", 1.18))
        split_local_ratio_thr = float(stage.get("split_local_ratio_thr", 1.40))
        proximity_dist_thr = float(stage.get("proximity_dist_thr", 9.0))
        proximity_persist = int(max(1, stage.get("proximity_persist", 2)))
        bridge_tangent_dot_max = float(stage.get("bridge_tangent_dot_max", 0.94))
        stage_split_count = 0
        stage_bridge_count = 0
        logger.info(
            "Force deform stage %s: iterations=%d step=%.3f node_gain=%.2f edge_gain=%.2f mobility=%.2f",
            stage_name,
            stage_iters,
            base_stage_step,
            float(stage["node_force_gain"]),
            float(stage["edge_external_gain"]),
            float(stage["mobility_scale"]),
        )
        for local_iter in tqdm(range(max(1, stage_iters)), desc=f"Deform {stage_name}",
                               unit="iter", position=2, leave=False, disable=None):
            total_iter += 1
            node_ids = sorted(node_pos.keys())
            node_pts = np.asarray([node_pos[nid] for nid in node_ids], dtype=np.float32)
            smooth_blend = float(np.clip(stage.get("smooth_force_blend", 0.8), 0.0, 1.0))
            node_force_raw = _sample_field_bilinear(field_xy, node_pts)
            node_force_smooth = _sample_field_bilinear(field_smooth, node_pts)
            node_force = (1.0 - smooth_blend) * node_force_raw + smooth_blend * node_force_smooth
            for i, nid in enumerate(node_ids):
                deg = node_deg.get(int(nid), 2)
                mobility = _node_mobility_by_degree(deg) * float(stage["mobility_scale"])
                mobility = float(np.clip(mobility, 0.02, 0.44))
                if deg >= 3:
                    anchor = float(stage["node_anchor_junction"])
                elif deg <= 1:
                    anchor = float(stage["node_anchor_endpoint"])
                else:
                    anchor = float(stage["node_anchor_bend"])
                node_disp = float(np.linalg.norm(node_pos[nid] - base_node_pos[nid]))
                node_disp_cap = float(stage.get("max_node_displacement", 10.0))
                ext_scale = float(np.clip(1.0 - node_disp / max(1e-5, node_disp_cap), 0.18, 1.0))
                delta = stage_step * (
                    ext_scale * float(stage["node_force_gain"]) * node_force[i] - anchor * (node_pos[nid] - base_node_pos[nid])
                )
                node_step = _clip_step_delta(mobility * delta, float(stage.get("max_node_step", 0.6)))
                next_node = node_pos[nid] + node_step
                if support_outside_dist is not None and support_pull_xy is not None:
                    d_out = float(_sample_scalar_bilinear(support_outside_dist, next_node.reshape(1, 2))[0])
                    if d_out > float(corridor_max_dist):
                        v_pull = _sample_field_bilinear(support_pull_xy, next_node.reshape(1, 2))[0]
                        next_node = next_node + (float(corridor_pull_gain) * (d_out - float(corridor_max_dist))) * v_pull
                next_node = _clip_to_base_displacement(next_node, base_node_pos[nid], max_disp=node_disp_cap)
                node_pos[nid] = _clip_points(next_node.reshape(1, 2), canvas_size=canvas_size)[0]

            for snake in snakes.values():
                u = int(snake["u"])
                v = int(snake["v"])
                pts = np.asarray(snake["points"], dtype=np.float32)
                base = np.asarray(snake["base"], dtype=np.float32)
                if pts.shape[0] < 2:
                    continue
                pts[0] = node_pos[u]
                pts[-1] = node_pos[v]
                ext_raw = _sample_field_bilinear(field_xy, pts)
                ext_smooth = _sample_field_bilinear(field_smooth, pts)
                ext = (1.0 - smooth_blend) * ext_raw + smooth_blend * ext_smooth
                out = pts.copy()
                if pts.shape[0] >= 3:
                    for i in range(1, int(pts.shape[0]) - 1):
                        lap = pts[i - 1] - 2.0 * pts[i] + pts[i + 1]
                        v_prev = pts[i] - pts[i - 1]
                        v_next = pts[i + 1] - pts[i]
                        npv = float(np.linalg.norm(v_prev))
                        nnv = float(np.linalg.norm(v_next))
                        if npv > 1e-6 and nnv > 1e-6:
                            spacing = (v_prev / npv) - (v_next / nnv)
                        else:
                            spacing = np.zeros((2,), dtype=np.float32)
                        anchor = -(pts[i] - base[i])
                        pdisp = float(np.linalg.norm(pts[i] - base[i]))
                        pdisp_cap = float(stage.get("max_point_displacement", 12.0))
                        ext_scale = float(np.clip(1.0 - pdisp / max(1e-5, pdisp_cap), 0.15, 1.0))
                        force = (
                            ext_scale * float(stage["edge_external_gain"]) * ext[i]
                            + float(stage["edge_laplacian_gain"]) * lap
                            + float(stage["edge_spacing_gain"]) * spacing
                            + float(stage["edge_anchor_gain"]) * anchor
                        )
                        step_delta = _clip_step_delta(stage_step * force, float(stage.get("max_point_step", 0.7)))
                        candidate = pts[i] + step_delta
                        if support_outside_dist is not None and support_pull_xy is not None:
                            d_out = float(_sample_scalar_bilinear(support_outside_dist, candidate.reshape(1, 2))[0])
                            if d_out > float(corridor_max_dist):
                                v_pull = _sample_field_bilinear(support_pull_xy, candidate.reshape(1, 2))[0]
                                candidate = candidate + (float(corridor_pull_gain) * (d_out - float(corridor_max_dist))) * v_pull
                        out[i] = _clip_to_base_displacement(candidate, base[i], max_disp=pdisp_cap)
                if pts.shape[0] >= 3:
                    smooth = out.copy()
                    smooth[1:-1] = 0.22 * out[:-2] + 0.56 * out[1:-1] + 0.22 * out[2:]
                    out = smooth
                out[0] = node_pos[u]
                out[-1] = node_pos[v]
                out = _clip_points(out, canvas_size=canvas_size)
                out = _resample_curve_to_points(out, n_points=int(pts.shape[0]))
                out[0] = node_pos[u]
                out[-1] = node_pos[v]
                snake["points"] = out.astype(np.float32)

            if (local_iter + 1) % adapt_every == 0 or local_iter == stage_iters - 1:
                disps = [float(np.linalg.norm(node_pos[nid] - base_node_pos[nid])) for nid in node_ids]
                disp_mean = float(np.mean(disps)) if disps else 0.0
                disp_p90 = float(np.percentile(np.asarray(disps, dtype=np.float32), 90.0)) if disps else 0.0
                inter_count = _estimate_intersection_count(snakes, sample_step=3)
                curv_p95 = _estimate_curvature_p95(snakes)
                if inter_count > intersection_limit or curv_p95 > 2.1:
                    stage_step = max(0.42 * base_stage_step, stage_step * 0.82)
                elif disp_mean < disp_target_min and inter_count < int(0.7 * intersection_limit):
                    stage_step = min(1.55 * base_stage_step, stage_step * 1.09)
                elif disp_mean > disp_target_max:
                    stage_step = max(0.45 * base_stage_step, stage_step * 0.92)
                metric_log.append(
                    {
                        "stage": stage_name,
                        "iter": int(local_iter + 1),
                        "total_iter": int(total_iter),
                        "step": float(stage_step),
                        "disp_mean": disp_mean,
                        "disp_p90": disp_p90,
                        "intersection_count": int(inter_count),
                        "curvature_p95": float(curv_p95),
                    }
                )
                logger.info(
                    "Force adapt %s iter %d/%d: step=%.3f disp_mean=%.2f p90=%.2f intersections=%d curv_p95=%.3f",
                    stage_name,
                    local_iter + 1,
                    stage_iters,
                    float(stage_step),
                    disp_mean,
                    disp_p90,
                    int(inter_count),
                    float(curv_p95),
                )
                if topology_enabled:
                    if stage_split_count < max_split_events:
                        cand = _find_split_candidate(
                            snakes=snakes,
                            split_strain_thr=split_strain_thr,
                            split_local_ratio_thr=split_local_ratio_thr,
                        )
                        if cand is not None:
                            sid, split_idx, score = cand
                            split_res = _split_snake_at_index(
                                snakes=snakes,
                                sid=int(sid),
                                idx=int(split_idx),
                                node_pos=node_pos,
                                base_node_pos=base_node_pos,
                                next_node_id=int(next_node_id),
                                next_eid=int(next_eid),
                            )
                            if split_res is not None:
                                new_nid, eid1, eid2 = split_res
                                next_node_id += 1
                                next_eid += 2
                                stage_split_count += 1
                                total_split_count += 1
                                proximity_hits.clear()
                                node_deg = _recompute_node_degrees_from_snakes(node_pos=node_pos, snakes=snakes)
                                evt = {
                                    "stage": stage_name,
                                    "type": "split",
                                    "iter": int(local_iter + 1),
                                    "sid": int(sid),
                                    "new_node_id": int(new_nid),
                                    "new_edge_ids": [int(eid1), int(eid2)],
                                    "score": float(score),
                                }
                                topology_events.append(evt)
                                logger.info(
                                    "Topology split %s iter %d: sid=%d -> edges=(%d,%d) score=%.3f",
                                    stage_name,
                                    local_iter + 1,
                                    int(sid),
                                    int(eid1),
                                    int(eid2),
                                    float(score),
                                )
                    if stage_bridge_count < max_bridge_events:
                        cand_b = _find_bridge_candidate(
                            snakes=snakes,
                            proximity_dist_thr=proximity_dist_thr,
                            tangent_dot_max=bridge_tangent_dot_max,
                        )
                        if cand_b is not None:
                            s1, i1, s2, i2, bd = cand_b
                            key = (int(min(s1, s2)), int(max(s1, s2)))
                            for k in list(proximity_hits.keys()):
                                if k == key:
                                    proximity_hits[k] = int(proximity_hits.get(k, 0) + 1)
                                else:
                                    proximity_hits[k] = int(max(0, proximity_hits[k] - 1))
                                    if proximity_hits[k] <= 0:
                                        del proximity_hits[k]
                            if key not in proximity_hits:
                                proximity_hits[key] = 1
                            if int(proximity_hits.get(key, 0)) >= proximity_persist:
                                split1 = _split_snake_at_index(
                                    snakes=snakes,
                                    sid=int(s1),
                                    idx=int(i1),
                                    node_pos=node_pos,
                                    base_node_pos=base_node_pos,
                                    next_node_id=int(next_node_id),
                                    next_eid=int(next_eid),
                                )
                                if split1 is not None:
                                    n1, _, _ = split1
                                    next_node_id += 1
                                    next_eid += 2
                                    split2 = _split_snake_at_index(
                                        snakes=snakes,
                                        sid=int(s2),
                                        idx=int(i2),
                                        node_pos=node_pos,
                                        base_node_pos=base_node_pos,
                                        next_node_id=int(next_node_id),
                                        next_eid=int(next_eid),
                                    )
                                    if split2 is not None:
                                        n2, _, _ = split2
                                        next_node_id += 1
                                        next_eid += 2
                                        p1 = np.asarray(node_pos[int(n1)], dtype=np.float32)
                                        p2 = np.asarray(node_pos[int(n2)], dtype=np.float32)
                                        d = float(np.linalg.norm(p2 - p1))
                                        if d >= max(4.0, 0.45 * proximity_dist_thr):
                                            beid = int(next_eid)
                                            next_eid += 1
                                            npts = int(np.clip(np.ceil(d / 1.8) + 1, 12, 48))
                                            bridge_pts = _resample_curve_to_points(np.stack([p1, p2], axis=0), n_points=npts)
                                            snakes[beid] = {
                                                "eid": int(beid),
                                                "u": int(n1),
                                                "v": int(n2),
                                                "points": bridge_pts.astype(np.float32),
                                                "base": bridge_pts.astype(np.float32).copy(),
                                            }
                                            stage_bridge_count += 1
                                            total_bridge_count += 1
                                            proximity_hits.clear()
                                            node_deg = _recompute_node_degrees_from_snakes(node_pos=node_pos, snakes=snakes)
                                            evt = {
                                                "stage": stage_name,
                                                "type": "bridge",
                                                "iter": int(local_iter + 1),
                                                "snake_pair": [int(s1), int(s2)],
                                                "new_edge_id": int(beid),
                                                "distance": float(bd),
                                            }
                                            topology_events.append(evt)
                                            logger.info(
                                                "Topology bridge %s iter %d: snakes=(%d,%d) edge=%d dist=%.2f",
                                                stage_name,
                                                local_iter + 1,
                                                int(s1),
                                                int(s2),
                                                int(beid),
                                                float(bd),
                                            )

            if snapshot is not None and total_iter % 50 == 0:
                snapshot(total_iter, _render_snake_snapshot(snakes, canvas_size))

            if int(log_every_iters) > 0 and ((local_iter + 1) % int(log_every_iters) == 0 or local_iter == stage_iters - 1):
                disps = [
                    float(np.linalg.norm(node_pos[nid] - base_node_pos[nid]))
                    for nid in node_ids
                ]
                logger.info(
                    "Force deform %s iter %d/%d total=%d: node_disp_mean=%.2f node_disp_max=%.2f",
                    stage_name,
                    local_iter + 1,
                    stage_iters,
                    total_iter,
                    float(np.mean(disps)) if disps else 0.0,
                    float(np.max(disps)) if disps else 0.0,
                )
        disps = [float(np.linalg.norm(node_pos[nid] - base_node_pos[nid])) for nid in sorted(node_pos.keys())]
        stage_debug.append(
            {
                "name": stage_name,
                "iterations": stage_iters,
                "step_size": base_stage_step,
                "final_step_size": float(stage_step),
                "node_disp_mean": float(np.mean(disps)) if disps else 0.0,
                "node_disp_max": float(np.max(disps)) if disps else 0.0,
                "split_events": int(stage_split_count),
                "bridge_events": int(stage_bridge_count),
            }
        )

    node_deg = _recompute_node_degrees_from_snakes(node_pos=node_pos, snakes=snakes)
    g["nodes"] = []
    for nid in sorted(node_pos.keys()):
        p = np.asarray(node_pos[nid], dtype=np.float32)
        deg = int(node_deg.get(int(nid), 0))
        kind = "junction" if deg >= 3 else ("endpoint" if deg <= 1 else "bend")
        g["nodes"].append(
            {
                "id": int(nid),
                "x": float(p[0]),
                "y": float(p[1]),
                "degree": int(deg),
                "kind": str(kind),
            }
        )

    g["edges"] = []
    for eid in sorted(snakes.keys()):
        s = snakes[eid]
        pts = np.asarray(s["points"], dtype=np.float32)
        if pts.shape[0] < 2:
            continue
        if pts.shape[0] >= 3:
            pts = _chaikin(pts, iterations=1, closed=False)
            pts = _resample_curve_to_points(pts, n_points=max(20, int(pts.shape[0])))
        u = int(s["u"])
        v = int(s["v"])
        pts[0] = np.asarray(node_pos[u], dtype=np.float32)
        pts[-1] = np.asarray(node_pos[v], dtype=np.float32)
        g["edges"].append(
            {
                "id": int(eid),
                "u": int(u),
                "v": int(v),
                "path_xy": [[float(p[0]), float(p[1])] for p in pts.tolist()],
                "length_px": float(_path_length(pts)),
            }
        )
    _refresh_graph_degrees(g)
    dbg = {
        "profile": str(profile),
        "iterations": int(total_iter),
        "base_iterations": int(iterations),
        "base_step_size": float(step_size),
        "log_every_iters": int(log_every_iters),
        "snake_edge_count": int(len(snakes)),
        "stages": stage_debug,
        "adaptive_metrics": metric_log,
        "corridor_max_dist": float(corridor_max_dist),
        "corridor_pull_gain": float(corridor_pull_gain),
        "topology_split_count": int(total_split_count),
        "topology_bridge_count": int(total_bridge_count),
        "topology_events": topology_events[:220],
    }
    return g, dbg


def _post_deformation_cleanup(graph: Dict[str, Any]) -> Dict[str, Any]:
    g = copy.deepcopy(graph)
    g = _remove_short_terminal_edges(g, min_length=6.0, max_passes=5)
    g = _simplify_edge_paths(g, epsilon=0.95, smooth_iterations=2)
    g = _merge_collinear_degree2_nodes(g, angle_tol_deg=10.0)
    g = _remove_short_terminal_edges(g, min_length=7.0, max_passes=4)
    g = _remove_weak_graph_components(g, min_total_length=24.0)
    _refresh_graph_degrees(g)
    return g


def _render_density_u8(density: np.ndarray) -> np.ndarray:
    den = np.asarray(density, dtype=np.float32)
    mx = float(den.max())
    if mx <= 1e-8:
        return np.zeros_like(den, dtype=np.uint8)
    return np.clip((den / mx) * 255.0, 0.0, 255.0).astype(np.uint8)


def _render_force_quiver(field_xy: np.ndarray, stride: int = 12) -> np.ndarray:
    h, w, _ = field_xy.shape
    img = np.zeros((h, w, 3), dtype=np.uint8)
    if cv2 is None:
        return img
    for y in range(0, h, max(4, int(stride))):
        for x in range(0, w, max(4, int(stride))):
            f = field_xy[y, x]
            n = float(np.linalg.norm(f))
            if n <= 1e-4:
                continue
            scale = min(10.0, 7.0 * n)
            p0 = (int(x), int(y))
            p1 = (int(round(x + scale * f[0])), int(round(y + scale * f[1])))
            cv2.arrowedLine(
                img,
                p0,
                p1,
                color=(80, 220, 255),
                thickness=1,
                line_type=cv2.LINE_AA,
                tipLength=0.25,
            )
    return img


def run_average_tag_force_deform_pipeline(
    mask_paths: Sequence[Path],
    out_dir: Path,
    canvas_size: int = 512,
    deform_profile: str = "aggressive_safe_v2",
    deform_log_every_iters: int = 40,
) -> Dict[str, Any]:
    with logging_redirect_tqdm(), timed_action(logger, f"force-deform render ({len(mask_paths)} masks)"), tqdm(
            total=13, desc="Force-deform", unit="stage", position=1,
            leave=False, disable=None) as bar:
        progress = StageProgress(bar, logger)
        try:
            return _run_average_tag_force_deform_pipeline(
                mask_paths, out_dir, canvas_size, deform_profile, deform_log_every_iters, progress
            )
        except Exception:
            progress.failed()
            raise


def _run_average_tag_force_deform_pipeline(
    mask_paths: Sequence[Path],
    out_dir: Path,
    canvas_size: int,
    deform_profile: str,
    deform_log_every_iters: int,
    progress: StageProgress,
) -> Dict[str, Any]:
    if cv2 is None:
        raise ModuleNotFoundError("OpenCV (cv2) is required for the density-force deformation average pipeline.")
    if not mask_paths:
        raise ValueError("No mask paths provided.")

    _ensure_dir(out_dir)
    logger.info(
        "Starting average_tag_force_deform: masks=%d canvas=%d profile=%s",
        len(mask_paths),
        int(canvas_size),
        str(deform_profile),
    )
    canvas_size = int(max(64, int(canvas_size)))
    stage_dirs = {
        "cleaned_masks": out_dir / "01_cleaned_masks",
        "cleaned_skeletons": out_dir / "02_cleaned_skeletons",
        "embedded_graphs": out_dir / "03_embedded_graphs",
        "simplified_graphs": out_dir / "04_simplified_graphs_hard",
        "normalized_graphs": out_dir / "05_normalized_graphs",
        "distance": out_dir / "06_graph_distance",
        "medoid": out_dir / "07_medoid_graph",
        "aligned_masks": out_dir / "08_aligned_masks",
        "density": out_dir / "09_consensus_density",
        "force": out_dir / "10_force_field",
        "deformed": out_dir / "11_deformed_medoid_graph",
        "snapshots": out_dir / "11_deformed_medoid_graph" / "iterations",
        "post": out_dir / "12_post_deformation_cleanup",
        "spline": out_dir / "13_spline_graph",
        "final": out_dir / "14_final_render",
    }
    for path in stage_dirs.values():
        _ensure_dir(path)

    used_masks: List[Dict[str, Any]] = []
    rejected_masks: List[Dict[str, Any]] = []
    progress.set_postfix_str("clean masks", refresh=False)
    for i, path in enumerate(tqdm(mask_paths, desc="Clean masks", unit="mask",
                                  position=2, leave=False, disable=None)):
        try:
            raw = _load_binary_mask(path, canvas_size=canvas_size)
        except Exception:
            continue
        if int((raw > 0).sum()) <= 0:
            continue
        quality = evaluate_tag_mask_quality(raw)
        if bool(quality.get("rejected", False)):
            qm = quality.get("metrics", {})
            logger.warning(
                "Average tag force-deform skipping rejected mask: path=%s reasons=%s fill=%.4f components=%d holes=%d circularity=%.4f",
                str(path),
                ",".join([str(x) for x in quality.get("reasons", [])]),
                float(qm.get("bbox_fill_ratio", 0.0)),
                int(qm.get("component_count", 0)),
                int(qm.get("hole_count", 0)),
                float(qm.get("circularity", 0.0)),
            )
            rejected_masks.append(
                {
                    "index": int(i),
                    "path": str(path),
                    "reasons": list(quality.get("reasons", [])),
                    "metrics": dict(qm),
                }
            )
            continue
        cleaned_bool = _clean_mask(raw, denoise_kernel=3, max_hole_area=72, min_fragment_area=56)
        if int(cleaned_bool.sum()) <= 24:
            continue
        prefix = f"{i:04d}_{_safe_stem(path)}"
        _save_u8_png((cleaned_bool.astype(np.uint8) * 255), stage_dirs["cleaned_masks"] / f"{prefix}__cleaned_mask.png")
        used_masks.append(
            {
                "index": int(i),
                "graph_id": int(i),
                "path": str(path),
                "prefix": prefix,
                "cleaned_bool": cleaned_bool,
            }
        )
    if not used_masks:
        raise ValueError("No valid non-empty masks after cleaning.")
    progress.update()

    skeleton_stage = SkeletonizationStage()
    graphs: List[Dict[str, Any]] = []
    graph_masks: List[Dict[str, Any]] = []
    progress.set_postfix_str("trace graphs", refresh=False)
    for i, m in enumerate(tqdm(used_masks, desc="Trace graphs", unit="mask",
                               position=2, leave=False, disable=None)):
        skel_u8, skel_meta = skeleton_stage.run((m["cleaned_bool"].astype(np.uint8) * 255))
        skel_bool = skel_u8 > 0
        skel_bool = _prune_short_skeleton_spurs(skel_bool, min_branch_len=12)
        skel_bool = _remove_small_components(skel_bool, min_area=8)
        _save_u8_png((skel_bool.astype(np.uint8) * 255), stage_dirs["cleaned_skeletons"] / f"{m['prefix']}__cleaned_skeleton.png")
        graph = _trace_embedded_graph_from_skeleton(skel_bool, graph_id=i, source_path=str(m["path"]))
        graph["meta"]["skeleton_meta"] = skel_meta
        _save_json(stage_dirs["embedded_graphs"] / f"graph_{i:04d}.json", _graph_json_payload(graph))
        _save_u8_png(_render_graph_basic(graph, canvas_size=canvas_size, thickness=1), stage_dirs["embedded_graphs"] / f"graph_{i:04d}__render.png")
        if not graph["edges"]:
            logger.warning("Skipping mask with no traceable skeleton edges: %s", m["path"])
            continue
        m["graph_id"] = len(graphs)
        graph["graph_id"] = len(graphs)
        graphs.append(graph)
        graph_masks.append(m)

    if not graphs:
        raise ValueError("No masks produced a traceable skeleton graph.")
    used_masks = graph_masks
    style = _median_tag_style(used_masks)
    progress.update()

    simplified_graphs: List[Dict[str, Any]] = []
    progress.set_postfix_str("simplify graphs", refresh=False)
    for i, g in enumerate(tqdm(graphs, desc="Simplify graphs", unit="graph",
                               position=2, leave=False, disable=None)):
        sg = _simplify_graph_hard(g)
        if not sg["edges"]:
            logger.warning("Graph simplification removed all edges; preserving traced graph for %s", g["source_path"])
            sg = g
        _save_json(stage_dirs["simplified_graphs"] / f"graph_{i:04d}.json", _graph_json_payload(sg))
        _save_u8_png(_render_graph_basic(sg, canvas_size=canvas_size, thickness=1), stage_dirs["simplified_graphs"] / f"graph_{i:04d}__render.png")
        simplified_graphs.append(sg)
    progress.update()

    normalized_graphs = [copy.deepcopy(g) for g in simplified_graphs]
    norm_meta = {
        "target_angle_rad": 0.0,
        "target_extent": 0.0,
        "target_slant": 0.0,
        "transforms": [],
    }
    logger.info(
        "Skipping secondary graph normalization: preserving upstream mask orientation (no extra rotate/shear)."
    )
    progress.set_postfix_str("prepare graphs", refresh=False)
    for i, g in enumerate(tqdm(normalized_graphs, desc="Prepare graphs", unit="graph",
                               position=2, leave=False, disable=None)):
        _save_json(stage_dirs["normalized_graphs"] / f"graph_{i:04d}.json", _graph_json_payload(g))
        _save_u8_png(_render_graph_basic(g, canvas_size=canvas_size, thickness=1), stage_dirs["normalized_graphs"] / f"graph_{i:04d}__render.png")
    progress.update()

    progress.set_postfix_str("graph distances", refresh=False)
    distance_matrix = _compute_distance_matrix(normalized_graphs, canvas_size=canvas_size)
    _save_distance_outputs(distance_matrix, stage_dirs["distance"])
    progress.update()
    progress.set_postfix_str("select representative", refresh=False)
    medoid_index = int(np.argmin(distance_matrix.sum(axis=1))) if distance_matrix.shape[0] > 1 else 0
    medoid_graph = copy.deepcopy(normalized_graphs[int(medoid_index)])
    _save_json(stage_dirs["medoid"] / "medoid_graph_pre_deformation.json", _graph_json_payload(medoid_graph))
    _save_u8_png(_render_graph_basic(medoid_graph, canvas_size=canvas_size, thickness=2), stage_dirs["medoid"] / "medoid_graph_pre_deformation.png")
    progress.update()

    progress.set_postfix_str("consensus density", refresh=False)
    density_raw, density_blur, aligned_masks, density_debug = _build_density_map(
        used_masks=used_masks,
        norm_meta=norm_meta,
        medoid_index=int(medoid_index),
        canvas_size=canvas_size,
        blur_sigma=3.2,
    )
    for i, am in enumerate(tqdm(aligned_masks, desc="Save aligned masks", unit="mask",
                                position=2, leave=False, disable=None)):
        _save_u8_png((am.astype(np.uint8) * 255), stage_dirs["aligned_masks"] / f"aligned_mask_{i:04d}.png")

    _save_u8_png(_render_density_u8(density_raw), stage_dirs["density"] / "density_raw.png")
    _save_u8_png(_render_density_u8(density_blur), stage_dirs["density"] / "density_blurred.png")
    support = density_blur >= float(density_debug["support_threshold"])
    _save_u8_png((support.astype(np.uint8) * 255), stage_dirs["density"] / "density_support_region.png")
    support_outside_dist, support_pull_xy = _build_support_corridor_fields(support)
    progress.update()

    progress.set_postfix_str("force field", refresh=False)
    field_xy_base, force_debug = _compute_force_field(
        density_blur=density_blur,
        support=support,
        density_weight=0.58,
        support_weight=0.42,
    )
    field_xy, stylized_debug = _compute_stylized_flow_field(
        density_blur=density_blur,
        support=support,
        base_field_xy=field_xy_base,
        base_gain=2.20,
        curl_weight=0.44,
        radial_weight=0.05,
        blend=0.62,
        max_force=2.10,
    )
    _save_u8_png(_render_force_quiver(field_xy, stride=12), stage_dirs["force"] / "force_field_quiver.png")
    _save_json(
        stage_dirs["force"] / "force_field_debug.json",
        {"density": density_debug, "force": force_debug, "stylized_force": stylized_debug},
    )
    progress.update()

    progress.set_postfix_str("deformation", refresh=False)
    snapshot_paths: List[str] = []

    def save_snapshot(iteration: int, canvas: np.ndarray) -> None:
        path = stage_dirs["snapshots"] / f"iteration_{iteration:06d}.png"
        _save_u8_png(canvas, path)
        snapshot_paths.append(str(path))
        logger.info("Saved force-deform iteration %d: %s", iteration, path)

    deformed_graph, deform_debug = _deform_medoid_graph_with_force_field(
        medoid_graph=medoid_graph,
        field_xy=field_xy,
        canvas_size=canvas_size,
        iterations=220,
        step_size=0.32,
        profile=str(deform_profile),
        log_every_iters=int(deform_log_every_iters),
        support_outside_dist=support_outside_dist,
        support_pull_xy=support_pull_xy,
        corridor_max_dist=20.0,
        corridor_pull_gain=0.38,
        snapshot=save_snapshot,
    )
    _save_json(stage_dirs["deformed"] / "deformed_medoid_graph.json", _graph_json_payload(deformed_graph))
    _save_u8_png(_render_graph_basic(deformed_graph, canvas_size=canvas_size, thickness=2), stage_dirs["deformed"] / "deformed_medoid_graph.png")
    progress.update()

    progress.set_postfix_str("post-cleanup", refresh=False)
    cleaned_graph = _post_deformation_cleanup(deformed_graph)
    _save_json(stage_dirs["post"] / "post_deformation_graph.json", _graph_json_payload(cleaned_graph))
    _save_u8_png(_render_graph_basic(cleaned_graph, canvas_size=canvas_size, thickness=2), stage_dirs["post"] / "post_deformation_graph.png")
    progress.update()

    progress.set_postfix_str("spline graph", refresh=False)
    spline_graph = _prepare_spline_graph(cleaned_graph)
    _save_json(stage_dirs["spline"] / "spline_graph.json", _graph_json_payload(spline_graph))
    _save_u8_png(_render_graph_basic(spline_graph, canvas_size=canvas_size, thickness=2), stage_dirs["spline"] / "spline_graph.png")
    progress.update()

    progress.set_postfix_str("final render", refresh=False)
    median_width = style["median_stroke_width_px"]
    thickness = max(1, int(round(median_width))) if median_width is not None else 4
    ink_mask = _render_final_average_tag(spline_graph, canvas_size=canvas_size, base_thickness=thickness)
    _save_u8_png(ink_mask, stage_dirs["final"] / "final_average_tag_mask.png")
    save_rgb_png(_colorize_sketch(ink_mask, style["median_color_rgb"] or [0, 0, 0]),
                 stage_dirs["final"] / "final_average_tag.png")
    style["rendered_stroke_width_px"] = thickness
    progress.update()

    progress.set_postfix_str("metadata", refresh=False)
    outputs = {
        "cleaned_masks": str(stage_dirs["cleaned_masks"]),
        "cleaned_skeletons": str(stage_dirs["cleaned_skeletons"]),
        "simplified_hard_graphs": str(stage_dirs["simplified_graphs"]),
        "normalized_graphs": str(stage_dirs["normalized_graphs"]),
        "graph_distance_matrix_npy": str(stage_dirs["distance"] / "graph_distance_matrix.npy"),
        "selected_medoid_graph": str(stage_dirs["medoid"] / "medoid_graph_pre_deformation.json"),
        "consensus_density_blurred_png": str(stage_dirs["density"] / "density_blurred.png"),
        "force_field_quiver_png": str(stage_dirs["force"] / "force_field_quiver.png"),
        "deformed_medoid_graph": str(stage_dirs["deformed"] / "deformed_medoid_graph.json"),
        "deformation_snapshots": snapshot_paths,
        "post_deformation_graph": str(stage_dirs["post"] / "post_deformation_graph.json"),
        "spline_graph": str(stage_dirs["spline"] / "spline_graph.json"),
        "final_rendered_average_tag": str(stage_dirs["final"] / "final_average_tag.png"),
        "final_average_tag_mask": str(stage_dirs["final"] / "final_average_tag_mask.png"),
    }
    meta = {
        "pipeline": "graph_medoid_density_force_deformation",
        "input_mask_count_total": int(len(mask_paths)),
        "input_mask_count_used": int(len(used_masks)),
        "input_mask_count_rejected": int(len(rejected_masks)),
        "graph_count": int(len(normalized_graphs)),
        "canvas_size": int(canvas_size),
        "medoid_index": int(medoid_index),
        "medoid_source_path": str(medoid_graph.get("source_path", "")),
        "rejected_masks": rejected_masks,
        "normalization": norm_meta,
        "density_debug": density_debug,
        "force_debug": force_debug,
        "stylized_force_debug": stylized_debug,
        "deformation_debug": deform_debug,
        "final_style": style,
        "outputs": outputs,
    }
    _save_json(out_dir / "average_tag_force_deform__meta.json", meta)
    progress.update()
    return meta


def run_average_tag_force_deform_for_run(
    run_root: Path,
    out_dir: Path | None = None,
    pattern: str = "*__05_tag_normalized_mask.png",
    canvas_size: int = 512,
    deform_profile: str = "aggressive_safe_v2",
    deform_log_every_iters: int = 40,
) -> Dict[str, Any]:
    masks = collect_tag_masks(run_root, pattern=pattern)
    if not masks:
        raise ValueError(f"No tag masks found under {run_root} with pattern {pattern!r}.")
    if out_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = run_root / f"average_tag_force_deform_{stamp}"
    return run_average_tag_force_deform_pipeline(
        mask_paths=masks,
        out_dir=out_dir,
        canvas_size=int(canvas_size),
        deform_profile=str(deform_profile),
        deform_log_every_iters=int(deform_log_every_iters),
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Average graffiti generation: representative graph + consensus density force deformation."
    )
    parser.add_argument("--search-root", type=str, default="runs", help="Runs root (or a specific run dir). Latest run is auto-selected.")
    parser.add_argument("--pattern", type=str, default="*__05_tag_normalized_mask.png", help="Mask filename pattern.")
    parser.add_argument("--out-dir", type=str, default=None, help="Output folder. Defaults to <current-run>/average_tag_force_deform_<timestamp>.")
    parser.add_argument("--canvas-size", type=int, default=512, help="Working canvas size.")
    parser.add_argument("--deform-profile", type=str, default="aggressive_safe_v2", help="Deformation profile: aggressive_safe_v3, aggressive_safe_v2, aggressive_tag, or legacy.")
    parser.add_argument("--deform-log-every-iters", type=int, default=40, help="Progress log interval during deformation iterations.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        )
    args = parse_args(argv)
    search_root = Path(args.search_root).resolve()
    if not search_root.exists():
        raise SystemExit(f"Search root does not exist: {search_root}")
    run_root = _resolve_current_run_dir(search_root)
    out_dir = Path(args.out_dir).resolve() if args.out_dir else None
    meta = run_average_tag_force_deform_for_run(
        run_root=run_root,
        out_dir=out_dir,
        pattern=str(args.pattern),
        canvas_size=int(args.canvas_size),
        deform_profile=str(args.deform_profile),
        deform_log_every_iters=int(args.deform_log_every_iters),
    )
    print(
        json.dumps(
            {
                "run_root": str(run_root),
                "out_dir": str(out_dir) if out_dir is not None else None,
                "input_mask_count_used": int(meta["input_mask_count_used"]),
                "graph_count": int(meta["graph_count"]),
                "medoid_index": int(meta["medoid_index"]),
                "final_rendered_average_tag": str(meta["outputs"]["final_rendered_average_tag"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
