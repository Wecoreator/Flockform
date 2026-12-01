"""Build graph inputs for weighted synthesis from saved masks or PostgreSQL."""

from __future__ import annotations

import logging

import cv2
import numpy as np

from ..masks.metrics import stroke_width_px
from ..masks.skeleton import SkeletonizationStage
from .graph_render import (
    _clean_mask,
    _prune_short_skeleton_spurs,
    _remove_small_components,
    _simplify_graph_hard,
    _trace_embedded_graph_from_skeleton,
)

logger = logging.getLogger(__name__)


def graph_from_mask(mask: np.ndarray, graph_id: int,
                    source_path: str, skeleton: np.ndarray | None = None) -> dict | None:
    raw = np.asarray(mask, dtype=np.uint8)
    if raw.shape != (512, 512):
        raw = cv2.resize(raw, (512, 512), interpolation=cv2.INTER_NEAREST)
    cleaned = _clean_mask(raw > 127, denoise_kernel=3, max_hole_area=72, min_fragment_area=56)
    if cleaned.sum() <= 24:
        return None
    if skeleton is None:
        skeleton, _ = SkeletonizationStage().run(cleaned.astype(np.uint8) * 255)
    elif skeleton.shape != (512, 512):
        skeleton = cv2.resize(skeleton, (512, 512), interpolation=cv2.INTER_NEAREST)
    pixels = _prune_short_skeleton_spurs(skeleton > 127, min_branch_len=12)
    pixels = _remove_small_components(pixels, min_area=8)
    graph = _trace_embedded_graph_from_skeleton(pixels, graph_id=graph_id,
                                                source_path=source_path)
    if not graph["edges"]:
        return None
    simplified = _simplify_graph_hard(graph)
    result = simplified if simplified["edges"] else graph
    # Measured on the cleaned 512 px mask with the ingestion estimator; "auto" stroke width
    # in weighted synthesis combines these per-source values.
    width = stroke_width_px(cleaned.astype(np.uint8) * 255)
    result["stroke_width_px"] = None if width is None else float(width)
    return result


def nearby_graph_inputs(rows: list, limit: int | None = None) -> tuple[list[dict], list[dict]]:
    graphs, sources = [], []
    for row in rows:
        mask = cv2.imdecode(np.frombuffer(row.normalized_png, np.uint8), cv2.IMREAD_GRAYSCALE)
        skeleton = cv2.imdecode(np.frombuffer(row.skeleton_png, np.uint8), cv2.IMREAD_GRAYSCALE)
        if mask is None or skeleton is None:
            logger.warning("Skipping invalid stored mask for image %s", row.image_id)
            continue
        graph = graph_from_mask(mask, len(graphs), f"database:{row.image_id}:tag:{row.tag_index}", skeleton)
        if graph is None:
            logger.warning("Skipping image %s: stored mask did not produce a graph", row.image_id)
            continue
        graphs.append(graph)
        sources.append({"graph_id": int(graph["graph_id"]), "image_id": row.image_id,
                        "filename": row.filename, "tag_index": row.tag_index,
                        "latitude": row.latitude, "longitude": row.longitude,
                        "distance_km": row.distance_km,
                        "processing_version": row.processing_version,
                        "stroke_width_px": row.stroke_width_px,
                        "color_rgb": row.color_rgb})
        if limit is not None and len(graphs) >= limit:
            break
    return graphs, sources


def default_graph_weights(graphs: list[dict]) -> np.ndarray:
    """Bounded nonuniform complexity weights used for non-geographic batches."""
    w = np.asarray([.65 + .85 * np.exp(-.5 * ((len(g["edges"]) - 29) / 24.) ** 2)
                    for g in graphs], np.float64)
    return w / w.sum()
