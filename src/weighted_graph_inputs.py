"""Build graph inputs for weighted synthesis from saved masks or PostgreSQL."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from .average_tag_graph import (
    _clean_mask, _prune_short_skeleton_spurs, _remove_small_components,
    _trace_embedded_graph_from_skeleton, collect_tag_masks,
)
from .average_tag_force_deform import _simplify_graph_hard
from .skeleton import SkeletonizationStage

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
    return simplified if simplified["edges"] else graph


def local_graph_inputs(run_root: Path, pattern: str, count: int,
                       selection_seed: int) -> tuple[list[dict], list[dict]]:
    """Select quality-filtered tags from distinct photos, as in the prototype."""
    paths = collect_tag_masks(run_root, pattern)
    by_image: dict[Path, list[Path]] = {}
    for path in paths:
        by_image.setdefault(path.parents[2], []).append(path)
    candidates = []
    for image in sorted(by_image):
        options = []
        for path in by_image[image]:
            try:
                mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                if mask is None:
                    raise ValueError("Cannot decode mask")
                graph = graph_from_mask(mask, 0, str(path))
            except (ValueError, cv2.error) as exc:
                logger.warning("Skipping unusable normalized mask %s: %s", path, exc)
                continue
            if graph is None:
                continue
            edges = len(graph["edges"])
            length = sum(float(e["length_px"]) for e in graph["edges"])
            if 8 <= edges <= 100 and 220 <= length <= 3500:
                score = abs(edges - 30) / 30 + abs(length - 1800) / 1800
                options.append((score, path, graph))
        if options:
            _, path, graph = min(options, key=lambda option: (option[0], str(option[1])))
            candidates.append((image, path, graph))
    if len(candidates) > count:
        rng = np.random.default_rng(selection_seed)
        candidates = [candidates[i] for i in sorted(rng.choice(len(candidates), count, replace=False))]
    graphs, sources = [], []
    for image, path, graph in candidates:
        graph["graph_id"] = len(graphs)
        graphs.append(graph)
        sources.append({"graph_id": int(graph["graph_id"]), "image": image.name,
                        "mask_path": str(path)})
    return graphs, sources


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
