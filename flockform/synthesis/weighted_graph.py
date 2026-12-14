"""Weighted graph-motif synthesis from extracted graffiti graphs."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..masks.metrics import average_ink_color, ink_palette
from .graph_core import (
    compact_nodes,
    prune_fragments,
    separate_detached_components,
    snap_tips,
    solve_distance,
    splice,
)
from .graph_render import _render_final_average_tag, _render_graph_basic
from .piece_render import input_digest, piece_genome, piece_roles, piece_style, render_piece

SIZE = 512
SLOTS = ((0, 175), (175, 335), (335, 512))

def save_png(image: np.ndarray, path: Path) -> None:
    Image.fromarray(np.asarray(image, np.uint8)).save(path)


def edge_length(graph: dict) -> float:
    return sum(float(e.get("length_px", 0)) for e in graph["edges"])


def slot_features(masks: list[np.ndarray], graphs: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Spatial strokes and junction/loop/tangent statistics per graph region."""
    rows, structures = [], []
    for mask, graph in zip(masks, graphs):
        features = []
        topology = []
        for lo, hi in SLOTS:
            crop = mask[:, lo:hi]
            small = cv2.resize(crop, (48, 64), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.
            small = cv2.GaussianBlur(small, (0, 0), sigmaX=2.0)
            vector = small.ravel()
            features.append(vector / max(float(np.linalg.norm(vector)), 1e-6))
            counts = np.zeros(10, np.float32)
            for node in graph["nodes"]:
                if lo <= float(node["x"]) < hi:
                    deg = int(node.get("degree", 2))
                    counts[0 if deg <= 1 else 2 if deg >= 3 else 1] += 1
            for edge in graph["edges"]:
                p = np.asarray(edge["path_xy"], np.float32)
                if len(p) < 2 or not lo <= float(np.median(p[:, 0])) < hi:
                    continue
                le = float(edge.get("length_px", 0))
                counts[3] += int(edge["u"] == edge["v"])
                counts[4] += float(le > 80)
                counts[5] += le / 100
                delta = p[-1] - p[0]
                angle = float(np.arctan2(delta[1], delta[0]) % np.pi)
                counts[6 + min(3, int(angle / np.pi * 4))] += min(le / 50., 4.)
            counts = np.sqrt(counts)
            topology.append(counts / max(float(np.linalg.norm(counts)), 1e-6))
        rows.append(features)
        structures.append(topology)
    return np.asarray(rows, np.float32), np.asarray(structures, np.float32)


def vote_motifs(features: np.ndarray, structure: np.ndarray,
                weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each graph (including those never copied) votes for each source motif."""
    n = len(weights)
    similarity = np.zeros((3, n, n), np.float32)
    votes = np.zeros((3, n), np.float64)
    for slot in range(3):
        cos = np.clip(features[:, slot] @ features[:, slot].T, 0., 1.)
        topo = np.clip(structure[:, slot] @ structure[:, slot].T, 0., 1.)
        # Positive floor: all examples can vote against a motif rather than
        # vanishing when their stroke pattern differs substantially.
        similarity[slot] = .08 + .92 * (.68 * cos ** 3 + .32 * topo)
        votes[slot] = weights @ similarity[slot]
    return votes, similarity


def candidate_triples(votes: np.ndarray, graph_ids: list[int], top: int = 10) -> list[tuple[int, int, int]]:
    pools = [np.argsort(-votes[s])[:top] for s in range(3)]
    options = []
    for a in pools[0]:
        for b in pools[1]:
            for c in pools[2]:
                if len({int(a), int(b), int(c)}) < 3:
                    continue
                score = float(votes[0, a] + votes[1, b] + votes[2, c])
                options.append((score, (int(a), int(b), int(c))))
    options.sort(key=lambda v: (-v[0], tuple(graph_ids[i] for i in v[1])))
    # Avoid showing three visually identical triples.
    chosen = []
    for _, triple in options:
        if all(sum(a == b for a, b in zip(triple, existing)) <= 1 for existing in chosen):
            chosen.append(triple)
        if len(chosen) == 3:
            break
    if not chosen:
        raise ValueError("No compatible three-donor combination")
    return chosen


def components(graph: dict) -> list[float]:
    adjacency = {int(n["id"]): [] for n in graph["nodes"]}
    for e in graph["edges"]:
        adjacency[int(e["u"])].append(e)
        adjacency[int(e["v"])].append(e)
    seen, lengths = set(), []
    for nid in adjacency:
        if nid in seen:
            continue
        stack, used = [nid], {}
        seen.add(nid)
        while stack:
            for e in adjacency[stack.pop()]:
                used[int(e["id"])] = e
                for other in (int(e["u"]), int(e["v"])):
                    if other not in seen:
                        seen.add(other)
                        stack.append(other)
        if used:
            lengths.append(sum(float(e["length_px"]) for e in used.values()))
    return sorted(lengths, reverse=True)


def weighted_force(graphs: list[dict], weights: np.ndarray, similarity: np.ndarray,
                   selected: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Locally matched forces from every input; streaming memory O(canvas)."""
    numerator = np.zeros((SIZE, SIZE, 2), np.float32)
    denominator = np.zeros((SIZE, SIZE), np.float32)
    nearest = np.full((SIZE, SIZE), 100., np.float32)
    contrib = np.zeros((3, len(graphs)), np.float64)
    yy, xx = np.indices((SIZE, SIZE), dtype=np.float32)
    coordinates = np.stack([xx, yy], axis=-1)
    background = np.ones((SIZE, SIZE), np.uint8)
    # Slots accumulate independently, so each receives contributions in the
    # same graph order while all three reuse the graph's raster.
    for i, graph in enumerate(graphs):
        ink = np.zeros((SIZE, SIZE), np.uint8)
        for edge in graph["edges"]:
            pts = np.rint(np.asarray(edge["path_xy"], np.float32)).astype(np.int32)
            if len(pts) >= 2:
                cv2.polylines(ink, [pts.reshape(-1, 1, 2)], False, 255, thickness=2)
        for slot, (lo, hi) in enumerate(SLOTS):
            band = slice(lo, hi)
            left, right = max(0, lo - 16), min(SIZE, hi + 16)
            strip = ink[:, left:right]
            ys, xs = np.nonzero(strip)
            if not ys.size:
                continue
            xs += left
            # Keep the distance transform's original canvas and traversal so
            # nearest-pixel labels still break equidistant ties the same way.
            background.fill(1)
            background[ys, xs] = 0
            dist, labels = cv2.distanceTransformWithLabels(
                background, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
            ink_labels = labels[ys, xs]
            lookup = np.zeros((int(ink_labels.max()) + 1, 2), np.float32)
            lookup[ink_labels] = np.stack([xs, ys], axis=1)
            d = dist[:, band]
            toward = lookup[labels[:, band]] - coordinates[:, band]
            # Sum the bounded force; no single strong tag can hijack the snake.
            unit = toward / np.maximum(np.linalg.norm(toward, axis=2, keepdims=True), 1.)
            relevance = float(weights[i] * similarity[slot, selected[slot], i])
            contrib[slot, i] = relevance
            spatial = relevance * np.exp(-d / 35.)
            numerator[:, band] += unit * spatial[:, :, None]
            denominator[:, band] += spatial
            nearest[:, band] = np.minimum(nearest[:, band], d)
    field = numerator / np.maximum(denominator[:, :, None], 1e-6)
    for c in range(2):
        field[:, :, c] = cv2.GaussianBlur(field[:, :, c], (0, 0), sigmaX=3.)
    for slot in range(3):
        contrib[slot] /= max(contrib[slot].sum(), 1e-12)
    return field, nearest, contrib


def contact_sheet(graphs: list[dict], ids: list[int], weights: np.ndarray) -> Image.Image:
    tile = 124
    sheet = Image.new("RGB", (10 * tile, ((len(graphs) + 9) // 10) * (tile + 25)), "white")
    for i, graph in enumerate(graphs):
        ink = _render_graph_basic(graph, SIZE, thickness=2)
        thumb = cv2.resize(ink, (tile, tile), interpolation=cv2.INTER_AREA)
        tile_img = Image.fromarray(thumb).convert("RGB")
        x, y = (i % 10) * tile, (i // 10) * (tile + 25)
        sheet.paste(tile_img, (x, y + 25))
        ImageDraw.Draw(sheet).text((x + 4, y + 5), f"{ids[i]}  {weights[i]*len(graphs):.2f}x", fill="black")
    return sheet


def vote_image(graphs: list[dict], ids: list[int], votes: np.ndarray,
               chosen: tuple[int, int, int]) -> Image.Image:
    sheet = Image.new("RGB", (3 * 330, 4 * 210), "white")
    draw = ImageDraw.Draw(sheet)
    for slot in range(3):
        draw.text((slot * 330 + 8, 4), f"{('LEFT', 'MIDDLE', 'RIGHT')[slot]}: {len(graphs)}-image vote", fill="black")
        top = list(np.argsort(-votes[slot])[:4])
        if chosen[slot] not in top:
            top[-1] = chosen[slot]
        for row, i in enumerate(top):
            im = _render_graph_basic(graphs[i], SIZE, thickness=2)
            lo, hi = SLOTS[slot]
            crop = im[:, lo:hi]
            preview = cv2.resize(crop, (288, 160), interpolation=cv2.INTER_AREA)
            x, y = slot * 330 + 15, row * 210 + 42
            sheet.paste(Image.fromarray(preview).convert("RGB"), (x, y))
            draw.text((x, y - 20), f"graph {ids[i]}  vote={votes[slot, i]:.3f}"
                      + ("  SELECTED" if i == chosen[slot] else ""), fill="black")
    return sheet


def labelled_tile(image: np.ndarray, text: str, size: int = 512) -> Image.Image:
    rgb = image if image.ndim == 3 else np.stack([image] * 3, axis=2)
    resized = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    tile = Image.new("RGB", (size, size + 40), "white")
    tile.paste(Image.fromarray(np.uint8(resized)).convert("RGB"), (0, 40))
    ImageDraw.Draw(tile).text((8, 12), text, fill="black", font=ImageFont.load_default())
    return tile


STROKE_WIDTH_RANGE = (2, 24)
FALLBACK_STROKE_WIDTH = 9


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Smallest value whose cumulative weight reaches half of the total."""
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(np.asarray(weights, np.float64)[order])
    return float(np.asarray(values, np.float64)[order][np.searchsorted(cumulative, cumulative[-1] / 2)])


def resolve_stroke_width(setting: int | str, graphs: list[dict], weights: np.ndarray) -> tuple[int, float | None]:
    """Rendered stroke width in canvas pixels and the measured weighted median (None if forced).

    "auto" takes the location-weighted median of each source's ``stroke_width_px`` (measured by
    graph_from_mask on the normalized 512 px mask); the median is robust to a few unusually thin
    or thick tags. An integer forces the width. Both are clipped to STROKE_WIDTH_RANGE.
    """
    low, high = STROKE_WIDTH_RANGE
    if isinstance(setting, str):
        if setting.strip().lower() != "auto":
            raise ValueError("stroke_width must be 'auto' or an integer")
        measured = [(g.get("stroke_width_px"), wt) for g, wt in zip(graphs, weights)]
        measured = [(float(v), float(wt)) for v, wt in measured if v is not None and np.isfinite(v) and v > 0]
        if not measured:
            return FALLBACK_STROKE_WIDTH, None
        median = weighted_median(np.array([v for v, _ in measured]), np.array([wt for _, wt in measured]))
        return int(np.clip(np.rint(median), low, high)), median
    if isinstance(setting, bool) or not isinstance(setting, (int, np.integer)):
        raise ValueError("stroke_width must be 'auto' or an integer")
    return int(np.clip(setting, low, high)), None


def synthesize_weighted_graph(
    graphs: list[dict], weights: np.ndarray, out_dir: Path,
    *, stroke_width: int | str = "auto", color_rgb: tuple[int, int, int] | None = None,
    sources: list[dict] | None = None, seam_gap_px: int = 24,
    min_detached_length_px: float = 90., max_components: int = 8,
    detached_clearance_px: int = 6,
    debug: bool = False,
    progress=None,
    preview=None,
    render_style: str = "piece",
    tag_max_width_px: float = 14, piece_min_width_px: float = 24,
) -> dict:
    """Build a seed-free tag; all provided graphs vote and exert local force.

    Inputs must be normalized to the 512px canvas. `sources` preserves source
    provenance (including distance for geographic queries) in the report.
    """
    if render_style not in ("piece", "flat"):
        raise ValueError("render_style must be 'piece' or 'flat'")
    if len(graphs) < 3:
        raise ValueError("Weighted graph synthesis needs at least three usable images")
    if len(graphs) != len(weights):
        raise ValueError("Each input graph must have a weight")
    w = np.asarray(weights, np.float64)
    if not np.all(np.isfinite(w)) or np.any(w <= 0):
        raise ValueError("Input weights must all be finite and positive")
    w /= w.sum()
    def report(stage: str, fraction: float = 0.0) -> None:
        # Optional UI hook (stage name, 0..1 within the stage); never affects the result.
        if progress is not None:
            progress(stage, fraction)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = [int(g["graph_id"]) for g in graphs]
    thickness, measured_width = resolve_stroke_width(stroke_width, graphs, w)
    if color_rgb is None:
        palette = ink_palette(sources or [], w)
        color_rgb = average_ink_color(sources or [], w)
    else:
        palette = [(tuple(int(c) for c in color_rgb), 1.0)]

    def colorize(ink: np.ndarray) -> np.ndarray:
        alpha = ink.astype(np.float32)[:, :, None] / 255.
        return np.rint(255 * (1 - alpha) + np.asarray(color_rgb) * alpha).astype(np.uint8)

    def emit_preview(stage: str, graph: dict) -> None:
        if preview is None:
            return
        rgb = colorize(_render_final_average_tag(graph, SIZE, thickness))
        small = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA)
        ok, png = cv2.imencode(".png", cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
        if ok:
            preview(stage, png.tobytes())

    report("vote")
    masks = [_render_graph_basic(g, SIZE, thickness=2) for g in graphs]
    if debug:
        contact_sheet(graphs, ids, w).save(out_dir / "01_inputs.png")
    spatial, structure = slot_features(masks, graphs)
    votes, similarity = vote_motifs(spatial, structure, w)
    assemblies = []
    for triple in candidate_triples(votes, ids):
        graph, info = splice([graphs[i] for i in triple], (175, 335), seam_gap_px,
                             min_component=min_detached_length_px,
                             max_components=max_components)
        sizes = components(graph)
        if not sizes:
            continue
        score = (sum(float(votes[s, triple[s]]) for s in range(3))
                 + .02 * sizes[0] / sum(sizes) - .0003 * len(graph["edges"]))
        assemblies.append((score, triple, graph, info, sizes))
    if not assemblies:
        raise ValueError("No assembled graph survived the component-length filter")
    assemblies.sort(key=lambda entry: -entry[0])
    _, chosen, assembled, splice_debug, before_sizes = assemblies[0]
    emit_preview("assembly", assembled)
    if debug:
        vote_image(graphs, ids, votes, chosen).save(out_dir / "02_motif_votes.png")
        candidates = Image.new("RGB", (SIZE * len(assemblies), SIZE + 40), "white")
        for k, (score, triple, graph, _, _) in enumerate(assemblies):
            img = _render_final_average_tag(graph, SIZE, thickness)
            candidates.paste(labelled_tile(img, f"Candidate {k+1} | source IDs {[ids[i] for i in triple]} | score {score:.3f}"),
                             (SIZE * k, 0))
        candidates.save(out_dir / "03_candidates.png")
        assembly_img = _render_final_average_tag(assembled, SIZE, thickness)
        save_png(assembly_img, out_dir / "04_assembly.png")
        (out_dir / "04_assembly_graph.json").write_text(json.dumps(assembled, indent=2))
    report("force")
    field, distance, contributions = weighted_force(graphs, w, similarity, chosen)
    if debug:
        flow = np.full((SIZE, SIZE, 3), 255, np.uint8)
        for y in range(16, SIZE, 22):
            for x in range(16, SIZE, 22):
                vec = field[y, x]
                if np.linalg.norm(vec) > .08:
                    cv2.arrowedLine(flow, (x, y), (int(x + vec[0] * 11), int(y + vec[1] * 11)),
                                    (20, 85, 160), 1, tipLength=.3)
        for x in (175, 335):
            cv2.line(flow, (x, 0), (x, SIZE - 1), (170, 170, 170), 1)
        save_png(cv2.cvtColor(flow, cv2.COLOR_BGR2RGB), out_dir / "05_weighted_force.png")
    relaxed = solve_distance(
        assembled, field, distance, SIZE, iterations=145, field_gain=.095,
        anchor=.018, lap_gain=.21, displacement_smooth=.10,
        on_iteration=lambda i, n: report("relax", i / n),
    )
    emit_preview("relaxed", relaxed)
    if debug:
        relaxed_img = _render_final_average_tag(relaxed, SIZE, thickness)
        save_png(relaxed_img, out_dir / "06_relaxed.png")
    report("finish")
    final = copy.deepcopy(relaxed)
    snaps = snap_tips(final, distance, max_gap=16, support_limit=4,
                      preserve_components=True)
    contracted = compact_nodes(final, threshold=13)
    removed, components_removed = prune_fragments(final, distance, min_spur=22,
                                                   support_limit=3.5,
                                                   min_component=min_detached_length_px)
    moves = separate_detached_components(final, SIZE, thickness, detached_clearance_px)
    final_img = _render_final_average_tag(final, SIZE, thickness)
    if debug:
        save_png(final_img, out_dir / "07_fused.png")
        (out_dir / "final_graph.json").write_text(json.dumps(final, indent=2))
    piece_info = None
    if render_style == "piece":
        style = piece_style(measured_width, tag_max_width_px, piece_min_width_px)
        genome = piece_genome(input_digest(graphs), style)
        rgb = render_piece(final, genome, palette, thickness, SIZE)
        save_png(rgb, out_dir / "final_average_tag.png")
        roles = piece_roles(palette)
        piece_info = {**{k: v for k, v in genome.items() if k != "seed"},
                      "palette": [{"rgb": list(c), "share": sh} for c, sh in palette],
                      "roles": {k: list(roles[k]) for k in ("main", "second", "outline", "block")}}
    else:
        rgb = colorize(final_img)
        rgba = np.empty((*final_img.shape, 4), dtype=np.uint8)
        rgba[:, :, :3] = color_rgb
        rgba[:, :, 3] = final_img
        save_png(rgba, out_dir / "final_average_tag.png")
    report("done", 1.0)
    if debug:
        stages = [
            ("1. Source graphs", np.asarray(Image.open(out_dir / "01_inputs.png"))),
            ("2. Weighted motif votes", np.asarray(Image.open(out_dir / "02_motif_votes.png"))),
            ("3. New candidate graphs", np.asarray(candidates)),
            ("4. Assembled graph", assembly_img),
            ("5. Weighted force", np.asarray(Image.open(out_dir / "05_weighted_force.png"))),
            ("6. Relaxed snakes", relaxed_img),
            ("7. Fusion and cleanup", final_img),
            ("8. Final render", rgb),
        ]
        journey = Image.new("RGB", (4 * SIZE, 2 * (SIZE + 40)), "#ddd")
        for k, (label, image) in enumerate(stages):
            journey.paste(labelled_tile(image, label), ((k % 4) * SIZE, (k // 4) * (SIZE + 40)))
        journey.save(out_dir / "journey.png")
    deletion = np.zeros((3, len(graphs)))
    for s in range(3):
        vote = votes[s, chosen[s]]
        for i in range(len(graphs)):
            without = (vote - w[i] * similarity[s, chosen[s], i]) / (1 - w[i])
            deletion[s, i] = abs(vote - without)
    report = {
        "pipeline": "weighted_graph_assembly", "input_count": len(graphs),
        "inputs": sources or [{"graph_id": gid} for gid in ids],
        "normalized_weights": w.tolist(),
        "selected_motif_sources": [ids[i] for i in chosen],
        "candidate_sources": [[ids[i] for i in triple] for _, triple, *_ in assemblies],
        "candidate_scores": [float(score) for score, *_ in assemblies],
        "motif_contribution_normalized": contributions.tolist(),
        "leave_one_out_motif_vote_change": deletion.tolist(),
        "topology": {"before_edges": len(assembled["edges"]), "before_components": before_sizes,
                     "final_edges": len(final["edges"]), "final_components": components(final),
                      "snaps": snaps, "contracted": contracted, "pruned_spurs": removed,
                      "pruned_component_edges": components_removed,
                      "detached_component_moves": moves},
        "render_style": render_style, "piece": piece_info,
        "splice": splice_debug, "rendered_stroke_width_px": thickness,
        "measured_stroke_width_px": measured_width, "stroke_width_setting": stroke_width,
        "component_settings": {"seam_gap_px": seam_gap_px,
                               "min_detached_length_px": min_detached_length_px,
                               "max_components": max_components,
                               "detached_clearance_px": detached_clearance_px},
        "outputs": {"final_rendered_average_tag": str(out_dir / "final_average_tag.png"),
                    "journey": str(out_dir / "journey.png"),
                    "final_graph": str(out_dir / "final_graph.json")},
    }
    if debug:
        (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    else:
        report["outputs"] = {"final_rendered_average_tag": str(out_dir / "final_average_tag.png")}
    return report

