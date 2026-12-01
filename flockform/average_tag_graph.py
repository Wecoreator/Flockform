"""Mask and graph helpers: skeleton tracing, graph clean-up and simplification, distances."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from tqdm.auto import tqdm


def _ensure_dir(path: Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def _save_json(path: Path, payload: Any) -> None:
    _ensure_dir(Path(path).parent)
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _save_u8_png(image: np.ndarray, path: Path) -> None:
    _ensure_dir(Path(path).parent)
    Image.fromarray(np.asarray(image, dtype=np.uint8)).save(path)


def _safe_stem(path: Path) -> str:
    return re.sub(r"[^\w.-]+", "_", Path(path).stem)[:100]


def _resolve_current_run_dir(search_root: Path) -> Path:
    root = Path(search_root)
    if (root / "results").is_dir():
        return root
    runs = sorted((p for p in root.iterdir() if p.is_dir() and (p / "results").is_dir()), key=lambda p: p.name)
    if not runs:
        raise ValueError(f"No runs with a results directory under {root}")
    return runs[-1]


def collect_tag_masks(run_root: Path, pattern: str = "*__05_tag_normalized_mask.png") -> list[Path]:
    # Only extraction results, never previously generated average-tag outputs.
    results = Path(run_root) / "results"
    return sorted(p for p in results.rglob(pattern) if p.is_file()) if results.is_dir() else []


def _load_binary_mask(path: Path, canvas_size: int) -> np.ndarray:
    with Image.open(path) as image:
        gray = np.asarray(image.convert("L"), dtype=np.uint8)
    size = int(canvas_size)
    if gray.shape != (size, size):
        gray = cv2.resize(gray, (size, size), interpolation=cv2.INTER_NEAREST)
    return gray > 127


def _remove_small_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    src = np.asarray(mask, dtype=np.uint8)
    if not src.any():
        return src.astype(bool)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(src, connectivity=8)
    keep = np.zeros(count, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= int(min_area)
    return keep[labels]


def _clean_mask(mask: np.ndarray, denoise_kernel: int = 3, max_hole_area: int = 72,
                min_fragment_area: int = 56) -> np.ndarray:
    src = np.asarray(mask, dtype=bool)
    # Closing bridges tiny gaps without erasing narrow strokes (opening would).
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(1, denoise_kernel),) * 2)
    closed = cv2.morphologyEx(src.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool)
    components = _remove_small_components(closed, min_fragment_area)
    if not components.any():
        return components
    inverse = (~components).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(inverse, connectivity=4)
    border = set(np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1]))))
    for index in range(1, count):
        if index not in border and stats[index, cv2.CC_STAT_AREA] <= max_hole_area:
            components[labels == index] = True
    return components


def _neighbors(pixel: tuple[int, int], points: set[tuple[int, int]]) -> list[tuple[int, int]]:
    y, x = pixel
    result = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if not (dy or dx) or (y + dy, x + dx) not in points:
                continue
            # Avoid diagonal shortcuts across an existing orthogonal connection.
            if dy and dx and ((y + dy, x) in points or (y, x + dx) in points):
                continue
            result.append((y + dy, x + dx))
    return sorted(result)


def _path_length(points: np.ndarray) -> float:
    pts = np.asarray(points, dtype=np.float32)
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()) if len(pts) > 1 else 0.0


def _edge_path_array(edge: dict) -> np.ndarray:
    return np.asarray(edge["path_xy"], dtype=np.float32).reshape(-1, 2).copy()


def _normalize_graph_ids_inplace(graph: dict) -> None:
    graph["nodes"] = sorted(graph["nodes"], key=lambda node: int(node["id"]))
    ids = {int(node["id"]): i for i, node in enumerate(graph["nodes"])}
    for i, node in enumerate(graph["nodes"]):
        node["id"] = i
    graph["edges"] = [edge for edge in graph["edges"] if int(edge["u"]) in ids and int(edge["v"]) in ids]
    for i, edge in enumerate(graph["edges"]):
        edge["id"] = i
        edge["u"] = ids[int(edge["u"])]
        edge["v"] = ids[int(edge["v"])]
    _refresh_graph_degrees(graph)


def _refresh_graph_degrees(graph: dict) -> None:
    degrees = {int(node["id"]): 0 for node in graph["nodes"]}
    for edge in graph["edges"]:
        degrees[int(edge["u"])] += 1
        degrees[int(edge["v"])] += 1
    for node in graph["nodes"]:
        degree = degrees[int(node["id"])]
        node["degree"] = degree
        node["kind"] = "junction" if degree >= 3 else ("endpoint" if degree <= 1 else "bend")


def _trace_embedded_graph_from_skeleton(skeleton: np.ndarray, graph_id: int,
                                        source_path: str) -> dict:
    pixels = set(zip(*np.nonzero(np.asarray(skeleton, dtype=bool))))
    adjacency = {p: _neighbors(p, pixels) for p in pixels}
    # Collapse connected junction pixels into one vertex. An all-degree-2 loop
    # gets a single anchor vertex and an edge returning to it.
    special = {p for p in pixels if len(adjacency[p]) != 2}
    if pixels and not special:
        special.add(min(pixels))
    groups = []
    remaining = set(special)
    while remaining:
        seed = min(remaining)
        stack = [seed]
        group = set()
        remaining.remove(seed)
        while stack:
            p = stack.pop()
            group.add(p)
            for q in adjacency[p]:
                # Nearby branch pixels represent one junction; distinct
                # endpoints and junctions must remain separate vertices.
                if q in remaining and len(adjacency[p]) >= 3 and len(adjacency[q]) >= 3:
                    remaining.remove(q)
                    stack.append(q)
        groups.append(group)
    groups.sort(key=lambda group: min(group))
    owner = {p: i for i, group in enumerate(groups) for p in group}
    nodes = []
    for i, group in enumerate(groups):
        xy = np.asarray([(x, y) for y, x in group], dtype=np.float32).mean(axis=0)
        nodes.append({"id": i, "x": float(xy[0]), "y": float(xy[1]), "degree": 0, "kind": "bend"})
    visited = set()

    def segment(a: tuple[int, int], b: tuple[int, int]) -> frozenset:
        return frozenset((a, b))

    edges = []
    for group_id, group in enumerate(groups):
        for start in sorted(group):
            for neighbor in adjacency[start]:
                if neighbor in group or segment(start, neighbor) in visited:
                    continue
                path = [start, neighbor]
                visited.add(segment(start, neighbor))
                previous, current = start, neighbor
                while current not in owner:
                    choices = [p for p in adjacency[current] if p != previous and segment(current, p) not in visited]
                    if not choices:
                        break
                    nxt = choices[0]
                    visited.add(segment(current, nxt))
                    path.append(nxt)
                    previous, current = current, nxt
                if current not in owner:
                    # Rare skeleton ambiguity: terminate an otherwise dangling chain.
                    end_id = len(nodes)
                    owner[current] = end_id
                    nodes.append({"id": end_id, "x": float(current[1]), "y": float(current[0]), "degree": 0, "kind": "endpoint"})
                else:
                    end_id = owner[current]
                xy = np.asarray([(x, y) for y, x in path], dtype=np.float32)
                xy[0] = [nodes[group_id]["x"], nodes[group_id]["y"]]
                xy[-1] = [nodes[end_id]["x"], nodes[end_id]["y"]]
                edges.append({"id": len(edges), "u": group_id, "v": end_id,
                              "path_xy": xy.tolist(), "length_px": _path_length(xy)})
    graph = {"graph_id": int(graph_id), "source_path": str(source_path),
             "meta": {}, "nodes": nodes, "edges": edges}
    _refresh_graph_degrees(graph)
    return graph


def _prune_short_skeleton_spurs(skeleton: np.ndarray, min_branch_len: int) -> np.ndarray:
    # Only remove terminal paths that end at a junction; preserve short isolated strokes.
    result = np.asarray(skeleton, dtype=bool).copy()
    if not result.size or min_branch_len <= 1:
        return result
    kernel = np.ones((3, 3), np.uint8)
    for _ in range(8):
        # An endpoint can have at most three raw neighbors. Its sole retained
        # orthogonal neighbor can suppress at most two diagonals.
        counts = cv2.filter2D(result.astype(np.uint8), -1, kernel, borderType=cv2.BORDER_CONSTANT)
        rows, columns = np.nonzero(result & (counts >= 2) & (counts <= 4))
        if not rows.size:
            break
        ys, xs = np.nonzero(result)
        pixels = set(zip(ys.tolist(), xs.tolist()))
        adjacency = {}

        def neighbors(pixel, adjacency=adjacency, pixels=pixels):
            if pixel not in adjacency:
                adjacency[pixel] = _neighbors(pixel, pixels)
            return adjacency[pixel]

        to_remove = set()
        for p in zip(rows.tolist(), columns.tolist()):
            adjacent = neighbors(p)
            if len(adjacent) != 1:
                continue
            path = [p]
            prev, cur = p, adjacent[0]
            while len(neighbors(cur)) == 2 and len(path) < min_branch_len:
                path.append(cur)
                first, second = neighbors(cur)
                prev, cur = cur, second if first == prev else first
            if len(neighbors(cur)) >= 3 and len(path) < min_branch_len:
                to_remove.update(path)
        if not to_remove:
            break
        for y, x in to_remove:
            result[y, x] = False
    return result


def _merge_close_nodes(graph: dict, max_dist: float) -> dict:
    g = copy.deepcopy(graph)
    nodes = g["nodes"]
    parent = {n["id"]: n["id"] for n in nodes}

    def find(i: int) -> int:
        while parent[i] != i:
            i = parent[i]
        return i

    for i, a in enumerate(nodes):
        for b in nodes[i + 1:]:
            if np.hypot(a["x"] - b["x"], a["y"] - b["y"]) <= max_dist:
                parent[find(b["id"])] = find(a["id"])
    groups = {}
    for n in nodes:
        groups.setdefault(find(n["id"]), []).append(n)
    centers = {root: np.mean([[n["x"], n["y"]] for n in members], axis=0) for root, members in groups.items()}
    for edge in g["edges"]:
        edge["u"], edge["v"] = find(edge["u"]), find(edge["v"])
        pts = _edge_path_array(edge)
        pts[0], pts[-1] = centers[edge["u"]], centers[edge["v"]]
        edge["path_xy"], edge["length_px"] = pts.tolist(), _path_length(pts)
    g["nodes"] = [{"id": root, "x": float(p[0]), "y": float(p[1])} for root, p in centers.items()]
    _normalize_graph_ids_inplace(g)
    return g


def _remove_short_terminal_edges(graph: dict, min_length: float, max_passes: int = 8) -> dict:
    g = copy.deepcopy(graph)
    for _ in range(max_passes):
        _refresh_graph_degrees(g)
        degrees = {n["id"]: n["degree"] for n in g["nodes"]}
        kept = [e for e in g["edges"] if not (e["length_px"] < min_length and
                (degrees[e["u"]] == 1 or degrees[e["v"]] == 1) and
                (degrees[e["u"]] > 1 or degrees[e["v"]] > 1))]
        if len(kept) == len(g["edges"]):
            break
        g["edges"] = kept
        used = {i for e in kept for i in (e["u"], e["v"])}
        g["nodes"] = [n for n in g["nodes"] if n["id"] in used]
        _normalize_graph_ids_inplace(g)
    return g


def _remove_weak_graph_components(graph: dict, min_total_length: float) -> dict:
    g = copy.deepcopy(graph)
    adjacency = {n["id"]: set() for n in g["nodes"]}
    for e in g["edges"]:
        adjacency[e["u"]].add(e["v"])
        adjacency[e["v"]].add(e["u"])
    unseen = set(adjacency)
    kept = set()
    while unseen:
        stack = [min(unseen)]
        component = set()
        while stack:
            n = stack.pop()
            if n in component:
                continue
            component.add(n)
            unseen.discard(n)
            stack.extend(adjacency[n] - component)
        length = sum(e["length_px"] for e in g["edges"] if e["u"] in component)
        if length >= min_total_length:
            kept.update(component)
    g["edges"] = [e for e in g["edges"] if e["u"] in kept and e["v"] in kept]
    g["nodes"] = [n for n in g["nodes"] if n["id"] in kept]
    _normalize_graph_ids_inplace(g)
    return g


def _chaikin(points: np.ndarray, iterations: int = 1, closed: bool = False) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32)
    for _ in range(max(0, iterations)):
        if len(pts) < 3:
            break
        if closed:
            nxt = np.roll(pts, -1, axis=0)
            pts = np.stack((0.75 * pts + 0.25 * nxt, 0.25 * pts + 0.75 * nxt), axis=1).reshape(-1, 2)
        else:
            a, b = pts[:-1], pts[1:]
            pts = np.concatenate((pts[:1], np.stack((0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b), axis=1).reshape(-1, 2), pts[-1:]))
    return pts


def _resample_curve_to_points(points: np.ndarray, n_points: int) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if len(pts) == 0:
        return np.zeros((max(2, n_points), 2), dtype=np.float32)
    if len(pts) == 1:
        return np.repeat(pts, max(2, n_points), axis=0)
    lengths = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))))
    unique, indices = np.unique(lengths, return_index=True)
    if len(unique) == 1:
        return np.repeat(pts[:1], max(2, n_points), axis=0)
    positions = np.linspace(0, unique[-1], max(2, n_points))
    return np.stack([np.interp(positions, unique, pts[indices, axis]) for axis in (0, 1)], axis=1).astype(np.float32)


def _simplify_edge_paths(graph: dict, epsilon: float, smooth_iterations: int) -> dict:
    g = copy.deepcopy(graph)
    for e in g["edges"]:
        pts = _edge_path_array(e)
        if len(pts) < 3:
            continue
        # Preserve self-loop geometry and endpoint coordinates.
        closed = e["u"] == e["v"]
        simplified = cv2.approxPolyDP(pts.reshape(-1, 1, 2), float(epsilon), closed).reshape(-1, 2)
        if len(simplified) < (3 if closed else 2):
            simplified = pts
        if closed:
            simplified = np.concatenate((simplified, simplified[:1]))
        else:
            simplified[0], simplified[-1] = pts[0], pts[-1]
        smoothed = _chaikin(simplified, iterations=smooth_iterations, closed=False)
        smoothed[0], smoothed[-1] = pts[0], pts[-1]
        e["path_xy"] = smoothed.tolist()
        e["length_px"] = _path_length(smoothed)
    return g


def _prepare_spline_graph(graph: dict) -> dict:
    return _simplify_edge_paths(graph, epsilon=0.5, smooth_iterations=2)


def _render_graph_basic(graph: dict, canvas_size: int, thickness: int = 1) -> np.ndarray:
    canvas = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
    for e in graph["edges"]:
        pts = _edge_path_array(e)
        if len(pts) >= 2:
            cv2.polylines(canvas, [np.rint(pts).astype(np.int32).reshape(-1, 1, 2)], False, 255,
                          thickness=max(1, int(thickness)), lineType=cv2.LINE_AA)
    return canvas


def _render_final_average_tag(graph: dict, canvas_size: int, base_thickness: int = 4) -> np.ndarray:
    return _render_graph_basic(graph, canvas_size, thickness=base_thickness)


def _compute_distance_matrix(graphs: list[dict], canvas_size: int) -> np.ndarray:
    n = len(graphs)
    matrix = np.zeros((n, n), dtype=np.float32)
    binary = []
    transforms = []
    for graph in tqdm(graphs, desc="Prepare graph distances", unit="graph",
                      position=2, leave=False, disable=None):
        mask = _render_graph_basic(graph, canvas_size, thickness=2) > 0
        binary.append(mask)
        transforms.append(cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3))
    with tqdm(total=n * (n - 1) // 2, desc="Graph distances", unit="pair",
              position=2, leave=False, disable=None) as progress:
        for i in range(n):
            for j in range(i + 1, n):
                if binary[i].any() and binary[j].any():
                    # Symmetric chamfer distance, capped so outlying strokes cannot
                    # dominate the representative choice. Penalize incompatible topology.
                    d = 0.5 * (np.minimum(transforms[j][binary[i]], 32).mean() +
                               np.minimum(transforms[i][binary[j]], 32).mean())
                    d += 3.0 * abs(len(graphs[i]["edges"]) - len(graphs[j]["edges"]))
                elif binary[i].any() != binary[j].any():
                    d = float(canvas_size)
                else:
                    d = 0.0
                matrix[i, j] = matrix[j, i] = float(d)
                progress.update()
    return matrix


def _save_distance_outputs(matrix: np.ndarray, out_dir: Path) -> None:
    _ensure_dir(out_dir)
    np.save(Path(out_dir) / "graph_distance_matrix.npy", matrix)
    _save_json(Path(out_dir) / "graph_distance_matrix.json", np.asarray(matrix).tolist())


def _graph_json_payload(graph: dict) -> dict:
    # Graphs contain only JSON-native coordinates after construction/editing.
    return copy.deepcopy(graph)


def _incident_edge_ids(graph: dict) -> dict[int, list[int]]:
    inc: dict[int, list[int]] = {int(n["id"]): [] for n in graph["nodes"]}
    for idx, edge in enumerate(graph["edges"]):
        inc.setdefault(int(edge["u"]), []).append(int(idx))
        inc.setdefault(int(edge["v"]), []).append(int(idx))
    return inc


def _edge_other_node(edge: dict, node_id: int) -> int:
    if int(edge["u"]) == int(node_id):
        return int(edge["v"])
    return int(edge["u"])


def _edge_path_oriented(edge: dict, src: int, dst: int) -> np.ndarray:
    pts = _edge_path_array(edge)
    if int(edge["u"]) == int(src) and int(edge["v"]) == int(dst):
        return pts
    if int(edge["u"]) == int(dst) and int(edge["v"]) == int(src):
        return pts[::-1].copy()
    return pts


def _collapse_degree2_chains(graph: dict, max_passes: int = 4096) -> dict:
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

        new_edges: list[dict] = []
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


def _simplify_graph_hard(graph: dict) -> dict:
    g = copy.deepcopy(graph)
    g = _merge_close_nodes(g, max_dist=4.0)
    g = _remove_short_terminal_edges(g, min_length=12.0, max_passes=8)
    g = _collapse_degree2_chains(g)
    g = _simplify_edge_paths(g, epsilon=1.55, smooth_iterations=2)
    g = _remove_weak_graph_components(g, min_total_length=36.0)
    g = _remove_short_terminal_edges(g, min_length=10.0, max_passes=4)
    _refresh_graph_degrees(g)
    return g
