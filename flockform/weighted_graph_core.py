"""Graph assembly, snake relaxation and topology edits used by weighted synthesis."""
from __future__ import annotations

import copy

import cv2
import numpy as np

from .average_tag_graph import _resample_curve_to_points


def points(edge: dict, count: int = 32) -> np.ndarray:
    return _resample_curve_to_points(np.asarray(edge["path_xy"], np.float32), n_points=count)


def sample(image: np.ndarray, p: np.ndarray) -> np.ndarray:
    xy = p.reshape(-1, 1, 2).astype(np.float32)
    return cv2.remap(image, xy[:, :, 0], xy[:, :, 1], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE).reshape((len(p),) + image.shape[2:])


def solve(seed: dict, field: np.ndarray, distance: np.ndarray, coarse: np.ndarray,
          targets: dict[int, np.ndarray], density_field: np.ndarray | None,
          mode: str, size: int, config: dict | None = None) -> dict:
    config = config or {}
    graph = copy.deepcopy(seed)
    node_ids = [int(n["id"]) for n in graph["nodes"]]
    orig_nodes = np.asarray([[n["x"], n["y"]] for n in graph["nodes"]], np.float32)
    index = {nid: i for i, nid in enumerate(node_ids)}
    curves = {int(e["id"]): points(e) for e in graph["edges"]}
    originals = {k: v.copy() for k, v in curves.items()}
    use_coarse = "coarse" in mode
    use_match = "match" in mode
    use_distance = "distance" in mode
    # A large displacement shared by neighboring snakes is applied before the
    # local solver, preserving connectivity at all original graph junctions.
    def move(p: np.ndarray) -> np.ndarray:
        shift = np.stack([np.interp(p[:, 0], coarse[:, 0], coarse[:, j]) for j in (1, 2)], axis=1)
        return p + np.clip(float(config.get("coarse_gain", 1.45)) * shift,
                           -float(config.get("coarse_cap", 52)),
                           float(config.get("coarse_cap", 52))) if use_coarse else p.copy()

    base_nodes = move(orig_nodes)
    node_pos = base_nodes.copy()
    base_curves = {eid: move(p) for eid, p in originals.items()}
    curves = {eid: p.copy() for eid, p in base_curves.items()}
    # Start from the same seed for every variant, then iterate all snake points.
    total_iterations = int(config.get("iterations", 150))
    on_iteration = config.get("on_iteration")
    for iteration in range(total_iterations):
        if on_iteration is not None:
            on_iteration(iteration, total_iterations)
        proposals = {nid: [] for nid in node_ids}
        for e in graph["edges"]:
            eid = int(e["id"])
            p = curves[eid]
            original = base_curves[eid]
            ext = np.zeros_like(p)
            if use_distance:
                pull = sample(field, p)
                d = sample(distance, p)
                # Limit spurious long-range attachments to other letters.
                if config.get("normal_pull", False) and len(p) >= 3:
                    tangent = np.gradient(p, axis=0)
                    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-6)
                    pull -= np.sum(pull * tangent, axis=1, keepdims=True) * tangent
                ext += float(config.get("field_gain", 0.065)) * np.clip(pull, -24, 24) * np.exp(-d[:, None] / 55.0)
            if use_match and eid in targets:
                # Elastic target movement: all corresponding curve samples move.
                ext += 0.042 * np.clip(targets[eid] - p, -48, 48)
            if density_field is not None:
                ext += 0.75 * sample(density_field, p)
            lap = np.zeros_like(p)
            lap[1:-1] = p[:-2] - 2 * p[1:-1] + p[2:]
            anchor = float(config.get("anchor", 0.012 if mode == "relaxed_density" else 0.024))
            lap_gain = float(config.get("lap_gain", 0.14))
            delta = ext + lap_gain * lap - anchor * (p - original)
            # Optional displacement smoothing: keep each snake's original
            # curvature instead of flattening its natural loops and corners.
            smooth = float(config.get("displacement_smooth", 0.0))
            if smooth and len(p) >= 5:
                shift = p - original
                regularizer = np.zeros_like(p)
                regularizer[2:-2] = (shift[:-4] + 4 * shift[1:-3] - 10 * shift[2:-2]
                                     + 4 * shift[3:-1] + shift[4:]) / 16.0
                delta += smooth * regularizer
            delta *= np.minimum(1.0, 1.8 / np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1e-6))
            p += delta
            for nid, end in ((int(e["u"]), 0), (int(e["v"]), -1)):
                proposals[nid].append(p[end].copy())
        for nid in node_ids:
            i = index[nid]
            proposed = np.mean(proposals[nid], axis=0)
            cap = 80 if mode == "relaxed_density" else 90
            delta = proposed - base_nodes[i]
            node_pos[i] = base_nodes[i] + delta * min(1.0, cap / max(np.linalg.norm(delta), 1e-5))
        for e in graph["edges"]:
            p = curves[int(e["id"])]
            p[0] = node_pos[index[int(e["u"])]]
            p[-1] = node_pos[index[int(e["v"])]]
            np.clip(p, 2, size - 3, out=p)

    for node in graph["nodes"]:
        node["x"], node["y"] = map(float, node_pos[index[int(node["id"])]] )
    for e in graph["edges"]:
        p = curves[int(e["id"])]
        e["path_xy"] = p.tolist()
        e["length_px"] = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
    return graph


def solve_distance(
    seed: dict, field: np.ndarray, distance: np.ndarray, size: int, *,
    iterations: int, field_gain: float, anchor: float, lap_gain: float,
    displacement_smooth: float, on_iteration=None,
) -> dict:
    """Batch the distance-only relaxation used by weighted synthesis."""
    edges = seed["edges"]
    # Use the scalar path if the batch would exceed OpenCV's remap dimension
    # limit. The map has one row per sample, as in the scalar sampler.
    if not edges or len(edges) * 32 >= 32767:
        return solve(seed, field, distance, np.zeros((3, 3)), {}, None, "distance", size,
                     {"iterations": iterations, "field_gain": field_gain, "anchor": anchor,
                      "lap_gain": lap_gain, "displacement_smooth": displacement_smooth,
                      "on_iteration": on_iteration})

    graph = copy.deepcopy(seed)
    nodes, edges = graph["nodes"], graph["edges"]
    node_index = {int(node["id"]): i for i, node in enumerate(nodes)}
    base_nodes = np.asarray([[node["x"], node["y"]] for node in nodes], np.float32)
    node_pos = base_nodes.copy()
    endpoint_nodes = np.asarray([[node_index[int(edge["u"])], node_index[int(edge["v"])]]
                                 for edge in edges])
    # Preserve the original accumulation order per node, including self-loops.
    incident = [[] for _ in nodes]
    for i, node in enumerate(endpoint_nodes.flat):
        incident[node].append(i)
    base_curves = np.stack([points(edge) for edge in edges])
    curves = base_curves.copy()

    for iteration in range(iterations):
        if on_iteration is not None:
            on_iteration(iteration, iterations)
        coordinates = curves.reshape(-1, 2)
        pull = sample(field, coordinates).reshape(curves.shape)
        d = sample(distance, coordinates).reshape(curves.shape[:2])
        external = np.zeros_like(curves)
        external += field_gain * np.clip(pull, -24, 24) * np.exp(-d[:, :, None] / 55.0)
        lap = np.zeros_like(curves)
        lap[:, 1:-1] = curves[:, :-2] - 2 * curves[:, 1:-1] + curves[:, 2:]
        shift = curves - base_curves
        delta = external + lap_gain * lap - anchor * shift
        if displacement_smooth:
            regularizer = np.zeros_like(curves)
            regularizer[:, 2:-2] = (shift[:, :-4] + 4 * shift[:, 1:-3] - 10 * shift[:, 2:-2]
                                    + 4 * shift[:, 3:-1] + shift[:, 4:]) / 16.0
            delta += displacement_smooth * regularizer
        delta *= np.minimum(1.0, 1.8 / np.maximum(np.linalg.norm(delta, axis=2, keepdims=True), 1e-6))
        curves += delta

        endpoints = curves[:, [0, -1]].reshape(-1, 2)
        for i, indices in enumerate(incident):
            proposed = np.mean(endpoints[indices], axis=0)
            displacement = proposed - base_nodes[i]
            node_pos[i] = base_nodes[i] + displacement * min(
                1.0, 90 / max(np.linalg.norm(displacement), 1e-5))
        curves[:, 0] = node_pos[endpoint_nodes[:, 0]]
        curves[:, -1] = node_pos[endpoint_nodes[:, 1]]
        np.clip(curves, 2, size - 3, out=curves)

    for node, xy in zip(nodes, node_pos):
        node["x"], node["y"] = map(float, xy)
    for edge, path in zip(edges, curves):
        edge["path_xy"] = path.tolist()
        edge["length_px"] = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
    return graph


def clip_path(points: np.ndarray, lo: float, hi: float) -> list[np.ndarray]:
    """Clip a polyline to a vertical strip, retaining separate fragments."""
    output: list[np.ndarray] = []
    current: list[np.ndarray] = []
    for a, b in zip(points[:-1], points[1:]):
        dx = float(b[0] - a[0])
        if abs(dx) < 1e-7:
            if lo <= a[0] <= hi:
                if not current:
                    current.append(a.copy())
                current.append(b.copy())
            elif len(current) > 1:
                output.append(np.stack(current))
                current = []
            continue
        tlo, thi = sorted(((lo - a[0]) / dx, (hi - a[0]) / dx))
        enter, exit = max(0., tlo), min(1., thi)
        if enter > exit:
            if len(current) > 1:
                output.append(np.stack(current))
                current = []
            continue
        start, end = a + enter * (b - a), a + exit * (b - a)
        if current and np.linalg.norm(current[-1] - start) > .05:
            output.append(np.stack(current))
            current = []
        if not current:
            current.append(start)
        if np.linalg.norm(current[-1] - end) > .05:
            current.append(end)
        if exit < 1. - 1e-6 and len(current) > 1:
            output.append(np.stack(current))
            current = []
    if len(current) > 1:
        output.append(np.stack(current))
    return output


def splice(graphs: list[dict], boundaries: tuple[int, int], seam_gap: int,
           min_component: float = 90., max_components: int = 8) -> tuple[dict, dict]:
    """Take a full vertical region from each of three separate graph examples."""
    graph = {"nodes": [], "edges": [], "meta": {"experimental": "region_splice"}}
    registry: dict[tuple[int, int, int], int] = {}
    ranges = ((0., float(boundaries[0])), (float(boundaries[0]), float(boundaries[1])),
              (float(boundaries[1]), 511.))
    def node(p: np.ndarray, band: int) -> int:
        key = (band, int(round(float(p[0]) * 4)), int(round(float(p[1]) * 4)))
        if key not in registry:
            nid = len(graph["nodes"])
            registry[key] = nid
            graph["nodes"].append({"id": nid, "x": float(p[0]), "y": float(p[1]), "band": band})
        return registry[key]
    for band, (source, (lo, hi)) in enumerate(zip(graphs, ranges)):
        for e in source["edges"]:
            pts = np.asarray(e["path_xy"], np.float32)
            for path in clip_path(pts, lo, hi):
                le = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
                if le < 3.:
                    continue
                graph["edges"].append({"id": len(graph["edges"]), "u": node(path[0], band),
                                       "v": node(path[-1], band), "path_xy": path.tolist(),
                                       "length_px": le, "source_band": band})
    initial_edges = len(graph["edges"])
    seams = 0
    for seam, x in enumerate(boundaries):
        for _ in range(60):
            deg = {n["id"]: 0 for n in graph["nodes"]}
            for e in graph["edges"]:
                deg[e["u"]] += 1
                deg[e["v"]] += 1
            left = [n for n in graph["nodes"] if n["band"] == seam and
                    abs(n["x"] - x) < 1 and deg[n["id"]] == 1]
            right = [n for n in graph["nodes"] if n["band"] == seam + 1 and
                     abs(n["x"] - x) < 1 and deg[n["id"]] == 1]
            choices = [(abs(l["y"] - r["y"]), l, r) for l in left for r in right]
            if not choices:
                break
            gap, l, r = min(choices, key=lambda t: t[0])
            if gap > seam_gap:
                break
            # Keep actual graph endpoints fixed; the middle control point bows
            # gently so the connector can be smoothed without broken joints.
            p = np.asarray([[l["x"], l["y"]], [x + 4, (l["y"] + r["y"]) / 2],
                            [r["x"], r["y"]]], np.float32)
            graph["edges"].append({"id": len(graph["edges"]), "u": l["id"],
                                   "v": r["id"], "path_xy": p.tolist(),
                                   "length_px": float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()),
                                   "source_band": -1})
            seams += 1
    # Trim short dangling fragments left at the artificial slice boundaries.
    trimmed = 0
    for _ in range(100):
        deg = {n["id"]: 0 for n in graph["nodes"]}
        for e in graph["edges"]:
            deg[e["u"]] += 1
            deg[e["v"]] += 1
        tiny = next((e for e in graph["edges"] if e["length_px"] < 14 and
                     (deg[e["u"]] == 1 or deg[e["v"]] == 1)), None)
        if tiny is None:
            break
        graph["edges"].remove(tiny)
        trimmed += 1
    # Keep substantial detached motifs; only discard short accidental scraps.
    adjacency: dict[int, list[dict]] = {n["id"]: [] for n in graph["nodes"]}
    for e in graph["edges"]:
        adjacency[e["u"]].append(e)
        adjacency[e["v"]].append(e)
    edge_by_id = {e["id"]: e for e in graph["edges"]}
    components, seen = [], set()
    for nid in adjacency:
        if nid in seen:
            continue
        stack, ids = [nid], set()
        seen.add(nid)
        while stack:
            for e in adjacency[stack.pop()]:
                ids.add(e["id"])
                for candidate in (e["u"], e["v"]):
                    if candidate not in seen:
                        seen.add(candidate)
                        stack.append(candidate)
        if ids:
            components.append((sum(edge_by_id[i]["length_px"] for i in ids), ids))
    components.sort(key=lambda item: -item[0])
    keep = set().union(*(ids for le, ids in components[:max_components] if le >= min_component))
    graph["edges"] = [e for e in graph["edges"] if e["id"] in keep]
    used = {nid for e in graph["edges"] for nid in (e["u"], e["v"])}
    graph["nodes"] = [n for n in graph["nodes"] if n["id"] in used]
    for n in graph["nodes"]:
        n["degree"] = sum(n["id"] in (e["u"], e["v"]) for e in graph["edges"])
    return graph, {"segments_before_filter": initial_edges, "seams_joined": seams,
                   "tiny_tips_trimmed": trimmed,
                   "segments_retained": len(graph["edges"]),
                   "components_retained": sum(bool(ids & keep) for _, ids in components)}


def length(edge: dict) -> float:
    p = np.asarray(edge["path_xy"], np.float32)
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def degree(graph: dict) -> dict[int, int]:
    d = {int(n["id"]): 0 for n in graph["nodes"]}
    for e in graph["edges"]:
        d[int(e["u"])] += 1
        d[int(e["v"])] += 1
    return d


def set_endpoint(edge: dict, nid: int, p: np.ndarray) -> None:
    pts = np.asarray(edge["path_xy"], np.float32)
    if int(edge["u"]) == nid:
        pts[0] = p
    if int(edge["v"]) == nid:
        pts[-1] = p
    edge["path_xy"] = pts.tolist()
    edge["length_px"] = length(edge)


def compact_nodes(graph: dict, threshold: float) -> int:
    """Contract short graph edges, removing tiny cycles but retaining large loops."""
    edits = 0
    for _ in range(100):
        nodes = {int(n["id"]): n for n in graph["nodes"]}
        candidate = None
        for edge in sorted(graph["edges"], key=length):
            u, v = int(edge["u"]), int(edge["v"])
            if u == v:
                if length(edge) < threshold * 2:
                    candidate = (edge, u, v)
                    break
                continue
            a = np.asarray([nodes[u]["x"], nodes[u]["y"]], np.float32)
            b = np.asarray([nodes[v]["x"], nodes[v]["y"]], np.float32)
            if length(edge) < threshold and np.linalg.norm(a - b) < threshold:
                candidate = (edge, u, v)
                break
        if candidate is None:
            break
        edge, u, v = candidate
        graph["edges"].remove(edge)
        if u != v:
            a = np.asarray([nodes[u]["x"], nodes[u]["y"]], np.float32)
            b = np.asarray([nodes[v]["x"], nodes[v]["y"]], np.float32)
            center = (a + b) / 2
            nodes[u]["x"], nodes[u]["y"] = map(float, center)
            for other in graph["edges"]:
                if int(other["u"]) == v:
                    other["u"] = u
                if int(other["v"]) == v:
                    other["v"] = u
                if int(other["u"]) == u or int(other["v"]) == u:
                    set_endpoint(other, u, center)
            graph["nodes"] = [n for n in graph["nodes"] if int(n["id"]) != v]
        edits += 1
    return edits


def snap_tips(graph: dict, peer_dist: np.ndarray, max_gap: float, support_limit: float,
              preserve_components: bool = False) -> int:
    """Make a dangling endpoint a junction on a nearby stroke, splitting that edge."""
    edits = 0
    for _ in range(24):
        nodes = {int(n["id"]): n for n in graph["nodes"]}
        deg = degree(graph)
        groups = {}
        if preserve_components:
            adjacency = {nid: set() for nid in nodes}
            for edge in graph["edges"]:
                u, v = int(edge["u"]), int(edge["v"])
                adjacency[u].add(v)
                adjacency[v].add(u)
            for nid in adjacency:
                if nid in groups:
                    continue
                stack = [nid]
                groups[nid] = nid
                while stack:
                    for other in adjacency[stack.pop()]:
                        if other not in groups:
                            groups[other] = nid
                            stack.append(other)
        best = None
        for source in graph["edges"]:
            for end, nid in ((0, int(source["u"])), (-1, int(source["v"]))):
                if deg[nid] != 1:
                    continue
                pts = np.asarray(source["path_xy"], np.float32)
                tip = pts[end]
                previous = pts[1] if end == 0 else pts[-2]
                direction = tip - previous
                direction /= max(1e-5, float(np.linalg.norm(direction)))
                for target in graph["edges"]:
                    if target is source:
                        continue
                    if preserve_components and groups[nid] != groups[int(target["u"])]:
                        continue
                    tp = np.asarray(target["path_xy"], np.float32)
                    for i in range(2, len(tp) - 3):
                        seg = tp[i + 1] - tp[i]
                        t = float(np.clip(np.dot(tip - tp[i], seg) /
                                          max(1e-6, np.dot(seg, seg)), 0, 1))
                        projected = tp[i] + t * seg
                        gap = float(np.linalg.norm(projected - tip))
                        if gap < 2.0 or gap > max_gap:
                            continue
                        alignment = float(np.dot(direction, (projected - tip) / gap))
                        if alignment < 0.45:
                            continue
                        support = float(sample(peer_dist, projected[None, :])[0])
                        if support > support_limit:
                            continue
                        score = gap + 2 * support - alignment
                        if best is None or score < best[0]:
                            best = (score, source, end, nid, target, i, projected.copy())
        if best is None:
            break
        _, source, end, nid, target, i, projected = best
        # Split the target at the projected point; the tip now shares this node.
        new_id = max(nodes) + 1
        new_edge_id = max(int(e["id"]) for e in graph["edges"]) + 1
        tp = np.asarray(target["path_xy"], np.float32)
        first = np.vstack([tp[:i + 1], projected])
        second = np.vstack([projected, tp[i + 1:]])
        old_v = int(target["v"])
        target["v"] = new_id
        target["path_xy"] = first.tolist()
        target["length_px"] = length(target)
        graph["edges"].append({"id": new_edge_id, "u": new_id, "v": old_v,
                               "path_xy": second.tolist(),
                               "length_px": float(np.linalg.norm(np.diff(second, axis=0), axis=1).sum())})
        nodes[nid]["x"], nodes[nid]["y"] = map(float, projected)
        set_endpoint(source, nid, projected)
        graph["nodes"].append({"id": new_id, "x": float(projected[0]), "y": float(projected[1])})
        # Replace the old endpoint ID with the new junction to avoid a zero-length connector.
        if int(source["u"]) == nid:
            source["u"] = new_id
        else:
            source["v"] = new_id
        graph["nodes"] = [n for n in graph["nodes"] if int(n["id"]) != nid]
        edits += 1
    return edits


def prune_fragments(graph: dict, peer_dist: np.ndarray, min_spur: float,
                    support_limit: float, min_component: float) -> tuple[int, int]:
    removed = 0
    for _ in range(100):
        deg = degree(graph)
        weak = []
        for e in graph["edges"]:
            if min(deg[int(e["u"])], deg[int(e["v"])]) != 1 or length(e) >= min_spur:
                continue
            p = np.asarray(e["path_xy"], np.float32)
            support = float(np.mean(sample(peer_dist, p)))
            if support > support_limit:
                weak.append(e)
        if not weak:
            break
        graph["edges"].remove(max(weak, key=length))
        removed += 1
    # Remove entire tiny disconnected components, never isolated ink dots.
    adjacency = {int(n["id"]): [] for n in graph["nodes"]}
    for e in graph["edges"]:
        adjacency[int(e["u"])].append(e)
        adjacency[int(e["v"])].append(e)
    seen, component_removed = set(), 0
    for nid in adjacency:
        if nid in seen:
            continue
        stack, edges = [nid], {}
        seen.add(nid)
        while stack:
            here = stack.pop()
            for e in adjacency[here]:
                edges[int(e["id"])] = e
                other = int(e["v"]) if int(e["u"]) == here else int(e["u"])
                if other not in seen:
                    seen.add(other)
                    stack.append(other)
        if sum(length(e) for e in edges.values()) < min_component:
            graph["edges"] = [e for e in graph["edges"] if int(e["id"]) not in edges]
            component_removed += len(edges)
    used = {int(nid) for e in graph["edges"] for nid in (e["u"], e["v"])}
    graph["nodes"] = [n for n in graph["nodes"] if int(n["id"]) in used]
    for n in graph["nodes"]:
        n["degree"] = degree(graph)[int(n["id"])]
    return removed, component_removed


def separate_detached_components(graph: dict, size: int, thickness: int,
                                 clearance: int = 6, max_shift: int = 120) -> list[dict]:
    """Give existing detached graph components visible space without splitting strokes.

    Whole components move together only when their rendered ink would touch
    other components. The longest component remains the composition's anchor.
    """
    adjacency: dict[int, list[dict]] = {int(n["id"]): [] for n in graph["nodes"]}
    for edge in graph["edges"]:
        adjacency[int(edge["u"])].append(edge)
        adjacency[int(edge["v"])].append(edge)
    seen: set[int] = set()
    groups = []
    for nid in adjacency:
        if nid in seen or not adjacency[nid]:
            continue
        stack, edge_ids, node_ids = [nid], set(), set()
        seen.add(nid)
        while stack:
            here = stack.pop()
            node_ids.add(here)
            for edge in adjacency[here]:
                edge_ids.add(int(edge["id"]))
                for other in (int(edge["u"]), int(edge["v"])):
                    if other not in seen:
                        seen.add(other)
                        stack.append(other)
        edges = [e for e in graph["edges"] if int(e["id"]) in edge_ids]
        groups.append((sum(length(e) for e in edges), edges, node_ids))
    groups.sort(key=lambda item: -item[0])
    if len(groups) < 2:
        return []

    def pixels(edges: list[dict]) -> tuple[np.ndarray, np.ndarray]:
        mask = np.zeros((size, size), np.uint8)
        for edge in edges:
            pts = np.rint(np.asarray(edge["path_xy"], np.float32)).astype(np.int32)
            if len(pts) >= 2:
                cv2.polylines(mask, [pts.reshape(-1, 1, 2)], False, 1, thickness=thickness)
        return np.where(mask > 0)

    occupied = np.zeros((size, size), np.uint8)
    anchor_y, anchor_x = pixels(groups[0][1])
    occupied[anchor_y, anchor_x] = 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * clearance + 1,) * 2)
    offsets = [(dx, dy) for dy in range(-max_shift, max_shift + 1, 5)
               for dx in range(-max_shift, max_shift + 1, 5)]
    offsets.append((0, 0))
    offsets.sort(key=lambda shift: (shift[0] ** 2 + shift[1] ** 2, abs(shift[0]), abs(shift[1])))
    nodes = {int(n["id"]): n for n in graph["nodes"]}
    moves = []
    for component_length, edges, node_ids in groups[1:]:
        ys, xs = pixels(edges)
        if not len(xs):
            continue
        forbidden = cv2.dilate(occupied, kernel)
        move = None
        for dx, dy in offsets:
            if (xs.min() + dx < clearance or xs.max() + dx >= size - clearance or
                    ys.min() + dy < clearance or ys.max() + dy >= size - clearance):
                continue
            if not forbidden[ys + dy, xs + dx].any():
                move = (dx, dy)
                break
        if move is None:
            # Do not push a motif off canvas if the available space is full.
            move = (0, 0)
        dx, dy = move
        if dx or dy:
            for nid in node_ids:
                nodes[nid]["x"] += dx
                nodes[nid]["y"] += dy
            for edge in edges:
                points = np.asarray(edge["path_xy"], np.float32)
                edge["path_xy"] = (points + [dx, dy]).tolist()
            moves.append({"length_px": round(component_length, 1), "dx": dx, "dy": dy})
        valid = (xs + dx >= 0) & (xs + dx < size) & (ys + dy >= 0) & (ys + dy < size)
        occupied[ys[valid] + dy, xs[valid] + dx] = 1
    return moves

