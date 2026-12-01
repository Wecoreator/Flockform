"""Substantial detached strokes remain separate and small scraps are removed."""

import cv2
import numpy as np
import pytest

from flockform.synthesis.graph_core import prune_fragments, separate_detached_components, solve, solve_distance


def _edge(graph, start, end):
    u = len(graph["nodes"])
    v = u + 1
    graph["nodes"].extend([{"id": u, "x": start[0], "y": start[1]},
                           {"id": v, "x": end[0], "y": end[1]}])
    graph["edges"].append({"id": len(graph["edges"]), "u": u, "v": v,
                           "path_xy": [list(start), list(end)],
                           "length_px": float(np.linalg.norm(np.subtract(end, start)))})


def test_overlapping_disconnected_strokes_get_visible_clearance():
    graph = {"nodes": [], "edges": []}
    _edge(graph, (80, 100), (230, 100))
    _edge(graph, (180, 100), (310, 100))
    lengths_before = [edge["length_px"] for edge in graph["edges"]]

    moves = separate_detached_components(graph, size=400, thickness=9, clearance=6)

    ink = np.zeros((400, 400), np.uint8)
    for edge in graph["edges"]:
        pts = np.rint(edge["path_xy"]).astype(np.int32)
        cv2.polylines(ink, [pts], False, 255, thickness=9)
        assert graph["nodes"][edge["u"]]["x"] == edge["path_xy"][0][0]
        assert graph["nodes"][edge["v"]]["y"] == edge["path_xy"][-1][1]
    count, _, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    assert count - 1 == 2
    assert min(stats[1:, cv2.CC_STAT_AREA]) > 500
    assert len(moves) == 1
    assert [edge["length_px"] for edge in graph["edges"]] == lengths_before


def test_cleanup_keeps_long_detached_stroke_but_removes_short_scrap():
    graph = {"nodes": [], "edges": []}
    _edge(graph, (30, 50), (180, 50))
    _edge(graph, (30, 120), (150, 120))
    _edge(graph, (30, 200), (39, 200))

    prune_fragments(graph, np.zeros((256, 256), np.float32),
                    min_spur=22, support_limit=3.5, min_component=90)

    assert len(graph["edges"]) == 2
    assert {edge["id"] for edge in graph["edges"]} == {0, 1}


@pytest.mark.parametrize("iterations", [0, 1, 145])
def test_batched_distance_relaxation_matches_scalar_graph_and_progress(iterations):
    graph = {"nodes": [], "edges": []}
    _edge(graph, (9, 8), (45, 36))
    _edge(graph, (9, 8), (9, 8))
    _edge(graph, (56, 19), (9, 8))
    graph["edges"][1].update(u=0, v=0, path_xy=[[9, 8], [3, -5], [21, 6], [9, 8]])
    graph["edges"][2]["v"] = 0
    graph["nodes"] = [graph["nodes"][i] for i in (4, 1, 0)]
    rng = np.random.default_rng(40)
    field = rng.uniform(-24, 24, (64, 64, 2)).astype(np.float32)
    distance = rng.uniform(0, 100, (64, 64)).astype(np.float32)
    config = dict(iterations=iterations, field_gain=.095, anchor=.018, lap_gain=.21,
                  displacement_smooth=.10)
    scalar_steps, batch_steps = [], []
    scalar = solve(graph, field, distance, np.zeros((3, 3)), {}, None, "distance", 64,
                   dict(config, on_iteration=lambda i, n: scalar_steps.append((i, n))))
    batched = solve_distance(graph, field, distance, 64, **config,
                             on_iteration=lambda i, n: batch_steps.append((i, n)))
    assert batched == scalar
    assert batch_steps == scalar_steps
