"""Small, model-free checks of skeleton tracing, graph simplification and distances."""

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from flockform.average_tag_graph import (
    _compute_distance_matrix,
    _prune_short_skeleton_spurs,
    _simplify_graph_hard,
    _trace_embedded_graph_from_skeleton,
    collect_tag_masks,
)


class GraphHelpersTest(unittest.TestCase):
    def test_branch_loop_and_terminal_spur(self):
        branch = np.zeros((80, 80), dtype=bool)
        branch[15:65, 40] = True
        branch[40, 15:65] = True
        branch[41:44, 55] = True  # A short terminal spur off the horizontal arm.
        graph = _trace_embedded_graph_from_skeleton(branch, 0, "branch")
        self.assertGreaterEqual(len(graph["edges"]), 4)
        self.assertTrue(any(node["degree"] >= 3 for node in graph["nodes"]))
        self.assertEqual({n["id"] for n in graph["nodes"]},
                         {endpoint for e in graph["edges"] for endpoint in (e["u"], e["v"])})
        self.assertTrue(all(e["length_px"] > 0 for e in graph["edges"]))
        self.assertLess(np.count_nonzero(_prune_short_skeleton_spurs(branch, 5)), np.count_nonzero(branch))

        loop = np.zeros((80, 80), dtype=np.uint8)
        cv2.rectangle(loop, (20, 20), (60, 60), 1, 1)
        ring = _trace_embedded_graph_from_skeleton(loop > 0, 1, "loop")
        self.assertTrue(any(e["u"] == e["v"] and e["length_px"] > 100 for e in ring["edges"]))
        distances = _compute_distance_matrix([graph, ring], 80)
        self.assertEqual(distances.shape, (2, 2))
        np.testing.assert_allclose(distances, distances.T)
        np.testing.assert_array_equal(np.diag(distances), [0, 0])

    def test_collect_tag_masks_ignores_other_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_root = Path(tmp) / "run"
            paths = []
            for i, shift in enumerate((0, 3, -2)):
                tag_dir = run_root / "results" / f"image_{i}" / "05_tags" / "tag_000"
                tag_dir.mkdir(parents=True)
                mask = np.zeros((128, 128), dtype=np.uint8)
                cv2.line(mask, (22 + shift, 85), (40 + shift, 32), 255, 9)
                cv2.line(mask, (40 + shift, 32), (66 + shift, 83), 255, 9)
                cv2.line(mask, (28 + shift, 65), (58 + shift, 65), 255, 8)
                cv2.line(mask, (73 + shift, 30), (73 + shift, 85), 255, 9)
                path = tag_dir / f"image_{i}__05_tag_normalized_mask.png"
                Image.fromarray(mask).save(path)
                (tag_dir.parents[1] / f"image_{i}__05_tags_summary.json").write_text(json.dumps({
                    "tags": [{"index": 0, "rejected": False,
                              "average_stroke_width_px": [3, 7, 11][i],
                              "dominant_color_rgb": [20 + 10 * i, 40 + 10 * i, 60 + 10 * i]}]
                }), encoding="utf-8")
                paths.append(path)
            out_dir = run_root / "average_tag_weighted_graph"
            out_dir.mkdir()
            Image.fromarray(mask).save(out_dir / "ignored__05_tag_normalized_mask.png")
            self.assertEqual(collect_tag_masks(run_root), sorted(paths))

    def test_simplify_graph_hard_merges_chains_and_keeps_topology(self):
        cross = np.zeros((120, 120), dtype=bool)
        cross[20:100, 60] = True
        cross[60, 20:100] = True
        graph = _trace_embedded_graph_from_skeleton(cross, 0, "cross")
        simplified = _simplify_graph_hard(graph)
        self.assertGreaterEqual(len(simplified["edges"]), 4)
        self.assertTrue(any(node["degree"] >= 3 for node in simplified["nodes"]))
        self.assertLessEqual(len(simplified["nodes"]), len(graph["nodes"]))
        for node in simplified["nodes"]:
            if node["degree"] == 2:
                self.assertNotIn(node.get("kind", "bend"), ("bend", "endpoint"))


if __name__ == "__main__":
    unittest.main()
