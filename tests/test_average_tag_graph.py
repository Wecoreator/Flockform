"""Small, model-free checks of skeleton tracing, graph simplification and distances."""

import unittest

import cv2
import numpy as np

from flockform.synthesis.graph_render import (
    _prune_short_skeleton_spurs,
    _simplify_graph_hard,
    _trace_embedded_graph_from_skeleton,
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
