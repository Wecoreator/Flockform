"""Small, model-free checks of the reconstructed force-deform graph contract."""

import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
from PIL import Image

from flockform.average_tag_force_deform import run_average_tag_force_deform_for_run
from flockform.average_tag_graph import (
    _compute_distance_matrix,
    _prune_short_skeleton_spurs,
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

    def test_run_collects_only_extracted_masks_and_renders(self):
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
            out_dir = run_root / "average_tag_force_deform"
            out_dir.mkdir()
            Image.fromarray(mask).save(out_dir / "ignored__05_tag_normalized_mask.png")
            self.assertEqual(collect_tag_masks(run_root), sorted(paths))

            meta = run_average_tag_force_deform_for_run(run_root, out_dir=out_dir,
                                                        canvas_size=128, deform_log_every_iters=900)
            self.assertEqual(meta["input_mask_count_used"], 3)
            self.assertEqual(meta["graph_count"], 3)
            self.assertIn(meta["medoid_index"], range(3))
            final = np.asarray(Image.open(meta["outputs"]["final_rendered_average_tag"]))
            self.assertEqual(final.shape, (128, 128, 3))
            self.assertEqual(meta["final_style"]["median_stroke_width_px"], 7)
            self.assertEqual(meta["final_style"]["median_color_rgb"], [30, 50, 70])
            self.assertEqual(meta["final_style"]["rendered_stroke_width_px"], 7)
            mask_render = np.asarray(Image.open(meta["outputs"]["final_average_tag_mask"]))
            self.assertGreater(np.count_nonzero(mask_render), 0)
            np.testing.assert_array_equal(final[mask_render == 255][0], [30, 50, 70])
            np.testing.assert_array_equal(final[mask_render == 0][0], [255, 255, 255])
            snapshots = meta["outputs"]["deformation_snapshots"]
            self.assertEqual(len(snapshots), 18)  # 900 global iterations, every 50
            self.assertTrue(snapshots[0].endswith("iteration_000050.png"))
            self.assertTrue(snapshots[-1].endswith("iteration_000900.png"))
            self.assertTrue(all(Path(path).is_file() for path in snapshots))
            matrix = np.load(meta["outputs"]["graph_distance_matrix_npy"])
            np.testing.assert_allclose(matrix, matrix.T)
            self.assertTrue(np.isfinite(matrix).all())
            for key in ("selected_medoid_graph", "deformed_medoid_graph", "post_deformation_graph", "spline_graph"):
                graph = json.loads(Path(meta["outputs"][key]).read_text(encoding="utf-8"))
                ids = {node["id"] for node in graph["nodes"]}
                self.assertGreater(len(graph["edges"]), 0, key)
                self.assertTrue(all(edge["u"] in ids and edge["v"] in ids for edge in graph["edges"]), key)


if __name__ == "__main__":
    unittest.main()
