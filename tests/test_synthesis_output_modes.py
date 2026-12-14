"""Debug exports must not affect the synthesized result."""

import cv2
import numpy as np
from PIL import Image

from flockform.synthesis.graph_inputs import graph_from_mask
from flockform.synthesis.weighted_graph import synthesize_weighted_graph


def test_normal_synthesis_writes_only_final_render_and_debug_is_identical(tmp_path):
    graphs = []
    for i in range(3):
        mask = np.zeros((512, 512), np.uint8)
        points = np.array([[45, 250 + i * 10], [125, 100], [205, 390], [290, 120], [370, 380], [465, 240]], np.int32)
        cv2.polylines(mask, [points], False, 255, thickness=9)
        graph = graph_from_mask(mask, i, f"test:{i}")
        assert graph is not None
        graphs.append(graph)
    weights = np.array([.2, .3, .5])
    minimal = tmp_path / "minimal"
    debug = tmp_path / "debug"
    normal_report = synthesize_weighted_graph(graphs, weights.copy(), minimal)
    debug_report = synthesize_weighted_graph(graphs, weights.copy(), debug, debug=True)
    assert {p.name for p in minimal.iterdir()} == {"final_average_tag.png"}
    assert set(normal_report["outputs"]) == {"final_rendered_average_tag"}
    assert (debug / "journey.png").exists() and (debug / "report.json").exists()
    assert "journey" in debug_report["outputs"]
    assert np.array_equal(np.asarray(Image.open(minimal / "final_average_tag.png")),
                          np.asarray(Image.open(debug / "final_average_tag.png")))
    image = np.asarray(Image.open(minimal / "final_average_tag.png"))
    assert image.shape == (512, 512, 3)  # opaque piece render on white
    assert tuple(image[0, 0]) == (255, 255, 255)
    assert image.min() < 200  # a grey (115) tag: no ink colours, so the neutral fallback
