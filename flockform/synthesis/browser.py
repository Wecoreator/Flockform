"""Pure-compute entry point for the website's synthesis.

This module (and everything it imports) runs both natively and inside Pyodide in the
visitor's browser, so it must not import the database, config, web or GPU code.
"""
import base64
import tempfile
from pathlib import Path

import cv2
import numpy as np

from ..masks.metrics import representative_color
from .graph_inputs import graph_from_mask
from .weighted_graph import synthesize_weighted_graph

DEFAULT_COLOR = (123, 108, 113)


def render_png(payload: dict, progress=None, preview=None) -> bytes:
    """Render the final average tag PNG from a server snapshot.

    `progress(stage, fraction)` is optional and only reports; stages are
    "graphs" (per source), "vote", "force", "relax", "finish" and "done".
    `preview(stage, png)` optionally receives small "assembly" and "relaxed" PNGs.
    """
    report = progress or (lambda stage, fraction=0.0: None)
    cv2.setNumThreads(1)
    sources = payload["sources"]
    graphs = []
    for i, source in enumerate(sources):
        report("graphs", i / len(sources))
        images = [cv2.imdecode(np.frombuffer(base64.b64decode(source[key], validate=True), np.uint8),
                               cv2.IMREAD_GRAYSCALE) for key in ("normalized", "skeleton")]
        if any(image is None for image in images):
            raise ValueError("Invalid stored source mask")
        graph = graph_from_mask(images[0], i, "private", images[1])
        if graph is None:
            raise ValueError("Stored source did not produce a graph")
        graphs.append(graph)
    report("graphs", 1.0)
    weights = np.asarray(payload["weights"], dtype=np.float64)
    colors = [(s["color_rgb"], weights[i]) for i, s in enumerate(sources)
              if isinstance(s["color_rgb"], list) and len(s["color_rgb"]) == 3]
    color = (tuple(representative_color([c for c, _ in colors], [w for _, w in colors]))
             if colors else DEFAULT_COLOR)
    cfg = payload["settings"]
    with tempfile.TemporaryDirectory(prefix="graffiti-synthesis-") as directory:
        synthesize_weighted_graph(
            graphs, weights, Path(directory), color_rgb=color, debug=False, progress=report,
            seam_gap_px=cfg["seam_gap_px"], min_detached_length_px=cfg["min_detached_length_px"],
            max_components=cfg["max_components"], detached_clearance_px=cfg["detached_clearance_px"],
            stroke_width=cfg.get("stroke_width", "auto"), preview=preview,
        )
        return (Path(directory) / "final_average_tag.png").read_bytes()
