"""Auto stroke width: measured on the normalized 512 masks, shared by the CLI and browser paths."""
import base64
from dataclasses import asdict
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image

from flockform.config import AverageTagWeightedGraphConfig, load_pipeline_config
from flockform.masks.metrics import measure_tag, stroke_width_px
from flockform.masks.skeleton import SkeletonizationStage
from flockform.synthesis.browser import render_png
from flockform.synthesis.graph_inputs import graph_from_mask, nearby_graph_inputs
from flockform.synthesis.recipe import SYNTHESIS_VERSION, snapshot_from_sources
from flockform.synthesis.weighted_graph import (
    STROKE_WIDTH_RANGE,
    resolve_stroke_width,
    synthesize_weighted_graph,
    weighted_median,
)

ROOT = Path(__file__).resolve().parents[1]


def stroke_mask(seed: int, thickness: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mask = np.zeros((512, 512), np.uint8)
    xs = np.linspace(70, 440, 7) + rng.uniform(-12, 12, 7)
    ys = 256 + rng.uniform(-90, 90, 7)
    points = np.stack([xs, ys], 1).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(mask, [points], False, 255, thickness, cv2.LINE_8)
    start = points[3, 0]
    cv2.line(mask, (int(start[0]), int(start[1])), (int(start[0]) + 30, int(start[1]) + 90), 255, thickness)
    return mask


def png(image: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    return encoded.tobytes()


def source_rows(thicknesses):
    rows = []
    for i, thickness in enumerate(thicknesses):
        mask = stroke_mask(i, thickness)
        skeleton, _ = SkeletonizationStage().run(mask)
        rows.append(SimpleNamespace(image_id=i, filename=f"{i}.jpg", tag_index=0, latitude=52., longitude=13.,
                                    distance_km=float(i), processing_version="v", stroke_width_px=None,
                                    color_rgb=[200, 60, 50], normalized_png=png(mask), skeleton_png=png(skeleton)))
    return rows


def graphs_for(thicknesses):
    graphs, sources = nearby_graph_inputs(source_rows(thicknesses))
    assert len(graphs) == len(thicknesses)
    return graphs, sources


def test_stroke_width_estimator_is_the_one_measure_tag_reports():
    mask = stroke_mask(1, 14)
    rgb = np.full((512, 512, 3), 90, np.uint8)
    assert measure_tag(mask, rgb)["average_stroke_width_px"] == round(stroke_width_px(mask), 2)
    assert stroke_width_px(np.zeros((8, 8), np.uint8)) is None
    assert stroke_width_px(stroke_mask(1, 6)) < stroke_width_px(stroke_mask(1, 18))


def test_graph_from_mask_records_the_measured_width():
    thin, thick = (graph_from_mask(stroke_mask(3, t), 0, "t") for t in (6, 20))
    assert thin["stroke_width_px"] == pytest.approx(5, abs=2)
    assert thick["stroke_width_px"] == pytest.approx(19, abs=3)


def test_weighted_median_and_resolution_rules():
    assert weighted_median(np.array([1., 5., 9.]), np.array([.1, .3, .6])) == 9
    assert weighted_median(np.array([1., 5., 9.]), np.array([.6, .3, .1])) == 1
    graphs = [{"stroke_width_px": 4.}, {"stroke_width_px": 12.}, {"stroke_width_px": None}]
    weights = np.array([.2, .5, .3])
    assert resolve_stroke_width("auto", graphs, weights) == (12, 12.)
    assert resolve_stroke_width("auto", [{}, {}], np.ones(2)) == (9, None)  # legacy graphs without a measurement
    assert resolve_stroke_width(7, graphs, weights) == (7, None)
    assert resolve_stroke_width(1, graphs, weights)[0] == STROKE_WIDTH_RANGE[0]
    assert resolve_stroke_width(99, graphs, weights)[0] == STROKE_WIDTH_RANGE[1]
    assert resolve_stroke_width("auto", [{"stroke_width_px": 80.}], np.ones(1))[0] == STROKE_WIDTH_RANGE[1]
    for bad in ("wide", 2.5, True, None):
        with pytest.raises(ValueError):
            resolve_stroke_width(bad, graphs, weights)


def test_thin_and_thick_sources_render_different_widths(tmp_path):
    weights = np.ones(4) / 4
    widths = {}
    for name, thickness in (("thin", 6), ("thick", 20)):
        graphs, _ = graphs_for([thickness] * 4)
        report = synthesize_weighted_graph(graphs, weights, tmp_path / name, debug=False)
        widths[name] = report["rendered_stroke_width_px"]
        assert report["measured_stroke_width_px"] is not None
        assert report["stroke_width_setting"] == "auto"
    assert widths["thin"] < widths["thick"]
    assert STROKE_WIDTH_RANGE[0] <= widths["thin"] and widths["thick"] <= STROKE_WIDTH_RANGE[1]
    assert widths["thin"] != 9 and widths["thick"] != 9  # no longer the fixed legacy width


def test_forced_integer_width_is_respected(tmp_path):
    graphs, _ = graphs_for([6, 6, 6])
    report = synthesize_weighted_graph(graphs, np.ones(3) / 3, tmp_path, stroke_width=13, debug=False)
    assert report["rendered_stroke_width_px"] == 13 and report["measured_stroke_width_px"] is None


def test_location_weights_decide_between_thin_and_thick_sources():
    graphs, _ = graphs_for([6, 6, 6, 20, 20])
    thin_heavy = resolve_stroke_width("auto", graphs, np.array([.3, .3, .2, .1, .1]))[0]
    thick_heavy = resolve_stroke_width("auto", graphs, np.array([.05, .05, .1, .4, .4]))[0]
    assert thin_heavy < thick_heavy


def test_browser_and_cli_paths_render_identically(tmp_path):
    thicknesses = [8, 12, 12, 16]
    rows = source_rows(thicknesses)
    distances = [row.distance_km for row in rows]
    sources = [{"normalized": base64.b64encode(row.normalized_png).decode(),
                "skeleton": base64.b64encode(row.skeleton_png).decode(), "color_rgb": row.color_rgb}
               for row in rows]
    for setting in ("auto", 11):
        settings = {**asdict(AverageTagWeightedGraphConfig(sample_count=4)), "stroke_width": setting}
        payload = snapshot_from_sources(settings, distances, sources)
        browser_png = render_png(payload)
        graphs, cli_sources = nearby_graph_inputs(rows)
        synthesize_weighted_graph(
            graphs, np.asarray(payload["weights"]), tmp_path / str(setting), sources=cli_sources, debug=False,
            seam_gap_px=settings["seam_gap_px"], min_detached_length_px=settings["min_detached_length_px"],
            max_components=settings["max_components"], detached_clearance_px=settings["detached_clearance_px"],
            stroke_width=setting)
        cli_png = (tmp_path / str(setting) / "final_average_tag.png").read_bytes()
        assert np.array_equal(np.asarray(Image.open(BytesIO(browser_png))), np.asarray(Image.open(BytesIO(cli_png))))


def test_old_snapshot_settings_without_stroke_width_default_to_auto():
    graphs, _ = graphs_for([8, 8, 8])
    rows = source_rows([8, 8, 8])
    sources = [{"normalized": base64.b64encode(r.normalized_png).decode(),
                "skeleton": base64.b64encode(r.skeleton_png).decode(), "color_rgb": None} for r in rows]
    settings = asdict(AverageTagWeightedGraphConfig(sample_count=3))
    settings.pop("stroke_width")
    assert Image.open(BytesIO(render_png(snapshot_from_sources(settings, [0., 1., 2.], sources)))).size == (512, 512)


def test_synthesis_version_was_bumped_for_the_rendering_change():
    assert SYNTHESIS_VERSION == "web-weighted-graph-v5"


def test_config_parses_stroke_width(tmp_path):
    def load(value):
        path = tmp_path / "config.yaml"
        path.write_text(f"average_tag_weighted_graph:\n  stroke_width: {value}\n")
        return load_pipeline_config(path, environment_overrides=False)[0].average_tag_weighted_graph.stroke_width
    assert load("auto") == "auto" and load("AUTO") == "auto"
    assert load(12) == 12 and load('"12"') == 12
    for bad in (1, 25, "wide", "true", 3.5):
        with pytest.raises(ValueError, match="stroke_width"):
            load(bad)
    shipped = load_pipeline_config(ROOT / "flockform/config.yaml", environment_overrides=False)[0]
    assert shipped.average_tag_weighted_graph.stroke_width == "auto"
