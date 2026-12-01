"""Geographic selection and positive-weight synthesis contracts."""

from pathlib import Path
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from flockform.artifacts import RunArtifactWriter
from flockform.config import load_pipeline_config
from flockform.database import ExtractionStore, location_weights
from flockform.pipeline import GraffitiPipelineV2


def test_distance_weights_keep_every_selected_image_influential():
    weights = location_weights([0, 1, 10, 10000], distance_scale_km=10, weight_floor=.15)
    assert np.all(np.isfinite(weights)) and np.all(weights > 0)
    assert np.isclose(weights.sum(), 1)
    assert np.all(np.diff(weights) < 0)
    with pytest.raises(ValueError, match="positive"):
        location_weights([0, 1], 0, .15)
    with pytest.raises(ValueError, match="non-negative"):
        location_weights([0, -1], 10, .15)


def test_nearest_masks_query_uses_spatial_index_before_loading_blobs():
    store = ExtractionStore.__new__(ExtractionStore)
    store.conn = Mock()
    store.conn.transaction.side_effect = nullcontext
    cursor = Mock()
    cursor.fetchall.return_value = [(17, 0, 52., 13., .5)]
    blobs = Mock()
    blobs.fetchall.return_value = [(17, "image.jpg", 52., 13., .5, 0, b"mask", b"skel", 6., [9, 8, 7], "old-version")]
    store.conn.execute.side_effect = [Mock(), cursor, blobs]
    result = store.nearest_masks(52., 13., 50, "extract-v1")
    statement, args = store.conn.execute.call_args_list[1].args
    assert "ORDER BY p.location <-> q.point" in statement
    assert "ST_DWithin" in statement and "graph_usable" in statement
    assert "normalized_png" not in statement and "original_bytes" not in statement
    assert args == (13., 52., 50)
    assert result[0].distance_km == .5 and result[0].normalized_png == b"mask"
    assert result[0].processing_version == "old-version"
    with pytest.raises(ValueError, match="Latitude"):
        store.nearest_masks(91., 13., 50, "extract-v1")


def test_location_route_passes_nearest_valid_graphs_and_distance_weights(tmp_path):
    cfg, _ = load_pipeline_config(Path(__file__).resolve().parents[1] / "flockform/config.yaml")
    writer = RunArtifactWriter(cfg, tmp_path / "run")
    with patch.dict("os.environ", {"DATABASE_URL": "postgresql://localhost/test"}):
        with patch("flockform.database.ExtractionStore"):
            pipeline = GraffitiPipelineV2(cfg, writer.run_root, writer)
    pipeline.store = Mock()
    pipeline.processing_version = "this-extraction-version"
    pipeline.store.nearest_masks.return_value = [SimpleNamespace(distance_km=i) for i in range(50)]
    sources = [{"distance_km": float(i), "color_rgb": [20, 40, 60]}
               for i in range(50)]
    fake_graphs = [{"graph_id": i} for i in range(50)]
    with patch("flockform.weighted_graph_inputs.nearby_graph_inputs", return_value=(fake_graphs, sources)) as inputs:
        with patch("flockform.average_tag_weighted_graph.synthesize_weighted_graph",
                   return_value={"outputs": {"final_rendered_average_tag": "render.png"}}) as synth:
            report = pipeline.run_at_location(52.1, 13.2)
    pipeline.store.nearest_masks.assert_called_once_with(52.1, 13.2, 50, selection_seed=cfg.average_tag_weighted_graph.selection_seed)
    inputs.assert_called_once()
    assert inputs.call_args.kwargs["limit"] == 50
    weights = synth.call_args.args[1]
    assert np.isclose(weights.sum(), 1) and np.all(weights > 0)
    assert weights[0] > weights[-1]
    assert report["query"]["nearest_count"] == 50
    assert synth.call_args.kwargs["debug"] is False
    assert not writer.run_root.exists()
