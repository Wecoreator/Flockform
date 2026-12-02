from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from unittest.mock import Mock

import pytest
from PIL import Image
from pipeline_helpers import process
from test_native_resolution import picture, setup_fake_stages

from flockform import config_path
from flockform.ingestion import ReferencePipeline


def cached_result(monkeypatch):
    setup_fake_stages(monkeypatch)
    source, analysis = picture((200, 100)), picture((80, 40))
    lookup = Mock(return_value=None)
    loader = Mock(return_value=source)
    pipeline = ReferencePipeline(config_path().read_text(), high_resolution_loader=loader, native_cache_lookup=lookup)
    result = process(pipeline, analysis, "123")
    cached = dict(digest=result["digest"], summary=deepcopy(result["summary"]), masks=[])
    # Exercise an accepted mask without running any model.
    stream = BytesIO()
    Image.new("L", (100, 50), 255).save(stream, format="PNG")
    png = stream.getvalue()
    cached["masks"] = [dict(index=0, cleaned=png, normalized=png)]
    cached["summary"]["native_cache"]["masks"] = {
        "0": dict(normalized_sha256=sha256(png).hexdigest(), cleaned_sha256=sha256(png).hexdigest())
    }
    lookup.return_value = cached
    return pipeline, analysis, result, cached, lookup, loader


def test_native_cache_skips_all_inference_and_rebuilds_identical_crops(monkeypatch):
    pipeline, analysis, fresh, cached, lookup, loader = cached_result(monkeypatch)
    try:
        pipeline.service.process_image_steps = Mock(side_effect=AssertionError("No inference on hit"))
        result = process(pipeline, analysis, "123")
        assert result["cache_hit"] and result["masks"] is None
        assert result["crops"] == fresh["crops"]
        assert result["source_bytes"] == fresh["source_bytes"]
        assert result["summary"] == cached["summary"]
        lookup.assert_called_with("123", sha256(analysis).hexdigest(), pipeline.version)
        assert loader.call_count == 2  # One source verification per run.
        assert pipeline.high_resolution_bytes is None and pipeline.crops == []
    finally:
        pipeline.close()


@pytest.mark.parametrize(
    "change",
    [
        "old_manifest",
        "analysis",
        "source",
        "bounds",
        "crop_hash",
        "mask_hash",
        "mask_size",
        "missing_mask",
        "duplicate_crop",
    ],
)
def test_invalid_native_cache_falls_back_to_normal_ingestion(monkeypatch, change):
    pipeline, analysis, fresh, cached, lookup, loader = cached_result(monkeypatch)
    manifest = cached["summary"]["native_cache"]
    if change == "old_manifest":
        del cached["summary"]["native_cache"]
    elif change == "analysis":
        manifest["analysis_sha256"] = "wrong"
    elif change == "source":
        loader.return_value = picture((400, 200))
    elif change == "bounds":
        manifest["crops"][0]["geometry"]["source_box_xyxy"][0] = -1
    elif change == "crop_hash":
        manifest["crops"][0]["sha256"] = "wrong"
    elif change == "mask_hash":
        manifest["masks"]["0"]["normalized_sha256"] = "wrong"
    elif change == "mask_size":
        stream = BytesIO()
        Image.new("L", (10, 10)).save(stream, format="PNG")
        cached["masks"][0]["cleaned"] = stream.getvalue()
        manifest["masks"]["0"]["cleaned_sha256"] = sha256(stream.getvalue()).hexdigest()
    elif change == "missing_mask":
        cached["masks"] = []
    elif change == "duplicate_crop":
        manifest["crops"].append(deepcopy(manifest["crops"][0]))
    try:
        result = process(pipeline, analysis, "123")
        assert not result["cache_hit"]
        assert len(result["crops"]) == len(fresh["crops"]) == 1
        assert pipeline.high_resolution_bytes is None
    finally:
        pipeline.close()


def test_native_cache_can_reuse_all_rejected_detection_crops(monkeypatch):
    pipeline, analysis, fresh, cached, lookup, _ = cached_result(monkeypatch)
    cached["masks"] = []
    cached["summary"]["native_cache"]["masks"] = {}
    try:
        pipeline.service.process_image_steps = Mock(side_effect=AssertionError("No inference on hit"))
        assert process(pipeline, analysis, "123")["cache_hit"]
    finally:
        pipeline.close()
