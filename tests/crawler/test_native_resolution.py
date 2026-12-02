from dataclasses import replace
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from pipeline_helpers import drive, process

from flockform import config_path
from flockform.config import BiRefNetStageConfig
from flockform.ingestion import IngestionService, ReferencePipeline
from flockform.ingestion.records import ProposalResult
from flockform.ingestion.stages.segmentation import BiRefNetCropStage
from flockform.storage.mapillary_storage import MapillaryOriginalStorage


def stage():
    obj = BiRefNetCropStage.__new__(BiRefNetCropStage)
    obj.cfg = replace(BiRefNetStageConfig(), crop_padding_frac=0, threshold=0.5)
    obj.segmenter = SimpleNamespace(threshold=lambda p, threshold: np.uint8(p >= threshold) * 255)

    def segment(rgb, crop_index):
        return np.zeros(rgb.shape[:2], np.float32), np.zeros(rgb.shape[:2], np.uint8), {}
        yield

    obj._segment_single_crop_steps = segment
    return obj


def proposals(count=1):
    return ProposalResult(
        "test",
        np.array([[10, 5, 30, 15]] * count, dtype=np.float32).reshape(-1, 4),
        np.ones(count, np.float32),
        ["graffiti"] * count,
    )


def picture(size):
    stream = BytesIO()
    Image.new("RGB", size, "green").save(stream, format="JPEG")
    return stream.getvalue()


def test_segmenter_uses_native_crop_pixels_but_preserves_detector_coordinate_contract():
    source = np.arange(100 * 200 * 3, dtype=np.uint8).reshape(100, 200, 3)
    calls = []
    result = drive(
        stage().run_steps(
            np.zeros((20, 40, 3), np.uint8),
            proposals(),
            crop_source_rgb=source,
            crop_callback=lambda index, rgb, meta: calls.append((rgb.copy(), meta)),
        )
    )
    crop = result.crops[0]
    assert crop.box_xyxy == [10, 5, 30, 15]
    assert crop.source_box_xyxy == [50, 25, 150, 75]
    assert crop.mask_u8.shape == (50, 100)
    assert np.array_equal(crop.crop_rgb, source[25:75, 50:150])
    assert np.array_equal(calls[0][0], crop.crop_rgb)
    assert result.merged_mask_u8.shape == (20, 40)
    assert calls[0][1]["crop_size"] == [100, 50]


def setup_fake_stages(monkeypatch, count=1):
    def initialize(self):
        self.preprocessing_stage = SimpleNamespace(
            run=lambda *a, **kw: SimpleNamespace(
                image_rgb=np.zeros((20, 40, 3), np.uint8), applied_steps=[], features={}
            )
        )
        self.proposal_stage = SimpleNamespace(run=lambda *a: proposals(count))
        self.segmentation_stage = stage()

    monkeypatch.setattr(IngestionService, "_initialize_stages", initialize)


def test_full_reference_api_fetches_original_only_after_detection_and_returns_reference_bytes(monkeypatch):
    setup_fake_stages(monkeypatch)
    calls = []
    original = picture((200, 100))
    pipeline = ReferencePipeline(
        config_path().read_text(), "cpu", high_resolution_loader=lambda image_id: calls.append(image_id) or original
    )
    try:
        result = process(pipeline, picture((80, 40)), "123")
        assert calls == ["123"]
        assert result["source_resolution"] == "original" and result["source_bytes"] == original
        from hashlib import sha256

        assert result["digest"] == sha256(original).hexdigest()
        assert pipeline.service.last_result["content_sha256"] == sha256(original).hexdigest()
        assert result["summary"]["geometry"]["original_size"] == [200, 100]
        assert result["summary"]["geometry"]["analysis_size"] == [80, 40]
        assert result["summary"]["geometry"]["preprocessed_size"] == [40, 20]
        assert result["crops"][0]["geometry"]["source_box_xyxy"] == [50, 25, 150, 75]
        with Image.open(BytesIO(result["crops"][0]["jpeg"])) as im:
            assert im.size == (100, 50)
        assert not pipeline.service.cfg.birefnet.fast_path_enabled
        assert pipeline.high_resolution_bytes is None
    finally:
        pipeline.close()


def test_no_original_download_when_detector_finds_nothing(monkeypatch):
    setup_fake_stages(monkeypatch, count=0)

    def forbidden(image_id):
        raise AssertionError("Must not fetch original without detections")

    pipeline = ReferencePipeline(config_path().read_text(), "cpu", high_resolution_loader=forbidden)
    try:
        result = process(pipeline, picture((80, 40)), "123")
        assert not result["crops"]
        assert "source_bytes" not in result
    finally:
        pipeline.close()


def test_original_reference_is_reference_only_and_roundtrips_reference_key():
    original = picture((200, 100))
    reference = MapillaryOriginalStorage("123", "original").put(original, "image/jpeg")
    assert "/123/original/" in reference.key
    assert reference.backend == "mapillary"


def test_original_reference_refreshes_original_url_not_analysis_thumbnail(monkeypatch):
    original = picture((200, 100))
    reference = MapillaryOriginalStorage("123", "original").put(original, "image/jpeg")
    monkeypatch.setenv("MAPILLARY_ACCESS_TOKEN", "not-a-real-token")
    calls = []

    class Response:
        ok = True

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def json(self):
            return {"thumb_original_url": "https://example.invalid/image"}

        def iter_content(self, *args):
            yield original

    def get(url, **kwargs):
        calls.append(kwargs)
        return Response()

    monkeypatch.setattr(__import__("requests"), "get", get)
    assert MapillaryOriginalStorage().get(reference) == original
    assert calls[0]["params"]["fields"] == "thumb_original_url"
    assert "headers" not in calls[1]


@pytest.mark.parametrize("size", [(200, 200), (40, 20)])
def test_misaligned_or_smaller_original_is_never_silently_used(monkeypatch, size):
    setup_fake_stages(monkeypatch)
    pipeline = ReferencePipeline(
        config_path().read_text(), "cpu", high_resolution_loader=lambda image_id: picture(size)
    )
    try:
        with pytest.raises(ValueError, match="refusing unsafe crop mapping"):
            process(pipeline, picture((80, 40)), "123")
        assert pipeline.high_resolution_bytes is None
    finally:
        pipeline.close()


def test_native_source_pixel_safety_budget_and_processing_version_are_explicit(monkeypatch):
    setup_fake_stages(monkeypatch)
    legacy = ReferencePipeline(config_path().read_text(), "cpu")
    pipeline = ReferencePipeline(
        config_path().read_text(),
        "cpu",
        high_resolution_loader=lambda image_id: picture((200, 100)),
        max_source_pixels=100,
    )
    try:
        assert pipeline.version != legacy.version
        with pytest.raises(ValueError, match="pixel safety budget"):
            process(pipeline, picture((80, 40)), "123")
    finally:
        pipeline.close()
        legacy.close()
