from hashlib import sha256
from io import BytesIO

import numpy as np
import pytest
from PIL import Image
from pipeline_helpers import process

from flockform import config_path
from flockform.ingestion import IngestionService, ReferencePipeline
from flockform.storage.mapillary_storage import MapillaryOriginalStorage


def picture():
    stream = BytesIO()
    Image.new("RGB", (80, 60), "grey").save(stream, format="JPEG")
    return stream.getvalue()


def test_full_service_is_used_with_deferred_commit_and_crops_not_source_blobs(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://must-not-connect/unused")
    monkeypatch.setattr(IngestionService, "_initialize_stages", lambda self: None)

    def run_one(self, path, root, progress=None, original=None, digest=None):
        assert original == picture()
        self.crop_sink(0, np.zeros((20, 30, 3), np.uint8), {"box_xyxy": [1, 1, 31, 21]})
        self.store.save(digest, self.processing_version, path, original, {"tags": [], "proposals": {}}, [], config={})
        return None
        yield  # staged ingestion drives a generator

    monkeypatch.setattr(IngestionService, "_run_one_steps", run_one)
    pipeline = ReferencePipeline(config_path().read_text(), "cpu")
    try:
        result = process(pipeline, picture(), "123")
        assert result["digest"] == sha256(picture()).hexdigest()
        assert len(result["crops"]) == 1
        assert result["crops"][0]["jpeg"] != picture()
        assert "original" not in result
        assert not list(__import__("pathlib").Path(pipeline.temp.name).glob("*.jpg"))
    finally:
        pipeline.close()


def test_cached_extraction_reconstructs_crops_without_inference(monkeypatch):
    def forbidden(self):
        pytest.fail("Inference should not run for an exact cached extraction")

    monkeypatch.setattr(IngestionService, "_initialize_stages", forbidden)
    cached = {
        "photo_id": 42,
        "summary": {
            "geometry": {"preprocessed_size": [80, 60]},
            "proposals": {"boxes_xyxy": [[10, 10, 40, 40]]},
            "tags": [],
        },
    }
    pipeline = ReferencePipeline(config_path().read_text(), "cpu", lookup=lambda d, v: cached)
    try:
        result = process(pipeline, picture(), "123")
        assert result["cache_hit"] and result["masks"] is None
        assert len(result["crops"]) == 1
    finally:
        pipeline.close()


def test_frozen_extraction_config_is_not_changed_by_vm_model_environment(monkeypatch):
    monkeypatch.setenv("BIREFNET_MODEL_ID", "unrelated/model")
    monkeypatch.setenv("BIREFNET_MODEL_REVISION", "b" * 40)
    pipeline = ReferencePipeline(config_path().read_text(), "cpu")
    try:
        assert pipeline.service.cfg.birefnet.model_id == "ZhengPeng7/BiRefNet"
        assert pipeline.service.cfg.birefnet.model_revision != "b" * 40
    finally:
        pipeline.close()


def test_reference_backend_put_is_lossless_reference_only():
    original = picture()
    backend = MapillaryOriginalStorage("123", 2048)
    reference = backend.put(original, "image/jpeg")
    assert reference.backend == "mapillary"
    assert reference.sha256 == sha256(original).hexdigest()
    assert "123/2048" in reference.key
    assert not any(isinstance(v, bytes) for v in vars(backend).values())


def test_reference_backend_refreshes_urls_and_checks_exact_source_bytes(monkeypatch):
    original = picture()
    reference = MapillaryOriginalStorage("123").put(original, "image/jpeg")
    monkeypatch.setenv("MAPILLARY_ACCESS_TOKEN", "test-secret")
    calls = []

    class Response:
        ok = True

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def json(self):
            return {"thumb_2048_url": "https://cdn.example/test"}

        def iter_content(self, size):
            yield original

    def get(url, **kwargs):
        calls.append((url, kwargs))
        return Response()

    monkeypatch.setattr(__import__("requests"), "get", get)
    assert MapillaryOriginalStorage().get(reference) == original
    assert "headers" in calls[0][1]
    assert "headers" not in calls[1][1]  # never forward graph credentials to CDN
    reference_bad = type(reference)(reference.backend, reference.key, reference.sha256, 1, reference.media_type)
    with pytest.raises(ValueError):
        MapillaryOriginalStorage().get(reference_bad)
