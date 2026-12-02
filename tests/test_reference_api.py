"""Public ingestion API contracts: extraction identity, device semantics, Mapillary reference storage."""
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

from flockform import config_path
from flockform.config import BiRefNetStageConfig, ProposalStageConfig, load_pipeline_config
from flockform.storage.database import processing_version
from flockform.storage.mapillary_storage import MapillaryOriginalStorage

# The crawler (flockform.crawler)'s DB cache keys are these hashes. ReferencePipeline overrides both devices with
# its explicit device, so the shipped config must keep producing exactly SHIPPED_VERSION_CUDA0.
# Never edit these constants to make a test pass: a change invalidates every cached extraction.
#
# Deliberate change: enabling the CLIP gate's hard negatives (clip_gate.hard_negative_texts) in the shipped
# config moved these from 08cd305e... (cuda:0), 3cb0dc21... (cpu) and 071a5883... (auto). Registered areas keep
# their frozen YAML and old hashes (tests/crawler/test_flockform_identity.py); the shipped config without the
# hard negatives still reproduces them exactly.
SHIPPED_VERSION_CUDA0 = "959dc1c125e6bf7e3095f0beda55af985ecaa7e083b3f6437c8d2549ab32782b"
# The same identity for an explicit cpu device.
SHIPPED_VERSION_CPU = "643754d4dde6fd2ddceb94ccfb2a81da703c0f81b3c9a46067f0e55cf8ac90ec"
# The shipped default (proposals.device "auto") is a new identity by design: it differs only in that value.
SHIPPED_VERSION_AUTO = "281024d6b3202daad5a6690b2c3e61945013f508c035b0c4290339900ac75177"


def shipped():
    return load_pipeline_config(Path(str(config_path())), environment_overrides=False)[0]


def with_device(cfg, device):
    return replace(cfg, debug=False, proposals=replace(cfg.proposals, device=device),
                   birefnet=replace(cfg.birefnet, device=device))


def test_extraction_identity_of_the_shipped_config_is_stable():
    cfg = shipped()
    assert processing_version(with_device(cfg, "cuda:0")) == SHIPPED_VERSION_CUDA0
    assert processing_version(with_device(cfg, "cpu")) == SHIPPED_VERSION_CPU
    assert processing_version(cfg) == SHIPPED_VERSION_AUTO


def test_reference_pipeline_keeps_the_production_processing_version():
    from flockform.ingestion import ReferencePipeline
    pipeline = ReferencePipeline(Path(str(config_path())).read_text(encoding="utf-8"), device="cuda:0")
    try:
        assert pipeline.version == SHIPPED_VERSION_CUDA0
        assert pipeline.service.processing_version == SHIPPED_VERSION_CUDA0
    finally:
        pipeline.close()


def test_reference_pipeline_defaults_to_auto_device():
    from flockform.ingestion import ReferencePipeline
    pipeline = ReferencePipeline(Path(str(config_path())).read_text(encoding="utf-8"))
    try:
        cfg = pipeline.service.cfg
        assert cfg.proposals.device == "auto" and cfg.birefnet.device == "auto"
        assert pipeline.version == SHIPPED_VERSION_AUTO
    finally:
        pipeline.close()


def test_device_defaults_are_auto_everywhere():
    assert ProposalStageConfig().device == "auto" and BiRefNetStageConfig().device == "auto"
    cfg = shipped()
    assert cfg.proposals.device == "auto" and cfg.birefnet.device == "auto"
    assert load_pipeline_config(Path(str(config_path())))[0].proposals.device == "auto"


@pytest.mark.parametrize("device", ["gpu", "cuda:", "cuda:x", "auto2", ""])
def test_config_rejects_unknown_devices(tmp_path, device):
    path = tmp_path / "config.yaml"
    path.write_text(f'proposals:\n  device: "{device}"\n')
    with pytest.raises(ValueError, match="proposals.device"):
        load_pipeline_config(path, environment_overrides=False)
    path.write_text(f'birefnet:\n  device: "{device}"\n')
    with pytest.raises(ValueError, match="birefnet.device"):
        load_pipeline_config(path, environment_overrides=False)


@pytest.mark.parametrize("raw", [
    "preprocessing:\n  preset: clahe\n",
    "preprocessing:\n  extra_steps: [edge_preserving_denoise]\n",
    "normalization:\n  allow_180_flip: true\n",
    "normalization:\n  flip_template_profile: [1, 2, 3, 4]\n",
    "postprocessing_cleanup:\n  smooth_mode: morph\n",
])
def test_options_kept_only_for_the_identity_accept_a_single_value(tmp_path, raw):
    path = tmp_path / "config.yaml"
    path.write_text(raw)
    with pytest.raises(ValueError):
        load_pipeline_config(path, environment_overrides=False)


def test_mapillary_reference_backend_keeps_no_source_bytes():
    stream = BytesIO()
    Image.new("RGB", (20, 20), "red").save(stream, format="JPEG")
    original = stream.getvalue()
    ref = MapillaryOriginalStorage("123", 2048).put(original, "image/jpeg")
    assert ref.sha256 == sha256(original).hexdigest()
    assert ref.backend == "mapillary"
    assert ref.key == f"mapillary/123/2048/{ref.sha256}" and ref.byte_size == len(original)
    with pytest.raises(ValueError, match="source context"):
        MapillaryOriginalStorage(None).put(original, "image/jpeg")
    with pytest.raises(ValueError, match="Invalid Mapillary"):
        MapillaryOriginalStorage().get(replace(ref, key="mapillary/abc/2048/" + ref.sha256))
    with pytest.raises(ValueError, match="Not a Mapillary"):
        MapillaryOriginalStorage().get(replace(ref, backend="postgres"))


def test_store_installs_the_mapillary_backend_for_stored_references(monkeypatch):
    from unittest.mock import Mock

    from flockform.storage.database import ExtractionStore
    original = b"reference-only source"
    digest = sha256(original).hexdigest()
    store = ExtractionStore.__new__(ExtractionStore)
    store.original_backends = {}
    store.conn = Mock()
    store.conn.execute.return_value.fetchone.return_value = (
        "mapillary", f"mapillary/9/1024/{digest}", digest, len(original), "image/jpeg")
    monkeypatch.setattr(MapillaryOriginalStorage, "get", lambda self, reference: original)
    assert store.get_original(1) == original
    assert isinstance(store.original_backends["mapillary"], MapillaryOriginalStorage)
