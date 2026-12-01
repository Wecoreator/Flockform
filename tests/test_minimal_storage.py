"""Minimal ingestion, immutable provenance, and storage boundary contracts."""

import json
from contextlib import nullcontext
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
from PIL import Image

from flockform.config import load_pipeline_config
from flockform.ingestion.artifacts import RunArtifactWriter
from flockform.ingestion.service import IngestionService
from flockform.storage.asset_storage import AssetReference, PostgresOriginalStorage, verify_original
from flockform.storage.database import ExtractionStore, StoredMask, _png, processing_version, select_location_tags
from flockform.storage.schema import SCHEMA_SQL
from flockform.synthesis.service import SynthesisService


def iter_value(value):
    """A generator that yields nothing and returns `value` (stands in for a stage's steps)."""
    return value
    yield  # pragma: no cover


def drain(steps):
    """Run a stage generator to completion on this thread and return its value."""
    while True:
        try:
            next(steps)
        except StopIteration as done:
            return done.value


def config():
    return load_pipeline_config(Path(__file__).resolve().parents[1] / "flockform/config.yaml")[0]


def test_schema_automatically_enables_postgis_in_new_databases():
    store = ExtractionStore.__new__(ExtractionStore)
    store.conn = Mock()
    store.conn.execute.return_value.fetchone.return_value = None
    store._ensure_schema()
    assert store.conn.execute.call_args_list[1].args == ("CREATE EXTENSION IF NOT EXISTS postgis",)
    assert store.conn.execute.call_args_list[2].args == (SCHEMA_SQL,)


def test_schema_does_not_require_extension_creation_privilege_if_already_enabled():
    store = ExtractionStore.__new__(ExtractionStore)
    store.conn = Mock()
    store.conn.execute.return_value.fetchone.return_value = (1,)
    store._ensure_schema()
    assert len(store.conn.execute.call_args_list) == 2
    assert store.conn.execute.call_args_list[1].args == (SCHEMA_SQL,)


def test_minimal_artifact_writer_never_creates_output(tmp_path):
    writer = RunArtifactWriter(config(), tmp_path / "run")
    root = writer.image_root("image")
    writer.write_preprocessing(root, None)
    writer.write_proposals(root, None, None)
    writer.write_segmentation(root, None, None)
    writer.write_tag_summary(root, None, [])
    writer.write_error(root, "failure")
    assert not writer.run_root.exists()


def service_for(tmp_path, store, **kwargs):
    cfg = kwargs.pop("cfg", None) or config()
    writer = RunArtifactWriter(cfg, tmp_path / "run")
    return IngestionService(cfg, writer.run_root, writer, show_progress=False, store_override=store, **kwargs)


def test_cache_hit_returns_handoff_without_initializing_models(tmp_path):
    image = tmp_path / "image.jpg"
    Image.fromarray(np.zeros((10, 10, 3), np.uint8)).save(image)
    store = Mock()
    store.has_extraction.return_value = True
    store.photo_id.return_value = 42
    service = service_for(tmp_path, store)
    assert drain(service.process_image_steps(image)) is None
    store.ensure_photo.assert_not_called()
    store.record_source.assert_called_once_with(42, image)
    assert service.preprocessing_stage is None
    assert service.photo_ids == [42]
    result = service.last_result
    assert result["photo_id"] == 42 and result["cache_hit"] is True
    assert result["content_sha256"] == sha256(image.read_bytes()).hexdigest()
    assert result["processing_version"] == service.processing_version
    assert result["output_dir"] is None
    assert not service.run_root.exists()


def test_inference_failure_propagates_without_saving_or_local_files(tmp_path):
    image = tmp_path / "image.jpg"
    Image.fromarray(np.zeros((10, 10, 3), np.uint8)).save(image)
    store = Mock()
    store.has_extraction.return_value = False
    service = service_for(tmp_path, store)
    with patch.object(service, "_initialize_stages", side_effect=RuntimeError("inference failed")):
        with pytest.raises(RuntimeError, match="inference failed"):
            drain(service.process_image_steps(image))
    store.ensure_photo.assert_called_once()
    store.save.assert_not_called()
    assert not service.run_root.exists()


def test_minimal_fresh_ingestion_keeps_training_metadata_without_outputs(tmp_path):
    import cv2

    from flockform.ingestion.stages.normalization import NormalizationStage
    from flockform.masks.skeleton import SkeletonizationStage

    image = tmp_path / "image.png"
    rgb = np.full((64, 64, 3), 128, np.uint8)
    Image.fromarray(rgb).save(image)
    source_mask = np.zeros((64, 64), np.uint8)
    cv2.line(source_mask, (5, 10), (55, 50), 255, thickness=3)
    crop = SimpleNamespace(index=0, box_xyxy=[0., 0., 64., 64.], crop_rgb=rgb,
                           mask_u8=source_mask, prob_map=source_mask.astype(np.float32) / 255.)
    store = Mock()
    store.has_extraction.return_value = False
    store.photo_id.return_value = 42
    service = service_for(tmp_path, store)
    service.preprocessing_stage = Mock()
    service.preprocessing_stage.run.return_value = SimpleNamespace(image_rgb=rgb, applied_steps=[], features={})
    service.proposal_stage = Mock()
    service.proposal_stage.run.return_value = SimpleNamespace(backend="test", boxes_xyxy=np.array([crop.box_xyxy]),
                                                              scores=np.array([.9]), labels=["graffiti"])
    service.segmentation_stage = Mock()
    service.segmentation_stage.run_steps.side_effect = lambda *a, **k: iter_value(SimpleNamespace(crops=[crop]))
    service.cleanup_stage = Mock()
    service.cleanup_stage.run_mask.return_value = (source_mask, {"changed": False})
    service.normalization_stage = NormalizationStage(service.cfg.normalization)
    service.skeleton_stage = SkeletonizationStage()
    with patch("flockform.ingestion.service.evaluate_tag_mask_quality", return_value={"rejected": False}):
        assert drain(service.process_image_steps(image)) is None
    summary = store.save.call_args.args[4]
    masks = store.save.call_args.args[5]
    assert summary["geometry"]["original_size"] == [64, 64]
    assert summary["geometry"]["box_coordinate_space"] == "preprocessed_pixels"
    assert "normalization" in summary["tags"][0] and "cleanup" in summary["tags"][0]
    assert len(masks) == 1
    json.dumps(summary)
    json.dumps(store.save.call_args.kwargs["config"])
    assert not service.run_root.exists()


def test_ingestion_requires_a_store(tmp_path):
    cfg = config()
    with pytest.raises(ValueError, match="requires a store"):
        IngestionService(cfg, tmp_path / "run", RunArtifactWriter(cfg, tmp_path / "run"))


def test_fingerprint_ignores_outputs_but_tracks_models_and_algorithms():
    cfg = config()
    output_changes = replace(cfg, debug=True,
                             preprocessing=replace(cfg.preprocessing, export_features=[]),
                             birefnet=replace(cfg.birefnet, save_probability_npy=True,
                                              save_probability_png=False, save_per_crop_outputs=False))
    assert processing_version(cfg) == processing_version(output_changes)
    changed = replace(cfg, birefnet=replace(cfg.birefnet, threshold=.6))
    assert processing_version(cfg) != processing_version(changed)
    changed = replace(cfg, proposals=replace(cfg.proposals, gdino_revision="a" * 40))
    assert processing_version(cfg) != processing_version(changed)
    baseline = processing_version(cfg)
    with patch("flockform.storage.database.EXTRACTION_ALGORITHM_VERSION", "new-algorithm"):
        assert processing_version(cfg) != baseline


def test_same_location_boundary_samples_tags_reproducibly():
    nearer = [(i, 0, 50., 10. + i / 1000, float(i)) for i in range(48)]
    boundary = [(100 + i, i, 52., 13., 100.) for i in range(4)]
    farther = [(200, 0, 54., 15., 200.)]
    rows = nearer + boundary + farther
    selected = select_location_tags(rows, 50, 17)
    assert selected[:48] == nearer
    assert len(selected) == 50 and len(set(selected)) == 50
    assert all(row in boundary for row in selected[48:])
    assert selected == select_location_tags(rows, 50, 17)
    choices = {tuple(select_location_tags(rows, 50, seed)[48:]) for seed in range(20)}
    assert len(choices) > 1


def test_original_adapter_reads_exact_bytes_and_checks_integrity():
    original = b"original file bytes including EXIF"
    digest = sha256(original).hexdigest()
    reference = AssetReference("postgres", f"originals/{digest[:2]}/{digest}", digest, len(original), "image/jpeg")
    conn = Mock()
    conn.execute.return_value.fetchone.return_value = (memoryview(original),)
    assert PostgresOriginalStorage(conn).get(reference) == original
    with pytest.raises(ValueError, match="checksum/size"):
        verify_original(original + b"corruption", reference)


def test_existing_original_is_not_uploaded_again():
    original = b"unchanged original"
    digest = sha256(original).hexdigest()
    conn = Mock()
    conn.execute.return_value.fetchone.return_value = ("postgres", "key", len(original), "image/jpeg")
    reference = PostgresOriginalStorage(conn).put(original, "image/jpeg")
    assert reference.sha256 == digest
    assert conn.execute.call_count == 1
    assert "INSERT" not in conn.execute.call_args.args[0]


def test_mask_compression_is_lossless_for_binary_and_grayscale():
    import cv2
    for values in ([0, 255], [0, 64, 128, 255]):
        mask = np.tile(np.array(values, dtype=np.uint8), (16, 16))
        encoded = _png(mask)
        decoded = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_GRAYSCALE)
        assert np.array_equal(mask, decoded)
        if len(values) == 2:
            assert encoded[24] == 1  # PNG IHDR bit depth.


def test_replacement_locks_photo_and_replaces_tags_in_one_transaction():
    store = ExtractionStore.__new__(ExtractionStore)
    store.conn = Mock()
    store.conn.transaction.side_effect = nullcontext
    store.ensure_photo = Mock(return_value=42)
    original = b"unchanged original"
    mask = StoredMask(1, [0., 0., 10., 10.], b"clean", b"norm", b"skel", 2., None, None)
    store.save(sha256(original).hexdigest(), "v" * 64, Path("image.jpg"), original, {}, [mask])
    statements = [call.args[0] for call in store.conn.execute.call_args_list]
    assert "FOR UPDATE" in statements[0]
    assert "ON CONFLICT (photo_id) DO UPDATE" in statements[1]
    assert "DELETE FROM graffiti_tags" in statements[2]
    assert "INSERT INTO graffiti_tags" in statements[3]
    store.conn.transaction.assert_called_once()


def test_batch_synthesis_reads_database_for_given_photos(tmp_path):
    cfg = config()
    store = Mock()
    service = SynthesisService(cfg, tmp_path / "run", store)
    with patch("flockform.synthesis.graph_inputs.nearby_graph_inputs", return_value=([{"edges": []}] * 3, [])):
        with patch("flockform.synthesis.weighted_graph.synthesize_weighted_graph", return_value={"outputs": {"final_rendered_average_tag": "final.png"}}) as synth:
            service.run_for_photos([1, 2, 3])
    store.masks_for_photos.assert_called_once_with([1, 2, 3], cfg.average_tag_weighted_graph.sample_count, cfg.average_tag_weighted_graph.selection_seed)
    assert synth.call_args.kwargs["debug"] is False
    assert not service.run_root.exists()
