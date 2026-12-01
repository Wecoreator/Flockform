"""Minimal ingestion, immutable provenance, and storage boundary contracts."""

from contextlib import nullcontext
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import json

import numpy as np
from PIL import Image
import pytest

from flockform.artifacts import RunArtifactWriter
from flockform.asset_storage import AssetReference, PostgresOriginalStorage, verify_original
from flockform.config import load_pipeline_config
from flockform.database import ExtractionStore, StoredMask, _png, processing_version, select_location_tags
from flockform.pipeline import GraffitiPipelineV2
from flockform.storage_schema import SCHEMA_SQL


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
    writer.restore_cached(root, "image", b"not decoded", {}, [])
    writer.write_error(root, "failure")
    assert not writer.run_root.exists()


def test_minimal_cache_hit_does_not_restore_or_initialize_models(tmp_path):
    cfg = config()
    image = tmp_path / "image.jpg"
    Image.fromarray(np.zeros((10, 10, 3), np.uint8)).save(image)
    with patch.dict("os.environ", {"DATABASE_URL": "postgresql://localhost/test"}):
        with patch("flockform.database.ExtractionStore") as store_class:
            store = store_class.return_value
            store.load.return_value = ({"tag_count": 0, "tags": []}, [])
            store.has_extraction.return_value = True
            store.photo_id.return_value = 42
            writer = RunArtifactWriter(cfg, tmp_path / "run")
            pipeline = GraffitiPipelineV2(cfg, writer.run_root, writer)
            with patch.object(writer, "restore_cached") as restore:
                assert pipeline.process_image(image) is None
            restore.assert_not_called()
            store.ensure_photo.assert_not_called()
            store.load.assert_not_called()
            store.record_source.assert_called_once_with(42, image)
    assert pipeline.preprocessing_stage is None
    assert pipeline.photo_ids == [42]
    assert not writer.run_root.exists()


def test_inference_failure_records_error_without_local_files(tmp_path):
    image = tmp_path / "image.jpg"
    Image.fromarray(np.zeros((10, 10, 3), np.uint8)).save(image)
    with patch.dict("os.environ", {"DATABASE_URL": "postgresql://localhost/test"}):
        with patch("flockform.database.ExtractionStore") as store_class:
            store = store_class.return_value
            store.load.return_value = None
            store.has_extraction.return_value = False
            writer = RunArtifactWriter(config(), tmp_path / "run")
            pipeline = GraffitiPipelineV2(writer.cfg, writer.run_root, writer)
            with patch.object(pipeline, "_initialize_stages", side_effect=RuntimeError("inference failed")):
                with pytest.raises(RuntimeError, match="inference failed"):
                    pipeline.process_image(image)
            store.ensure_photo.assert_called_once()
            store.record_error.assert_called_once()
            store.save.assert_not_called()
    assert not writer.run_root.exists()


def test_minimal_fresh_ingestion_keeps_training_metadata_without_outputs(tmp_path):
    import cv2
    from flockform.normalization import NormalizationStage
    from flockform.skeleton import SkeletonizationStage

    image = tmp_path / "image.png"
    rgb = np.full((64, 64, 3), 128, np.uint8)
    Image.fromarray(rgb).save(image)
    source_mask = np.zeros((64, 64), np.uint8)
    cv2.line(source_mask, (5, 10), (55, 50), 255, thickness=3)
    crop = SimpleNamespace(index=0, box_xyxy=[0., 0., 64., 64.], crop_rgb=rgb,
                           mask_u8=source_mask, prob_map=source_mask.astype(np.float32) / 255.)
    with patch.dict("os.environ", {"DATABASE_URL": "postgresql://localhost/test"}):
        with patch("flockform.database.ExtractionStore") as store_class:
            store = store_class.return_value
            store.has_extraction.return_value = False
            store.photo_id.return_value = 42
            writer = RunArtifactWriter(config(), tmp_path / "run")
            pipeline = GraffitiPipelineV2(writer.cfg, writer.run_root, writer)
            pipeline.preprocessing_stage = Mock()
            pipeline.preprocessing_stage.run.return_value = SimpleNamespace(image_rgb=rgb, applied_steps=[], features={})
            pipeline.proposal_stage = Mock()
            pipeline.proposal_stage.run.return_value = SimpleNamespace(backend="test", boxes_xyxy=np.array([crop.box_xyxy]),
                                                                       scores=np.array([.9]), labels=["graffiti"])
            pipeline.segmentation_stage = Mock()
            pipeline.segmentation_stage.run.return_value = SimpleNamespace(crops=[crop])
            pipeline.cleanup_stage = Mock()
            pipeline.cleanup_stage.run_mask.return_value = (source_mask, {"changed": False})
            pipeline.normalization_stage = NormalizationStage(writer.cfg.normalization)
            pipeline.skeleton_stage = SkeletonizationStage()
            with patch("flockform.ingestion.evaluate_tag_mask_quality", return_value={"rejected": False}):
                assert pipeline.process_image(image) is None
            summary = store.save.call_args.args[4]
            masks = store.save.call_args.args[5]
            assert summary["geometry"]["original_size"] == [64, 64]
            assert summary["geometry"]["box_coordinate_space"] == "preprocessed_pixels"
            assert "normalization" in summary["tags"][0] and "cleanup" in summary["tags"][0]
            assert len(masks) == 1
            json.dumps(summary)
            json.dumps(store.save.call_args.kwargs["config"])
    assert not writer.run_root.exists()


def test_minimal_mode_requires_persistent_storage(tmp_path):
    cfg = config()
    with patch.dict("os.environ", {"DATABASE_URL": ""}):
        with pytest.raises(ValueError, match="DATABASE_URL"):
            GraffitiPipelineV2(cfg, tmp_path / "run", RunArtifactWriter(cfg, tmp_path / "run"))


def test_fingerprint_ignores_outputs_but_tracks_models_and_algorithms():
    cfg = config()
    output_changes = replace(cfg, debug=True, save_config_snapshot=True,
                             preprocessing=replace(cfg.preprocessing, export_features=[]),
                             birefnet=replace(cfg.birefnet, save_probability_npy=True,
                                              save_probability_png=False, save_per_crop_outputs=False))
    assert processing_version(cfg) == processing_version(output_changes)
    changed = replace(cfg, birefnet=replace(cfg.birefnet, threshold=.6))
    assert processing_version(cfg) != processing_version(changed)
    changed = replace(cfg, proposals=replace(cfg.proposals, gdino_revision="a" * 40))
    assert processing_version(cfg) != processing_version(changed)
    baseline = processing_version(cfg)
    with patch("flockform.database.EXTRACTION_ALGORITHM_VERSION", "new-algorithm"):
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


def test_batch_synthesis_reads_database_without_local_mask_scan(tmp_path):
    cfg = config()
    writer = RunArtifactWriter(cfg, tmp_path / "run")
    with patch.dict("os.environ", {"DATABASE_URL": "postgresql://localhost/test"}):
        with patch("flockform.database.ExtractionStore"):
            pipeline = GraffitiPipelineV2(cfg, writer.run_root, writer)
    pipeline.photo_ids = [1, 2, 3]
    with patch("flockform.weighted_graph_inputs.local_graph_inputs") as local:
        with patch("flockform.weighted_graph_inputs.nearby_graph_inputs", return_value=([{"edges": []}] * 3, [])):
            with patch("flockform.average_tag_weighted_graph.synthesize_weighted_graph", return_value={"outputs": {"final_rendered_average_tag": "final.png"}}) as synth:
                pipeline._run_average_tag_weighted_graph()
    local.assert_not_called()
    pipeline.store.masks_for_photos.assert_called_once_with([1, 2, 3], cfg.average_tag_weighted_graph.sample_count, cfg.average_tag_weighted_graph.selection_seed)
    assert synth.call_args.kwargs["debug"] is False
    assert not writer.run_root.exists()
