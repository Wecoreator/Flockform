from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")

from flockform.config import BiRefNetStageConfig, default_clip_gate_config, load_pipeline_config
from flockform.ingestion.stages.clip_gate import GateConfig, decide_summary
from flockform.ingestion.stages.segmentation import BiRefNetCropStage
from flockform.storage.database import extraction_config, processing_version


def drain(steps):
    while True:
        try:
            next(steps)
        except StopIteration as done:
            return done.value


def stage(gate):
    obj = BiRefNetCropStage.__new__(BiRefNetCropStage)
    obj.cfg = replace(BiRefNetStageConfig(), crop_padding_frac=0)
    obj.pre_segmentation_gate = gate
    obj.segmenter = SimpleNamespace(threshold=lambda prob, threshold: (prob >= threshold).astype(np.uint8)*255)
    obj.calls = []
    def segment(rgb, crop_index):
        obj.calls.append((crop_index, rgb.shape))
        return np.ones(rgb.shape[:2], np.float32), np.full(rgb.shape[:2], 255, np.uint8), {}
        yield  # makes this a generator like the real per-crop steps
    obj._segment_single_crop_steps = segment
    obj.run = lambda *args, **kwargs: drain(obj.run_steps(*args, **kwargs))
    return obj


def proposals():
    return SimpleNamespace(boxes_xyxy=np.array([[0, 0, 5, 5], [5, 5, 10, 10]], np.float32), scores=[.8, .9])


def test_gate_skips_forwards_preserves_native_crop_ids_and_saves_rejected_crops():
    seen = []
    def evaluate(crops):
        assert [c.shape for c in crops] == [(10, 10, 3)]*2
        return [{'keep': False, 'reason': 'hard_negative'}, {'keep': True, 'reason': 'passed'}]
    obj = stage(SimpleNamespace(evaluate=evaluate))
    result = obj.run(np.zeros((10, 10, 3), np.uint8), proposals(),
        crop_source_rgb=np.zeros((20, 20, 3), np.uint8),
        crop_callback=lambda index, rgb, metadata: seen.append((index, metadata)))
    assert obj.calls == [(1, (10, 10, 3))]
    assert [index for index, _ in seen] == [0, 1]
    assert result.crops[0].index == 1
    assert result.crops[0].source_box_xyxy == [10, 10, 20, 20]
    assert not result.merged_mask_u8[:5, :5].any()
    assert result.merged_mask_u8[5:, 5:].all()
    assert result.debug['clip_gate']['rejected'] == 1
    assert result.debug['clip_gate']['decisions'][0]['index'] == 0


def test_all_rejected_means_zero_birefnet_crop_calls():
    obj = stage(SimpleNamespace(evaluate=lambda crops: [{'keep': False} for _ in crops]))
    result = obj.run(np.zeros((10, 10, 3), np.uint8), proposals())
    assert obj.calls == [] and result.crops == []
    assert not result.merged_mask_u8.any()


def test_disabled_gate_preserves_all_crops_without_evaluation():
    obj = stage(None)
    result = obj.run(np.zeros((10, 10, 3), np.uint8), proposals())
    assert [i for i, _ in obj.calls] == [0, 1]
    assert not result.debug['clip_gate']['enabled']


def test_empty_proposals_do_not_call_segmenter():
    obj = stage(SimpleNamespace(evaluate=lambda crops: []))
    result = obj.run(np.zeros((10, 10, 3), np.uint8), SimpleNamespace(boxes_xyxy=[]))
    assert not obj.calls and not result.crops


def test_gate_failure_or_incomplete_decisions_does_not_silently_bypass():
    obj = stage(SimpleNamespace(evaluate=lambda crops: []))
    with pytest.raises(RuntimeError, match='incomplete'):
        obj.run(np.zeros((10, 10, 3), np.uint8), proposals())
    assert not obj.calls


def test_default_config_matches_tested_recipe_and_disable_changes_version(tmp_path):
    cfg, _ = load_pipeline_config(Path(__file__).resolve().parents[1]/'flockform/config.yaml', environment_overrides=False)
    assert cfg.clip_gate.enabled and cfg.clip_gate.allow_blank_wall_margin_override
    assert tuple(cfg.clip_gate.additional_negative_texts) == ('a photo of a street or bicycle track',)
    assert cfg.clip_gate == replace(default_clip_gate_config(), hard_negative_texts=cfg.clip_gate.hard_negative_texts)
    assert cfg.clip_gate.minimum_similarity == .20 and cfg.clip_gate.minimum_margin == .02
    disabled = replace(cfg, clip_gate=replace(cfg.clip_gate, enabled=False))
    assert processing_version(cfg) != processing_version(disabled)
    changed = replace(cfg, clip_gate=replace(cfg.clip_gate, minimum_margin=.03))
    assert processing_version(cfg) != processing_version(changed)
    assert 'a photo of a street or bicycle track' in extraction_config(cfg)['stages']['clip_gate']['negative_texts']
    path = tmp_path/'config.yaml'
    path.write_text('clip_gate:\n  enabled: false\n')
    off, _ = load_pipeline_config(path, environment_overrides=False)
    assert not off.clip_gate.enabled


def test_blank_wall_exception_does_not_override_positive_floor_or_other_negatives():
    config = GateConfig(enabled=True, allow_blank_wall_margin_override=True)
    assert decide_summary(.25, .30, 'a photo of a blank wall without graffiti', config)['keep']
    assert not decide_summary(.19, .30, 'a photo of a blank wall without graffiti', config)['keep']
    assert not decide_summary(.25, .30, 'a photo of a traffic sign', config)['keep']


@pytest.mark.parametrize('enabled', [True, False])
def test_ingestion_wiring_reuses_detector_clip_and_disable_needs_no_gate(monkeypatch, tmp_path, enabled):
    from flockform.ingestion import service as ingestion
    cfg, _ = load_pipeline_config(Path(__file__).resolve().parents[1]/'flockform/config.yaml', environment_overrides=False)
    cfg = replace(cfg, clip_gate=replace(cfg.clip_gate, enabled=enabled))
    shared_clip = object()
    monkeypatch.setattr(ingestion, 'PreprocessingStage', lambda cfg: object())
    monkeypatch.setattr(ingestion, 'BoundingBoxStage', lambda cfg: SimpleNamespace(_impl=SimpleNamespace(clip_filter=shared_clip)))
    monkeypatch.setattr(ingestion, 'BiRefNetCropStage', lambda cfg: SimpleNamespace(pre_segmentation_gate=None))
    monkeypatch.setattr(ingestion, 'PostprocessingCleanupStage', lambda cfg: object())
    monkeypatch.setattr(ingestion, 'NormalizationStage', lambda cfg: object())
    monkeypatch.setattr(ingestion, 'SkeletonizationStage', lambda: object())
    obj = ingestion.IngestionService.__new__(ingestion.IngestionService)
    obj.cfg = cfg
    obj.preprocessing_stage = None
    obj.show_progress = False
    obj._initialize_stages()
    gate = obj.segmentation_stage.pre_segmentation_gate
    if enabled:
        assert gate.clip is shared_clip
        assert gate.config is cfg.clip_gate
    else:
        assert gate is None
