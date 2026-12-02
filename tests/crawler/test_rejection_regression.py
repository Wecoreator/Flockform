import base64
import json
import zlib
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from pipeline_helpers import process

from flockform import config_path
from flockform.config import load_pipeline_config
from flockform.ingestion import IngestionService
from flockform.ingestion.stages.mask_filter import evaluate_tag_mask_quality

DATA = json.loads((Path(__file__).parent / "fixtures" / "rejection_masks.json").read_text())


def decode(case):
    count = int(np.prod(case["shape"]))
    packed = np.frombuffer(zlib.decompress(base64.b64decode(case["bits_zlib_base64"])), np.uint8)
    return np.unpackbits(packed)[:count].reshape(case["shape"]).astype(np.uint8) * 255


@pytest.mark.parametrize("case", DATA["cases"], ids=lambda c: f"{c['sample']}-crop-{c['crop']}")
def test_frozen_nine_crop_quality_regression(case):
    result = evaluate_tag_mask_quality(decode(case), reject_solid_objects=True)
    assert (not result["rejected"]) == case["keep"], result


def service():
    cfg, _ = load_pipeline_config(config_path(), environment_overrides=False)
    obj = IngestionService.__new__(IngestionService)
    obj.cfg = cfg
    return obj


def prepared(index, box, mask):
    return {
        "crop": SimpleNamespace(index=index, box_xyxy=box),
        "source_mask_u8": mask,
        "source_area_px": int((mask > 0).sum()),
    }


def test_actual_wall_pair_deduplicates_even_without_quality_filter():
    pair = DATA["duplicate_pair"]
    rows = [prepared(c["index"], c["box_xyxy"], decode(c)) for c in pair["crops"]]
    kept = service()._dedup_segmentation_crops(rows, tuple(pair["image_shape"]))
    assert len(kept) == pair["expected_kept"] == 1
    dropped = [r for r in rows if "dedup_rejection" in r]
    assert len(dropped) == 1
    evidence = dropped[0]["dedup_rejection"]
    assert 0.5 < evidence["iou"] < 0.9  # Previous 0.90-only rule missed this pair.
    assert evidence["overlap_smaller"] >= 0.8
    assert evidence["box_containment"] >= 0.95


def test_nested_boxes_with_disjoint_ink_are_not_merged():
    a = np.zeros((40, 40), np.uint8)
    a[5:15, 5:15] = 255
    b = np.zeros((50, 50), np.uint8)
    b[35:45, 35:45] = 255
    rows = [prepared(0, [5, 5, 45, 45], a), prepared(1, [0, 0, 50, 50], b)]
    assert len(service()._dedup_segmentation_crops(rows, (60, 60))) == 2


def test_tiny_contained_tag_is_not_dropped_by_new_comparable_extent_rule():
    # Existing new-area suppression is disabled here to isolate containment logic.
    obj = service()
    obj.cfg = replace(obj.cfg, birefnet=replace(obj.cfg.birefnet, post_dedup_min_new_area_fraction=0))
    big = np.ones((100, 100), np.uint8) * 255
    small = np.ones((10, 10), np.uint8) * 255
    rows = [prepared(0, [0, 0, 100, 100], big), prepared(1, [10, 10, 20, 20], small)]
    assert len(obj._dedup_segmentation_crops(rows, (100, 100))) == 2


def test_no_largest_mask_rescue_when_all_candidates_invalid():
    row = prepared(0, [0, 0, 0, 0], np.ones((10, 10), np.uint8) * 255)
    assert service()._dedup_segmentation_crops([row], (100, 100)) == []


def test_thin_lettering_and_hollow_counterspace_survive():
    text = np.zeros((256, 512), np.uint8)
    cv2.putText(text, "TAG HI", (15, 170), cv2.FONT_HERSHEY_SIMPLEX, 2.8, 255, 5)
    ring = np.zeros((200, 200), np.uint8)
    cv2.circle(ring, (100, 100), 60, 255, 6)
    for mask in (text, ring):
        assert not evaluate_tag_mask_quality(mask, reject_solid_objects=True)["rejected"]


def test_wall_with_pinholes_and_disconnected_solid_bars_are_rejected():
    wall = np.zeros((256, 512), np.uint8)
    cv2.fillPoly(wall, [np.array([[10, 80], [490, 40], [480, 190], [20, 170]])], 255)
    cv2.circle(wall, (100, 110), 2, 0, -1)
    cv2.circle(wall, (300, 120), 2, 0, -1)
    bars = np.zeros((256, 512), np.uint8)
    for x in (20, 150, 300, 450):
        cv2.rectangle(bars, (x, 30), (x + 9, 200), 255, -1)
    for mask in (wall, bars):
        result = evaluate_tag_mask_quality(mask, reject_solid_objects=True)
        assert "solid_object_dominated_mask" in result["reasons"]


def test_legacy_candidate_gate_is_unchanged_until_final_rejection():
    case = next(c for c in DATA["cases"] if c["sample"] == "232072662582477" and c["crop"] == 0)
    mask = decode(case)
    assert not evaluate_tag_mask_quality(mask)["rejected"]
    assert evaluate_tag_mask_quality(mask, reject_solid_objects=True)["rejected"]


@pytest.mark.parametrize("sample", sorted({c["sample"] for c in DATA["cases"]}))
def test_actual_ingestion_final_gate_wiring_keeps_only_expected_masks(monkeypatch, sample):
    from io import BytesIO

    from PIL import Image

    from flockform.ingestion import ReferencePipeline
    from flockform.ingestion.records import CropSegmentationResult, ProposalResult, SegmentationResult
    from flockform.masks.skeleton import SkeletonizationStage

    cases = [c for c in DATA["cases"] if c["sample"] == sample]

    def initialize(self):
        self.preprocessing_stage = SimpleNamespace(
            run=lambda rgb, **kw: SimpleNamespace(image_rgb=rgb, applied_steps=[], features={})
        )
        self.proposal_stage = SimpleNamespace(
            run=lambda rgb: ProposalResult(
                "fixture", np.tile([0, 0, 512, 512], (len(cases), 1)), np.ones(len(cases)), ["graffiti"] * len(cases)
            )
        )
        crops = [
            CropSegmentationResult(
                c["crop"],
                [0, 0, 512, 512],
                np.full((512, 512, 3), 180, np.uint8),
                decode(c).astype(np.float32) / 255,
                decode(c),
                [0, 0, 512, 512],
            )
            for c in cases
        ]

        def run_steps(*a, **kw):
            return SegmentationResult(np.zeros((512, 512), np.float32), np.zeros((512, 512), np.uint8), crops)
            yield

        self.segmentation_stage = SimpleNamespace(run_steps=run_steps)
        self.cleanup_stage = SimpleNamespace(run_mask=lambda m: (m, {}))
        self.normalization_stage = SimpleNamespace(run=lambda m: SimpleNamespace(normalized_mask_u8=m, debug={}))
        self.skeleton_stage = SkeletonizationStage()

    monkeypatch.setattr(IngestionService, "_initialize_stages", initialize)
    stream = BytesIO()
    Image.new("RGB", (512, 512), "grey").save(stream, format="JPEG")
    pipeline = ReferencePipeline(config_path().read_text(), "cpu")
    try:
        result = process(pipeline, stream.getvalue(), sample)
        assert [m.index for m in result["masks"]] == [c["crop"] for c in cases if c["keep"]]
        rejected = {t["index"] for t in result["summary"]["tags"] if t.get("rejected")}
        assert rejected == {c["crop"] for c in cases if not c["keep"]}
    finally:
        pipeline.close()
