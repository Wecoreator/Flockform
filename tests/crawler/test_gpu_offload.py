"""CPU work stays off the GPU owner's stages; results do not depend on the stage split."""
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from test_native_resolution import picture, setup_fake_stages, stage  # noqa: E402
from transformers import BatchFeature  # noqa: E402

from flockform import config_path  # noqa: E402
from flockform.config import POSITIVE_TEXTS, GateConfig  # noqa: E402
from flockform.crawler.worker.stages import GPU_STAGES  # noqa: E402
from flockform.ingestion import IngestionService, ReferencePipeline  # noqa: E402
from flockform.ingestion.stages import clip_gate  # noqa: E402
from flockform.ingestion.stages.bounding_boxes import BoundingBoxStage  # noqa: E402
from flockform.ingestion.stages.clip_filter import ClipFilter  # noqa: E402
from flockform.ingestion.stages.clip_gate import AdditionalClipGate  # noqa: E402
from flockform.ingestion.stages.proposals import (  # noqa: E402
    GDinoCurrentProposalBackend,
    GroundingDinoPreprocessor,
)

CLIP_POSITIVE = ["graffiti"]


def staged(steps, current, stages):
    """Drive ``steps``; ``current[0]`` names the stage whose step is executing."""
    stage_name = None
    while True:
        current[0] = stage_name
        try:
            stage_name = next(steps)
        except StopIteration as done:
            current[0] = None
            return done.value
        stages.append(stage_name)


class GDinoProcessor:
    """Processor stand-in: text and image parts are independent, like the real one."""

    def __init__(self, log, current):
        self.log, self.current = log, current

    def __call__(self, images=None, text=None, return_tensors=None):
        out = {}
        if text is not None:
            self.log.append(("gdino_tokenize", self.current[0]))
            out["input_ids"] = torch.tensor([[101, 7, 8, 102]])
        if images is not None:
            self.log.append(("gdino_image", self.current[0]))
            out["pixel_values"] = torch.from_numpy(np.asarray(images, np.float32)).permute(2, 0, 1)[None]
        return BatchFeature(out)

    def post_process_grounded_object_detection(self, outputs, target_sizes=None, threshold=None,
                                               text_threshold=None):
        self.log.append(("gdino_post", self.current[0]))
        return [{"boxes": torch.tensor([[10.0, 5.0, 30.0, 15.0]]), "scores": torch.tensor([0.9]),
                 "labels": ["graffiti"]}]


class GDinoModel(torch.nn.Module):
    def __init__(self, log, current):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.log, self.current = log, current

    def forward(self, input_ids, pixel_values):
        self.log.append(("gdino_forward", self.current[0]))
        return {"logits": pixel_values.mean()[None]}


class ClipProcessor:
    def __init__(self, log, current):
        self.log, self.current = log, current

    def __call__(self, images=None, text=None, return_tensors=None, padding=None, **kwargs):
        if text is not None:
            positive = set(CLIP_POSITIVE) | set(POSITIVE_TEXTS)
            return BatchFeature({"input_ids": torch.tensor([[float(t in positive)] for t in text])})
        self.log.append(("clip_preprocess", self.current[0]))
        return BatchFeature({"pixel_values": torch.ones(len(images), 2)})


class ClipModel:
    def __init__(self, log, current):
        self.log, self.current = log, current
        self.logit_scale = torch.tensor(4.6)
        self.config = SimpleNamespace(vision_config=SimpleNamespace(image_size=224))

    def get_text_features(self, input_ids):
        return torch.cat([input_ids, 1 - input_ids], dim=1)

    def get_image_features(self, pixel_values):
        self.log.append(("clip_forward", self.current[0]))
        return torch.cat([pixel_values[:, :1], 0 * pixel_values[:, 1:]], dim=1)


def fake_clip(log, current):
    clip = ClipFilter.__new__(ClipFilter)
    clip.pos_texts, clip.neg_texts = list(CLIP_POSITIVE), ["wall"]
    clip.pos_prob_threshold, clip.margin_over_neg = 0.35, 0.05
    clip.crop_pad_frac, clip.batch_size, clip.device = 0.08, 8, "cpu"
    clip.processor, clip.model, clip._text_features = ClipProcessor(log, current), ClipModel(log, current), None
    return clip


def fake_detector(log, current, clip):
    backend = GDinoCurrentProposalBackend.__new__(GDinoCurrentProposalBackend)
    backend.cfg = SimpleNamespace(text_prompt="graffiti.", box_threshold=0.2, text_threshold=0.2,
                                  early_reject_use_geometry=False)
    backend.processor, backend.model = GDinoProcessor(log, current), GDinoModel(log, current)
    backend._preprocess = GroundingDinoPreprocessor(backend.processor, backend.cfg.text_prompt)
    backend.clip_filter = clip

    def boxid(boxes_xyxy, scores, labels, clip_pos_prob, H, W):
        log.append(("boxid", current[0]))
        return SimpleNamespace(boxes_xyxy=boxes_xyxy, scores=scores, labels=labels)

    backend.boxid = SimpleNamespace(run=boxid)
    detector = BoundingBoxStage.__new__(BoundingBoxStage)
    detector._impl = backend
    return detector


def offload_pipeline(monkeypatch, log, current):
    setup_fake_stages(monkeypatch)
    initialize = IngestionService._initialize_stages

    def init(self):
        initialize(self)
        clip = fake_clip(log, current)
        self.proposal_stage = fake_detector(log, current, clip)
        segmentation = stage()

        def segment(rgb, crop_index):
            yield "segment"
            log.append(("birefnet_forward", current[0]))
            yield "evaluate"
            return np.zeros(rgb.shape[:2], np.float32), np.zeros(rgb.shape[:2], np.uint8), {}

        segmentation._segment_single_crop_steps = segment
        segmentation.pre_segmentation_gate = AdditionalClipGate(clip, GateConfig(enabled=True))
        self.segmentation_stage = segmentation

    monkeypatch.setattr(IngestionService, "_initialize_stages", init)
    pad = clip_gate.ImageOps.pad

    def logged_pad(*args, **kwargs):
        log.append(("gate_letterbox", current[0]))
        return pad(*args, **kwargs)

    monkeypatch.setattr(clip_gate.ImageOps, "pad", logged_pad)
    return ReferencePipeline(config_path().read_text(), "cpu", high_resolution_loader=lambda image_id: picture((200, 100)))


def test_moved_cpu_work_never_runs_on_a_gpu_stage(monkeypatch):
    log, current, stages = [], [None], []
    pipeline = offload_pipeline(monkeypatch, log, current)
    try:
        result = staged(pipeline.process_steps(picture((80, 40)), "123"), current, stages)
    finally:
        pipeline.close()
    where = {}
    for event, stage_name in log:
        where.setdefault(event, set()).add(stage_name)
    # CPU preprocessing, all off the GPU owner:
    assert where["gdino_image"] == where["gdino_tokenize"] == {"prepare"}
    assert where["clip_preprocess"] == {"clip_crops", "crops"}  # CLIP filter, then CLIP gate
    assert where["gate_letterbox"] == {"crops"}
    # Model forwards stay on the GPU stages:
    assert where["gdino_forward"] == where["gdino_post"] == {"detect"}
    assert where["clip_forward"] == {"detect", "segment"}  # CLIP filter, then CLIP gate
    assert where["boxid"] == {"detect"} and where["birefnet_forward"] == {"segment"}
    assert {"clip_crops", "crops"}.isdisjoint(GPU_STAGES)
    assert result["crops"] and result["source_resolution"] == "original"
    # The gate's CLIP forward and the first BiRefNet forward share one GPU step.
    assert stages[stages.index("crops") + 1:stages.index("crops") + 3] == ["segment", "evaluate"]


def test_prompt_tokenised_once_and_staged_detection_matches_blocking(monkeypatch):
    log, current = [], [None]
    detector = fake_detector(log, current, fake_clip(log, current))
    image = np.random.default_rng(0).integers(0, 255, (20, 40, 3), dtype=np.uint8)
    blocking = [detector.run(image) for _ in range(3)]
    stepped = staged(detector.run_steps(detector.prepare(image)), current, [])
    # First call verifies the cache against one combined call; then no tokenizer use.
    assert sum(event == "gdino_tokenize" for event, _ in log) == 2
    for result in blocking[1:] + [stepped]:
        assert np.array_equal(result.boxes_xyxy, blocking[0].boxes_xyxy)
        assert np.array_equal(result.scores, blocking[0].scores) and result.labels == blocking[0].labels
    first = detector._impl._preprocess(image)
    assert first.inputs["input_ids"] is not detector._impl._preprocess(image).inputs["input_ids"]


def test_prompt_cache_falls_back_to_combined_calls_when_split_differs():
    calls = []

    def processor(images=None, text=None, return_tensors=None):
        calls.append((images is not None, text is not None))
        both = images is not None and text is not None
        out = {}
        if text is not None:
            out["input_ids"] = torch.tensor([[1, 2 if both else 3]])
        if images is not None:
            out["pixel_values"] = torch.zeros(1, 3, 2, 2)
        return out

    preprocess = GroundingDinoPreprocessor(processor, "graffiti.")
    image = np.zeros((2, 2, 3), np.uint8)
    for _ in range(3):
        assert preprocess(image).inputs["input_ids"].tolist() == [[1, 2]]
    assert calls[3:] == [(True, True), (True, True)]


def test_setup_is_skipped_once_stages_are_initialised(monkeypatch):
    setup_fake_stages(monkeypatch)
    initialize = IngestionService._initialize_stages
    loads = []
    monkeypatch.setattr(IngestionService, "_initialize_stages",
                        lambda self: (self.preprocessing_stage is None and loads.append(1), initialize(self)))
    pipeline = ReferencePipeline(config_path().read_text(), "cpu")
    try:
        first, second, forked = [], [], []
        staged(pipeline.process_steps(picture((80, 40)), "1"), [None], first)
        staged(pipeline.process_steps(picture((60, 40)), "2"), [None], second)
        child = pipeline.fork()
        try:
            staged(child.process_steps(picture((40, 40)), "3"), [None], forked)
        finally:
            child.close()
    finally:
        pipeline.close()
    assert "setup" in first
    assert "setup" not in second and "setup" not in forked
    assert loads == [1]
    assert second[second.index("prepare"):] == first[first.index("prepare"):]
