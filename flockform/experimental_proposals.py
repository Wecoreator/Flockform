from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import inspect
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from transformers import AutoProcessor, GroundingDinoForObjectDetection

from .boxid import BoxID, early_reject_by_geometry
from .clip_filter import ClipFilter
from .experimental_types import ProposalResult


def load_groundingdino_cpu(model_id: str, use_fast: bool, revision: str | None = None, device: str = "cpu"):
    processor = AutoProcessor.from_pretrained(model_id, use_fast=use_fast, revision=revision)
    model = GroundingDinoForObjectDetection.from_pretrained(model_id, revision=revision)
    model.to(device).eval()
    return processor, model


def _post_process_gdino(
    processor,
    outputs,
    target_sizes: torch.Tensor,
    box_threshold: float,
    text_threshold: float,
):
    if hasattr(processor, "post_process_grounded_object_detection"):
        fn = processor.post_process_grounded_object_detection
        params = inspect.signature(fn).parameters

        kwargs = {}
        args = [outputs]

        if "target_sizes" in params:
            kwargs["target_sizes"] = target_sizes
        else:
            args.append(target_sizes)

        if "box_threshold" in params:
            kwargs["box_threshold"] = box_threshold
        elif "threshold" in params:
            kwargs["threshold"] = box_threshold

        if "text_threshold" in params:
            kwargs["text_threshold"] = text_threshold
        elif "text_thresh" in params:
            kwargs["text_thresh"] = text_threshold

        return fn(*args, **kwargs)

    if hasattr(processor, "post_process_grounding_dino"):
        fn = processor.post_process_grounding_dino
        params = inspect.signature(fn).parameters

        kwargs = {}
        args = [outputs]

        if "target_sizes" in params:
            kwargs["target_sizes"] = target_sizes
        else:
            args.append(target_sizes)

        if "box_threshold" in params:
            kwargs["box_threshold"] = box_threshold
        if "text_threshold" in params:
            kwargs["text_threshold"] = text_threshold

        return fn(*args, **kwargs)

    raise AttributeError("No supported GroundingDINO post-process method found on processor.")


def _normalize_labels(raw_labels, n: int) -> List[str]:
    if raw_labels is None:
        return [""] * n
    if isinstance(raw_labels, list):
        out: List[str] = []
        for x in raw_labels:
            if isinstance(x, str):
                out.append(x.strip())
            elif isinstance(x, (list, tuple)) and len(x) and isinstance(x[0], str):
                out.append(" ".join([t.strip() for t in x]))
            else:
                out.append(str(x))
        if len(out) < n:
            out += [""] * (n - len(out))
        return out[:n]
    return [str(raw_labels)] * n


@torch.inference_mode()
def groundingdino_detections(
    processor,
    model,
    image_rgb_uint8: np.ndarray,
    text: str,
    box_threshold: float,
    text_threshold: float,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    pil = Image.fromarray(image_rgb_uint8)
    inputs = processor(images=pil, text=[text], return_tensors="pt")
    device = next(model.parameters()).device
    outputs = model(**{k: v.to(device) for k, v in inputs.items()})

    target_sizes = torch.tensor([pil.size[::-1]])
    results = _post_process_gdino(processor, outputs, target_sizes, box_threshold, text_threshold)[0]

    if "boxes" not in results or results["boxes"] is None or results["boxes"].numel() == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32), []

    boxes = results["boxes"].cpu().numpy().astype(np.float32)
    if "scores" in results and results["scores"] is not None:
        scores = results["scores"].detach().cpu().numpy().astype(np.float32)
    else:
        scores = np.zeros((boxes.shape[0],), dtype=np.float32)
    labels = _normalize_labels(results.get("labels", None), n=boxes.shape[0])

    h, w = image_rgb_uint8.shape[:2]
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w - 1)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h - 1)
    return boxes, scores, labels


@dataclass(frozen=True)
class GDinoCurrentConfig:
    text_prompt: str
    box_threshold: float
    text_threshold: float
    gdino_model_id: str
    gdino_use_fast: bool

    early_reject_use_geometry: bool
    early_reject_max_aspect_ratio: float
    early_reject_min_area_px: int

    use_clip_filter: bool
    clip_model_id: str
    clip_pos_texts: List[str]
    clip_neg_texts: List[str]
    clip_pos_prob_threshold: float
    clip_margin_over_neg: float
    clip_crop_pad_frac: float
    clip_batch_size: int

    nms_iou_threshold: float
    drop_edge_cutoff: bool
    edge_margin_frac: float
    edge_drop_max_area_frac: float
    edge_drop_min_side_frac: float
    use_containment_suppress: bool
    contain_thr: float
    area_ratio_thr: float
    score_margin: float
    clip_delta_thr: float
    keep_topk: int
    min_score_for_selection: float
    huge_area_frac: float
    area_penalty_alpha: float
    huge_fallback_max_fragment_area_frac: float
    gdino_revision: str | None = None
    clip_revision: str | None = None
    device: str = "cpu"


class GDinoCurrentProposalBackend:
    """
    Reuses the project's current GDINO proposal flow:
      GDINO -> geometry reject -> optional CLIP -> BoxID selection.
    """

    def __init__(self, cfg: GDinoCurrentConfig) -> None:
        self.cfg = cfg
        self.processor, self.model = load_groundingdino_cpu(cfg.gdino_model_id, cfg.gdino_use_fast, cfg.gdino_revision, cfg.device)

        self.clip_filter: Optional[ClipFilter] = None
        if cfg.use_clip_filter:
            self.clip_filter = ClipFilter(
                model_id=cfg.clip_model_id,
                revision=cfg.clip_revision,
                pos_texts=cfg.clip_pos_texts,
                neg_texts=cfg.clip_neg_texts,
                pos_prob_threshold=cfg.clip_pos_prob_threshold,
                margin_over_neg=cfg.clip_margin_over_neg,
                crop_pad_frac=cfg.clip_crop_pad_frac,
                batch_size=cfg.clip_batch_size,
                device=cfg.device,
            )

        self.boxid = BoxID(
            nms_iou_threshold=cfg.nms_iou_threshold,
            drop_edge_cutoff=cfg.drop_edge_cutoff,
            edge_margin_frac=cfg.edge_margin_frac,
            edge_drop_max_area_frac=cfg.edge_drop_max_area_frac,
            edge_drop_min_side_frac=cfg.edge_drop_min_side_frac,
            use_containment_suppress=cfg.use_containment_suppress,
            contain_thr=cfg.contain_thr,
            area_ratio_thr=cfg.area_ratio_thr,
            score_margin=cfg.score_margin,
            clip_delta_thr=cfg.clip_delta_thr,
            keep_topk=cfg.keep_topk,
            min_score_for_selection=cfg.min_score_for_selection,
            huge_area_frac=cfg.huge_area_frac,
            area_penalty_alpha=cfg.area_penalty_alpha,
            huge_fallback_max_fragment_area_frac=cfg.huge_fallback_max_fragment_area_frac,
        )

    def propose(self, image_rgb_uint8: np.ndarray) -> ProposalResult:
        h, w = image_rgb_uint8.shape[:2]
        start = perf_counter()
        boxes, scores, labels = groundingdino_detections(
            self.processor,
            self.model,
            image_rgb_uint8,
            text=self.cfg.text_prompt,
            box_threshold=self.cfg.box_threshold,
            text_threshold=self.cfg.text_threshold,
        )
        debug: Dict[str, Any] = {"raw_count": int(len(boxes)), "gdino_ms": round((perf_counter() - start) * 1000, 1)}

        if self.cfg.early_reject_use_geometry and len(boxes) > 0:
            boxes, scores, labels, keep_geom = early_reject_by_geometry(
                boxes_xyxy=boxes,
                scores=scores,
                labels=labels,
                H=h,
                W=w,
                max_aspect_ratio=self.cfg.early_reject_max_aspect_ratio,
                min_area_px=self.cfg.early_reject_min_area_px,
            )
            debug["after_geom_count"] = int(len(boxes))
            debug["geom_rejected_count"] = int((~keep_geom).sum()) if keep_geom.size else 0

        clip_pos_prob = None
        if self.clip_filter is not None and len(boxes) > 0:
            clip_start = perf_counter()
            decision = self.clip_filter.run(image_rgb_uint8, boxes)
            debug["clip_ms"] = round((perf_counter() - clip_start) * 1000, 1)
            keep = decision.keep_mask
            clip_pos_prob = decision.pos_prob.copy()

            boxes = boxes[keep]
            scores = scores[keep]
            labels = [decision.best_label[i] for i in range(len(keep)) if keep[i]]
            clip_pos_prob = decision.pos_prob[keep]
            debug["after_clip_count"] = int(len(boxes))

        box_start = perf_counter()
        boxres = self.boxid.run(
            boxes_xyxy=boxes,
            scores=scores,
            labels=labels,
            clip_pos_prob=clip_pos_prob,
            H=h,
            W=w,
        )
        debug["boxid_ms"] = round((perf_counter() - box_start) * 1000, 1)
        debug["selected_count"] = int(len(boxres.boxes_xyxy))

        return ProposalResult(
            backend="gdino_current",
            boxes_xyxy=boxres.boxes_xyxy.astype(np.float32),
            scores=boxres.scores.astype(np.float32),
            labels=list(boxres.labels),
            polygons=None,
            debug=debug,
        )


@dataclass(frozen=True)
class TextSnakeConfig:
    score_threshold: float = 0.15
    min_area_px: float = 16.0
    max_proposals: int = 300
    detector_name: str = "TextSnake"


class TextSnakeProposalBackend:
    def __init__(self, cfg: TextSnakeConfig) -> None:
        self.cfg = cfg
        MMOCRInferencer = self._safe_import_mmocr_inferencer()

        self.inferencer = MMOCRInferencer(det=cfg.detector_name, rec=None)

    def _safe_import_mmocr_inferencer(self):
        """
        Work around mmengine+new torch collision where 'Adafactor' is already
        present in torch.optim when mmengine tries to register it again.
        Important: do this BEFORE first mmocr import attempt, otherwise mmengine
        may partially initialize registries and subsequent retries can fail with
        duplicate registrations (e.g. ASGD).
        """
        had_attr = False
        old_attr = None
        try:
            import torch.optim as torch_optim
            had_attr = hasattr(torch_optim, "Adafactor")
            old_attr = getattr(torch_optim, "Adafactor", None)
            if had_attr:
                delattr(torch_optim, "Adafactor")

            from mmocr.apis import MMOCRInferencer
            return MMOCRInferencer
        except Exception as exc:  # pragma: no cover - runtime guard
            raise RuntimeError(
                "TextSnake backend could not import MMOCR. "
                "Your mmocr/mmengine stack is present, but import failed due to an optimizer registry conflict."
            ) from exc
        finally:
            try:
                import torch.optim as torch_optim
                if had_attr and old_attr is not None:
                    setattr(torch_optim, "Adafactor", old_attr)
            except Exception:
                pass

    def _extract_predictions(self, raw_output: Any) -> Tuple[List[np.ndarray], List[float]]:
        payload = raw_output
        if isinstance(payload, dict):
            if "predictions" in payload:
                predictions = payload["predictions"]
                payload = predictions[0] if isinstance(predictions, list) and predictions else predictions
            elif "results" in payload:
                results = payload["results"]
                payload = results[0] if isinstance(results, list) and results else results

        polygons: List[np.ndarray] = []
        scores: List[float] = []

        if isinstance(payload, dict):
            if "det_polygons" in payload:
                raw_polys = payload.get("det_polygons", [])
                raw_scores = payload.get("det_scores", [1.0] * len(raw_polys))
                for poly, score in zip(raw_polys, raw_scores):
                    polygons.append(np.asarray(poly, dtype=np.float32).reshape(-1, 2))
                    scores.append(float(score))
                return polygons, scores

            instances = payload.get("instances", [])
            if isinstance(instances, list):
                for item in instances:
                    if not isinstance(item, dict):
                        continue
                    poly = item.get("polygon", item.get("points", None))
                    if poly is None:
                        continue
                    polygons.append(np.asarray(poly, dtype=np.float32).reshape(-1, 2))
                    scores.append(float(item.get("score", 1.0)))
                return polygons, scores

        if isinstance(payload, list):
            for item in payload:
                arr = np.asarray(item, dtype=np.float32)
                if arr.ndim == 2 and arr.shape[1] == 2:
                    polygons.append(arr)
                    scores.append(1.0)

        return polygons, scores

    def propose(self, image_rgb_uint8: np.ndarray) -> ProposalResult:
        h, w = image_rgb_uint8.shape[:2]
        raw = self.inferencer(image_rgb_uint8, return_vis=False)
        polygons, scores = self._extract_predictions(raw)

        boxes: List[List[float]] = []
        kept_scores: List[float] = []
        labels: List[str] = []
        kept_polys: List[np.ndarray] = []
        for poly, score in zip(polygons, scores):
            if poly.size < 6:
                continue
            x1 = float(np.clip(poly[:, 0].min(), 0, w - 1))
            y1 = float(np.clip(poly[:, 1].min(), 0, h - 1))
            x2 = float(np.clip(poly[:, 0].max(), 0, w - 1))
            y2 = float(np.clip(poly[:, 1].max(), 0, h - 1))
            area = max(1.0, (x2 - x1) * (y2 - y1))
            if score < self.cfg.score_threshold:
                continue
            if area < float(self.cfg.min_area_px):
                continue
            boxes.append([x1, y1, x2, y2])
            kept_scores.append(float(score))
            labels.append("textsnake")
            kept_polys.append(poly.astype(np.float32))

        if len(boxes) > self.cfg.max_proposals:
            order = np.argsort(np.asarray(kept_scores, dtype=np.float32))[::-1][: self.cfg.max_proposals]
            boxes = [boxes[i] for i in order.tolist()]
            kept_scores = [kept_scores[i] for i in order.tolist()]
            labels = [labels[i] for i in order.tolist()]
            kept_polys = [kept_polys[i] for i in order.tolist()]

        return ProposalResult(
            backend="textsnake",
            boxes_xyxy=np.asarray(boxes, dtype=np.float32) if boxes else np.zeros((0, 4), dtype=np.float32),
            scores=np.asarray(kept_scores, dtype=np.float32) if kept_scores else np.zeros((0,), dtype=np.float32),
            labels=labels,
            polygons=kept_polys,
            debug={"raw_polygon_count": int(len(polygons)), "kept_count": int(len(boxes))},
        )
