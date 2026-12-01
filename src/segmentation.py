from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any, Dict, List, Tuple

import numpy as np
from tqdm.auto import tqdm

from .config import BiRefNetStageConfig
from .models import CropSegmentationResult, SegmentationResult
from .tag_mask_filter import evaluate_tag_mask_quality

try:
    import cv2
except Exception:
    cv2 = None

logger = logging.getLogger(__name__)


def pad_box_xyxy(box_xyxy: np.ndarray, h: int, w: int, pad_frac: float) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = [float(v) for v in box_xyxy.tolist()]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    px = bw * float(pad_frac)
    py = bh * float(pad_frac)

    x1p = int(np.clip(np.floor(x1 - px), 0, max(0, w - 1)))
    y1p = int(np.clip(np.floor(y1 - py), 0, max(0, h - 1)))
    x2p = int(np.clip(np.ceil(x2 + px), 1, max(1, w)))
    y2p = int(np.clip(np.ceil(y2 + py), 1, max(1, h)))
    if x2p <= x1p:
        x2p = min(w, x1p + 1)
    if y2p <= y1p:
        y2p = min(h, y1p + 1)
    return x1p, y1p, x2p, y2p


@dataclass
class _MaskCandidate:
    pass_id: str
    resolution_tag: str
    inference_size: int
    threshold: float
    prob_map: np.ndarray
    mask_u8: np.ndarray
    metrics: Dict[str, Any]
    accepted: bool
    reject_reasons: List[str]


def _drain(steps):
    """Run a stage generator to completion on the current thread; return its value."""
    while True:
        try:
            next(steps)
        except StopIteration as done:
            return done.value


@dataclass
class BiRefNetCropStage:
    """
    Runs BiRefNet per proposal crop and merges probabilities back into image space.
    """

    cfg: BiRefNetStageConfig
    pre_segmentation_gate: Any = None

    def __post_init__(self) -> None:
        try:
            from .experimental_birefnet import BiRefNetConfig, BiRefNetSegmenter
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "Missing optional dependency 'experimental_birefnet' "
                "(copied from another project)."
            ) from exc

        self.segmenter = BiRefNetSegmenter(
            BiRefNetConfig(
                model_id=self.cfg.model_id,
                model_revision=self.cfg.model_revision,
                device=self.cfg.device,
                threshold=self.cfg.threshold,
                size_multiple=self.cfg.size_multiple,
            )
        )

    @staticmethod
    def _threshold_key(value: float) -> float:
        return round(float(value), 4)

    @staticmethod
    def _mask_iou(a_bool: np.ndarray, b_bool: np.ndarray) -> float:
        inter = int(np.logical_and(a_bool, b_bool).sum())
        union = int(np.logical_or(a_bool, b_bool).sum())
        if union <= 0:
            return 1.0
        return float(inter) / float(union)

    @staticmethod
    def _component_stats(mask_bool: np.ndarray) -> Tuple[int, int]:
        if not bool(mask_bool.any()):
            return 0, 0

        if cv2 is not None:
            num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask_bool.astype(np.uint8), connectivity=8)
            comp_count = int(max(0, num_labels - 1))
            if comp_count <= 0:
                return 0, 0
            largest = int(np.max(stats[1:, cv2.CC_STAT_AREA]))
            return comp_count, largest

        h, w = mask_bool.shape
        visited = np.zeros((h, w), dtype=np.uint8)
        ys, xs = np.nonzero(mask_bool)
        component_count = 0
        largest = 0
        for y, x in zip(ys.tolist(), xs.tolist()):
            if visited[y, x]:
                continue
            component_count += 1
            size = 0
            stack: List[Tuple[int, int]] = [(int(y), int(x))]
            visited[y, x] = 1
            while stack:
                cy, cx = stack.pop()
                size += 1
                y0 = max(0, cy - 1)
                y1 = min(h, cy + 2)
                x0 = max(0, cx - 1)
                x1 = min(w, cx + 2)
                for ny in range(y0, y1):
                    for nx in range(x0, x1):
                        if visited[ny, nx]:
                            continue
                        if not mask_bool[ny, nx]:
                            continue
                        visited[ny, nx] = 1
                        stack.append((ny, nx))
            largest = max(largest, size)
        return int(component_count), int(largest)

    def _effective_min_largest_component_fraction(
        self,
        component_count: int,
        mean_fg_prob: float,
        area_fraction: float,
    ) -> float:
        threshold = float(self.cfg.min_largest_component_fraction)
        if not bool(self.cfg.enable_fragment_relax):
            return threshold
        if component_count < int(self.cfg.fragment_relax_min_components):
            return threshold
        if mean_fg_prob < float(self.cfg.fragment_relax_min_mean_fg_prob):
            return threshold
        if area_fraction < float(self.cfg.min_mask_area_fraction):
            return threshold
        return min(threshold, float(self.cfg.fragment_relax_min_largest_component_fraction))

    @staticmethod
    def _fallback_candidate_rank(candidate: _MaskCandidate, support_metrics: Dict[str, float]) -> float:
        largest_component_fraction = float(candidate.metrics.get("largest_component_fraction", 0.0))
        component_count = float(candidate.metrics.get("component_count", 0.0))
        mean_fg_prob = float(candidate.metrics.get("mean_fg_prob", 0.0))
        stability_same = float(support_metrics.get("iou_same_resolution_best", 0.0))
        stability_cross = float(support_metrics.get("iou_cross_resolution_same_threshold", 0.0))
        stability = max(stability_same, stability_cross)
        return (2.5 * largest_component_fraction) + (1.5 * stability) + (0.5 * mean_fg_prob) - (0.01 * component_count)

    def _evaluate_candidate(
        self,
        prob_map: np.ndarray,
        pass_id: str,
        resolution_tag: str,
        inference_size: int,
        threshold: float,
    ) -> _MaskCandidate:
        mask_u8 = self.segmenter.threshold(prob_map, threshold=threshold)
        mask_bool = mask_u8 > 0
        area_px = int(mask_bool.sum())
        image_area = int(prob_map.shape[0] * prob_map.shape[1])
        area_fraction = float(area_px) / float(max(1, image_area))
        peak_prob = float(prob_map.max()) if prob_map.size else 0.0
        mean_fg_prob = float(prob_map[mask_bool].mean()) if area_px > 0 else 0.0
        component_count, largest_component_area = self._component_stats(mask_bool)
        largest_component_fraction = float(largest_component_area) / float(max(1, area_px))
        effective_min_largest_component_fraction = self._effective_min_largest_component_fraction(
            component_count=component_count,
            mean_fg_prob=mean_fg_prob,
            area_fraction=area_fraction,
        )

        delta = max(0.0, float(self.cfg.boundary_iou_delta))
        low_thr = max(0.0, float(threshold) - delta)
        high_thr = min(1.0, float(threshold) + delta)
        mask_low = prob_map >= low_thr
        mask_high = prob_map >= high_thr
        if bool(mask_low.any()) and bool(mask_high.any()):
            boundary_iou = self._mask_iou(mask_low, mask_high)
        else:
            boundary_iou = 0.0

        metrics: Dict[str, Any] = {
            "pass_id": pass_id,
            "resolution": resolution_tag,
            "inference_size": int(inference_size),
            "threshold": float(threshold),
            "area_px": int(area_px),
            "area_fraction": float(area_fraction),
            "mean_fg_prob": float(mean_fg_prob),
            "peak_prob": float(peak_prob),
            "component_count": int(component_count),
            "largest_component_fraction": float(largest_component_fraction),
            "effective_min_largest_component_fraction": float(effective_min_largest_component_fraction),
            "boundary_iou_pm_delta": float(boundary_iou),
            "boundary_delta": float(delta),
        }

        reject_reasons: List[str] = []
        if area_px <= 0:
            reject_reasons.append("empty_mask")
        else:
            if area_fraction < float(self.cfg.min_mask_area_fraction):
                reject_reasons.append("area_too_small")
            if area_fraction > float(self.cfg.max_mask_area_fraction):
                reject_reasons.append("area_too_large")
            if component_count > int(self.cfg.max_component_count):
                reject_reasons.append("too_many_components")
            if largest_component_fraction < float(effective_min_largest_component_fraction):
                reject_reasons.append("largest_component_too_small")
            if mean_fg_prob < float(self.cfg.min_mean_fg_prob):
                reject_reasons.append("mean_fg_prob_too_low")
            if boundary_iou < float(self.cfg.min_boundary_iou):
                reject_reasons.append("boundary_unstable")

        soft_accept = False
        if bool(self.cfg.enable_soft_topology_accept):
            if reject_reasons == ["largest_component_too_small"]:
                if (
                    mean_fg_prob >= float(self.cfg.soft_accept_min_mean_fg_prob)
                    and boundary_iou >= float(self.cfg.soft_accept_min_boundary_iou)
                    and area_fraction >= float(self.cfg.soft_accept_min_area_fraction)
                ):
                    soft_accept = True
                    reject_reasons = []

        metrics["soft_accept"] = bool(soft_accept)
        if soft_accept:
            metrics["soft_accept_reason"] = "largest_component_override"

        accepted = len(reject_reasons) == 0
        return _MaskCandidate(
            pass_id=pass_id,
            resolution_tag=resolution_tag,
            inference_size=int(inference_size),
            threshold=float(threshold),
            prob_map=prob_map,
            mask_u8=mask_u8,
            metrics=metrics,
            accepted=accepted,
            reject_reasons=reject_reasons,
        )

    def _fallback_is_stable(
        self,
        candidate: _MaskCandidate,
        by_res_thr: Dict[Tuple[str, float], _MaskCandidate],
    ) -> Tuple[bool, Dict[str, float]]:
        support_metrics: Dict[str, float] = {}
        mask_bool = candidate.mask_u8 > 0
        if not bool(mask_bool.any()):
            return False, support_metrics

        stable = False
        iou_same_best = 0.0
        for (resolution_tag, _), pair in by_res_thr.items():
            if resolution_tag != candidate.resolution_tag:
                continue
            if abs(pair.threshold - candidate.threshold) <= 1e-6:
                continue
            iou_same = self._mask_iou(mask_bool, pair.mask_u8 > 0)
            key = f"iou_same_resolution_thr_{candidate.threshold:.2f}_vs_{pair.threshold:.2f}"
            support_metrics[key] = float(iou_same)
            iou_same_best = max(iou_same_best, float(iou_same))
        support_metrics["iou_same_resolution_best"] = float(iou_same_best)
        if iou_same_best >= float(self.cfg.min_stability_iou_same_resolution):
            stable = True

        other_resolution_tag = "high" if candidate.resolution_tag == "base" else "base"
        counterpart = by_res_thr.get((other_resolution_tag, self._threshold_key(candidate.threshold)))
        if counterpart is not None:
            iou_cross = self._mask_iou(mask_bool, counterpart.mask_u8 > 0)
            support_metrics["iou_cross_resolution_same_threshold"] = float(iou_cross)
            if iou_cross >= float(self.cfg.min_stability_iou_cross_resolution):
                stable = True

        return stable, support_metrics

    def _segment_single_crop(self, crop_rgb: np.ndarray, crop_index: int) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        return _drain(self._segment_single_crop_steps(crop_rgb, crop_index))

    def _segment_single_crop_steps(self, crop_rgb: np.ndarray, crop_index: int):
        """Same algorithm as before, as a generator: yields 'segment' before each
        BiRefNet forward (GPU) and 'evaluate' before the CPU-only candidate
        evaluation, so a staged scheduler can overlap CPU work with other images'
        GPU work. Results are identical; only the executing thread changes."""
        crop_h, crop_w = crop_rgb.shape[:2]
        strict_threshold = float(self.cfg.threshold)
        base_size = max(1, int(self.cfg.inference_base_size))
        higher_size = max(1, int(self.cfg.inference_higher_size))
        if higher_size <= base_size:
            higher_size = base_size + max(32, int(self.cfg.size_multiple))

        fallback_thresholds: List[float] = []
        seen_threshold_keys = set()
        for raw in self.cfg.fallback_thresholds:
            threshold = float(raw)
            if threshold < 0.0 or threshold > 1.0:
                continue
            if abs(threshold - strict_threshold) <= 1e-6:
                continue
            threshold_key = self._threshold_key(threshold)
            if threshold_key in seen_threshold_keys:
                continue
            seen_threshold_keys.add(threshold_key)
            fallback_thresholds.append(threshold)
        fallback_thresholds.sort(
            key=lambda t: (abs(t - strict_threshold), 0 if t < strict_threshold else 1, t)
        )

        candidates_in_order: List[_MaskCandidate] = []
        by_res_thr: Dict[Tuple[str, float], _MaskCandidate] = {}
        next_pass_ord = ord("B")

        def _next_pass_id() -> str:
            nonlocal next_pass_ord
            if next_pass_ord <= ord("Z"):
                pass_id = chr(next_pass_ord)
            else:
                pass_id = f"P{next_pass_ord - ord('A') + 1}"
            next_pass_ord += 1
            return pass_id

        def _add_candidate(
            prob_map: np.ndarray,
            resolution_tag: str,
            inference_size: int,
            threshold: float,
            pass_id: str | None = None,
        ) -> _MaskCandidate:
            candidate = self._evaluate_candidate(
                prob_map=prob_map,
                pass_id=pass_id or _next_pass_id(),
                resolution_tag=resolution_tag,
                inference_size=inference_size,
                threshold=threshold,
            )
            candidates_in_order.append(candidate)
            by_res_thr[(candidate.resolution_tag, self._threshold_key(candidate.threshold))] = candidate
            logger.debug(
                "Crop %d pass %s size=%d thr=%.2f accepted=%s reasons=%s metrics=%s",
                crop_index,
                candidate.pass_id,
                candidate.inference_size,
                candidate.threshold,
                candidate.accepted,
                candidate.reject_reasons,
                candidate.metrics,
            )
            return candidate

        fast_report: Dict[str, Any] | None = None
        if bool(self.cfg.fast_path_enabled) and int(self.cfg.fast_path_size) < base_size:
            fast_size = max(32, int(self.cfg.fast_path_size))
            yield 'segment'
            fast_prob = self.segmenter.predict_prob(crop_rgb, inference_size=fast_size)
            yield 'evaluate'
            fast = self._evaluate_candidate(fast_prob, "fast", "fast", fast_size, strict_threshold)
            quality = evaluate_tag_mask_quality(fast.mask_u8)
            qm = quality["metrics"]
            dense_suspect = (
                float(fast.metrics["area_fraction"]) >= float(self.cfg.fast_path_dense_area_fraction)
                and float(qm["bbox_fill_ratio"]) >= 0.70
                and float(qm["largest_component_fraction"]) >= 0.98
            )
            # Soft acceptance of many separate fragments can conceal missing
            # strokes; a five-component handwritten tag remained consistent at
            # 1024, so do not escalate every soft-accepted mask.
            topology_suspect = (
                bool(fast.metrics["soft_accept"])
                and int(fast.metrics["component_count"]) >= int(self.cfg.fragment_relax_min_components)
            )
            fast_report = {
                **fast.metrics,
                "accepted": bool(fast.accepted and not quality["rejected"] and not dense_suspect and not topology_suspect),
                "reject_reasons": (
                    list(fast.reject_reasons)
                    + list(quality["reasons"])
                    + (["dense_blob_suspect"] if dense_suspect else [])
                    + (["soft_topology_suspect"] if topology_suspect else [])
                ),
            }
            if fast_report["accepted"]:
                return fast.prob_map, fast.mask_u8, {
                    "selected_pass": "fast", "selected_resolution": "fast",
                    "selected_inference_size": fast_size, "selected_threshold": strict_threshold,
                    "fallback_used": False, "decision": "fast_accept",
                    "candidate_metrics": [fast_report],
                }
            logger.info("Crop %d fast mask escalated: reasons=%s", crop_index, fast_report["reject_reasons"])

        yield 'segment'
        base_prob = self.segmenter.predict_prob(crop_rgb, inference_size=base_size)
        yield 'evaluate'
        cand_a = _add_candidate(
            prob_map=base_prob,
            resolution_tag="base",
            inference_size=base_size,
            threshold=strict_threshold,
            pass_id="A",
        )

        if cand_a.accepted:
            return cand_a.prob_map, cand_a.mask_u8, {
                "selected_pass": cand_a.pass_id,
                "selected_resolution": cand_a.resolution_tag,
                "selected_inference_size": cand_a.inference_size,
                "selected_threshold": cand_a.threshold,
                "fallback_used": False,
                "decision": "strict_accept",
                "candidate_metrics": ([fast_report] if fast_report else []) + [
                    {
                        **cand_a.metrics,
                        "accepted": cand_a.accepted,
                        "reject_reasons": list(cand_a.reject_reasons),
                    }
                ],
            }

        for threshold in fallback_thresholds:
            _add_candidate(
                prob_map=base_prob,
                resolution_tag="base",
                inference_size=base_size,
                threshold=threshold,
            )

        yield 'segment'
        high_prob = self.segmenter.predict_prob(crop_rgb, inference_size=higher_size)
        yield 'evaluate'
        _add_candidate(
            prob_map=high_prob,
            resolution_tag="high",
            inference_size=higher_size,
            threshold=strict_threshold,
        )
        for threshold in fallback_thresholds:
            _add_candidate(
                prob_map=high_prob,
                resolution_tag="high",
                inference_size=higher_size,
                threshold=threshold,
            )

        fallback_order = [c for c in candidates_in_order if c.pass_id != "A"]
        selected: _MaskCandidate | None = None
        selected_support: Dict[str, float] = {}
        selected_score = -1e9
        for candidate in fallback_order:
            if not candidate.accepted:
                continue
            stable, support_metrics = self._fallback_is_stable(
                candidate=candidate,
                by_res_thr=by_res_thr,
            )
            if not stable:
                continue
            candidate_score = self._fallback_candidate_rank(candidate, support_metrics)
            support_with_score = {
                **support_metrics,
                "selection_score": float(candidate_score),
            }
            if selected is None or candidate_score > selected_score:
                selected = candidate
                selected_support = support_with_score
                selected_score = candidate_score

        candidate_metrics = ([fast_report] if fast_report else []) + [
            {
                **c.metrics,
                "accepted": c.accepted,
                "reject_reasons": list(c.reject_reasons),
            }
            for c in candidates_in_order
        ]

        if selected is not None:
            logger.info(
                "Crop %d fallback accepted via pass %s (size=%d thr=%.2f) support=%s",
                crop_index,
                selected.pass_id,
                selected.inference_size,
                selected.threshold,
                selected_support,
            )
            return selected.prob_map, selected.mask_u8, {
                "selected_pass": selected.pass_id,
                "selected_resolution": selected.resolution_tag,
                "selected_inference_size": selected.inference_size,
                "selected_threshold": selected.threshold,
                "fallback_used": True,
                "decision": "fallback_accept",
                "stability_support": selected_support,
                "candidate_metrics": candidate_metrics,
            }

        logger.warning("Crop %d: no stable fallback mask found; returning empty mask.", crop_index)
        return (
            np.zeros((crop_h, crop_w), dtype=np.float32),
            np.zeros((crop_h, crop_w), dtype=np.uint8),
            {
                "selected_pass": None,
                "selected_resolution": None,
                "selected_inference_size": None,
                "selected_threshold": None,
                "fallback_used": True,
                "decision": "no_mask",
                "candidate_metrics": candidate_metrics,
            },
        )

    def run(self, image_rgb_uint8: np.ndarray, proposals: Any, *, crop_source_rgb=None, crop_callback=None) -> SegmentationResult:
        return _drain(self.run_steps(image_rgb_uint8, proposals, crop_source_rgb=crop_source_rgb,
                                     crop_callback=crop_callback))

    def run_steps(self, image_rgb_uint8: np.ndarray, proposals: Any, *, crop_source_rgb=None, crop_callback=None):
        """Generator form of run(); see _segment_single_crop_steps."""
        h, w = image_rgb_uint8.shape[:2]
        merged_prob = np.zeros((h, w), dtype=np.float32)
        crop_results: List[CropSegmentationResult] = []
        crop_debug: List[Dict[str, Any]] = []

        prepared = []
        for idx, box in enumerate(proposals.boxes_xyxy):
            x1, y1, x2, y2 = pad_box_xyxy(box, h, w, self.cfg.crop_padding_frac)
            source_box = None
            if crop_source_rgb is None:
                crop = image_rgb_uint8[y1:y2, x1:x2]
            else:
                sh,sw = crop_source_rgb.shape[:2]
                sx1,sy1=max(0,int(np.floor(x1*sw/w))),max(0,int(np.floor(y1*sh/h)))
                sx2,sy2=min(sw,int(np.ceil(x2*sw/w))),min(sh,int(np.ceil(y2*sh/h)))
                source_box=[sx1,sy1,sx2,sy2]
                crop=crop_source_rgb[sy1:sy2,sx1:sx2]
                if crop_callback is not None:
                    crop_callback(idx,crop,{'box_xyxy':[x1,y1,x2,y2], 'source_box_xyxy':source_box,
                        'detector_box_xyxy':[float(v) for v in box], 'coordinate_space':'preprocessed_pixels',
                        'source_size':[sw,sh], 'crop_size':[sx2-sx1,sy2-sy1],
                        'source_resolution':'original','score':float(proposals.scores[idx])})
            prepared.append((idx, x1, y1, x2, y2, source_box, crop))

        gate_debug = {'enabled': False}
        decisions = [{'keep': True} for _ in prepared]
        if self.pre_segmentation_gate is not None:
            from time import perf_counter
            started = perf_counter()
            decisions = self.pre_segmentation_gate.evaluate([item[-1] for item in prepared])
            if len(decisions) != len(prepared):
                raise RuntimeError('CLIP gate returned incomplete crop decisions')
            gate_debug = {'enabled': True, 'seconds': perf_counter() - started,
                'kept': sum(d['keep'] for d in decisions),
                'rejected': sum(not d['keep'] for d in decisions),
                'decisions': [dict(index=item[0], **decision) for item, decision in zip(prepared, decisions)]}
            logger.info('Extra CLIP gate kept %d/%d crops in %.3fs; skipped %d BiRefNet crop jobs',
                gate_debug['kept'], len(prepared), gate_debug['seconds'], gate_debug['rejected'])

        for item, decision in tqdm(list(zip(prepared, decisions)), desc="Segment crops", unit="crop",
                                   position=2, leave=False, disable=None):
            idx, x1, y1, x2, y2, source_box, crop = item
            if not decision['keep']:
                continue
            if getattr(self._segment_single_crop, '__func__', None) is BiRefNetCropStage._segment_single_crop:
                crop_prob, crop_mask, crop_meta = yield from self._segment_single_crop_steps(crop, idx)
            else:  # overridden per instance/subclass (tests, experiments): keep calling it
                crop_prob, crop_mask, crop_meta = self._segment_single_crop(crop, crop_index=idx)

            # Only the cheap merged/dedup canvas stays detector-sized. Per-crop
            # masks and RGB retain native source pixels.
            aligned_prob = crop_prob if source_box is None else cv2.resize(crop_prob,(x2-x1,y2-y1),interpolation=cv2.INTER_LINEAR)
            merged_prob[y1:y2, x1:x2] = np.maximum(merged_prob[y1:y2, x1:x2], aligned_prob)

            crop_results.append(
                CropSegmentationResult(
                    index=idx,
                    box_xyxy=[float(x1), float(y1), float(x2), float(y2)],
                    crop_rgb=crop,
                    prob_map=crop_prob,
                    mask_u8=crop_mask,
                    source_box_xyxy=source_box,
                )
            )
            crop_debug.append(
                {
                    "index": int(idx),
                    "box_xyxy": [float(x1), float(y1), float(x2), float(y2)],
                    **crop_meta,
                }
            )

        merged_mask = self.segmenter.threshold(merged_prob, threshold=self.cfg.threshold)
        return SegmentationResult(
            merged_prob_map=merged_prob,
            merged_mask_u8=merged_mask,
            crops=crop_results,
            debug={
                "proposal_count": int(len(proposals.boxes_xyxy)),
                "positive_px": int((merged_mask > 0).sum()),
                "empty_crop_count": int(sum(int((c.mask_u8 > 0).sum() == 0) for c in crop_results)),
                "crop_debug": crop_debug,
                "clip_gate": gate_debug,
            },
        )
