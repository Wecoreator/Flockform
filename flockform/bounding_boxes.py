from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import ProposalStageConfig


@dataclass
class BoundingBoxStage:
    """
    Stage that proposes graffiti bounding boxes.
    This is intentionally isolated so a different proposer can be swapped in.
    """

    cfg: ProposalStageConfig

    def __post_init__(self) -> None:
        try:
            from .experimental_proposals import GDinoCurrentConfig, GDinoCurrentProposalBackend
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "Missing optional dependency 'experimental_proposals' "
                "(copied from another project)."
            ) from exc

        self._impl = GDinoCurrentProposalBackend(
            GDinoCurrentConfig(
                device=self.cfg.device,
                text_prompt=self.cfg.text_prompt,
                box_threshold=self.cfg.box_threshold,
                text_threshold=self.cfg.text_threshold,
                gdino_model_id=self.cfg.gdino_model_id,
                gdino_revision=self.cfg.gdino_revision,
                gdino_use_fast=self.cfg.gdino_use_fast,
                early_reject_use_geometry=self.cfg.early_reject_use_geometry,
                early_reject_max_aspect_ratio=self.cfg.early_reject_max_aspect_ratio,
                early_reject_min_area_px=self.cfg.early_reject_min_area_px,
                use_clip_filter=self.cfg.use_clip_filter,
                clip_model_id=self.cfg.clip_model_id,
                clip_revision=self.cfg.clip_revision,
                clip_pos_texts=self.cfg.clip_pos_texts,
                clip_neg_texts=self.cfg.clip_neg_texts,
                clip_pos_prob_threshold=self.cfg.clip_pos_prob_threshold,
                clip_margin_over_neg=self.cfg.clip_margin_over_neg,
                clip_crop_pad_frac=self.cfg.clip_crop_pad_frac,
                clip_batch_size=self.cfg.clip_batch_size,
                nms_iou_threshold=self.cfg.nms_iou_threshold,
                drop_edge_cutoff=self.cfg.drop_edge_cutoff,
                edge_margin_frac=self.cfg.edge_margin_frac,
                edge_drop_max_area_frac=self.cfg.edge_drop_max_area_frac,
                edge_drop_min_side_frac=self.cfg.edge_drop_min_side_frac,
                use_containment_suppress=self.cfg.use_containment_suppress,
                contain_thr=self.cfg.contain_thr,
                area_ratio_thr=self.cfg.area_ratio_thr,
                score_margin=self.cfg.score_margin,
                clip_delta_thr=self.cfg.clip_delta_thr,
                keep_topk=self.cfg.keep_topk,
                min_score_for_selection=self.cfg.min_score_for_selection,
                huge_area_frac=self.cfg.huge_area_frac,
                area_penalty_alpha=self.cfg.area_penalty_alpha,
                huge_fallback_max_fragment_area_frac=self.cfg.huge_fallback_max_fragment_area_frac,
            )
        )

    def run(self, image_rgb_uint8: np.ndarray) -> Any:
        if image_rgb_uint8.ndim != 3:
            raise ValueError(f"Expected RGB image with shape (H,W,3), got {image_rgb_uint8.shape}")
        return self._impl.propose(image_rgb_uint8)

    @staticmethod
    def has_boxes(result: Any) -> bool:
        return isinstance(result.boxes_xyxy, np.ndarray) and len(result.boxes_xyxy) > 0
