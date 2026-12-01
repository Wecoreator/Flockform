from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..config import PipelineConfig, write_json
from .io_utils import draw_boxes_with_scores, overlay_mask, save_rgb_png, save_u8_png
from .records import CropSegmentationResult, ImageContext, NormalizationResult, SegmentationResult

ProposalResult = Any


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def probability_to_u8(prob_map: np.ndarray) -> np.ndarray:
    return np.clip(prob_map * 255.0, 0, 255).astype(np.uint8)


def serialize_proposals(proposals: ProposalResult) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "backend": proposals.backend,
        "count": int(len(proposals.boxes_xyxy)),
        "scores": [float(x) for x in proposals.scores.tolist()],
        "boxes_xyxy": [[float(v) for v in box] for box in proposals.boxes_xyxy.tolist()],
        "labels": list(proposals.labels),
        "debug": proposals.debug,
    }
    return payload


@dataclass
class RunArtifactWriter:
    cfg: PipelineConfig
    run_root: Path

    def __post_init__(self) -> None:
        self.results_root = self.run_root / "results"
        if self.cfg.debug:
            ensure_dir(self.results_root)

    def image_root(self, image_stem: str) -> Path:
        root = self.results_root / image_stem
        if self.cfg.debug:
            ensure_dir(root)
        return root

    def write_preprocessing(self, image_root: Path, ctx: ImageContext) -> None:
        if not self.cfg.debug:
            return
        save_rgb_png(ctx.input_rgb, image_root / f"{ctx.stem}__00_input.png")
        save_rgb_png(ctx.preprocessed_rgb, image_root / f"{ctx.stem}__01_preprocessed.png")

        if not self.cfg.debug:
            return

        features_dir = image_root / "01_features"
        ensure_dir(features_dir)
        for key, arr in ctx.preproc_features.items():
            out = features_dir / f"{ctx.stem}__01f_{key}.png"
            if arr.ndim == 2:
                save_u8_png(arr.astype(np.uint8), out)
            elif arr.ndim == 3 and arr.shape[2] == 3:
                save_rgb_png(arr.astype(np.uint8), out)

        write_json(
            image_root / f"{ctx.stem}__01_preprocessing_meta.json",
            {
                "source_path": str(ctx.source_path),
                "applied_steps": list(ctx.preproc_steps),
                "exported_features": sorted(ctx.preproc_features.keys()),
            },
        )

    def write_proposals(self, image_root: Path, ctx: ImageContext, proposals: ProposalResult) -> None:
        if not self.cfg.debug:
            return
        proposal_preview = draw_boxes_with_scores(
            ctx.preprocessed_rgb,
            proposals.boxes_xyxy,
            scores=proposals.scores,
            labels=proposals.labels,
        )
        save_rgb_png(proposal_preview, image_root / f"{ctx.stem}__02_proposals.png")
        write_json(image_root / f"{ctx.stem}__02_proposals.json", serialize_proposals(proposals))

    def write_segmentation(self, image_root: Path, ctx: ImageContext, seg: SegmentationResult) -> None:
        if not self.cfg.debug:
            return
        if self.cfg.birefnet.save_probability_npy:
            np.save(image_root / f"{ctx.stem}__03_merged_prob.npy", seg.merged_prob_map)
        if self.cfg.birefnet.save_probability_png:
            save_u8_png(probability_to_u8(seg.merged_prob_map), image_root / f"{ctx.stem}__03_merged_prob.png")

        save_u8_png(seg.merged_mask_u8, image_root / f"{ctx.stem}__03_merged_mask.png")
        save_rgb_png(
            overlay_mask(ctx.preprocessed_rgb, seg.merged_mask_u8, alpha=0.45),
            image_root / f"{ctx.stem}__03_merged_overlay.png",
        )

        if not self.cfg.debug:
            return
        if not self.cfg.birefnet.save_per_crop_outputs:
            return

        crops_root = image_root / "03_crops"
        ensure_dir(crops_root)
        for crop in seg.crops:
            prefix = f"{ctx.stem}__03_crop_{crop.index:03d}"
            save_rgb_png(crop.crop_rgb, crops_root / f"{prefix}_input.png")
            save_u8_png(crop.mask_u8, crops_root / f"{prefix}_mask.png")
            save_rgb_png(overlay_mask(crop.crop_rgb, crop.mask_u8, alpha=0.45), crops_root / f"{prefix}_overlay.png")
            if self.cfg.birefnet.save_probability_png:
                save_u8_png(probability_to_u8(crop.prob_map), crops_root / f"{prefix}_prob.png")
            if self.cfg.birefnet.save_probability_npy:
                np.save(crops_root / f"{prefix}_prob.npy", crop.prob_map)

        write_json(
            image_root / f"{ctx.stem}__03_segmentation_meta.json",
            {
                "crop_count": len(seg.crops),
                "debug": seg.debug,
                "crop_boxes_xyxy": [c.box_xyxy for c in seg.crops],
            },
        )

    def write_tag_result(
        self,
        image_root: Path,
        ctx: ImageContext,
        crop: CropSegmentationResult,
        source_mask_u8: np.ndarray,
        source_info: dict[str, Any],
        cleaned_mask_u8: np.ndarray,
        cleanup_debug: dict[str, Any],
        norm: NormalizationResult,
        skeleton_mask_u8: np.ndarray,
        skeleton_meta: dict[str, Any],
        metrics: dict[str, Any],
    ) -> None:
        if not self.cfg.debug:
            return
        tags_root = image_root / "05_tags"
        ensure_dir(tags_root)
        tag_root = tags_root / f"tag_{int(crop.index):03d}"
        ensure_dir(tag_root)

        save_rgb_png(crop.crop_rgb, tag_root / f"{ctx.stem}__05_tag_input.png")
        save_u8_png(crop.mask_u8, tag_root / f"{ctx.stem}__05_tag_raw_mask.png")
        save_rgb_png(overlay_mask(crop.crop_rgb, crop.mask_u8, alpha=0.45), tag_root / f"{ctx.stem}__05_tag_raw_overlay.png")
        save_u8_png(source_mask_u8, tag_root / f"{ctx.stem}__05_tag_source_mask.png")
        save_rgb_png(
            overlay_mask(crop.crop_rgb, source_mask_u8, alpha=0.45),
            tag_root / f"{ctx.stem}__05_tag_source_overlay.png",
        )
        save_u8_png(cleaned_mask_u8, tag_root / f"{ctx.stem}__05_tag_clean_mask.png")
        save_rgb_png(
            overlay_mask(crop.crop_rgb, cleaned_mask_u8, alpha=0.45),
            tag_root / f"{ctx.stem}__05_tag_clean_overlay.png",
        )

        save_u8_png(norm.normalized_mask_u8, tag_root / f"{ctx.stem}__05_tag_normalized_mask.png")
        save_u8_png(probability_to_u8(norm.normalized_soft_map), tag_root / f"{ctx.stem}__05_tag_normalized_soft.png")
        save_u8_png(skeleton_mask_u8, tag_root / f"{ctx.stem}__05_tag_normalized_skeleton.png")

        write_json(
            tag_root / f"{ctx.stem}__05_tag_meta.json",
            {
                "index": int(crop.index),
                "box_xyxy": [float(v) for v in crop.box_xyxy],
                "source": source_info,
                "cleanup": cleanup_debug,
                "normalization": norm.debug,
                "skeleton": skeleton_meta,
                "metrics": metrics,
            },
        )

    def write_tag_summary(self, image_root: Path, ctx: ImageContext, tags: list[dict[str, Any]]) -> None:
        if not self.cfg.debug:
            return
        write_json(
            image_root / f"{ctx.stem}__05_tags_summary.json",
            {
                "tag_count": int(len(tags)),
                "tags": tags,
            },
        )

    def clear_previous_masks(self, image_root: Path, stem: str) -> None:
        if not self.cfg.debug:
            return
        for path in (image_root / "05_tags").glob(f"tag_*/{stem}__05_tag_normalized_mask.png"):
            path.unlink()

    def write_error(self, image_root: Path, message: str) -> None:
        if not self.cfg.debug:
            return
        ensure_dir(image_root)
        payload = {"error": message}
        (image_root / "_error.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
