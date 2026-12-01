from __future__ import annotations

import logging
import os
import sys
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from tqdm.auto import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

from .artifacts import RunArtifactWriter
from .bounding_boxes import BoundingBoxStage
from .config import PipelineConfig
from .models import ImageContext
from .normalization import NormalizationStage
from .postprocessing_cleanup import PostprocessingCleanupStage
from .preprocessing import PreprocessingStage
from .progress import timed_action
from .segmentation import BiRefNetCropStage
from .skeleton import SkeletonizationStage
from .tag_mask_filter import evaluate_tag_mask_quality
from .tag_metrics import measure_tag

try:
    from io_utils import iter_images as _iter_images
except ModuleNotFoundError:
    def _iter_images(in_dir: Path) -> list[Path]:
        patterns = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff", "*.webp")
        paths: list[Path] = []
        for pattern in patterns:
            paths.extend(in_dir.glob(pattern))
        return sorted(paths)

iter_images: Callable[[Path], list[Path]] = _iter_images

logger = logging.getLogger(__name__)


@dataclass
class IngestionService:
    """
    Extraction pipeline:
      1) Preprocessing
      2) Bounding boxes
      3) BiRefNet per box crop
      4) Per-crop tag processing (cleanup -> normalization -> skeleton)
    Synthesis is deliberately not part of ingestion.
    """

    cfg: PipelineConfig
    run_root: Path
    artifacts: RunArtifactWriter
    show_progress: bool = True
    store_override: Any = None
    crop_sink: Any = None
    segmentation_source_loader: Any = None

    def __post_init__(self) -> None:
        self._batch_progress = False
        self.store = None
        self.processing_version = None
        self.photo_ids = []
        self.last_result = None
        if self.store_override is not None:
            from .database import processing_version
            self.store = self.store_override
            self.processing_version = processing_version(self.cfg)
        elif os.environ.get("DATABASE_URL"):
            logger.info("Database cache configured; connecting to extraction store")
            from .database import ExtractionStore, processing_version
            self.store = ExtractionStore(os.environ["DATABASE_URL"])
            self.processing_version = processing_version(self.cfg)
            logger.info("Database extraction store ready")
        else:
            if not self.cfg.debug:
                raise ValueError("Minimal ingestion requires DATABASE_URL. Enable debug for local-only diagnostic processing.")
            logger.info("Database cache disabled; outputs will be written to %s", self.run_root)
        self.preprocessing_stage = None
        self.proposal_stage = None
        self.segmentation_stage = None
        self.cleanup_stage = None
        self.normalization_stage = None
        self.skeleton_stage = None

    def _progress(self, *args, **kwargs):
        # PyCharm's Run console is often not a TTY. Don't silently hide bars there.
        # stderr preserves the worker's machine-readable stdout JSON contract.
        return tqdm(*args, disable=not self.show_progress, file=sys.stderr,
                    ascii=True, dynamic_ncols=True, mininterval=.2, **kwargs)

    def _initialize_stages(self) -> None:
        if self.preprocessing_stage is not None:
            return
        with self._progress(total=4, desc="Model setup", unit="stage",
                            position=1 if self._batch_progress else 0, leave=False) as progress:
            progress.set_postfix_str("Preprocessing", refresh=True)
            with timed_action(logger, "preprocessing stage initialization"):
                self.preprocessing_stage = PreprocessingStage(self.cfg.preprocessing)
            progress.update()
            progress.set_postfix_str("Detector + CLIP (loading/downloading)", refresh=True)
            with timed_action(logger, "detector and CLIP model loading"):
                self.proposal_stage = BoundingBoxStage(self.cfg.proposals)
            progress.update()
            progress.set_postfix_str("BiRefNet (loading/downloading)", refresh=True)
            with timed_action(logger, "BiRefNet model loading"):
                self.segmentation_stage = BiRefNetCropStage(self.cfg.birefnet)
                if self.cfg.clip_gate.enabled:
                    from .clip_gate import AdditionalClipGate
                    clip = self.proposal_stage._impl.clip_filter
                    if clip is None:
                        # If the earlier proposal CLIP filter is disabled, load just
                        # one CLIP instance for this gate, never a duplicate model.
                        from .clip_filter import ClipFilter
                        p = self.cfg.proposals
                        clip = ClipFilter(p.clip_model_id, p.clip_pos_texts, p.clip_neg_texts,
                            p.clip_pos_prob_threshold, p.clip_margin_over_neg, p.clip_crop_pad_frac,
                            p.clip_batch_size, revision=p.clip_revision, device=p.device)
                    self.segmentation_stage.pre_segmentation_gate = AdditionalClipGate(clip, self.cfg.clip_gate)
            progress.update()
            progress.set_postfix_str("Cleanup + normalization + skeleton", refresh=True)
            with timed_action(logger, "cleanup, normalization and skeleton stage initialization"):
                self.cleanup_stage = PostprocessingCleanupStage(self.cfg.postprocessing_cleanup)
                self.normalization_stage = NormalizationStage(self.cfg.normalization)
                self.skeleton_stage = SkeletonizationStage()
            progress.update()

    def run(self) -> list[int]:
        logger.info("Scanning for input images in %s", self.cfg.in_dir)
        image_paths = iter_images(self.cfg.in_dir)
        if not image_paths:
            logger.error("No input images found in %s", self.cfg.in_dir.resolve())
            raise SystemExit(f"No input images found in {self.cfg.in_dir.resolve()}")

        logger.info("Ingestion starting: %d images from %s; output=%s; debug=%s",
                    len(image_paths), self.cfg.in_dir, self.run_root, self.cfg.debug)

        start = len(self.photo_ids)
        cached = newly_processed = 0
        self._batch_progress = True
        try:
            with logging_redirect_tqdm(), timed_action(logger, "ingestion batch"), self._progress(
                    total=len(image_paths), desc="Ingestion", unit="image", position=0) as progress:
                for image_path in image_paths:
                    try:
                        self.process_image(image_path)
                    except Exception:
                        progress.set_postfix_str(f"Failed: {image_path.name[:32]}", refresh=True)
                        raise
                    if self.last_result and self.last_result.get("cache_hit"):
                        cached += 1
                    else:
                        newly_processed += 1
                    progress.set_postfix(cached=cached, new=newly_processed, refresh=False)
                    progress.update()
        finally:
            self._batch_progress = False
        return self.photo_ids[start:]

    def ingest_image(self, image_path: Path, *, image_id: str | None = None) -> dict:
        """Return a JSON-compatible handoff for a completed extraction."""
        self.process_image(image_path, image_id=image_id)
        return dict(self.last_result)

    def process_image(self, image_path: Path, *, image_id: str | None = None) -> Path | None:
        steps = self._process_image_steps(image_path, image_id=image_id, staged=False)
        while True:
            try:
                next(steps)
            except StopIteration as done:
                return done.value

    def process_image_steps(self, image_path: Path, *, image_id: str | None = None):
        """Yield the lane owning the next step; advance each image serially.

        Prepared services may share model stages, but only one GPU lane may
        advance detection/segmentation. Each image needs its own service/store.
        """
        return self._process_image_steps(image_path, image_id=image_id, staged=True)

    def _process_image_steps(self, image_path: Path, *, image_id=None, staged=False):
        """Extract one upload with the already-loaded detector and segmenter.

        Keep this pipeline instance alive in the upload worker. Weighted graph
        synthesis remains the separate batch/query step.
        """
        image_path = Path(image_path)
        self.last_result = None
        image_root = self.artifacts.image_root(image_id or image_path.stem)
        digest = None
        yield 'lookup'
        with (logging_redirect_tqdm() if self.show_progress else nullcontext()), timed_action(logger, f"image {image_path.name}"):
            try:
                original = image_path.read_bytes() if self.store else None
                if self.store is not None:
                    with timed_action(logger, f"cache lookup for {image_path.name}"):
                        digest = sha256(original).hexdigest()
                        if self.cfg.debug:
                            cached = self.store.load(digest, self.processing_version, original)
                        else:
                            cached = (({}, []) if self.store.has_extraction(digest, self.processing_version) else None) if self.segmentation_source_loader is None else None
                    if cached is not None:
                        photo_id = self.store.photo_id(digest)
                        self.store.record_source(photo_id, image_path)
                        self.photo_ids.append(photo_id)
                        if self.cfg.debug:
                            with timed_action(logger, f"restore cached masks for {image_path.name}"):
                                self.artifacts.restore_cached(image_root, image_path.stem, original, *cached)
                        logger.info("Reused finished PostgreSQL extraction: %s", image_path)
                        self.last_result = {"photo_id": photo_id, "content_sha256": digest,
                                            "processing_version": self.processing_version, "cache_hit": True,
                                            "output_dir": str(image_root) if self.cfg.debug else None}
                        return image_root if self.cfg.debug else None
                    if self.segmentation_source_loader is None:
                        self.store.ensure_photo(image_path, original)
                with timed_action(logger, f"clear previous masks for {image_path.name}"):
                    self.artifacts.clear_previous_masks(image_root, image_path.stem)
                yield 'setup'
                self._initialize_stages()
                with self._progress(total=5, desc=f"Extract {image_path.name[:24]}", unit="stage",
                                    position=1 if self._batch_progress else 0, leave=False) as progress:
                    if staged:
                        saved_digest = yield from self._run_one_steps(image_path, image_root,
                            progress=progress, original=original, digest=digest)
                    else:
                        saved_digest = self._run_one(image_path, image_root, progress=progress,
                            original=original, digest=digest)
                    if saved_digest is not None:
                        digest=saved_digest
            except Exception as exc:
                self.artifacts.write_error(image_root, f"{type(exc).__name__}: {exc}")
                if self.store is not None:
                    try:
                        self.store.record_error(image_path, digest, self.processing_version, f"{type(exc).__name__}: {exc}")
                    except Exception:
                        logger.exception("Could not persist ingestion error for %s", image_path)
                logger.exception("Image ingestion failed: %s", image_path)
                raise
        if self.store is not None:
            self.photo_ids.append(self.store.photo_id(digest))
        self.last_result = {"photo_id": self.photo_ids[-1] if self.store is not None else None,
                            "content_sha256": digest, "processing_version": self.processing_version,
                            "cache_hit": False, "output_dir": str(image_root) if self.cfg.debug else None}
        return image_root if self.cfg.debug else None

    @staticmethod
    def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
        inter = int(np.logical_and(a, b).sum())
        union = int(np.logical_or(a, b).sum())
        if union <= 0:
            return 0.0
        return float(inter) / float(union)

    def _dedup_segmentation_crops(
        self,
        prepared: list[dict[str, Any]],
        image_shape: tuple[int, int],
    ) -> list[dict[str, Any]]:
        if not prepared:
            return []
        if not bool(self.cfg.birefnet.enable_post_segmentation_dedup):
            return sorted(prepared, key=lambda x: int(x["crop"].index))

        h, w = image_shape
        max_iou_thr = float(np.clip(self.cfg.birefnet.post_dedup_max_iou, 0.0, 1.0))
        min_new_area_frac = float(np.clip(self.cfg.birefnet.post_dedup_min_new_area_fraction, 0.0, 1.0))

        ranked = sorted(
            prepared,
            key=lambda x: (-int(x["source_area_px"]), int(x["crop"].index)),
        )
        kept: list[dict[str, Any]] = []
        kept_full_masks: list[np.ndarray] = []
        accepted_union = np.zeros((h, w), dtype=bool)

        for cand in ranked:
            crop = cand["crop"]
            source_mask_u8 = cand["source_mask_u8"]
            x1, y1, x2, y2 = [int(round(v)) for v in crop.box_xyxy]
            x1 = max(0, min(x1, w))
            x2 = max(0, min(x2, w))
            y1 = max(0, min(y1, h))
            y2 = max(0, min(y2, h))
            mask_local = source_mask_u8 > 0
            source_area_px = int(mask_local.sum())
            if source_area_px <= 0:
                logger.info("Tag dedup: dropping empty crop index=%d", int(crop.index))
                continue

            full_mask = np.zeros((h, w), dtype=bool)
            target_h = max(0, y2 - y1)
            target_w = max(0, x2 - x1)
            if target_h <= 0 or target_w <= 0:
                logger.info("Tag dedup: dropping invalid crop bounds index=%d", int(crop.index))
                continue
            if mask_local.shape != (target_h,target_w):
                mask_local=cv2.resize(mask_local.astype(np.uint8),(target_w,target_h),interpolation=cv2.INTER_NEAREST)>0
                source_area_px=int(mask_local.sum())
            full_mask[y1:y2, x1:x2] = mask_local[:target_h, :target_w]

            new_area_px = int(np.logical_and(full_mask, np.logical_not(accepted_union)).sum())
            new_area_fraction = float(new_area_px) / float(max(1, source_area_px))

            best_iou = 0.0
            best_iou_index = -1
            contained_duplicate=None
            for kept_idx, kept_mask in enumerate(kept_full_masks):
                iou = self._mask_iou(full_mask, kept_mask)
                if iou > best_iou:
                    best_iou = iou
                    best_iou_index = int(kept[kept_idx]["crop"].index)
                other=kept[kept_idx]['crop']
                a=np.asarray(crop.box_xyxy,float)
                b=np.asarray(other.box_xyxy,float)
                box_inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
                aa=max(1,(a[2]-a[0])*(a[3]-a[1]));ba=max(1,(b[2]-b[0])*(b[3]-b[1]))
                box_containment=float(box_inter/min(aa,ba))
                box_ratio=float(max(aa,ba)/min(aa,ba))
                other_area=int(kept_mask.sum())
                overlap=float(np.logical_and(full_mask,kept_mask).sum()/max(1,min(source_area_px,other_area)))
                area_ratio=max(source_area_px,other_area)/max(1,min(source_area_px,other_area))
                if (box_containment>=.95 and box_ratio<=self.cfg.birefnet.post_dedup_containment_max_area_ratio
                        and area_ratio<=self.cfg.birefnet.post_dedup_containment_max_area_ratio
                        and overlap>=self.cfg.birefnet.post_dedup_containment_overlap
                        and iou>=self.cfg.birefnet.post_dedup_containment_min_iou):
                    contained_duplicate={'duplicate_of':int(other.index),'iou':iou,
                        'overlap_smaller':overlap,'box_containment':box_containment,'area_ratio':area_ratio}

            drop_for_iou = best_iou >= max_iou_thr
            drop_for_low_new_area = new_area_fraction < min_new_area_frac

            if drop_for_iou or drop_for_low_new_area or contained_duplicate is not None:
                cand['dedup_rejection']=contained_duplicate or {'duplicate_of':best_iou_index,'iou':best_iou,
                    'new_area_fraction':new_area_fraction}
                logger.info(
                    "Tag dedup: dropping crop index=%d area=%d new_area=%d new_frac=%.4f best_iou=%.4f best_iou_with=%d containment_match=%s",
                    int(crop.index),
                    source_area_px,
                    new_area_px,
                    new_area_fraction,
                    best_iou,
                    best_iou_index,
                    contained_duplicate is not None,
                )
                continue

            kept.append(cand)
            kept_full_masks.append(full_mask)
            accepted_union |= full_mask

        dropped_count = len(prepared) - len(kept)
        if dropped_count > 0:
            logger.info(
                "Tag dedup kept %d/%d candidates (dropped=%d, max_iou_thr=%.2f, min_new_area_frac=%.2f)",
                len(kept),
                len(prepared),
                dropped_count,
                max_iou_thr,
                min_new_area_frac,
            )

        return sorted(kept, key=lambda x: int(x["crop"].index))

    def _run_one(self, image_path: Path, image_root: Path, progress: Any = None,
                 original: bytes | None = None, digest: str | None = None) -> str | None:
        steps = self._run_one_steps(image_path, image_root, progress, original, digest)
        while True:
            try:
                next(steps)
            except StopIteration as done:
                return done.value

    def _run_one_steps(self, image_path: Path, image_root: Path, progress: Any = None,
                       original: bytes | None = None, digest: str | None = None):
        yield 'prepare'
        if progress is not None:
            progress.set_postfix_str("Preprocessing", refresh=True)
        with timed_action(logger, f"preprocess {image_path.name}"):
            image = np.array(Image.open(BytesIO(original) if original is not None else image_path).convert("RGB"), dtype=np.uint8)
            pre = self.preprocessing_stage.run(image, export_features=self.cfg.debug)
            ctx = ImageContext(
                source_path=image_path,
                stem=image_path.stem,
                input_rgb=image,
                preprocessed_rgb=pre.image_rgb,
                preproc_steps=pre.applied_steps,
                preproc_features=pre.features,
            )
            self.artifacts.write_preprocessing(image_root, ctx)
        if progress is not None:
            progress.update()
            progress.set_postfix_str("Detecting", refresh=True)

        yield 'detect'
        with timed_action(logger, f"detect proposals for {image_path.name}"):
            proposals = self.proposal_stage.run(ctx.preprocessed_rgb)
            self.artifacts.write_proposals(image_root, ctx, proposals)
            if self.crop_sink is not None and self.segmentation_source_loader is None:
                h, w = ctx.preprocessed_rgb.shape[:2]
                sx, sy = ctx.input_rgb.shape[1]/w, ctx.input_rgb.shape[0]/h
                for index, box in enumerate(proposals.boxes_xyxy):
                    x1, y1 = max(0, int(np.floor(box[0]*sx))), max(0, int(np.floor(box[1]*sy)))
                    x2, y2 = min(ctx.input_rgb.shape[1], int(np.ceil(box[2]*sx))), min(ctx.input_rgb.shape[0], int(np.ceil(box[3]*sy)))
                    if x2 > x1 and y2 > y1:
                        self.crop_sink(index, ctx.input_rgb[y1:y2, x1:x2], {
                            "box_xyxy": [float(v) for v in box], "source_box_xyxy": [x1,y1,x2,y2],
                            "score": float(proposals.scores[index]), "coordinate_space": "preprocessed_pixels"})
        logger.info("Detector found %d proposals for %s", len(proposals.boxes_xyxy), image_path.name)
        yield 'source'
        native_source = None
        if self.segmentation_source_loader is not None and len(proposals.boxes_xyxy):
            with timed_action(logger,"fetch highest-resolution segmentation source"):
                original=self.segmentation_source_loader()
                with Image.open(BytesIO(original)) as high:
                    native_source=np.array(high.convert('RGB'),dtype=np.uint8)
                ah,aw=ctx.input_rgb.shape[:2]
                sh,sw=native_source.shape[:2]
                if abs((sw/sh)/(aw/ah)-1)>.01 or sw<aw or sh<ah:
                    raise ValueError('Original/analysis image dimensions do not align; refusing unsafe crop mapping')
                digest=sha256(original).hexdigest()
                ctx=ImageContext(ctx.source_path,ctx.stem,native_source,ctx.preprocessed_rgb,ctx.preproc_steps,ctx.preproc_features)
                logger.info('Native source %dx%d; detector canvas %dx%d; no source upscaling',sw,sh,ctx.preprocessed_rgb.shape[1],ctx.preprocessed_rgb.shape[0])
        if progress is not None:
            progress.update()
            progress.set_postfix_str("Segmenting", refresh=True)

        yield 'segment'
        with timed_action(logger, f"segment {len(proposals.boxes_xyxy)} crops for {image_path.name}"):
            kwargs = {} if native_source is None else dict(crop_source_rgb=native_source, crop_callback=self.crop_sink)
            if isinstance(self.segmentation_stage, BiRefNetCropStage):
                # Per-crop: BiRefNet forwards stay on the GPU stage; mask evaluation
                # yields 'evaluate' so staged workers run it on a CPU thread.
                seg_raw = yield from self.segmentation_stage.run_steps(ctx.preprocessed_rgb, proposals, **kwargs)
            else:
                seg_raw = self.segmentation_stage.run(ctx.preprocessed_rgb, proposals, **kwargs)
            self.artifacts.write_segmentation(image_root, ctx, seg_raw)
        if progress is not None:
            progress.update()
            progress.set_postfix_str("Processing tags", refresh=True)

        yield 'finish'
        tag_summaries: list[dict] = []
        stored_masks = []
        strict_threshold = float(self.cfg.birefnet.threshold)
        prepared_candidates: list[dict[str, Any]] = []
        logger.info("Starting tag mask preparation for %s (%d crops)", image_path.name, len(seg_raw.crops))
        for crop in self._progress(seg_raw.crops, desc="Prepare masks", unit="crop",
                                   position=2 if self._batch_progress else 1, leave=False):
            if not np.any(crop.mask_u8):
                continue
            prob_primary_u8 = ((crop.prob_map >= strict_threshold).astype(np.uint8) * 255)
            # A stable fallback can be at a different threshold. The selected
            # mask is authoritative; rethresholding at 0.5 discards that choice.
            if np.array_equal(prob_primary_u8, crop.mask_u8):
                source_mask_u8 = prob_primary_u8
                source_mode = "prob_threshold_primary"
                fallback_used = False
            else:
                source_mask_u8 = crop.mask_u8
                source_mode = "segmentation_mask_fallback"
                fallback_used = True

            source_info = {
                "mode": source_mode,
                "fallback_used": bool(fallback_used),
                "strict_threshold": float(strict_threshold),
                "prob_primary_area_px": int((prob_primary_u8 > 0).sum()),
                "segmentation_mask_area_px": int((crop.mask_u8 > 0).sum()),
                "source_area_px": int((source_mask_u8 > 0).sum()),
            }

            prepared_candidates.append(
                {
                    "crop": crop,
                    "source_mask_u8": source_mask_u8,
                    "source_mode": source_mode,
                    "fallback_used": bool(fallback_used),
                    "source_info": source_info,
                    "source_area_px": int((source_mask_u8 > 0).sum()),
                }
            )

        # Reject invalid masks before overlap deduplication. A large filled-wall
        # mask could otherwise suppress the actual tag's smaller valid mask.
        logger.info("Finished mask preparation for %s: %d nonempty masks", image_path.name, len(prepared_candidates))
        logger.info("Starting cleanup and normalization for %s (%d masks)", image_path.name, len(prepared_candidates))
        quality_candidates: list[dict[str, Any]] = []
        for item in self._progress(prepared_candidates, desc="Filter tags", unit="tag",
                                   position=2 if self._batch_progress else 1, leave=False):
            crop = item["crop"]
            source_mask_u8 = item["source_mask_u8"]
            source_mode = str(item["source_mode"])
            fallback_used = bool(item["fallback_used"])

            cleaned_mask_u8, cleanup_debug = self.cleanup_stage.run_mask(source_mask_u8)
            norm = self.normalization_stage.run(cleaned_mask_u8)
            quality = evaluate_tag_mask_quality(norm.normalized_mask_u8,
                reject_solid_objects=self.cfg.birefnet.reject_solid_object_masks,
                solid_min_solidity=self.cfg.birefnet.solid_min_solidity,
                solid_min_area_fraction=self.cfg.birefnet.solid_min_area_fraction)
            if bool(quality.get("rejected", False)):
                qm = quality.get("metrics", {})
                logger.warning(
                    "Tag rejected by mask quality gate: image=%s index=%d reasons=%s fill=%.4f components=%d holes=%d circularity=%.4f",
                    ctx.stem,
                    int(crop.index),
                    ",".join([str(x) for x in quality.get("reasons", [])]),
                    float(qm.get("bbox_fill_ratio", 0.0)),
                    int(qm.get("component_count", 0)),
                    int(qm.get("hole_count", 0)),
                    float(qm.get("circularity", 0.0)),
                )
                tag_summaries.append(
                    {
                        "index": int(crop.index),
                        "box_xyxy": [float(v) for v in crop.box_xyxy],
                        "source_mode": source_mode,
                        "fallback_used": bool(fallback_used),
                        "source_area_px": int((source_mask_u8 > 0).sum()),
                        "cleanup_area_px": int((cleaned_mask_u8 > 0).sum()),
                        "normalized_area_px": int((norm.normalized_mask_u8 > 0).sum()),
                        "rejected": True,
                        "reject_reasons": list(quality.get("reasons", [])),
                        "reject_metrics": dict(qm),
                    }
                )
                continue
            item["cleaned_mask_u8"] = cleaned_mask_u8
            item["cleanup_debug"] = cleanup_debug
            item["norm"] = norm
            quality_candidates.append(item)

        logger.info("Finished cleanup and normalization for %s: %d valid masks", image_path.name, len(quality_candidates))
        with timed_action(logger, f"deduplicate tag masks for {image_path.name}"):
            deduped_candidates = self._dedup_segmentation_crops(
                prepared=quality_candidates,
                image_shape=ctx.preprocessed_rgb.shape[:2],
            )
        for item in quality_candidates:
            if 'dedup_rejection' in item:
                crop=item['crop']
                tag_summaries.append({'index':int(crop.index),'box_xyxy':[float(v) for v in crop.box_xyxy],
                    'rejected':True,'reject_reasons':['same_image_duplicate'],'dedup_evidence':item['dedup_rejection']})
        logger.info("Starting skeletonization and tag writes for %s (%d tags)", image_path.name, len(deduped_candidates))
        original_aligned = None
        for item in self._progress(deduped_candidates, desc="Write tags", unit="tag",
                                   position=2 if self._batch_progress else 1, leave=False):
            crop = item["crop"]
            source_mask_u8 = item["source_mask_u8"]
            source_mode = str(item["source_mode"])
            fallback_used = bool(item["fallback_used"])
            source_info = dict(item["source_info"])
            cleaned_mask_u8 = item["cleaned_mask_u8"]
            cleanup_debug = item["cleanup_debug"]
            norm = item["norm"]
            if getattr(crop,'source_box_xyxy',None) is not None:
                original_crop=crop.crop_rgb
                source_scale=1.0
            else:
                if original_aligned is None:
                    original_aligned = cv2.resize(ctx.input_rgb, (ctx.preprocessed_rgb.shape[1], ctx.preprocessed_rgb.shape[0]),
                                                  interpolation=cv2.INTER_AREA if ctx.input_rgb.shape[0] > ctx.preprocessed_rgb.shape[0]
                                                  else cv2.INTER_LINEAR)
                x1, y1, x2, y2 = [int(round(v)) for v in crop.box_xyxy]
                original_crop = original_aligned[y1:y2, x1:x2]
                source_scale = (ctx.input_rgb.shape[0] / ctx.preprocessed_rgb.shape[0]
                                + ctx.input_rgb.shape[1] / ctx.preprocessed_rgb.shape[1]) / 2.0
            metrics = measure_tag(cleaned_mask_u8, original_crop)
            # Measurements remain comparable when preprocessing resizes images.
            if metrics["average_stroke_width_px"] is not None:
                metrics["average_stroke_width_px"] = round(metrics["average_stroke_width_px"] * source_scale, 2)
            skeleton_mask_u8, skeleton_meta = self.skeleton_stage.run(norm.normalized_mask_u8)
            if self.store is not None:
                from .database import StoredMask
                stored_masks.append(StoredMask.from_arrays(
                    int(crop.index), [float(v) for v in crop.box_xyxy], cleaned_mask_u8,
                    norm.normalized_mask_u8, skeleton_mask_u8, metrics))
            self.artifacts.write_tag_result(
                image_root=image_root,
                ctx=ctx,
                crop=crop,
                source_mask_u8=source_mask_u8,
                source_info=source_info,
                cleaned_mask_u8=cleaned_mask_u8,
                cleanup_debug=cleanup_debug,
                norm=norm,
                skeleton_mask_u8=skeleton_mask_u8,
                skeleton_meta=skeleton_meta,
                metrics=metrics,
            )
            tag_summaries.append(
                {
                    "index": int(crop.index),
                    "box_xyxy": [float(v) for v in crop.box_xyxy],
                    "source_mode": source_mode,
                    "fallback_used": bool(fallback_used),
                    "source_area_px": int((source_mask_u8 > 0).sum()),
                    "cleanup_area_px": int((cleaned_mask_u8 > 0).sum()),
                    "normalized_area_px": int((norm.normalized_mask_u8 > 0).sum()),
                        "rejected": False,
                        "source": source_info,
                        "cleanup": cleanup_debug,
                        "normalization": norm.debug,
                        "skeleton": skeleton_meta,
                        **metrics,
                }
            )
        logger.info("Finished skeletonization and tag writes for %s: %d tags", image_path.name, len(deduped_candidates))
        if progress is not None:
            progress.update()
            progress.set_postfix_str("Saving results", refresh=True)
        with timed_action(logger, f"save tag summary for {image_path.name}"):
            self.artifacts.write_tag_summary(image_root, ctx, tag_summaries)
        if self.store is not None:
            from .database import extraction_config
            with timed_action(logger, f"persist masks for {image_path.name}"):
                self.store.save(digest, self.processing_version, image_path, original,
                                {"tag_count": len(tag_summaries), "tags": tag_summaries,
                                  "geometry": {"original_size": [int(ctx.input_rgb.shape[1]), int(ctx.input_rgb.shape[0])],
                                               "analysis_size": [int(image.shape[1]), int(image.shape[0])],
                                               "preprocessed_size": [int(ctx.preprocessed_rgb.shape[1]), int(ctx.preprocessed_rgb.shape[0])],
                                               "segmentation_crop_space": "source_pixels" if native_source is not None else "preprocessed_pixels",
                                               "highest_resolution_source_loaded": native_source is not None,
                                              "box_coordinate_space": "preprocessed_pixels",
                                              "exif_orientation_applied": False},
                                  "clip_gate": getattr(seg_raw, 'debug', {}).get('clip_gate', {'enabled': False}),
                                  "proposals": {"backend": proposals.backend,
                                               "boxes_xyxy": proposals.boxes_xyxy.tolist(),
                                               "scores": proposals.scores.tolist(), "labels": list(proposals.labels)}}, stored_masks,
                                config=extraction_config(self.cfg))
        if progress is not None:
            progress.update()
            progress.set_postfix_str("Saved", refresh=True)
        return digest

