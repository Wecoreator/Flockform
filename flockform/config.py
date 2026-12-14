from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import yaml

# Semantic-gate recipe. Part of the extraction identity (see storage.database.extraction_config).
POSITIVE_TEXTS = (
    'a close-up photo of a handwritten graffiti tag',
    'a photo of spray-painted graffiti lettering on a wall',
    'a photo of graffiti ink strokes',
    'a photo of a painted graffiti piece',
)
NEGATIVE_TEXTS = (
    'a photo of a trash can or garbage bin',
    'a photo of metal bollards and poles',
    'a photo of a metal railing or fence',
    'a photo of a park or street scene without graffiti',
    'a photo of a blank wall without graffiti',
    'a photo of a traffic sign',
    'a photo of trees and vegetation',
    'a photo of litter or a discarded object',
    'a photo of an electrical panel or utility box',
    'a photo of printed text on a manufactured sign',
    'a photo of a plain painted solid surface',
)


@dataclass(frozen=True)
class GateConfig:
    enabled: bool = False
    minimum_similarity: float = .20
    minimum_margin: float = .02
    batch_size: int = 8
    allow_blank_wall_margin_override: bool = False
    additional_negative_texts: tuple[str, ...] = ()
    # Hard negatives: recognisable non-graffiti objects. Unlike the negatives above (which only
    # need to come close to the best positive), a hard negative rejects a crop only when it beats
    # the best positive by more than hard_negative_margin, so broad prompts such as "a person"
    # do not cost real tags. Tuned on the stored Berlin crops; see docs/ALGORITHM.md.
    hard_negative_texts: tuple[str, ...] = ()
    hard_negative_margin: float = .02

    def __post_init__(self):
        if self.batch_size < 1 or not -1 <= self.minimum_similarity <= 1 or not 0 <= self.minimum_margin <= 2:
            raise ValueError('Invalid CLIP gate thresholds/batch size')
        if not 0 <= self.hard_negative_margin <= 2:
            raise ValueError('Invalid CLIP gate hard_negative_margin')


# Tuned hard negatives (pedestrians, painted bike-lane symbols). Not a default of the gate:
# adding them changes processing_version, so a config opts in by listing them under
# clip_gate.hard_negative_texts. `flockform-crawl regate` falls back to them.
RECOMMENDED_HARD_NEGATIVE_TEXTS = (
    'a photo of a person',
    'a photo of a white bicycle pictogram on asphalt',
)


def default_clip_gate_config() -> GateConfig:
    return GateConfig(enabled=True, allow_blank_wall_margin_override=True,
        additional_negative_texts=('a photo of a street or bicycle track',))


def _resolve_path(base_dir: Path, raw_path: str) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return (base_dir / path).resolve()


def _json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


DEVICE_PATTERN = re.compile(r"auto|cpu|cuda(:\d+)?")
STROKE_WIDTH_RANGE = (2, 24)


def _parse_render_style(value: Any) -> str:
    if value not in ("piece", "flat"):
        raise ValueError("average_tag_weighted_graph.render_style must be 'piece' or 'flat'")
    return value


def _parse_width_threshold(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
        raise ValueError(f"average_tag_weighted_graph.{name} must be a positive number")
    return float(value)


def _parse_stroke_width(value: Any) -> int | str:
    if isinstance(value, str) and value.strip().lower() == "auto":
        return "auto"
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError("average_tag_weighted_graph.stroke_width must be 'auto' or an integer")
    try:
        width = int(value)
    except ValueError:
        raise ValueError("average_tag_weighted_graph.stroke_width must be 'auto' or an integer") from None
    if not STROKE_WIDTH_RANGE[0] <= width <= STROKE_WIDTH_RANGE[1]:
        raise ValueError("average_tag_weighted_graph.stroke_width must be 'auto' or in "
                         f"[{STROKE_WIDTH_RANGE[0]}, {STROKE_WIDTH_RANGE[1]}]")
    return width


def _load_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


@dataclass(frozen=True)
class PreprocessingStageConfig:
    preset: str = "clahe_illumination_denoise"
    extra_steps: list[str] = field(default_factory=list)
    export_features: list[str] = field(default_factory=lambda: ["rgb", "lab", "hsv"])
    resize_long_side: int = 1024
    allow_upscale: bool = False
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: int = 8
    illumination_blur_sigma: float = 35.0
    denoise_strength: int = 7
    illumination_downsample: int = 1


@dataclass(frozen=True)
class ProposalStageConfig:
    device: str = "auto"
    text_prompt: str = "graffiti. graffiti tag."
    box_threshold: float = 0.20
    text_threshold: float = 0.20
    gdino_model_id: str = "IDEA-Research/grounding-dino-tiny"
    gdino_revision: str = "a2bb814dd30d776dcf7e30523b00659f4f141c71"
    gdino_use_fast: bool = False

    early_reject_use_geometry: bool = True
    early_reject_max_aspect_ratio: float = 10.0
    early_reject_min_area_px: int = 64

    use_clip_filter: bool = True
    clip_model_id: str = "openai/clip-vit-base-patch32"
    clip_revision: str = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
    clip_pos_texts: list[str] = field(default_factory=lambda: ["graffiti"])
    clip_neg_texts: list[str] = field(default_factory=lambda: ["plain wall"])
    clip_pos_prob_threshold: float = 0.35
    clip_margin_over_neg: float = 0.05
    clip_crop_pad_frac: float = 0.08
    clip_batch_size: int = 8

    nms_iou_threshold: float = 0.60
    min_score_for_selection: float = 0.20
    keep_topk: int = 4
    huge_area_frac: float = 0.85
    area_penalty_alpha: float = 0.35
    huge_fallback_max_fragment_area_frac: float = 0.12

    use_containment_suppress: bool = True
    contain_thr: float = 0.92
    area_ratio_thr: float = 1.7
    score_margin: float = 0.03
    clip_delta_thr: float = 0.03

    drop_edge_cutoff: bool = True
    edge_margin_frac: float = 0.01
    edge_drop_max_area_frac: float = 0.08
    edge_drop_min_side_frac: float = 0.10


@dataclass(frozen=True)
class BiRefNetStageConfig:
    model_id: str = "ZhengPeng7/BiRefNet"
    model_revision: str = "e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4"
    device: str = "auto"
    threshold: float = 0.50
    inference_base_size: int = 1024
    inference_higher_size: int = 1280
    fast_path_enabled: bool = False
    fast_path_size: int = 512
    fast_path_dense_area_fraction: float = 0.30
    fallback_thresholds: list[float] = field(default_factory=lambda: [0.45, 0.40, 0.55, 0.60])
    min_mask_area_fraction: float = 0.0005
    max_mask_area_fraction: float = 0.80
    max_component_count: int = 40
    min_largest_component_fraction: float = 0.35
    min_mean_fg_prob: float = 0.55
    boundary_iou_delta: float = 0.02
    min_boundary_iou: float = 0.55
    min_stability_iou_same_resolution: float = 0.50
    min_stability_iou_cross_resolution: float = 0.45
    enable_soft_topology_accept: bool = True
    soft_accept_min_mean_fg_prob: float = 0.90
    soft_accept_min_boundary_iou: float = 0.90
    soft_accept_min_area_fraction: float = 0.01
    enable_fragment_relax: bool = True
    fragment_relax_min_components: int = 10
    fragment_relax_min_mean_fg_prob: float = 0.90
    fragment_relax_min_largest_component_fraction: float = 0.22
    size_multiple: int = 32
    crop_padding_frac: float = 0.10
    enable_post_segmentation_dedup: bool = True
    post_dedup_max_iou: float = 0.90
    post_dedup_min_new_area_fraction: float = 0.08
    reject_solid_object_masks: bool = True
    solid_min_solidity: float = 0.80
    solid_min_area_fraction: float = 0.80
    post_dedup_containment_overlap: float = 0.80
    post_dedup_containment_min_iou: float = 0.50
    post_dedup_containment_max_area_ratio: float = 2.50
    save_probability_npy: bool = True
    save_probability_png: bool = True
    save_per_crop_outputs: bool = True


@dataclass(frozen=True)
class PostprocessingCleanupConfig:
    enabled: bool = True
    remove_small_blobs: bool = True
    min_blob_area_px: int = 64
    fill_small_holes: bool = True
    max_hole_area_px: int = 64
    min_hole_compactness: float = 0.20
    max_hole_aspect_ratio: float = 3.50
    smooth_boundary: bool = False
    smooth_mode: str = "distance"
    smooth_distance_sigma: float = 1.0
    smooth_kernel_size: int = 3
    smooth_iterations: int = 1
    max_area_growth_ratio: float = 0.15
    max_area_shrink_ratio: float = 0.35


@dataclass(frozen=True)
class NormalizationConfig:
    enabled: bool = True
    canvas_size: int = 512
    padding_px: int = 24
    rotate_by_pca_major_axis: bool = True
    major_axis_target_degrees: float = 0.0
    allow_180_flip: bool = False
    max_abs_rotation_degrees: float = 0.0
    rotation_penalty_quadratic: float = 0.02
    uncertainty_gate_enabled: bool = True
    uncertainty_min_pca_confidence: float = 0.30
    resolve_180_flip: bool = True
    flip_margin: float = 0.06
    flip_min_confidence: float = 0.12
    flip_profile_bins: int = 64
    flip_heuristic_weight: float = 1.0
    flip_template_weight: float = 1.0
    flip_template_profile: list[float] = field(default_factory=list)
    center_by_centroid: bool = True
    allow_upscale: bool = True
    antialias_downscale: bool = True
    downscale_blur_strength: float = 0.8
    output_threshold: float = 0.5


@dataclass(frozen=True)
class AverageTagWeightedGraphConfig:
    enabled: bool = True
    sample_count: int = 50
    canvas_size: int = 512
    out_dir_name: str = "average_tag_weighted_graph"
    selection_seed: int = 17
    distance_scale_km: float = 1.0
    distance_weight_floor: float = 0.15
    seam_gap_px: int = 24
    min_detached_length_px: float = 90.0
    max_components: int = 8
    detached_clearance_px: int = 6
    # "auto" measures the stroke width of the selected tags (location-weighted median);
    # an integer forces that rendered width in canvas pixels.
    stroke_width: int | str = "auto"
    # "piece" renders a graffiti throw-up or outlined handstyle in colour; "flat" is the plain
    # one-colour transparent tag.
    render_style: str = "piece"
    # Piece style by the location-weighted median stroke width (canvas px): below tag_max_width_px
    # a single-ink tag, below piece_min_width_px an outlined handstyle, otherwise a throw-up.
    tag_max_width_px: float = 14.0
    piece_min_width_px: float = 24.0


@dataclass(frozen=True)
class PipelineConfig:
    runs_root: Path
    run_name: Optional[str]
    debug: bool
    preprocessing: PreprocessingStageConfig
    proposals: ProposalStageConfig
    birefnet: BiRefNetStageConfig
    postprocessing_cleanup: PostprocessingCleanupConfig
    normalization: NormalizationConfig
    average_tag_weighted_graph: AverageTagWeightedGraphConfig
    clip_gate: GateConfig = field(default_factory=default_clip_gate_config)

    def resolved_run_name(self) -> str:
        return self.run_name or datetime.now().strftime("%Y%m%d_%H%M%S")


def _require_supported(pre: PreprocessingStageConfig, norm: NormalizationConfig,
                       post: PostprocessingCleanupConfig) -> None:
    """Fields kept only because they are part of the extraction identity accept one value.

    Experimental alternatives were removed from the pipeline; a config asking for one fails
    loudly instead of being silently ignored.
    """
    if pre.preset != "clahe_illumination_denoise" or pre.extra_steps:
        raise ValueError("preprocessing supports only preset 'clahe_illumination_denoise' without extra_steps")
    if norm.allow_180_flip:
        raise ValueError("normalization.allow_180_flip is not supported (use resolve_180_flip)")
    if norm.flip_template_profile:
        raise ValueError("normalization.flip_template_profile is not supported; it must be empty")
    if post.smooth_mode != "distance":
        raise ValueError("postprocessing_cleanup.smooth_mode must be 'distance'")


def load_pipeline_config(config_path: Path, *, environment_overrides: bool = True) -> tuple[PipelineConfig, dict[str, Any]]:
    raw = _load_yaml(config_path)
    base_dir = config_path.parent

    pre_raw = raw.get("preprocessing", {}) or {}
    proposal_raw = raw.get("proposals", {}) or {}
    birefnet_raw = raw.get("birefnet", {}) or {}
    post_raw = raw.get("postprocessing_cleanup", {}) or {}
    norm_raw = raw.get("normalization", {}) or {}
    avg_graph_raw = raw.get("average_tag_weighted_graph", {}) or {}

    pre_cfg = PreprocessingStageConfig(
        preset=str(pre_raw.get("preset", "clahe_illumination_denoise")),
        extra_steps=list(pre_raw.get("extra_steps", [])),
        export_features=list(pre_raw.get("export_features", ["rgb", "lab", "hsv"])),
        resize_long_side=int(pre_raw.get("resize_long_side", 1024)),
        allow_upscale=bool(pre_raw.get("allow_upscale", False)),
        clahe_clip_limit=float(pre_raw.get("clahe_clip_limit", 2.0)),
        clahe_tile_grid_size=int(pre_raw.get("clahe_tile_grid_size", 8)),
        illumination_blur_sigma=float(pre_raw.get("illumination_blur_sigma", 35.0)),
        denoise_strength=int(pre_raw.get("denoise_strength", 7)),
        illumination_downsample=int(pre_raw.get("illumination_downsample", 1)),
    )

    proposal_cfg = ProposalStageConfig(
        device=str(proposal_raw.get("device", "auto")),
        text_prompt=str(proposal_raw.get("text_prompt", "graffiti. graffiti tag.")),
        box_threshold=float(proposal_raw.get("box_threshold", 0.20)),
        text_threshold=float(proposal_raw.get("text_threshold", 0.20)),
        gdino_model_id=str(proposal_raw.get("gdino_model_id", "IDEA-Research/grounding-dino-tiny")),
        gdino_revision=str(proposal_raw.get("gdino_revision", ProposalStageConfig.gdino_revision)),
        gdino_use_fast=bool(proposal_raw.get("gdino_use_fast", False)),
        early_reject_use_geometry=bool(proposal_raw.get("early_reject_use_geometry", True)),
        early_reject_max_aspect_ratio=float(proposal_raw.get("early_reject_max_aspect_ratio", 10.0)),
        early_reject_min_area_px=int(proposal_raw.get("early_reject_min_area_px", 64)),
        use_clip_filter=bool(proposal_raw.get("use_clip_filter", True)),
        clip_model_id=str(proposal_raw.get("clip_model_id", "openai/clip-vit-base-patch32")),
        clip_revision=str(proposal_raw.get("clip_revision", ProposalStageConfig.clip_revision)),
        clip_pos_texts=list(proposal_raw.get("clip_pos_texts", ["graffiti"])),
        clip_neg_texts=list(proposal_raw.get("clip_neg_texts", ["plain wall"])),
        clip_pos_prob_threshold=float(proposal_raw.get("clip_pos_prob_threshold", 0.35)),
        clip_margin_over_neg=float(proposal_raw.get("clip_margin_over_neg", 0.05)),
        clip_crop_pad_frac=float(proposal_raw.get("clip_crop_pad_frac", 0.08)),
        clip_batch_size=int(proposal_raw.get("clip_batch_size", 8)),
        nms_iou_threshold=float(proposal_raw.get("nms_iou_threshold", 0.60)),
        min_score_for_selection=float(proposal_raw.get("min_score_for_selection", 0.20)),
        keep_topk=int(proposal_raw.get("keep_topk", 4)),
        huge_area_frac=float(proposal_raw.get("huge_area_frac", 0.85)),
        area_penalty_alpha=float(proposal_raw.get("area_penalty_alpha", 0.35)),
        huge_fallback_max_fragment_area_frac=float(proposal_raw.get("huge_fallback_max_fragment_area_frac", 0.12)),
        use_containment_suppress=bool(proposal_raw.get("use_containment_suppress", True)),
        contain_thr=float(proposal_raw.get("contain_thr", 0.92)),
        area_ratio_thr=float(proposal_raw.get("area_ratio_thr", 1.7)),
        score_margin=float(proposal_raw.get("score_margin", 0.03)),
        clip_delta_thr=float(proposal_raw.get("clip_delta_thr", 0.03)),
        drop_edge_cutoff=bool(proposal_raw.get("drop_edge_cutoff", True)),
        edge_margin_frac=float(proposal_raw.get("edge_margin_frac", 0.01)),
        edge_drop_max_area_frac=float(proposal_raw.get("edge_drop_max_area_frac", 0.08)),
        edge_drop_min_side_frac=float(proposal_raw.get("edge_drop_min_side_frac", 0.10)),
    )

    fallback_thresholds_raw = birefnet_raw.get("fallback_thresholds", [0.45, 0.40, 0.55, 0.60])
    if isinstance(fallback_thresholds_raw, (list, tuple)):
        fallback_thresholds = [float(x) for x in fallback_thresholds_raw]
    else:
        fallback_thresholds = [float(fallback_thresholds_raw)]

    birefnet_cfg = BiRefNetStageConfig(
        model_id=os.getenv("BIREFNET_MODEL_ID", str(birefnet_raw.get("model_id", "ZhengPeng7/BiRefNet"))) if environment_overrides else str(birefnet_raw.get("model_id", "ZhengPeng7/BiRefNet")),
        model_revision=os.getenv("BIREFNET_MODEL_REVISION", str(birefnet_raw.get("model_revision", BiRefNetStageConfig.model_revision))) if environment_overrides else str(birefnet_raw.get("model_revision", BiRefNetStageConfig.model_revision)),
        device=os.getenv("BIREFNET_DEVICE", str(birefnet_raw.get("device", "auto"))) if environment_overrides else str(birefnet_raw.get("device", "auto")),
        threshold=float(birefnet_raw.get("threshold", 0.50)),
        inference_base_size=int(birefnet_raw.get("inference_base_size", 1024)),
        inference_higher_size=int(birefnet_raw.get("inference_higher_size", 1280)),
        fast_path_enabled=bool(birefnet_raw.get("fast_path_enabled", False)),
        fast_path_size=int(birefnet_raw.get("fast_path_size", 512)),
        fast_path_dense_area_fraction=float(birefnet_raw.get("fast_path_dense_area_fraction", 0.30)),
        fallback_thresholds=fallback_thresholds,
        min_mask_area_fraction=float(birefnet_raw.get("min_mask_area_fraction", 0.0005)),
        max_mask_area_fraction=float(birefnet_raw.get("max_mask_area_fraction", 0.80)),
        max_component_count=int(birefnet_raw.get("max_component_count", 40)),
        min_largest_component_fraction=float(birefnet_raw.get("min_largest_component_fraction", 0.35)),
        min_mean_fg_prob=float(birefnet_raw.get("min_mean_fg_prob", 0.55)),
        boundary_iou_delta=float(birefnet_raw.get("boundary_iou_delta", 0.02)),
        min_boundary_iou=float(birefnet_raw.get("min_boundary_iou", 0.55)),
        min_stability_iou_same_resolution=float(
            birefnet_raw.get("min_stability_iou_same_resolution", 0.50)
        ),
        min_stability_iou_cross_resolution=float(
            birefnet_raw.get("min_stability_iou_cross_resolution", 0.45)
        ),
        enable_soft_topology_accept=bool(
            birefnet_raw.get("enable_soft_topology_accept", True)
        ),
        soft_accept_min_mean_fg_prob=float(
            birefnet_raw.get("soft_accept_min_mean_fg_prob", 0.90)
        ),
        soft_accept_min_boundary_iou=float(
            birefnet_raw.get("soft_accept_min_boundary_iou", 0.90)
        ),
        soft_accept_min_area_fraction=float(
            birefnet_raw.get("soft_accept_min_area_fraction", 0.01)
        ),
        enable_fragment_relax=bool(
            birefnet_raw.get("enable_fragment_relax", True)
        ),
        fragment_relax_min_components=int(
            birefnet_raw.get("fragment_relax_min_components", 10)
        ),
        fragment_relax_min_mean_fg_prob=float(
            birefnet_raw.get("fragment_relax_min_mean_fg_prob", 0.90)
        ),
        fragment_relax_min_largest_component_fraction=float(
            birefnet_raw.get("fragment_relax_min_largest_component_fraction", 0.22)
        ),
        size_multiple=int(birefnet_raw.get("size_multiple", 32)),
        crop_padding_frac=float(birefnet_raw.get("crop_padding_frac", 0.10)),
        enable_post_segmentation_dedup=bool(
            birefnet_raw.get("enable_post_segmentation_dedup", True)
        ),
        post_dedup_max_iou=float(birefnet_raw.get("post_dedup_max_iou", 0.90)),
        post_dedup_min_new_area_fraction=float(
            birefnet_raw.get("post_dedup_min_new_area_fraction", 0.08)
        ),
        save_probability_npy=bool(birefnet_raw.get("save_probability_npy", True)),
        reject_solid_object_masks=bool(birefnet_raw.get('reject_solid_object_masks',True)),
        solid_min_solidity=float(birefnet_raw.get('solid_min_solidity',.80)),
        solid_min_area_fraction=float(birefnet_raw.get('solid_min_area_fraction',.80)),
        post_dedup_containment_overlap=float(birefnet_raw.get('post_dedup_containment_overlap',.80)),
        post_dedup_containment_min_iou=float(birefnet_raw.get('post_dedup_containment_min_iou',.50)),
        post_dedup_containment_max_area_ratio=float(birefnet_raw.get('post_dedup_containment_max_area_ratio',2.50)),
        save_probability_png=bool(birefnet_raw.get("save_probability_png", True)),
        save_per_crop_outputs=bool(birefnet_raw.get("save_per_crop_outputs", True)),
    )
    for model_id, default_id, revision, explicit in (
        (proposal_cfg.gdino_model_id, ProposalStageConfig.gdino_model_id, proposal_cfg.gdino_revision, "gdino_revision" in proposal_raw),
        (proposal_cfg.clip_model_id, ProposalStageConfig.clip_model_id, proposal_cfg.clip_revision, "clip_revision" in proposal_raw),
        (birefnet_cfg.model_id, BiRefNetStageConfig.model_id, birefnet_cfg.model_revision,
          "model_revision" in birefnet_raw or (environment_overrides and bool(os.getenv("BIREFNET_MODEL_REVISION")))),
    ):
        if model_id != default_id and not explicit:
            raise ValueError(f"Provide an explicit model revision for custom model {model_id}")
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError(f"Model {model_id} revision must be an immutable 40-character commit hash")
    for name, device in (("proposals.device", proposal_cfg.device), ("birefnet.device", birefnet_cfg.device)):
        if not DEVICE_PATTERN.fullmatch(device):
            raise ValueError(f"{name} must be 'auto', 'cpu', 'cuda' or 'cuda:N', got {device!r}")
    post_cfg = PostprocessingCleanupConfig(
        enabled=bool(post_raw.get("enabled", True)),
        remove_small_blobs=bool(post_raw.get("remove_small_blobs", True)),
        min_blob_area_px=int(post_raw.get("min_blob_area_px", 64)),
        fill_small_holes=bool(post_raw.get("fill_small_holes", True)),
        max_hole_area_px=int(post_raw.get("max_hole_area_px", 64)),
        min_hole_compactness=float(post_raw.get("min_hole_compactness", 0.20)),
        max_hole_aspect_ratio=float(post_raw.get("max_hole_aspect_ratio", 3.50)),
        smooth_boundary=bool(post_raw.get("smooth_boundary", False)),
        smooth_mode=str(post_raw.get("smooth_mode", "distance")),
        smooth_distance_sigma=float(post_raw.get("smooth_distance_sigma", 1.0)),
        smooth_kernel_size=int(post_raw.get("smooth_kernel_size", 3)),
        smooth_iterations=int(post_raw.get("smooth_iterations", 1)),
        max_area_growth_ratio=float(post_raw.get("max_area_growth_ratio", 0.15)),
        max_area_shrink_ratio=float(post_raw.get("max_area_shrink_ratio", 0.35)),
    )
    norm_cfg = NormalizationConfig(
        enabled=bool(norm_raw.get("enabled", True)),
        canvas_size=int(norm_raw.get("canvas_size", 512)),
        padding_px=int(norm_raw.get("padding_px", 24)),
        rotate_by_pca_major_axis=bool(norm_raw.get("rotate_by_pca_major_axis", True)),
        major_axis_target_degrees=float(norm_raw.get("major_axis_target_degrees", 0.0)),
        allow_180_flip=bool(norm_raw.get("allow_180_flip", False)),
        max_abs_rotation_degrees=float(norm_raw.get("max_abs_rotation_degrees", 0.0)),
        rotation_penalty_quadratic=float(norm_raw.get("rotation_penalty_quadratic", 0.02)),
        uncertainty_gate_enabled=bool(norm_raw.get("uncertainty_gate_enabled", True)),
        uncertainty_min_pca_confidence=float(norm_raw.get("uncertainty_min_pca_confidence", 0.30)),
        resolve_180_flip=bool(norm_raw.get("resolve_180_flip", True)),
        flip_margin=float(norm_raw.get("flip_margin", 0.06)),
        flip_min_confidence=float(norm_raw.get("flip_min_confidence", 0.12)),
        flip_profile_bins=int(norm_raw.get("flip_profile_bins", 64)),
        flip_heuristic_weight=float(norm_raw.get("flip_heuristic_weight", 1.0)),
        flip_template_weight=float(norm_raw.get("flip_template_weight", 1.0)),
        flip_template_profile=[float(v) for v in list(norm_raw.get("flip_template_profile", []))],
        center_by_centroid=bool(norm_raw.get("center_by_centroid", True)),
        allow_upscale=bool(norm_raw.get("allow_upscale", True)),
        antialias_downscale=bool(norm_raw.get("antialias_downscale", True)),
        downscale_blur_strength=float(norm_raw.get("downscale_blur_strength", 0.8)),
        output_threshold=float(norm_raw.get("output_threshold", 0.5)),
    )
    _require_supported(pre_cfg, norm_cfg, post_cfg)
    avg_graph_cfg = AverageTagWeightedGraphConfig(
        enabled=bool(avg_graph_raw.get("enabled", True)),
        sample_count=int(avg_graph_raw.get("sample_count", 50)),
        canvas_size=int(avg_graph_raw.get("canvas_size", 512)),
        out_dir_name=str(avg_graph_raw.get("out_dir_name", "average_tag_weighted_graph")),
        selection_seed=int(avg_graph_raw.get("selection_seed", 17)),
        distance_scale_km=float(avg_graph_raw.get("distance_scale_km", 1.0)),
        distance_weight_floor=float(avg_graph_raw.get("distance_weight_floor", 0.15)),
        seam_gap_px=int(avg_graph_raw.get("seam_gap_px", 24)),
        min_detached_length_px=float(avg_graph_raw.get("min_detached_length_px", 90)),
        max_components=int(avg_graph_raw.get("max_components", 8)),
        detached_clearance_px=int(avg_graph_raw.get("detached_clearance_px", 6)),
        stroke_width=_parse_stroke_width(avg_graph_raw.get("stroke_width", "auto")),
        render_style=_parse_render_style(avg_graph_raw.get("render_style", "piece")),
        tag_max_width_px=_parse_width_threshold(avg_graph_raw.get("tag_max_width_px", 14), "tag_max_width_px"),
        piece_min_width_px=_parse_width_threshold(avg_graph_raw.get("piece_min_width_px", 24), "piece_min_width_px"),
    )
    if avg_graph_cfg.tag_max_width_px >= avg_graph_cfg.piece_min_width_px:
        raise ValueError("average_tag_weighted_graph.tag_max_width_px must be below piece_min_width_px")
    if avg_graph_cfg.sample_count < 3:
        raise ValueError("average_tag_weighted_graph.sample_count must be at least 3")
    if avg_graph_cfg.canvas_size != 512:
        raise ValueError("average_tag_weighted_graph.canvas_size must be 512 for the current graph model")
    if avg_graph_cfg.distance_scale_km <= 0 or not 0 < avg_graph_cfg.distance_weight_floor <= 1:
        raise ValueError("Weighted graph distance settings must have positive scale and floor in (0, 1]")
    if (not 0 <= avg_graph_cfg.seam_gap_px <= 100 or avg_graph_cfg.min_detached_length_px <= 0
            or avg_graph_cfg.max_components < 1 or not 0 <= avg_graph_cfg.detached_clearance_px <= 32):
        raise ValueError("Weighted graph component settings require a seam gap in [0, 100], positive length and at least one component")

    cfg = PipelineConfig(
        clip_gate=GateConfig(**{key: tuple(value) if isinstance(value, list) else value
                                for key, value in {**asdict(default_clip_gate_config()),
                                                   **(raw.get('clip_gate', {}) or {})}.items()}),
        runs_root=_resolve_path(base_dir, str(raw.get("runs_root", "../runs"))),
        run_name=raw.get("run_name"),
        debug=bool(raw.get("debug", False)),
        preprocessing=pre_cfg,
        proposals=proposal_cfg,
        birefnet=birefnet_cfg,
        postprocessing_cleanup=post_cfg,
        normalization=norm_cfg,
        average_tag_weighted_graph=avg_graph_cfg,
    )
    return cfg, raw


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(payload), indent=2, sort_keys=True), encoding="utf-8")
