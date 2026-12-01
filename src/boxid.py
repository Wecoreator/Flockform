from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Optional

import numpy as np
import torch
from torchvision.ops import nms


def box_area_fracs(boxes_xyxy: np.ndarray, H: int, W: int) -> np.ndarray:
    if len(boxes_xyxy) == 0:
        return np.zeros((0,), dtype=np.float32)
    x1, y1, x2, y2 = boxes_xyxy[:, 0], boxes_xyxy[:, 1], boxes_xyxy[:, 2], boxes_xyxy[:, 3]
    bw = np.clip(x2 - x1, 1.0, float(W))
    bh = np.clip(y2 - y1, 1.0, float(H))
    return ((bw * bh) / float(H * W + 1e-6)).astype(np.float32)


def nms_deduplicate(boxes_xyxy: np.ndarray, scores: np.ndarray, iou_thr: float) -> np.ndarray:
    if len(boxes_xyxy) == 0:
        return np.zeros((0,), dtype=int)
    b = torch.from_numpy(boxes_xyxy).float()
    s = torch.from_numpy(scores).float()
    keep = nms(b, s, float(iou_thr)).cpu().numpy().astype(int)
    return keep


def early_reject_by_geometry(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    labels: List[str],
    H: int,
    W: int,
    max_aspect_ratio: float,
    min_area_px: float,
) -> Tuple[np.ndarray, np.ndarray, List[str], np.ndarray]:
    """
    Drop boxes that are extremely thin (very large aspect ratio) or tiny in area.
    Intended to run BEFORE CLIP to avoid wasting CLIP calls on edge/frame strips, etc.
    """
    n = len(boxes_xyxy)
    if n == 0:
        keep_mask = np.zeros((0,), dtype=bool)
        return boxes_xyxy, scores, labels, keep_mask

    x1, y1, x2, y2 = boxes_xyxy[:, 0], boxes_xyxy[:, 1], boxes_xyxy[:, 2], boxes_xyxy[:, 3]
    bw = np.clip(x2 - x1, 1.0, None)
    bh = np.clip(y2 - y1, 1.0, None)
    area = bw * bh

    short_side = np.minimum(bw, bh)
    long_side = np.maximum(bw, bh)
    aspect = long_side / np.maximum(short_side, 1.0)

    keep_mask = (aspect <= float(max_aspect_ratio)) & (area >= float(min_area_px))

    boxes_f = boxes_xyxy[keep_mask]
    scores_f = scores[keep_mask]
    labels_f = [lab for lab, k in zip(labels, keep_mask.tolist()) if k]
    return boxes_f, scores_f, labels_f, keep_mask


def select_boxes_adaptive(
    boxes: np.ndarray,
    scores: np.ndarray,
    H: int,
    W: int,
    topk: int,
    min_score: float,
    huge_area_frac: float,
    area_penalty_alpha: float,
    huge_fallback_max_fragment_area_frac: float = 0.12,
) -> np.ndarray:
    n = len(boxes)
    if n == 0:
        return np.zeros((0,), dtype=int)

    area_frac = box_area_fracs(boxes, H, W)

    valid = scores >= float(min_score)
    if not valid.any():
        valid[:] = True

    non_huge = (area_frac < huge_area_frac) & valid
    candidate = non_huge if non_huge.any() else valid

    cand_idx = np.where(candidate)[0]
    rank_score = scores[cand_idx] * ((1.0 - area_frac[cand_idx]) ** float(area_penalty_alpha))
    order = cand_idx[np.argsort(rank_score)[::-1]]
    selected = order[: min(topk, len(order))]
    # A detector can propose an entire tag as a near-full-image box and a
    # tiny fragment within it. Hard-rejecting every large box loses the tag.
    # Retain one large fallback only when all surviving alternatives are small
    # fragments; downstream segmentation/quality checks can then arbitrate.
    huge = np.where(valid & (area_frac >= huge_area_frac))[0]
    if huge.size and non_huge.any() and float(area_frac[non_huge].max()) < huge_fallback_max_fragment_area_frac and topk > 0:
        best_huge = int(huge[np.argmax(scores[huge])])
        selected = np.concatenate((selected[:max(0, topk - 1)], [best_huge])).astype(int)
    return selected


def containment_suppress_with_clip_delta(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    clip_pos_prob: Optional[np.ndarray],
    contain_thr: float,
    area_ratio_thr: float,
    score_margin: float,
    clip_delta_thr: float,
) -> np.ndarray:
    n = len(boxes_xyxy)
    if n == 0:
        return np.zeros((0,), dtype=int)

    x1 = boxes_xyxy[:, 0]; y1 = boxes_xyxy[:, 1]
    x2 = boxes_xyxy[:, 2]; y2 = boxes_xyxy[:, 3]
    area = np.clip(x2 - x1, 1.0, None) * np.clip(y2 - y1, 1.0, None)

    keep = np.ones((n,), dtype=bool)

    for i in range(n):
        if not keep[i]:
            continue
        for j in range(n):
            if i == j or not keep[j]:
                continue
            # i = small, j = large
            if area[j] < area[i]:
                continue

            ix1 = max(x1[i], x1[j]); iy1 = max(y1[i], y1[j])
            ix2 = min(x2[i], x2[j]); iy2 = min(y2[i], y2[j])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)

            contain = inter / (area[i] + 1e-6)
            area_ratio = area[j] / (area[i] + 1e-6)

            if (contain >= contain_thr) and (area_ratio >= area_ratio_thr):
                if scores[j] <= scores[i] + score_margin:
                    if clip_pos_prob is not None and len(clip_pos_prob) == n:
                        if clip_pos_prob[j] <= clip_pos_prob[i] + clip_delta_thr:
                            keep[j] = False
                    else:
                        keep[j] = False

    return np.where(keep)[0].astype(int)


def drop_edge_cutoff_boxes(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    labels: List[str],
    clip_pos_prob: Optional[np.ndarray],
    H: int,
    W: int,
    edge_margin_frac: float,
    drop_max_area_frac: float,
    drop_min_side_frac: float,
) -> Tuple[np.ndarray, np.ndarray, List[str], Optional[np.ndarray], np.ndarray]:
    n = len(boxes_xyxy)
    if n == 0:
        keep_mask = np.zeros((0,), dtype=bool)
        return boxes_xyxy, scores, labels, clip_pos_prob, keep_mask

    mX = float(edge_margin_frac) * float(W)
    mY = float(edge_margin_frac) * float(H)

    x1 = boxes_xyxy[:, 0]; y1 = boxes_xyxy[:, 1]
    x2 = boxes_xyxy[:, 2]; y2 = boxes_xyxy[:, 3]
    bw = np.clip(x2 - x1, 1.0, None)
    bh = np.clip(y2 - y1, 1.0, None)

    touches = (x1 <= mX) | (y1 <= mY) | (x2 >= (W - 1 - mX)) | (y2 >= (H - 1 - mY))
    area_frac = (bw * bh) / float(H * W + 1e-6)
    min_side_frac = np.minimum(bw / float(W + 1e-6), bh / float(H + 1e-6))

    drop = touches & ((area_frac <= float(drop_max_area_frac)) | (min_side_frac <= float(drop_min_side_frac)))
    keep_mask = ~drop

    boxes_f = boxes_xyxy[keep_mask]
    scores_f = scores[keep_mask]
    labels_f = [lab for lab, k in zip(labels, keep_mask.tolist()) if k]
    clip_f = clip_pos_prob[keep_mask] if (clip_pos_prob is not None and len(clip_pos_prob) == n) else clip_pos_prob

    return boxes_f, scores_f, labels_f, clip_f, keep_mask


@dataclass(frozen=True)
class BoxIdResult:
    boxes_xyxy: np.ndarray
    scores: np.ndarray
    labels: List[str]
    clip_pos_prob: Optional[np.ndarray]

    # optional debug masks (to write .txt externally, if you want)
    keep_nms: Optional[np.ndarray] = None
    keep_edge_mask: Optional[np.ndarray] = None
    keep_cont: Optional[np.ndarray] = None
    sel_idx: Optional[np.ndarray] = None


class BoxID:
    def __init__(
        self,
        nms_iou_threshold: float,
        drop_edge_cutoff: bool,
        edge_margin_frac: float,
        edge_drop_max_area_frac: float,
        edge_drop_min_side_frac: float,
        use_containment_suppress: bool,
        contain_thr: float,
        area_ratio_thr: float,
        score_margin: float,
        clip_delta_thr: float,
        keep_topk: int,
        min_score_for_selection: float,
        huge_area_frac: float,
        area_penalty_alpha: float,
        huge_fallback_max_fragment_area_frac: float = 0.12,
    ) -> None:
        self.nms_iou_threshold = float(nms_iou_threshold)

        self.drop_edge_cutoff = bool(drop_edge_cutoff)
        self.edge_margin_frac = float(edge_margin_frac)
        self.edge_drop_max_area_frac = float(edge_drop_max_area_frac)
        self.edge_drop_min_side_frac = float(edge_drop_min_side_frac)

        self.use_containment_suppress = bool(use_containment_suppress)
        self.contain_thr = float(contain_thr)
        self.area_ratio_thr = float(area_ratio_thr)
        self.score_margin = float(score_margin)
        self.clip_delta_thr = float(clip_delta_thr)

        self.keep_topk = int(keep_topk)
        self.min_score_for_selection = float(min_score_for_selection)
        self.huge_area_frac = float(huge_area_frac)
        self.area_penalty_alpha = float(area_penalty_alpha)
        self.huge_fallback_max_fragment_area_frac = float(huge_fallback_max_fragment_area_frac)

    def run(
        self,
        boxes_xyxy: np.ndarray,
        scores: np.ndarray,
        labels: List[str],
        clip_pos_prob: Optional[np.ndarray],
        H: int,
        W: int,
    ) -> BoxIdResult:
        """
        Sub-orchestrator for BoxID:
          - NMS
          - edge artifact drop (optional)
          - containment suppression (optional)
          - adaptive selection (topk)
        """
        # NMS
        if len(boxes_xyxy) > 0:
            keep_nms = nms_deduplicate(boxes_xyxy, scores, self.nms_iou_threshold)
            boxes_n = boxes_xyxy[keep_nms]
            scores_n = scores[keep_nms]
            labels_n = [labels[i] for i in keep_nms.tolist()]
            clip_n = clip_pos_prob[keep_nms] if (clip_pos_prob is not None and len(clip_pos_prob) == len(boxes_xyxy)) else clip_pos_prob
        else:
            keep_nms = None
            boxes_n, scores_n, labels_n, clip_n = boxes_xyxy, scores, labels, clip_pos_prob

        # Edge drop
        keep_edge_mask = None
        if self.drop_edge_cutoff and len(boxes_n) > 0:
            boxes_e, scores_e, labels_e, clip_e, keep_edge_mask = drop_edge_cutoff_boxes(
                boxes_n, scores_n, labels_n, clip_n,
                H, W,
                edge_margin_frac=self.edge_margin_frac,
                drop_max_area_frac=self.edge_drop_max_area_frac,
                drop_min_side_frac=self.edge_drop_min_side_frac,
            )
        else:
            boxes_e, scores_e, labels_e, clip_e = boxes_n, scores_n, labels_n, clip_n

        # Containment suppress
        keep_cont = None
        if self.use_containment_suppress and len(boxes_e) > 0:
            keep_cont = containment_suppress_with_clip_delta(
                boxes_e,
                scores_e,
                clip_pos_prob=clip_e if (clip_e is not None and len(clip_e) == len(boxes_e)) else None,
                contain_thr=self.contain_thr,
                area_ratio_thr=self.area_ratio_thr,
                score_margin=self.score_margin,
                clip_delta_thr=self.clip_delta_thr,
            )
            boxes_c = boxes_e[keep_cont]
            scores_c = scores_e[keep_cont]
            labels_c = [labels_e[i] for i in keep_cont.tolist()]
            clip_c = clip_e[keep_cont] if (clip_e is not None and len(clip_e) == len(boxes_e)) else clip_e
        else:
            boxes_c, scores_c, labels_c, clip_c = boxes_e, scores_e, labels_e, clip_e

        # Selection
        sel_idx = select_boxes_adaptive(
            boxes_c, scores_c, H, W,
            topk=self.keep_topk,
            min_score=self.min_score_for_selection,
            huge_area_frac=self.huge_area_frac,
            area_penalty_alpha=self.area_penalty_alpha,
            huge_fallback_max_fragment_area_frac=self.huge_fallback_max_fragment_area_frac,
        )
        boxes_s = boxes_c[sel_idx] if len(sel_idx) else np.zeros((0, 4), dtype=np.float32)
        scores_s = scores_c[sel_idx] if len(sel_idx) else np.zeros((0,), dtype=np.float32)
        labels_s = [labels_c[i] for i in sel_idx.tolist()] if len(sel_idx) else []
        clip_s = clip_c[sel_idx] if (clip_c is not None and len(clip_c) == len(boxes_c)) else clip_c

        return BoxIdResult(
            boxes_xyxy=boxes_s,
            scores=scores_s,
            labels=labels_s,
            clip_pos_prob=clip_s,
            keep_nms=keep_nms,
            keep_edge_mask=keep_edge_mask,
            keep_cont=keep_cont,
            sel_idx=sel_idx,
        )
