from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

try:
    import cv2
except Exception:
    cv2 = None


def _bbox_metrics(mask_bool: np.ndarray) -> Tuple[int, int, int, float, float]:
    ys, xs = np.nonzero(mask_bool)
    area_px = int(mask_bool.sum())
    if area_px <= 0 or xs.size <= 0:
        return 0, 0, 0, 0.0, 0.0
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    bw = max(0, x2 - x1)
    bh = max(0, y2 - y1)
    bbox_area_px = int(bw * bh)
    bbox_fill_ratio = float(area_px) / float(max(1, bbox_area_px))
    aspect_ratio = max(float(bw) / float(max(1, bh)), float(bh) / float(max(1, bw)))
    return bw, bh, bbox_area_px, bbox_fill_ratio, aspect_ratio


def _component_and_contour_metrics(mask_bool: np.ndarray) -> Tuple[int, float, int, float]:
    if cv2 is None:
        return 1, 1.0, 0, 0.0
    mask_u8 = (mask_bool.astype(np.uint8) * 255)
    nlab, _labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    component_count = max(0, int(nlab) - 1)
    if component_count <= 0:
        return 0, 0.0, 0, 0.0
    comp_areas = [int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, int(nlab))]
    area_px = int(mask_bool.sum())
    largest_component_fraction = float(max(comp_areas)) / float(max(1, area_px))

    contours, hierarchy = cv2.findContours(mask_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    hole_count = 0
    if hierarchy is not None and len(hierarchy) > 0:
        hole_count = int(sum(1 for h in hierarchy[0] if int(h[3]) >= 0))

    circularity = 0.0
    if contours:
        largest = max(contours, key=cv2.contourArea)
        per = float(cv2.arcLength(largest, True))
        if per > 1e-6:
            circularity = float((4.0 * np.pi * float(area_px)) / (per * per))
    return component_count, largest_component_fraction, hole_count, circularity


def _solid_object_metrics(mask_bool: np.ndarray, min_solidity: float) -> Dict[str, Any]:
    """Measure near-convex filled components, not just global bounding-box fill.

    A wall with a couple of tiny holes, or disconnected solid poles, shouldn't
    evade rejection. Letter outlines have substantial counterspace/concavity.
    Solidity uses actual ink pixels / convex hull area, so holes count against it.
    """
    if cv2 is None:
        raise RuntimeError('OpenCV is required for solid-object mask rejection')
    area=int(mask_bool.sum())
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask_bool.astype(np.uint8),connectivity=8)
    solid_area=0
    significant=solid_count=0
    largest_solidity=0.0
    largest_area=0
    for i in range(1,n):
        component_area=int(stats[i,cv2.CC_STAT_AREA])
        if component_area<max(8,area*.005):continue
        significant+=1
        x,y,w,h=[int(stats[i,k]) for k in (cv2.CC_STAT_LEFT,cv2.CC_STAT_TOP,cv2.CC_STAT_WIDTH,cv2.CC_STAT_HEIGHT)]
        component=np.uint8(labels[y:y+h,x:x+w]==i)
        contours,_=cv2.findContours(component,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        hull_area=float(cv2.contourArea(cv2.convexHull(np.concatenate(contours)))) if contours else 0.0
        solidity=min(1.0,component_area/max(1.0,hull_area))
        if component_area>largest_area:
            largest_area=component_area
            largest_solidity=solidity
        if solidity>=min_solidity:
            solid_count+=1
            solid_area+=component_area
    return {'solid_foreground_fraction':solid_area/max(1,area),'solid_component_count':solid_count,
        'significant_component_count':significant,'largest_component_solidity':largest_solidity}


def evaluate_tag_mask_quality(mask_u8: np.ndarray, *, reject_solid_objects: bool = False,
                              solid_min_solidity: float = .80, solid_min_area_fraction: float = .80) -> Dict[str, Any]:
    """
    Reject dense single-component rectangle/blob masks that are likely failed structure captures.
    """
    mask_bool = np.asarray(mask_u8, dtype=np.uint8) > 0
    area_px = int(mask_bool.sum())
    bw, bh, bbox_area_px, bbox_fill_ratio, aspect_ratio = _bbox_metrics(mask_bool)
    component_count, largest_component_fraction, hole_count, circularity = _component_and_contour_metrics(mask_bool)

    reasons: List[str] = []
    if area_px <= 0:
        reasons.append("empty_mask")

    dense_single_blob = (
        bbox_fill_ratio >= 0.68
        and component_count == 1
        and largest_component_fraction >= 0.98
        and hole_count == 0
    )
    if dense_single_blob and circularity >= 0.35:
        reasons.append("dense_single_component_blob_or_rectangle")
    solid_metrics={}
    if reject_solid_objects:
        solid_metrics=_solid_object_metrics(mask_bool,solid_min_solidity)
        if area_px>0 and solid_metrics['solid_foreground_fraction']>=solid_min_area_fraction:
            reasons.append('solid_object_dominated_mask')

    return {
        "rejected": bool(reasons),
        "reasons": reasons,
        "metrics": {
            "area_px": int(area_px),
            "bbox_width_px": int(bw),
            "bbox_height_px": int(bh),
            "bbox_area_px": int(bbox_area_px),
            "bbox_fill_ratio": float(bbox_fill_ratio),
            "aspect_ratio": float(aspect_ratio),
            "component_count": int(component_count),
            "largest_component_fraction": float(largest_component_fraction),
            "hole_count": int(hole_count),
            "circularity": float(circularity),
            **solid_metrics,
        },
    }

