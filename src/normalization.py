from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict

import numpy as np

from .config import NormalizationConfig
from .models import NormalizationResult

try:
    import cv2
except Exception:
    cv2 = None


@dataclass
class NormalizationStage:
    cfg: NormalizationConfig

    def __post_init__(self) -> None:
        if bool(self.cfg.enabled) and cv2 is None:
            raise ModuleNotFoundError(
                "OpenCV (cv2) is required when normalization is enabled."
            )

    @staticmethod
    def _principal_axis_angle_and_confidence(mask_bool: np.ndarray) -> tuple[float, float, list[float]]:
        ys, xs = np.nonzero(mask_bool)
        if xs.size < 2:
            return 0.0, 0.0, [0.0, 0.0]
        points = np.stack([xs.astype(np.float64), ys.astype(np.float64)], axis=1)
        centered = points - points.mean(axis=0, keepdims=True)
        cov = np.dot(centered.T, centered) / float(max(1, centered.shape[0] - 1))
        eigvals_raw, eigvecs = np.linalg.eigh(cov)
        eigvals_raw = np.maximum(eigvals_raw.astype(np.float64), 0.0)
        major_idx = int(np.argmax(eigvals_raw))
        vec = eigvecs[:, major_idx]
        vx, vy = float(vec[0]), float(vec[1])
        if abs(vx) >= abs(vy):
            if vx < 0.0:
                vx, vy = -vx, -vy
        elif vy < 0.0:
            vx, vy = -vx, -vy
        eig_sorted = np.sort(eigvals_raw)[::-1]
        l1 = float(eig_sorted[0]) if eig_sorted.size >= 1 else 0.0
        l2 = float(eig_sorted[1]) if eig_sorted.size >= 2 else 0.0
        conf = (l1 - l2) / max(1e-8, l1 + l2)
        conf = float(np.clip(conf, 0.0, 1.0))
        return math.degrees(math.atan2(vy, vx)), conf, [l1, l2]

    @staticmethod
    def _wrap_degrees(angle_deg: float) -> float:
        wrapped = (float(angle_deg) + 180.0) % 360.0 - 180.0
        return wrapped

    @staticmethod
    def _resample_1d(values: np.ndarray, n: int) -> np.ndarray:
        if n <= 0:
            return np.zeros((0,), dtype=np.float32)
        src = np.asarray(values, dtype=np.float32).reshape(-1)
        if src.size == 0:
            return np.zeros((n,), dtype=np.float32)
        if src.size == n:
            return src.astype(np.float32, copy=True)
        x_src = np.linspace(0.0, 1.0, num=src.size, dtype=np.float32)
        x_dst = np.linspace(0.0, 1.0, num=n, dtype=np.float32)
        out = np.interp(x_dst, x_src, src).astype(np.float32)
        return out

    @staticmethod
    def _profile_from_soft(normalized_soft: np.ndarray) -> np.ndarray:
        profile = np.clip(normalized_soft.astype(np.float32), 0.0, 1.0).sum(axis=1)
        total = float(profile.sum())
        if total <= 1e-8:
            return np.zeros_like(profile, dtype=np.float32)
        return (profile / total).astype(np.float32)

    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        a_f = np.asarray(a, dtype=np.float32).reshape(-1)
        b_f = np.asarray(b, dtype=np.float32).reshape(-1)
        if a_f.size == 0 or b_f.size == 0:
            return 0.0
        if a_f.size != b_f.size:
            n = max(a_f.size, b_f.size)
            a_f = NormalizationStage._resample_1d(a_f, n)
            b_f = NormalizationStage._resample_1d(b_f, n)
        denom = float(np.linalg.norm(a_f) * np.linalg.norm(b_f))
        if denom <= 1e-8:
            return 0.0
        return float(np.dot(a_f, b_f) / denom)

    @staticmethod
    def _heuristic_mass_score(profile: np.ndarray) -> float:
        p = np.asarray(profile, dtype=np.float32).reshape(-1)
        if p.size == 0:
            return 0.0
        n = p.size
        q = max(1, n // 4)
        top = float(p[:q].sum())
        bottom = float(p[n - q :].sum())
        ys = np.linspace(-1.0, 1.0, num=n, dtype=np.float32)
        skew_like = float(np.dot(ys, p))
        # Positive score means "heavier towards bottom".
        return (bottom - top) + 0.5 * skew_like

    def _orientation_score(self, normalized_soft: np.ndarray) -> tuple[float, Dict[str, Any]]:
        profile = self._profile_from_soft(normalized_soft)
        bins = max(8, int(self.cfg.flip_profile_bins))
        prof_binned = self._resample_1d(profile, bins)

        heur_score = self._heuristic_mass_score(prof_binned)
        tpl_vals = [float(v) for v in list(self.cfg.flip_template_profile)]
        tpl_score = 0.0
        tpl_used = False
        if len(tpl_vals) >= 4:
            tpl_used = True
            tpl = self._resample_1d(np.asarray(tpl_vals, dtype=np.float32), bins)
            tpl_sum = float(tpl.sum())
            if tpl_sum > 1e-8:
                tpl = (tpl / tpl_sum).astype(np.float32)
            tpl_score = self._cosine_similarity(prof_binned, tpl)

        w_h = float(self.cfg.flip_heuristic_weight)
        w_t = float(self.cfg.flip_template_weight) if tpl_used else 0.0
        score = w_h * heur_score + w_t * tpl_score
        debug = {
            "score": float(score),
            "heuristic_mass_score": float(heur_score),
            "template_score": float(tpl_score),
            "template_used": bool(tpl_used),
            "profile_bins": int(bins),
        }
        return score, debug

    def _resolve_180_flip(
        self,
        normalized_soft: np.ndarray,
        output_threshold: float,
    ) -> tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        cand0_soft = np.clip(normalized_soft.astype(np.float32), 0.0, 1.0)
        cand180_soft = np.rot90(cand0_soft, 2).astype(np.float32)
        score0, score0_dbg = self._orientation_score(cand0_soft)
        score180, score180_dbg = self._orientation_score(cand180_soft)
        margin = float(score180 - score0)
        min_margin = max(0.0, float(self.cfg.flip_margin))
        min_conf = max(0.0, float(self.cfg.flip_min_confidence))
        conf = abs(margin)
        flip = bool(margin > min_margin and score180 > min_conf)

        chosen_soft = cand180_soft if flip else cand0_soft
        chosen_mask_u8 = ((chosen_soft >= output_threshold).astype(np.uint8) * 255)
        debug = {
            "enabled": True,
            "score_0": score0_dbg,
            "score_180": score180_dbg,
            "score_margin_180_minus_0": float(margin),
            "score_confidence_abs_margin": float(conf),
            "flip_margin_threshold": float(min_margin),
            "flip_min_confidence_threshold": float(min_conf),
            "flipped_180": bool(flip),
            "selected_candidate": "180" if flip else "0",
        }
        return chosen_soft, chosen_mask_u8, debug

    def _choose_rotation_degrees(self, source_angle_deg: float, angle_confidence: float) -> tuple[float, Dict[str, Any]]:
        target = float(self.cfg.major_axis_target_degrees)
        base_delta = self._wrap_degrees(target - float(source_angle_deg))
        offsets = [0.0]
        if bool(self.cfg.allow_180_flip):
            offsets.extend([180.0, -180.0])

        candidates = []
        penalty_q = max(0.0, float(self.cfg.rotation_penalty_quadratic))
        for offset in offsets:
            delta = self._wrap_degrees(base_delta + offset)
            abs_delta = abs(delta)
            cost = abs_delta + penalty_q * abs_delta * abs_delta
            candidates.append((delta, cost))
        candidates.sort(key=lambda x: x[1])
        selected = float(candidates[0][0])
        conf = float(np.clip(angle_confidence, 0.0, 1.0))
        min_conf = float(np.clip(self.cfg.uncertainty_min_pca_confidence, 0.0, 1.0))
        gated_to_zero = bool(self.cfg.uncertainty_gate_enabled) and (conf < min_conf)
        selected_after_gate = 0.0 if gated_to_zero else selected

        max_abs = max(0.0, float(self.cfg.max_abs_rotation_degrees))
        clamped = selected_after_gate
        if max_abs > 0.0:
            clamped = float(np.clip(selected_after_gate, -max_abs, max_abs))
        return clamped, {
            "base_delta_degrees": float(base_delta),
            "candidates": [{"delta_degrees": float(d), "cost": float(c)} for d, c in candidates],
            "selected_delta_degrees": float(selected),
            "selected_after_uncertainty_gate_degrees": float(selected_after_gate),
            "clamped_delta_degrees": float(clamped),
            "max_abs_rotation_degrees": float(max_abs),
            "angle_confidence": float(conf),
            "uncertainty_gate_enabled": bool(self.cfg.uncertainty_gate_enabled),
            "uncertainty_min_pca_confidence": float(min_conf),
            "gated_to_zero": bool(gated_to_zero),
        }

    def run(self, mask_u8: np.ndarray) -> NormalizationResult:
        canvas_size = max(32, int(self.cfg.canvas_size))
        output_threshold = float(np.clip(self.cfg.output_threshold, 0.0, 1.0))
        if not bool(self.cfg.enabled):
            mask_bool = mask_u8 > 0
            soft = mask_bool.astype(np.float32)
            return NormalizationResult(
                normalized_mask_u8=(mask_bool.astype(np.uint8) * 255),
                normalized_soft_map=soft,
                debug={"enabled": False, "note": "normalization disabled"},
            )

        if mask_u8.ndim != 2:
            raise ValueError(f"Normalization expects a binary mask (H,W), got {mask_u8.shape}")
        mask_bool = mask_u8 > 0
        if not bool(mask_bool.any()):
            empty = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
            return NormalizationResult(
                normalized_mask_u8=empty,
                normalized_soft_map=empty.astype(np.float32),
                debug={"enabled": True, "empty_input": True},
            )

        h, w = mask_bool.shape
        ys, xs = np.nonzero(mask_bool)
        cx_src = float(xs.mean()) if bool(self.cfg.center_by_centroid) else float((w - 1) / 2.0)
        cy_src = float(ys.mean()) if bool(self.cfg.center_by_centroid) else float((h - 1) / 2.0)

        angle_src = 0.0
        angle_conf = 0.0
        pca_eigvals = [0.0, 0.0]
        if bool(self.cfg.rotate_by_pca_major_axis):
            angle_src, angle_conf, pca_eigvals = self._principal_axis_angle_and_confidence(mask_bool)
        if bool(self.cfg.rotate_by_pca_major_axis):
            angle_apply, rotation_debug = self._choose_rotation_degrees(angle_src, angle_conf)
        else:
            angle_apply = 0.0
            rotation_debug = {
                "base_delta_degrees": 0.0,
                "candidates": [{"delta_degrees": 0.0, "cost": 0.0}],
                "selected_delta_degrees": 0.0,
                "selected_after_uncertainty_gate_degrees": 0.0,
                "clamped_delta_degrees": 0.0,
                "max_abs_rotation_degrees": float(self.cfg.max_abs_rotation_degrees),
                "angle_confidence": 0.0,
                "uncertainty_gate_enabled": bool(self.cfg.uncertainty_gate_enabled),
                "uncertainty_min_pca_confidence": float(
                    np.clip(self.cfg.uncertainty_min_pca_confidence, 0.0, 1.0)
                ),
                "gated_to_zero": False,
            }
        rad = math.radians(angle_apply)
        cos_a = math.cos(rad)
        sin_a = math.sin(rad)
        rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float64)

        coords = np.stack([xs.astype(np.float64), ys.astype(np.float64)], axis=1)
        centered = coords - np.array([[cx_src, cy_src]], dtype=np.float64)
        rotated = centered @ rot.T
        min_xy = rotated.min(axis=0)
        max_xy = rotated.max(axis=0)
        bbox_w = float(max_xy[0] - min_xy[0] + 1.0)
        bbox_h = float(max_xy[1] - min_xy[1] + 1.0)

        pad = int(max(0, self.cfg.padding_px))
        avail_w = max(1, canvas_size - 2 * pad)
        avail_h = max(1, canvas_size - 2 * pad)
        scale = min(float(avail_w) / max(1.0, bbox_w), float(avail_h) / max(1.0, bbox_h))
        if not bool(self.cfg.allow_upscale):
            scale = min(scale, 1.0)
        scale = max(scale, 1e-6)

        mask_f32 = mask_bool.astype(np.float32)
        blur_sigma = 0.0
        if bool(self.cfg.antialias_downscale) and scale < 1.0:
            blur_sigma = max(0.0, float(self.cfg.downscale_blur_strength) * (1.0 / scale - 1.0))
            if blur_sigma > 0.0:
                k = int(max(3, 2 * int(math.ceil(3.0 * blur_sigma)) + 1))
                mask_f32 = cv2.GaussianBlur(mask_f32, (k, k), sigmaX=blur_sigma, sigmaY=blur_sigma)

        m = (scale * rot).astype(np.float64)
        cx_dst = float((canvas_size - 1) / 2.0)
        cy_dst = float((canvas_size - 1) / 2.0)
        t = np.array([cx_dst, cy_dst], dtype=np.float64) - m @ np.array([cx_src, cy_src], dtype=np.float64)
        affine = np.array(
            [
                [float(m[0, 0]), float(m[0, 1]), float(t[0])],
                [float(m[1, 0]), float(m[1, 1]), float(t[1])],
            ],
            dtype=np.float32,
        )

        interpolation = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_LINEAR
        normalized_soft = cv2.warpAffine(
            mask_f32,
            affine,
            (canvas_size, canvas_size),
            flags=interpolation,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        normalized_soft = np.clip(normalized_soft, 0.0, 1.0).astype(np.float32)
        flip_debug = {"enabled": False, "note": "flip resolver disabled"}
        if bool(self.cfg.resolve_180_flip):
            normalized_soft, normalized_mask_u8, flip_debug = self._resolve_180_flip(
                normalized_soft=normalized_soft,
                output_threshold=output_threshold,
            )
        else:
            normalized_mask_u8 = ((normalized_soft >= output_threshold).astype(np.uint8) * 255)

        return NormalizationResult(
            normalized_mask_u8=normalized_mask_u8,
            normalized_soft_map=normalized_soft,
            debug={
                "enabled": True,
                "input_shape": [int(h), int(w)],
                "canvas_size": int(canvas_size),
                "padding_px": int(pad),
                "center_source_xy": [float(cx_src), float(cy_src)],
                "pca_angle_degrees": float(angle_src),
                "pca_confidence": float(angle_conf),
                "pca_eigenvalues": [float(pca_eigvals[0]), float(pca_eigvals[1])],
                "applied_rotation_degrees": float(angle_apply),
                "rotation_selection": rotation_debug,
                "bbox_rotated_wh": [float(bbox_w), float(bbox_h)],
                "scale": float(scale),
                "antialias_blur_sigma": float(blur_sigma),
                "interpolation": "cubic" if interpolation == cv2.INTER_CUBIC else "linear",
                "output_threshold": float(output_threshold),
                "affine_2x3": [
                    [float(v) for v in affine[0].tolist()],
                    [float(v) for v in affine[1].tolist()],
                ],
                "flip_resolution": flip_debug,
                "output_area_px": int((normalized_mask_u8 > 0).sum()),
            },
        )
