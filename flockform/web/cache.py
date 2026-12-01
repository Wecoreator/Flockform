"""Ordered, content-addressed synthesis recipes. All source data stays private."""
import base64
from dataclasses import asdict
from hashlib import sha256
import json

from flockform.browser_recipe import SYNTHESIS_VERSION, snapshot_from_sources, summary_from_rows
from flockform.database import NearbyMask


def make_recipe(rows: list[NearbyMask], cfg) -> tuple[str, dict, dict]:
    return recipe_key(rows, cfg), recipe_snapshot(rows, cfg), recipe_summary(rows)


def recipe_key(rows: list[NearbyMask], cfg) -> str:
    ordered_sources = [
        {"photo_id": r.image_id, "tag_index": r.tag_index,
         "processing_version": r.processing_version,
         "normalized_sha256": sha256(r.normalized_png).hexdigest(),
         "skeleton_sha256": sha256(r.skeleton_png).hexdigest(),
         "color_rgb": r.color_rgb, "stroke_width_px": r.stroke_width_px}
        for r in rows
    ]
    # Deliberate nearby reuse: distances/weights belong to the first generation,
    # not its cache identity. Keep source order/count and content/settings checks.
    identity = {"version": SYNTHESIS_VERSION, "count": len(rows),
                "settings": asdict(cfg), "ordered_sources": ordered_sources}
    return sha256(json.dumps(identity, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def recipe_snapshot(rows: list[NearbyMask], cfg) -> dict:
    return snapshot_from_sources(
        asdict(cfg), [r.distance_km for r in rows],
        [{"normalized": base64.b64encode(r.normalized_png).decode(),
          "skeleton": base64.b64encode(r.skeleton_png).decode(),
          "color_rgb": r.color_rgb} for r in rows])


def recipe_summary(rows: list[NearbyMask]) -> dict:
    return summary_from_rows([r.image_id for r in rows], [(r.latitude, r.longitude) for r in rows],
                             [r.distance_km for r in rows])
