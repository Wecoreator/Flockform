"""Ordered, content-addressed synthesis recipes. All source data stays private."""
import base64
from dataclasses import asdict
from hashlib import sha256
import json

from flockform.database import NearbyMask, location_weights

# Bump whenever graph construction, synthesis or rendering semantics change.
# v2: synthesis runs in the visitor's browser, so the server runtime is no longer part of the key.
SYNTHESIS_VERSION = "web-weighted-graph-v2"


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
    weights = location_weights([r.distance_km for r in rows], cfg.distance_scale_km,
                               cfg.distance_weight_floor).tolist()
    return {"version": SYNTHESIS_VERSION, "settings": asdict(cfg), "weights": weights,
            "sources": [{"normalized": base64.b64encode(r.normalized_png).decode(),
                         "skeleton": base64.b64encode(r.skeleton_png).decode(),
                         "color_rgb": r.color_rgb} for r in rows]}


def recipe_summary(rows: list[NearbyMask]) -> dict:
    return {"tag_count": len(rows), "photo_count": len({r.image_id for r in rows}),
            "location_count": len({(r.latitude, r.longitude) for r in rows}),
            "max_distance_km": round(max(r.distance_km for r in rows), 3)}
