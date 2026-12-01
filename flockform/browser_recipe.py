"""Build the synthesis recipe (snapshot + summary) from selected tags. numpy only.

Runs in the visitor's browser (Pyodide) and natively on the server-side cache code, so
both produce byte-identical snapshots. No database, config or web imports here.
"""
from .selection import location_weights, select_location_tags

# Bump whenever graph construction, synthesis or rendering semantics change.
# v2: synthesis runs in the visitor's browser, so the server runtime is no longer part of the key.
SYNTHESIS_VERSION = "web-weighted-graph-v2"


def snapshot_from_sources(settings: dict, distances_km: list[float], sources: list[dict]) -> dict:
    """sources: [{"normalized": b64, "skeleton": b64, "color_rgb": [r, g, b] | None}, ...]."""
    weights = location_weights(distances_km, settings["distance_scale_km"],
                               settings["distance_weight_floor"]).tolist()
    return {"version": SYNTHESIS_VERSION, "settings": dict(settings), "weights": weights,
            "sources": sources}


def summary_from_rows(photo_ids, locations, distances_km) -> dict:
    return {"tag_count": len(photo_ids), "photo_count": len(set(photo_ids)),
            "location_count": len(set(locations)),
            "max_distance_km": round(max(distances_km), 3)}


def select_rows(candidates: list[dict], count: int, settings: dict) -> list[dict]:
    """Deterministic tag selection; candidates are dicts with photo_id, tag_index, latitude,
    longitude, distance_km, already sorted by (distance_km, latitude, longitude, photo_id, tag_index)."""
    rows = [(c["photo_id"], c["tag_index"], c["latitude"], c["longitude"], c["distance_km"])
            for c in candidates]
    return [dict(zip(("photo_id", "tag_index", "latitude", "longitude", "distance_km"), r))
            for r in select_location_tags(rows, count, settings["selection_seed"])]


def build_recipe(candidates: list[dict], masks: dict, count: int, settings: dict) -> dict:
    """Return {"snapshot": ..., "summary": ..., "selected": [[photo_id, tag_index], ...]}.

    masks maps "<photo_id>:<tag_index>" to {"n": b64 normalized PNG, "s": b64 skeleton PNG,
    "c": [r, g, b] | None} (the static mask shard format); it must cover every selected tag.
    Raises ValueError when fewer than `count` tags are available.
    """
    selected = select_rows(candidates, count, settings)
    if len(selected) < count:
        raise ValueError(f"Not enough local data: {len(selected)} of {count} tags available")
    sources = []
    for row in selected:
        mask = masks[f"{row['photo_id']}:{row['tag_index']}"]
        color = mask.get("c")
        sources.append({"normalized": mask["n"], "skeleton": mask["s"],
                        "color_rgb": list(color) if color is not None else None})
    distances = [r["distance_km"] for r in selected]
    snapshot = snapshot_from_sources(settings, distances, sources)
    summary = summary_from_rows([r["photo_id"] for r in selected],
                                [(r["latitude"], r["longitude"]) for r in selected], distances)
    return {"snapshot": snapshot, "summary": summary,
            "selected": [[r["photo_id"], r["tag_index"]] for r in selected]}
