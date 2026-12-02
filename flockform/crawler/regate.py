"""Apply the CLIP gate's hard-negative rule to tags that are already stored.

Uses ``clip_gate.hard_negative_texts`` from the config, or ``RECOMMENDED_HARD_NEGATIVE_TEXTS`` when
the config lists none (the shipped config does not, to keep processing_version stable).

Source photos are not kept, but the crawler keeps every BiRefNet input crop in
``crawler.crops``. This re-scores those crops with the configured hard negatives
(pedestrians, painted bike-lane symbols, ...) and, with ``--apply``, marks matching tags as not
graph-usable so the next static export drops them. No GPU and no re-crawl are needed.

Only the hard-negative rule is replayed, not the whole gate: the stored crops come from the
native-resolution photo, not the contrast-corrected image the gate saw at ingestion time, so
replaying the ordinary margin rule would reject about 1 % of tags at random.

Every change is recorded in ``current_extractions.summary -> 'hard_negative_backfill'``, so it can be
reviewed or reverted:

    UPDATE graffiti_tags t SET graph_usable = true FROM current_extractions e,
        jsonb_array_elements(e.summary->'hard_negative_backfill') r
    WHERE t.photo_id = e.photo_id AND t.tag_index = (r->>'tag_index')::int;
"""
from __future__ import annotations

import io
import json
from dataclasses import replace
from datetime import datetime, timezone

import numpy as np

from ..config import POSITIVE_TEXTS, RECOMMENDED_HARD_NEGATIVE_TEXTS, GateConfig

USABLE_CROPS = """
SELECT DISTINCT ON (t.photo_id, t.tag_index) t.photo_id, t.tag_index, c.crop_jpeg
FROM graffiti_tags t
JOIN crawler.crops c ON c.photo_id = t.photo_id AND c.tag_index = t.tag_index
WHERE t.graph_usable AND (t.photo_id, t.tag_index) > (%s, %s)
ORDER BY t.photo_id, t.tag_index, c.mask_accepted DESC, c.id
LIMIT %s
"""
COUNT_WITHOUT_CROP = """
SELECT count(*) AS n FROM graffiti_tags t WHERE t.graph_usable AND NOT EXISTS (
    SELECT 1 FROM crawler.crops c WHERE c.photo_id = t.photo_id AND c.tag_index = t.tag_index)
"""


def hard_negative_rejections(keys, scores, config: GateConfig) -> list[dict]:
    """Rows of ``scores`` (columns in ``gate_texts`` order) whose hard negative wins by the margin."""
    from ..ingestion.stages.clip_gate import hard_negative_decision

    hard_count = len(config.hard_negative_texts)
    out = []
    for (photo_id, tag_index), row in zip(keys, np.asarray(scores)):
        positive = float(np.max(row[:len(POSITIVE_TEXTS)]))
        decision = hard_negative_decision(positive, row[len(row) - hard_count:], config)
        if decision and decision["reject"]:
            out.append({"photo_id": int(photo_id), "tag_index": int(tag_index),
                        "hard_negative": decision["hard_negative"],
                        "margin": round(decision["hard_negative_margin"], 4)})
    return out


def find_rejections(conn, gate, batch_size: int = 64, limit: int | None = None, progress=print):
    """Score every graph-usable tag that has a stored crop; return (rejections, scanned)."""
    from PIL import Image

    rejections, scanned, last = [], 0, (-1, -1)
    while limit is None or scanned < limit:
        take = batch_size if limit is None else min(batch_size, limit - scanned)
        rows = conn.execute(USABLE_CROPS, (*last, take)).fetchall()
        if not rows:
            break
        keys = [(r["photo_id"], r["tag_index"]) for r in rows]
        crops = [Image.open(io.BytesIO(r["crop_jpeg"])).convert("RGB") for r in rows]
        rejections += hard_negative_rejections(keys, gate.scores(crops), gate.config)
        scanned += len(rows)
        last = keys[-1]
        progress(f"scanned {scanned}, rejected {len(rejections)}")
    return rejections, scanned


def apply_rejections(conn, rejections: list[dict], config: GateConfig) -> int:
    """Mark the tags unusable and log each change on its extraction, in one transaction."""
    if not rejections:
        return 0
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    by_photo: dict[int, list[dict]] = {}
    for r in rejections:
        by_photo.setdefault(r["photo_id"], []).append(
            {"tag_index": r["tag_index"], "hard_negative": r["hard_negative"], "margin": r["margin"],
             "hard_negative_margin": config.hard_negative_margin, "at": stamp})
    with conn.transaction():
        changed = conn.execute(
            """UPDATE graffiti_tags t SET graph_usable = false
            FROM unnest(%s::bigint[], %s::int[]) k(photo_id, tag_index)
            WHERE t.photo_id = k.photo_id AND t.tag_index = k.tag_index AND t.graph_usable""",
            ([r["photo_id"] for r in rejections], [r["tag_index"] for r in rejections])).rowcount
        for photo_id, entries in by_photo.items():
            conn.execute(
                """UPDATE current_extractions SET summary = jsonb_set(summary, '{hard_negative_backfill}',
                    coalesce(summary->'hard_negative_backfill', '[]'::jsonb) || %s::jsonb)
                WHERE photo_id = %s""", (json.dumps(entries), photo_id))
    return changed


def run(apply: bool = False, limit: int | None = None, device: str = "auto", out: str | None = None) -> dict:
    """Entry point of ``flockform-crawl regate``."""
    from .. import config_path
    from ..config import load_pipeline_config
    from ..ingestion.stages.clip_filter import ClipFilter
    from ..ingestion.stages.clip_gate import AdditionalClipGate
    from . import db

    cfg, _ = load_pipeline_config(config_path())
    gate_cfg = cfg.clip_gate
    if not gate_cfg.hard_negative_texts:
        gate_cfg = replace(gate_cfg, hard_negative_texts=RECOMMENDED_HARD_NEGATIVE_TEXTS)
    p = cfg.proposals
    clip = ClipFilter(p.clip_model_id, list(p.clip_pos_texts), list(p.clip_neg_texts),
                      p.clip_pos_prob_threshold, p.clip_margin_over_neg, p.clip_crop_pad_frac,
                      p.clip_batch_size, revision=p.clip_revision, device=device)
    gate = AdditionalClipGate(clip, gate_cfg)
    with db.connect() as conn:
        without_crop = conn.execute(COUNT_WITHOUT_CROP).fetchone()["n"]
        rejections, scanned = find_rejections(conn, gate, limit=limit)
        changed = apply_rejections(conn, rejections, gate_cfg) if apply else 0
    report = {"scanned": scanned, "usable_without_stored_crop": without_crop,
              "rejected": len(rejections), "applied": changed,
              "hard_negative_texts": list(gate_cfg.hard_negative_texts),
              "hard_negative_margin": gate_cfg.hard_negative_margin, "rejections": rejections}
    if out:
        with open(out, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=1)
    return report
