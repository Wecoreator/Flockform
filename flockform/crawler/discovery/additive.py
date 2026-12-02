"""Exact Mapillary-ID reuse across mapping revisions, never physical-tag merges.

When an area is mapped again (``flockform-crawl map --refresh``), images that an earlier revision
already processed with a compatible extraction setup are not queued again. Anything processed
with a different setup is kept untouched and also not requeued, so old results are never
silently replaced.
"""

from copy import deepcopy
from functools import lru_cache


def normalized(config: dict) -> dict:
    """Copy of an extraction config with device placement removed, for comparing identities."""
    value = deepcopy(config)
    # Device placement is not a different graffiti extraction policy. The
    # shared cache's processing_version remains untouched (and device-specific).
    stages = value.get('stages', value)
    for stage in ('proposals', 'birefnet'):
        stages.get(stage, {}).pop('device', None)
    return value


@lru_cache(maxsize=16)
def extraction_identity(avg_yaml: str, native: bool) -> dict:
    """The normalized extraction config the pipeline would use for ``avg_yaml``.

    Built on CPU with a stub high-resolution loader: only the configuration is needed, not results.
    """
    from flockform.ingestion import ReferencePipeline
    from flockform.storage.database import extraction_config

    pipeline = ReferencePipeline(avg_yaml, 'cpu', high_resolution_loader=(lambda image_id: None) if native else None)
    try:
        return normalized(extraction_config(pipeline.service.cfg))
    finally:
        pipeline.close()


def history(conn, image_ids) -> dict:
    """Most relevant earlier outcome per image ID: a completed run, or a prior incompatible-result rejection."""
    image_ids = list(image_ids)
    if not image_ids:
        return {}
    rows = conn.execute(
        """WITH prior AS (
        SELECT r.image_id,r.task_id,r.photo_id,r.processing_version,
            e.processing_version AS current_version,e.extraction_config,
            a.config->'processing' AS processing,r.completed_at,0 AS priority
        FROM crawler.runs r JOIN crawler.tasks t ON t.id=r.task_id
        JOIN crawler.areas a ON a.id=t.area_id
        LEFT JOIN current_extractions e ON e.photo_id=r.photo_id
        WHERE t.status='done' AND r.image_id=ANY(%s::text[])
        UNION ALL
        SELECT t.external_key,t.id,(t.result->>'photo_id')::bigint,''::text,
            e.processing_version,e.extraction_config,a.config->'processing',t.updated_at,1
        FROM crawler.tasks t JOIN crawler.areas a ON a.id=t.area_id
        LEFT JOIN current_extractions e ON e.photo_id=(t.result->>'photo_id')::bigint
        WHERE t.kind='process' AND t.status='rejected'
            AND t.result->>'additive'='prior-result-incompatible'
            AND t.external_key=ANY(%s::text[]))
        SELECT DISTINCT ON (image_id) * FROM prior
        ORDER BY image_id,priority,completed_at DESC,task_id DESC""",
        (image_ids, image_ids),
    ).fetchall()
    return {row['image_id']: row for row in rows}


def decision(previous: dict | None, identity: dict, processing) -> str:
    """Classify an image as ``new``, ``previously-processed`` or ``prior-result-incompatible``."""
    if previous is None:
        return 'new'
    if (
        previous['current_version'] is not None
        and previous['current_version'].strip() == previous['processing_version'].strip()
        and normalized(previous['extraction_config']) == identity
        and previous['processing'] == processing.model_dump(mode='json')
    ):
        return 'previously-processed'
    # The shared extraction store replaces masks per photo. Do not silently
    # replace old results to produce another processing version by default.
    return 'prior-result-incompatible'
