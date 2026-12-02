"""Progress report for an area, as JSON (dashboard API) or a rich terminal table.

``snapshot`` runs read-only queries against the crawler schema. It backs the ``flockform-crawl status``
command and the dashboard in ``api.py``; ``display`` renders the same data in the terminal.
The richer interactive view lives in ``monitor.py``.
"""

import time

from .. import db

# Sample states that explain why a camera sample was not processed; reported as the "selection" funnel.
SELECTION_STATES = {
    "previously-processed",
    "prior-result-incompatible",
    "same-sequence-nearby-view",
    "no-eligible-on-foot-imagery",
}
PENDING_STATUSES = {"ready", "retry", "leased"}


def snapshot(area_id: str | None = None) -> dict:
    """Per-area task counts, coverage, selection funnel, results and worker health (all areas by default)."""
    with db.connect() as conn:
        areas = conn.execute(
            "SELECT id,name,status,created_at FROM crawler.areas WHERE (%s::text IS NULL OR id=%s) ORDER BY created_at DESC",
            (area_id, area_id),
        ).fetchall()
        for area in areas:
            area_key = area["id"]
            area["tasks"] = conn.execute(
                "SELECT kind,status,count(*) AS count FROM crawler.tasks WHERE area_id=%s GROUP BY kind,status ORDER BY kind,status",
                (area_key,),
            ).fetchall()
            area["coverage"] = conn.execute(
                """SELECT CASE WHEN t.result->>'additive'='prior-result-incompatible'
                THEN 'prior-result-incompatible' WHEN t.result->>'additive' IN ('previously-processed','reused-identical-source')
                THEN 'previously-processed' ELSE COALESCE(t.status,s.state) END AS state,count(*) AS count
                FROM crawler.samples s LEFT JOIN crawler.tasks t ON t.area_id=s.area_id AND t.kind='process' AND t.external_key=s.image_id
                WHERE s.area_id=%s GROUP BY 1""",
                (area_key,),
            ).fetchall()
            area["sources"] = conn.execute(
                """SELECT count(*) AS total,
                count(*) FILTER(WHERE metadata->>'on_foot'='true') AS walking,
                count(*) FILTER(WHERE NOT (metadata ? 'on_foot') OR metadata->'on_foot'='null'::jsonb) AS walking_unknown
                FROM crawler.sources WHERE area_id=%s""",
                (area_key,),
            ).fetchone()
            area["selection"] = conn.execute(
                """SELECT
                COALESCE(sum((result->'selection'->>'walking_in_area')::bigint),0) AS walking_records,
                COALESCE(sum((result->'selection'->>'qualified_views')::bigint),0) AS qualified_records,
                COALESCE(sum((result->>'candidate_ids')::bigint),0) AS metadata_candidates,
                COALESCE(sum((result->>'metadata_rejected')::bigint),0) AS metadata_rejected
                FROM crawler.tasks WHERE area_id=%s AND kind='map' """,
                (area_key,),
            ).fetchone()
            area["selection"].update(
                {row["state"]: row["count"] for row in area["coverage"] if row["state"] in SELECTION_STATES}
            )
            area["scan_state"] = (
                "discovery-incomplete"
                if area["status"] != "ready"
                else "processing-errors"
                if any(t["kind"] == "process" and t["status"] == "dead" for t in area["tasks"])
                else "processing"
                if any(t["kind"] == "process" and t["status"] in PENDING_STATUSES for t in area["tasks"])
                else "prior-results-need-review"
                if area["selection"].get("prior-result-incompatible", 0)
                else "selected-images-complete"
            )
            area["results"] = conn.execute(
                """SELECT count(*) AS crops,count(*) FILTER(WHERE mask_accepted) AS accepted_masks,
                count(*) FILTER(WHERE duplicate_of IS NOT NULL) AS exact_duplicates,
                count(*) FILTER(WHERE identity_state='review') AS needs_duplicate_review,
                COALESCE(sum(octet_length(crop_jpeg)),0) AS crop_bytes FROM crawler.crops c JOIN crawler.tasks t ON t.id=c.task_id WHERE t.area_id=%s""",
                (area_key,),
            ).fetchone()
            area["workers"] = conn.execute(
                "SELECT id,hostname,device,heartbeat_at,metrics,(heartbeat_at>now()-interval '60 seconds' AND metrics->>'stopped' IS DISTINCT FROM 'true') AS alive FROM crawler.workers WHERE area_id=%s ORDER BY heartbeat_at DESC",
                (area_key,),
            ).fetchall()
        return {
            "areas": areas,
            "coverage_note": "Camera-sample coverage, not proof every wall/tag is visible. Quality and imagery gaps remain explicit.",
        }


def display(area_id: str | None = None, watch: bool = False) -> None:
    """Print the progress table once, or refresh it every two seconds when ``watch`` is set."""
    from rich.console import Console
    from rich.live import Live
    from rich.table import Table

    def build_table():
        report = snapshot(area_id)
        table = Table(title="Durable Mapillary / Flockform progress")
        for heading in ["Area", "Stage", "State", "Photos / cells"]:
            table.add_column(heading)
        for a in report["areas"]:
            for row in a["tasks"]:
                table.add_row(a["name"] + " / " + a["id"][:10], row["kind"], row["status"], str(row["count"]))
            table.add_row(
                a["name"], "crops", f"{a['results']['accepted_masks']} accepted masks", str(a["results"]["crops"])
            )
            for row in a["coverage"]:
                if row["state"] in SELECTION_STATES:
                    table.add_row(a["name"], "selection", row["state"], str(row["count"]))
            for w in a["workers"]:
                if w["alive"]:
                    m = w["metrics"]
                    state = (
                        f"GPU {m.get('gpu_utilization', 'n/a')}% / ready {m.get('gpu_ready', 0)}"
                        f" / CPU-I/O {m.get('cpu_io_pending', 0)}"
                        f" / slots {m.get('pending', 0)}/{m.get('pipeline_capacity', '?')}"
                        + (f" / {m.get('adaptive_reason', '')}" if m.get("adaptive") else "")
                    )
                    table.add_row(w["hostname"], w["device"], state, str(m.get("completed", 0)))
        return table

    if not watch:
        Console().print(build_table())
        return
    with Live(build_table(), refresh_per_second=0.5) as live:
        while True:
            time.sleep(2)
            live.update(build_table())
