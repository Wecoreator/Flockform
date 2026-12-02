"""Read-only data collection and derived metrics for the run monitor TUI.

Two refresh tiers keep a remote database cheap to watch:

* ``live``   - task counts, workers, recent events and the completion timeline.
               Every refresh interval.
* ``detail`` - coverage, regions, quality, duplicates and grouped errors.
               Every few intervals, or on demand.

Every query is a plain SELECT run inside one REPEATABLE READ, READ ONLY
transaction, so all numbers in a tier come from the same snapshot. No query
reads crop or mask bytes.

``collect`` is the entry point used by ``monitor.py``. The rest of the module turns its rows into
progress figures, rates, alerts and display strings, and has no UI dependencies so it is easy to test.
"""

import time
from dataclasses import dataclass, field
from datetime import UTC, datetime

# Task statuses that still need work. Keep in sync with the SQL in this module.
PENDING = ("ready", "retry", "leased")
SELECTION_STATES = (
    "previously-processed",
    "prior-result-incompatible",
    "same-sequence-nearby-view",
    "no-eligible-on-foot-imagery",
)
# Bound the timeline scan: a backward PK-index walk over the newest events only.
EVENT_SCAN_LIMIT = 20000
TIMELINE_MINUTES = 60
WORKER_FRESH_SECONDS = 60


def list_areas(conn):
    """Every run (area), the most recently active first, with queue summary counts.

    Activity is the newest task update, falling back to the area's creation time
    for runs that were never mapped. One grouped scan of crawler.tasks.
    """
    return conn.execute("""SELECT a.id,a.name,a.status,a.created_at,
        greatest(a.created_at,t.last_task) AS last_activity,
        COALESCE(t.photos,0) AS photos, COALESCE(t.finished,0) AS finished,
        COALESCE(t.remaining,0) AS remaining, COALESCE(t.dead,0) AS dead
        FROM crawler.areas a LEFT JOIN (SELECT area_id,max(updated_at) AS last_task,
            count(*) FILTER (WHERE kind='process') AS photos,
            count(*) FILTER (WHERE kind='process' AND status IN ('done','rejected')) AS finished,
            count(*) FILTER (WHERE kind='process' AND status IN ('ready','retry','leased')) AS remaining,
            count(*) FILTER (WHERE kind='process' AND status='dead') AS dead
            FROM crawler.tasks GROUP BY area_id) t ON t.area_id=a.id
        ORDER BY last_activity DESC NULLS LAST, a.created_at DESC""").fetchall()


def run_state(area):
    """Short state for a run-list row (same vocabulary as scan_state)."""
    if area.get("status") != "ready":
        return "discovery-incomplete"
    if area.get("dead"):
        return "processing-errors"
    if area.get("remaining"):
        return "processing"
    return "selected-images-complete"


def resolve_area(areas, wanted=None):
    """Pick an area by id, id prefix or name; otherwise the most recent one (list order)."""
    if not areas:
        return None
    if wanted:
        for area in areas:  # names can repeat (re-runs): the most recent wins
            if wanted in (area["id"], area["name"]):
                return area["id"]
        prefixed = [a for a in areas if a["id"].startswith(wanted)]
        if len(prefixed) == 1:
            return prefixed[0]["id"]
    return areas[0]["id"]


def read_live(conn, area_id):
    """Cheap tier: task counts, workers, recent events and the completion timeline. None if the area is unknown."""
    area = conn.execute("SELECT id,name,status,created_at FROM crawler.areas WHERE id=%s", (area_id,)).fetchone()
    if area is None:
        return None
    db_now = conn.execute("SELECT now() AS now").fetchone()["now"]
    tasks = conn.execute(
        """SELECT kind,status,count(*) AS count,
        count(*) FILTER (WHERE status='leased' AND lease_until<now()) AS expired_leases,
        count(*) FILTER (WHERE status IN ('ready','retry') AND available_at>now()) AS delayed
        FROM crawler.tasks WHERE area_id=%s GROUP BY kind,status""",
        (area_id,),
    ).fetchall()
    workers = conn.execute(
        """SELECT id::text AS id,hostname,device,metrics,heartbeat_at,
        greatest(0,extract(epoch FROM now()-heartbeat_at))::float AS age,
        (metrics->>'stopped')='true' AS stopped,
        (heartbeat_at>now()-%s*interval '1 second'
         AND metrics->>'stopped' IS DISTINCT FROM 'true') AS alive
        FROM crawler.workers WHERE area_id=%s
        ORDER BY heartbeat_at DESC LIMIT 25""",
        (WORKER_FRESH_SECONDS, area_id),
    ).fetchall()
    events = conn.execute(
        """SELECT id,created_at,event,task_id,
        detail->>'detection_crops' AS crops,detail->>'accepted_masks' AS masks,
        detail->>'additive' AS additive,detail->'quality'->'reasons' AS reasons
        FROM crawler.events WHERE area_id=%s ORDER BY id DESC LIMIT 40""",
        (area_id,),
    ).fetchall()
    timeline = conn.execute(
        """SELECT
        floor(extract(epoch FROM now()-created_at)/60)::int AS minutes_ago,
        count(*) FILTER (WHERE event='done') AS done,
        count(*) FILTER (WHERE event='rejected') AS rejected,
        COALESCE(sum((detail->>'accepted_masks')::int),0) AS masks
        FROM (SELECT created_at,event,detail FROM crawler.events WHERE area_id=%s
              ORDER BY id DESC LIMIT %s) recent
        WHERE created_at>now()-%s*interval '1 minute' AND event IN ('done','rejected')
        GROUP BY 1""",
        (area_id, EVENT_SCAN_LIMIT, TIMELINE_MINUTES),
    ).fetchall()
    return dict(area=area, db_now=db_now, tasks=tasks, workers=workers, events=events, timeline=timeline)


def read_detail(conn, area_id):
    """Expensive tier: coverage, sources, regions, quality aggregates, duplicates and grouped errors."""
    coverage = conn.execute(
        """SELECT CASE WHEN t.result->>'additive'='prior-result-incompatible'
        THEN 'prior-result-incompatible' WHEN t.result->>'additive' IN ('previously-processed','reused-identical-source')
        THEN 'previously-processed' ELSE COALESCE(t.status,s.state) END AS state,count(*) AS count
        FROM crawler.samples s LEFT JOIN crawler.tasks t ON t.area_id=s.area_id AND t.kind='process'
        AND t.external_key=s.image_id WHERE s.area_id=%s GROUP BY 1 ORDER BY 2 DESC""",
        (area_id,),
    ).fetchall()
    sources = conn.execute(
        """SELECT count(*) AS total,
        count(*) FILTER (WHERE metadata->>'on_foot'='true') AS walking,
        count(*) FILTER (WHERE NOT (metadata ? 'on_foot') OR metadata->'on_foot'='null'::jsonb) AS walking_unknown,
        count(DISTINCT sequence_id) AS sequences,
        min(captured_at) AS oldest,max(captured_at) AS newest
        FROM crawler.sources WHERE area_id=%s""",
        (area_id,),
    ).fetchone()
    selection = conn.execute(
        """SELECT
        COALESCE(sum((result->'selection'->>'walking_in_area')::bigint),0) AS walking_records,
        COALESCE(sum((result->'selection'->>'qualified_views')::bigint),0) AS qualified_records,
        COALESCE(sum((result->>'candidate_ids')::bigint),0) AS metadata_candidates,
        COALESCE(sum((result->>'metadata_rejected')::bigint),0) AS metadata_rejected
        FROM crawler.tasks WHERE area_id=%s AND kind='map' """,
        (area_id,),
    ).fetchone()
    regions = conn.execute(
        """SELECT region,
        count(*) FILTER (WHERE kind='map') AS cells,
        count(*) FILTER (WHERE kind='map' AND status='done') AS cells_done,
        count(*) FILTER (WHERE kind='process') AS photos,
        count(*) FILTER (WHERE kind='process' AND status='done') AS done,
        count(*) FILTER (WHERE kind='process' AND status='rejected') AS rejected,
        count(*) FILTER (WHERE kind='process' AND status IN ('ready','retry','leased')) AS remaining,
        count(*) FILTER (WHERE kind='process' AND status='leased') AS leased,
        count(*) FILTER (WHERE kind='process' AND status='dead') AS dead
        FROM crawler.tasks WHERE area_id=%s GROUP BY region ORDER BY region""",
        (area_id,),
    ).fetchall()
    results = conn.execute(
        """SELECT count(*) AS crops,
        count(*) FILTER (WHERE c.mask_accepted) AS masks,
        count(*) FILTER (WHERE c.duplicate_of IS NOT NULL) AS exact_duplicates,
        count(*) FILTER (WHERE c.identity_state='review') AS needs_review,
        count(DISTINCT c.task_id) FILTER (WHERE t.status='done'
            AND t.result ? 'detection_crops') AS detected_photos,
        count(DISTINCT c.task_id) FILTER (WHERE c.mask_accepted AND t.status='done'
            AND t.result ? 'detection_crops') AS masked_photos
        FROM crawler.crops c JOIN crawler.tasks t ON t.id=c.task_id
        WHERE t.area_id=%s""",
        (area_id,),
    ).fetchone()
    evaluated = conn.execute(
        """SELECT count(*) AS evaluated,
        count(*) FILTER (WHERE (t.result->>'cache_hit')::boolean) AS cache_hits,
        avg((r.quality->>'sharpness_512')::float) AS sharpness_avg,
        percentile_cont(0.1) WITHIN GROUP (ORDER BY (r.quality->>'sharpness_512')::float) AS sharpness_p10,
        avg((r.quality->>'dark_fraction')::float) AS dark_avg,
        avg((r.quality->>'light_fraction')::float) AS light_avg
        FROM crawler.tasks t LEFT JOIN crawler.runs r ON r.task_id=t.id
        WHERE t.area_id=%s AND t.kind='process' AND t.status='done'
        AND t.result ? 'detection_crops' """,
        (area_id,),
    ).fetchone()
    rejections = conn.execute(
        """SELECT reason,count(*) AS count FROM crawler.tasks t,
        jsonb_array_elements_text(CASE WHEN jsonb_typeof(t.result->'quality'->'reasons')='array'
            THEN t.result->'quality'->'reasons' ELSE '[]'::jsonb END) AS reason
        WHERE t.area_id=%s AND t.kind='process' AND t.status='rejected'
        GROUP BY reason ORDER BY count DESC""",
        (area_id,),
    ).fetchall()
    additive = conn.execute(
        """SELECT result->>'additive' AS outcome,status,count(*) AS count
        FROM crawler.tasks WHERE area_id=%s AND kind='process' AND result ? 'additive'
        GROUP BY 1,2 ORDER BY count DESC""",
        (area_id,),
    ).fetchall()
    duplicates = conn.execute(
        """SELECT p.decision,count(*) AS count FROM crawler.duplicate_pairs p
        JOIN crawler.crops c ON c.id=p.candidate_id JOIN crawler.tasks t ON t.id=c.task_id
        WHERE t.area_id=%s GROUP BY p.decision ORDER BY count DESC""",
        (area_id,),
    ).fetchall()
    errors = conn.execute(
        """SELECT kind,status,left(regexp_replace(error,'\\s+',' ','g'),200) AS error,
        count(*) AS count,max(attempts) AS max_attempts,max(updated_at) AS last_seen
        FROM crawler.tasks WHERE area_id=%s AND error IS NOT NULL AND status IN ('retry','dead','ready','leased')
        GROUP BY 1,2,3 ORDER BY count DESC LIMIT 30""",
        (area_id,),
    ).fetchall()
    return dict(
        coverage=coverage,
        sources=sources,
        selection=selection,
        regions=regions,
        results=results,
        evaluated=evaluated,
        rejections=rejections,
        additive=additive,
        duplicates=duplicates,
        errors=errors,
    )


def collect(conn, area_id, detail: bool = True):
    """Read one consistent snapshot. Returns None when the area does not exist."""
    started = time.perf_counter()
    with conn.transaction():
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        live = read_live(conn, area_id)
        if live is None:
            return None
        if detail:
            live["detail"] = read_detail(conn, area_id)
    live["query_seconds"] = time.perf_counter() - started
    return live


# ---------------------------------------------------------------- derivations


@dataclass
class Progress:
    """Photo-task counts by status (``process`` tasks) plus mapping-cell counts (``map`` tasks)."""

    total: int = 0
    done: int = 0
    rejected: int = 0
    ready: int = 0
    retry: int = 0
    leased: int = 0
    dead: int = 0
    delayed: int = 0
    expired_leases: int = 0
    map_total: int = 0
    map_done: int = 0
    map_pending: int = 0
    map_dead: int = 0

    @property
    def remaining(self) -> int:
        return self.ready + self.retry + self.leased

    @property
    def finished(self) -> int:
        return self.done + self.rejected

    @property
    def fraction(self) -> float:
        """Share of photo tasks in a terminal state (finished or dead)."""
        return (self.finished + self.dead) / self.total if self.total else 0.0


def progress(tasks) -> Progress:
    """Fold the grouped kind/status/count rows from ``read_live`` into a ``Progress``."""
    p = Progress()
    for row in tasks:
        n = row["count"]
        if row["kind"] == "map":
            p.map_total += n
            if row["status"] == "done":
                p.map_done += n
            elif row["status"] in PENDING:
                p.map_pending += n
            elif row["status"] == "dead":
                p.map_dead += n
            continue
        p.total += n
        if row["status"] in ("done", "rejected", "ready", "retry", "leased", "dead"):
            setattr(p, row["status"], getattr(p, row["status"]) + n)
        p.delayed += row.get("delayed") or 0
        p.expired_leases += row.get("expired_leases") or 0
    return p


@dataclass
class Rates:
    """Completions per minute over the last hour, and averages over the last 5, 15 and 60 minutes."""

    per_minute: list[int] = field(default_factory=lambda: [0] * TIMELINE_MINUTES)  # oldest first
    masks_per_minute: list[int] = field(default_factory=lambda: [0] * TIMELINE_MINUTES)
    last_5: float = 0.0
    last_15: float = 0.0
    last_60: float = 0.0

    def eta_seconds(self, remaining: int) -> float | None:
        """Seconds to drain ``remaining`` tasks at the recent rate; None when nothing is completing."""
        rate = self.last_15 or self.last_60
        if not remaining:
            return 0.0
        return remaining / rate * 60 if rate else None


def rates(timeline) -> Rates:
    """Bucket the ``read_live`` timeline into per-minute series and rolling averages."""
    r = Rates()
    for row in timeline:
        ago = row["minutes_ago"]
        if 0 <= ago < TIMELINE_MINUTES:
            r.per_minute[TIMELINE_MINUTES - 1 - ago] += row["done"] + row["rejected"]
            r.masks_per_minute[TIMELINE_MINUTES - 1 - ago] += row["masks"] or 0

    # The newest minute is still filling up, so averages cover the complete minutes before it.
    def window(n):
        values = r.per_minute[-1 - n : -1]
        return sum(values) / n if values else 0.0

    r.last_5, r.last_15, r.last_60 = window(5), window(15), window(TIMELINE_MINUTES - 1)
    return r


def worker_state(worker) -> str:
    """'live' (fresh heartbeat), 'stopped' (clean shutdown) or 'stale' (silent, possibly crashed)."""
    if worker.get("alive"):
        return "live"
    if worker.get("stopped"):
        return "stopped"
    return "stale"


def processing_workers(workers):
    """Workers that process photos, i.e. everything except the mapping worker."""
    return [w for w in workers if w.get("device") != "mapping"]


def alerts(report, prog=None, rate=None):
    """Return (level, message) tuples, most important first."""
    prog = prog or progress(report["tasks"])
    rate = rate or rates(report["timeline"])
    out = []
    workers = report["workers"]
    live = [w for w in workers if w.get("alive")]
    live_processing = processing_workers(live)
    if prog.remaining and not live_processing:
        newest = min((w["age"] for w in processing_workers(workers)), default=None)
        out.append(
            (
                "error",
                "Work remaining but no live processing worker"
                + (f" (last heartbeat {format_duration(newest)} ago)" if newest is not None else ""),
            )
        )
    if prog.dead:
        out.append(
            (
                "error",
                f"{prog.dead:,} photo tasks failed permanently (dead); fix the cause, then run flockform-crawl retry",
            )
        )
    if prog.map_dead:
        out.append(("error", f"{prog.map_dead:,} mapping cells failed permanently"))
    if prog.expired_leases:
        out.append(
            (
                "warning",
                f"{prog.expired_leases:,} leases expired (crashed worker?); they are reclaimed on the next claim",
            )
        )
    if live_processing and prog.remaining and rate.last_5 == 0 and rate.last_15 == 0:
        out.append(("warning", "Live workers but no completions in the last 15 minutes"))
    paused = [w for w in live if w["metrics"].get("admission_paused")]
    if paused:
        reasons = sorted({w["metrics"].get("adaptive_reason", "?") for w in paused})
        out.append(("warning", f"{len(paused)} worker(s) paused admissions: {', '.join(reasons)}"))
    if prog.retry:
        out.append(("info", f"{prog.retry:,} tasks waiting to retry"))
    if report["area"]["status"] != "ready":
        out.append(("info", f"Mapping not finished (area status: {report['area']['status']})"))
    if prog.total and not prog.remaining and not prog.dead and report["area"]["status"] == "ready":
        out.append(("ok", "Queue drained: every selected photo is finished"))
    return out


def scan_state(report, prog=None) -> str:
    """Overall run state for the header (same vocabulary as ``run_state``)."""
    prog = prog or progress(report["tasks"])
    if report["area"]["status"] != "ready":
        return "discovery-incomplete"
    if prog.dead:
        return "processing-errors"
    if prog.remaining:
        return "processing"
    return "selected-images-complete"


# ------------------------------------------------------------------ formatting


def format_duration(seconds: float | None) -> str:
    """Compact duration such as '45s', '3m 05s', '2h 10m' or '3d 4h'; 'n/a' for None."""
    if seconds is None:
        return "n/a"
    seconds = int(max(0, seconds))
    if seconds < 60:
        return f"{seconds}s"
    minutes, seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m {seconds:02d}s"
    hours, minutes = divmod(minutes, 60)
    if hours < 48:
        return f"{hours}h {minutes:02d}m"
    days, hours = divmod(hours, 24)
    return f"{days}d {hours}h"


def fraction(numerator, denominator) -> str:
    """'3/4 (75.0%)' with thousands separators; tolerates None and a zero denominator."""
    numerator, denominator = numerator or 0, denominator or 0
    percent = f"{100 * numerator / denominator:.1f}%" if denominator else "n/a"
    return f"{numerator:,}/{denominator:,} ({percent})"


def format_bytes(value) -> str:
    """Binary-unit size such as '512 B' or '1.5 GB'; 'n/a' for None."""
    if value is None:
        return "n/a"
    value = float(value)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024


def as_utc(value: datetime | None) -> datetime | None:
    """Treat naive datetimes as UTC (the database stores UTC)."""
    if value is None:
        return None
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def local_time(value) -> str:
    value = as_utc(value)
    return value.astimezone().strftime("%H:%M:%S") if value else ""


def local_datetime(value) -> str:
    value = as_utc(value)
    return value.astimezone().strftime("%Y-%m-%d %H:%M") if value else ""


def now_local() -> datetime:
    return datetime.now().astimezone()
