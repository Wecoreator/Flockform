"""Run monitor TUI: derived metrics, read-only queries, headless UI and real SQL."""

import asyncio
import io
import uuid
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from psycopg.types.json import Jsonb
from test_production_postgres import pg  # noqa: F401,F811  (disposable PostGIS fixture)

from flockform.crawler.monitoring import monitor_data as md

NOW = datetime(2026, 11, 27, 12, 0, tzinfo=UTC)


def tasks(**counts):
    rows = []
    for key, n in counts.items():
        kind, status = key.split("_", 1)
        rows.append(dict(kind=kind, status=status, count=n, expired_leases=0, delayed=0))
    return rows


def worker(alive=True, **metrics):
    return dict(
        id=str(uuid.uuid4()),
        hostname="gpu-host",
        device="cuda:0",
        age=3.0 if alive else 400.0,
        alive=alive,
        stopped=False,
        heartbeat_at=NOW,
        metrics=metrics,
    )


def live_report(**overrides):
    report = dict(
        area=dict(id="a" * 64, name="berlin-ring", status="ready", created_at=NOW),
        db_now=NOW,
        tasks=tasks(map_done=10, process_done=60, process_rejected=10, process_ready=25, process_leased=5),
        workers=[
            worker(
                completed=40,
                images_per_second=0.5,
                pending=4,
                pipeline_capacity=8,
                stage_queues={"persist": 2},
                stage_seconds={"detect": 120.0},
                adaptive_reason="steady",
                gpu_utilization=87,
                gpu_free_bytes=2 * 2**30,
                gpu_total_bytes=16 * 2**30,
                timings=dict(
                    completed=40,
                    window_completed=40,
                    window_seconds=80,
                    rows={"stage.detect": dict(avg_ms=120, p95_ms=200)},
                ),
            )
        ],
        events=[
            dict(id=1, created_at=NOW, event="done", task_id=7, crops="3", masks="1", additive=None, reasons=None),
            dict(
                id=2,
                created_at=NOW,
                event="rejected",
                task_id=8,
                crops=None,
                masks=None,
                additive=None,
                reasons=["blur-or-insufficient-texture"],
            ),
        ],
        timeline=[dict(minutes_ago=m, done=6, rejected=0, masks=2) for m in range(0, 20)],
        query_seconds=0.12,
    )
    report.update(overrides)
    return report


def detail_report():
    return dict(
        coverage=[dict(state="done", count=60), dict(state="ready", count=25)],
        sources=dict(total=500, walking=400, walking_unknown=20, sequences=30, oldest=NOW, newest=NOW),
        selection=dict(walking_records=400, qualified_records=200, metadata_candidates=900, metadata_rejected=100),
        regions=[
            dict(region="r0", cells=10, cells_done=10, photos=100, done=60, rejected=10, remaining=30, leased=5, dead=0)
        ],
        results=dict(crops=90, masks=30, exact_duplicates=2, needs_review=1, detected_photos=40, masked_photos=20),
        evaluated=dict(
            evaluated=60, cache_hits=3, sharpness_avg=410.5, sharpness_p10=90.0, dark_avg=0.02, light_avg=0.01
        ),
        rejections=[dict(reason="blur-or-insufficient-texture", count=10)],
        additive=[dict(outcome="previously-processed", status="done", count=4)],
        duplicates=[dict(decision="review", count=1)],
        errors=[
            dict(
                kind="process", status="retry", error="TimeoutError: thumbnail", count=3, max_attempts=2, last_seen=NOW
            )
        ],
    )


# ----------------------------------------------------------------- derivations


def test_progress_separates_map_and_process_and_counts_remaining():
    p = md.progress(
        tasks(
            map_done=4,
            map_ready=1,
            map_dead=1,
            process_done=6,
            process_rejected=2,
            process_ready=3,
            process_retry=1,
            process_leased=2,
            process_dead=1,
        )
    )
    assert (p.map_total, p.map_done, p.map_pending, p.map_dead) == (6, 4, 1, 1)
    assert (p.total, p.finished, p.remaining, p.dead) == (15, 8, 6, 1)
    assert p.fraction == pytest.approx(9 / 15)


def test_rates_ignore_the_partial_current_minute_and_give_eta():
    timeline = [dict(minutes_ago=0, done=100, rejected=0, masks=0)]  # partial minute only
    timeline += [dict(minutes_ago=m, done=4, rejected=2, masks=1) for m in range(1, 16)]
    r = md.rates(timeline)
    assert r.last_5 == 6 and r.last_15 == 6
    assert r.per_minute[-1] == 100 and len(r.per_minute) == md.TIMELINE_MINUTES
    assert r.eta_seconds(60) == pytest.approx(600)
    assert r.eta_seconds(0) == 0
    assert md.rates([]).eta_seconds(10) is None


def test_alerts_flag_idle_queue_dead_tasks_and_drained_queue():
    report = live_report(workers=[worker(alive=False)], tasks=tasks(process_done=5, process_ready=5, process_dead=2))
    messages = [m for _, m in md.alerts(report)]
    assert any("no live processing worker" in m for m in messages)
    assert any("2 photo tasks failed" in m for m in messages)
    drained = live_report(tasks=tasks(process_done=5, process_rejected=1))
    assert md.alerts(drained)[-1] == ("ok", "Queue drained: every selected photo is finished")
    assert md.scan_state(drained) == "selected-images-complete"


def test_alerts_report_stalled_live_workers_and_paused_admission():
    report = live_report(
        timeline=[], workers=[worker(admission_paused=True, adaptive_reason="persistence_backpressure")]
    )
    messages = [m for _, m in md.alerts(report)]
    assert any("no completions in the last 15 minutes" in m for m in messages)
    assert any("persistence_backpressure" in m for m in messages)


def test_resolve_area_by_name_id_prefix_or_newest():
    areas = [dict(id="abc123", name="new"), dict(id="def456", name="old")]
    assert md.resolve_area(areas, "old") == "def456"
    assert md.resolve_area(areas, "def") == "def456"
    assert md.resolve_area(areas, "missing") == "abc123"
    assert md.resolve_area(areas) == "abc123"
    assert md.resolve_area([], "x") is None
    # Re-runs share a name; the list is most-recent-first, so the newest wins.
    assert md.resolve_area([dict(id="new1", name="ring"), dict(id="old1", name="ring")], "ring") == "new1"


def test_run_state_and_picker_rows():
    ready = dict(
        id="a" * 64,
        name="ring",
        status="ready",
        created_at=NOW,
        last_activity=NOW,
        photos=10,
        finished=10,
        remaining=0,
        dead=0,
    )
    assert md.run_state(ready) == "selected-images-complete"
    assert md.run_state(dict(ready, remaining=3)) == "processing"
    assert md.run_state(dict(ready, dead=1, remaining=3)) == "processing-errors"
    assert md.run_state(dict(ready, status="mapping")) == "discovery-incomplete"
    from flockform.crawler.monitoring.monitor import run_rows

    rows = run_rows([ready, dict(ready, id="b" * 64, photos=0, finished=0, last_activity=None)], "a" * 64)
    assert str(rows[0][0]) == "▶" and str(rows[1][0]) == ""
    assert rows[0][4] == "10/10" and rows[1][4] == "-"
    assert rows[1][6] == rows[1][7] and rows[1][6].startswith("2026-11-")  # falls back to created_at


def test_formatting_helpers():
    assert md.format_duration(59) == "59s"
    assert md.format_duration(3725) == "1h 02m"
    assert md.format_duration(3 * 86400) == "3d 0h"
    assert md.format_duration(None) == "n/a"
    assert md.fraction(1, 0) == "1/0 (n/a)"
    assert md.format_bytes(3 * 2**30) == "3.0 GB"


def test_workers_show_gpu_busy_and_idle_split_and_dash_for_older_workers():
    from flockform.crawler.monitoring import monitor

    new = worker(
        gpu_busy_fraction=0.62,
        gpu_idle_seconds={"starved_upstream": 5, "blocked_on_persist": 125, "no_work": 0},
    )
    old = worker(gpu_utilization=40)

    assert monitor.gpu_busy(new["metrics"]) == "62%"
    assert monitor.gpu_idle(new["metrics"]) == "5s / 2m 05s / 0s"
    assert monitor.gpu_busy(old["metrics"]) == "—"
    assert monitor.gpu_idle(old["metrics"]) == "—"
    # A partial split (one cause missing) keeps the known causes and dashes the rest.
    partial = worker(gpu_idle_seconds={"no_work": 7})
    assert monitor.gpu_idle(partial["metrics"]) == "— / — / 7s"

    pytest.importorskip("textual")
    from rich.console import Console

    def text(one_worker):
        console = Console(width=200, record=True, file=io.StringIO())
        console.print(monitor.render_worker_detail(one_worker))
        return console.export_text()

    assert "GPU busy" in text(new) and "62%" in text(new)
    assert "5s / 2m 05s / 0s" in text(new)
    older = text(old)
    assert "GPU busy" in older and "—" in older


# ------------------------------------------------------------ read-only proof


class RecordingConn:
    def __init__(self):
        self.queries = []

    def execute(self, query, params=None):
        self.queries.append(query)
        return SimpleNamespace(
            fetchone=lambda: {"id": "a", "name": "n", "status": "ready", "created_at": NOW, "now": NOW},
            fetchall=lambda: [],
        )

    def transaction(self):
        class Tx:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        return Tx()


def test_collect_only_reads_in_one_readonly_snapshot_and_never_reads_image_bytes():
    conn = RecordingConn()
    report = md.collect(conn, "a", detail=True)
    assert report["detail"] is not None and report["query_seconds"] >= 0
    assert conn.queries[0] == "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY"
    assert all(q.lstrip().startswith(("SELECT", "SET TRANSACTION")) for q in conn.queries)
    assert not any(word in q for q in conn.queries for word in ("crop_jpeg", "normalized_png", "original_bytes"))
    # Timeline scan is bounded to the newest events by primary key.
    assert any("ORDER BY id DESC LIMIT" in q and "minutes_ago" in q for q in conn.queries)


def test_live_tier_skips_detail_queries():
    conn = RecordingConn()
    assert "detail" not in md.collect(conn, "a", detail=False)
    assert not any("crawler.samples" in q for q in conn.queries)


def test_cli_monitor_does_not_initialize_schema(monkeypatch):
    from flockform.crawler import cli, db
    from flockform.crawler.monitoring import monitor

    monkeypatch.setattr("sys.argv", ["graffiti", "monitor", "--interval", "9"])
    monkeypatch.setattr(db, "initialize", lambda: pytest.fail("monitor must not run DDL/initialization"))
    seen = {}
    monkeypatch.setattr(monitor, "main", lambda argv: seen.setdefault("argv", argv) and 0)
    with pytest.raises(SystemExit):
        cli.main()
    assert seen["argv"] == ["--interval", "9"]


def test_monitor_rejects_short_interval():
    from flockform.crawler.monitoring import monitor

    with pytest.raises(SystemExit) as error:
        monitor.main(["--interval", "1"])
    assert error.value.code == 2


# -------------------------------------------------------------- headless UI


class FakeSource:
    def __init__(self, fail=False):
        self.fail, self.fetches, self.closed = fail, [], False

    def areas(self):
        self.area_lists = getattr(self, "area_lists", 0) + 1
        return [
            dict(
                id="a" * 64,
                name="berlin-ring",
                status="ready",
                created_at=NOW - timedelta(days=9),
                last_activity=NOW,
                photos=100,
                finished=70,
                remaining=30,
                dead=0,
            ),
            dict(
                id="b" * 64,
                name="neukoelln",
                status="mapping",
                created_at=NOW - timedelta(days=1),
                last_activity=NOW - timedelta(days=1),
                photos=0,
                finished=0,
                remaining=0,
                dead=0,
            ),
        ]

    def fetch(self, area_id, detail):
        self.fetches.append((area_id, detail))
        if self.fail:
            raise RuntimeError("password=secret host=db.example")
        report = live_report()
        report["area"] = dict(report["area"], id=area_id)
        if detail:
            report["detail"] = detail_report()
        return report

    def close(self):
        self.closed = True


def plain(widget):
    from rich.console import Console

    console = Console(width=200, record=True, file=io.StringIO())
    console.print(widget.content)
    return console.export_text()


def test_tui_renders_every_tab_and_keys_work():
    pytest.importorskip("textual")
    from textual.widgets import DataTable, TabbedContent

    from flockform.crawler.monitoring.monitor import MonitorApp

    async def scenario():
        source = FakeSource()
        app = MonitorApp(source, area="berlin-ring", interval=60)
        async with app.run_test(size=(160, 50)) as pilot:
            await app.workers.wait_for_complete()
            await pilot.pause()
            header = plain(app.query_one("#header"))
            assert "berlin-ring" in header and "LIVE" in header and "every 60s" in header
            assert "70" in plain(app.query_one("#kpi-done"))
            assert "30" in plain(app.query_one("#kpi-masks"))
            assert app.query_one("#states", DataTable).row_count == 5
            for key, tab in (("2", "coverage"), ("3", "quality"), ("4", "workers-tab"), ("5", "errors")):
                await pilot.press(key)
                assert app.query_one(TabbedContent).active == tab
            assert app.query_one("#regions", DataTable).row_count == 1
            assert app.query_one("#workers", DataTable).row_count == 1
            assert "stage.detect" in plain(app.query_one("#worker-detail"))
            assert app.query_one("#error-table", DataTable).row_count == 1
            assert app.query_one("#events", DataTable).row_count == 2
            await pilot.press("p")
            assert "PAUSED" in plain(app.query_one("#header"))
            await pilot.press("minus")
            assert app.interval == 30
            await pilot.press("a")
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert source.fetches[-1] == ("b" * 64, True)
        assert source.closed

    asyncio.run(scenario())


async def settle(app, pilot):
    for _ in range(2):
        await app.workers.wait_for_complete()
        await pilot.pause()


def test_tui_starts_with_run_picker_and_enter_opens_the_highlighted_run():
    pytest.importorskip("textual")
    from textual.widgets import DataTable

    from flockform.crawler.monitoring.monitor import MonitorApp, RunPicker

    async def scenario():
        source = FakeSource()
        app = MonitorApp(source, interval=60)
        async with app.run_test(size=(160, 50)) as pilot:
            await settle(app, pilot)
            assert isinstance(app.screen, RunPicker)
            assert source.fetches == []  # nothing is monitored before a run is chosen
            runs = app.screen.query_one("#runs", DataTable)
            assert runs.row_count == 2 and runs.cursor_row == 0
            assert "berlin-ring" in str(runs.get_row_at(0)[1])  # most recent first
            await pilot.press("down", "enter")
            await settle(app, pilot)
            assert not isinstance(app.screen, RunPicker)
            assert app.area_id == "b" * 64 and source.fetches[-1] == ("b" * 64, True)

    asyncio.run(scenario())


def test_tui_escape_at_startup_opens_most_recent_and_s_switches_runs():
    pytest.importorskip("textual")
    from flockform.crawler.monitoring.monitor import MonitorApp, RunPicker

    async def scenario():
        source = FakeSource()
        app = MonitorApp(source, interval=60)
        async with app.run_test(size=(160, 50)) as pilot:
            await settle(app, pilot)
            await pilot.press("escape")
            await settle(app, pilot)
            assert app.area_id == "a" * 64 and source.fetches[-1] == ("a" * 64, True)
            assert "berlin-ring" in plain(app.query_one("#header"))
            # s opens the picker on the current run; Esc keeps it.
            await pilot.press("s")
            await settle(app, pilot)
            assert isinstance(app.screen, RunPicker) and source.area_lists == 2
            fetched = len(source.fetches)
            await pilot.press("escape")
            await settle(app, pilot)
            assert not isinstance(app.screen, RunPicker)
            assert app.area_id == "a" * 64 and len(source.fetches) == fetched
            # s again, pick the other run.
            await pilot.press("s")
            await settle(app, pilot)
            await pilot.press("down", "enter")
            await settle(app, pilot)
            assert app.area_id == "b" * 64 and source.fetches[-1] == ("b" * 64, True)

    asyncio.run(scenario())


def test_main_shows_picker_unless_area_or_latest(monkeypatch):
    pytest.importorskip("textual")
    from flockform.crawler.monitoring import monitor

    seen = []

    class Fake:
        def __init__(self, source, **kwargs):
            seen.append(kwargs)

        def run(self):
            pass

    monkeypatch.setattr(monitor, "MonitorApp", Fake)
    monkeypatch.setenv("DATABASE_URL", "postgresql://unused")
    monkeypatch.setenv("AREA_NAME", "berlin")
    for argv in ([], ["--latest"], ["--area", "ring"]):
        assert monitor.main(argv) == 0
    assert [(k["area"], k["pick"]) for k in seen] == [(None, True), (None, False), ("ring", False)]


def test_tui_failure_shows_exception_type_only():
    pytest.importorskip("textual")
    from flockform.crawler.monitoring.monitor import MonitorApp

    async def scenario():
        app = MonitorApp(FakeSource(fail=True), interval=60, pick=False)
        async with app.run_test(size=(160, 40)) as pilot:
            await app.workers.wait_for_complete()
            await pilot.pause()
            text = plain(app.query_one("#header"))
            assert "RuntimeError" in text
            assert "secret" not in text and "example" not in text

    asyncio.run(scenario())


# --------------------------------------------------------- real PostGIS SQL


def test_real_collect_runs_against_schema(pg):
    from flockform.crawler import db

    conn = pg()
    conn.execute(
        "INSERT INTO crawler.tasks(area_id,kind,external_key,region,payload,status) "
        "VALUES ('area','map','cell-1','r','{}','done')"
    )
    for key in ("1", "2", "3"):
        conn.execute(
            "INSERT INTO crawler.tasks(area_id,kind,external_key,region,payload) VALUES ('area','process',%s,'r',%s)",
            (key, Jsonb({"image_id": key})),
        )
    first = db.claim(conn, "area", "process", uuid.uuid4(), 180, 5)
    with db.completion(conn, first):
        db.finish(conn, first, {"detection_crops": 2, "accepted_masks": 1, "cache_hit": False})
    second = db.claim(conn, "area", "process", uuid.uuid4(), 180, 5)
    with db.completion(conn, second):
        db.finish(conn, second, {"quality": {"reasons": ["extreme-exposure"]}}, state="rejected")
    third = db.claim(conn, "area", "process", uuid.uuid4(), 180, 5)
    db.fail(conn, third, "TimeoutError: thumbnail\n  details", 5)
    conn.execute(
        "INSERT INTO crawler.workers(id,area_id,hostname,device,metrics) VALUES (%s,'area','vm','cuda:0',%s)",
        (uuid.uuid4(), Jsonb({"completed": 2, "images_per_second": 0.4})),
    )
    conn.execute(
        "INSERT INTO crawler.samples(id,area_id,region,ordinal,image_id,state,details) "
        "VALUES ('s1','area','r',0,'1','selected','{}')"
    )

    report = md.collect(conn, "area", detail=True)
    p = md.progress(report["tasks"])
    assert (p.done, p.rejected, p.retry, p.map_done) == (1, 1, 1, 1)
    assert report["workers"][0]["alive"] is True
    assert md.rates(report["timeline"]).per_minute[-1] == 2
    assert md.rates(report["timeline"]).masks_per_minute[-1] == 1
    d = report["detail"]
    assert d["rejections"] == [{"reason": "extreme-exposure", "count": 1}]
    assert d["errors"][0]["error"] == "TimeoutError: thumbnail details"
    assert d["coverage"] == [{"state": "done", "count": 1}]
    assert d["evaluated"]["evaluated"] == 1
    assert d["regions"][0]["photos"] == 3
    assert md.collect(conn, "missing") is None


def test_real_list_areas_orders_by_latest_activity(pg):
    conn = pg()
    for area_id, name, created in (
        ("old-active", "ring", "2026-10-01"),
        ("new-idle", "ring", "2026-11-01"),
        ("unmapped", "x", "2026-10-15"),
    ):
        conn.execute(
            "INSERT INTO crawler.areas(id,name,config,avg_yaml,recipe,status,created_at) "
            "VALUES (%s,%s,'{}','','r','ready',%s)",
            (area_id, name, created),
        )
    conn.execute(
        "INSERT INTO crawler.tasks(area_id,kind,external_key,region,payload,status,updated_at) VALUES "
        "('old-active','process','1','r','{}','done','2026-11-20'),"
        "('old-active','process','2','r','{}','ready','2026-11-20'),"
        "('old-active','process','3','r','{}','dead','2026-11-20'),"
        "('new-idle','process','1','r','{}','rejected','2026-11-02')"
    )
    conn.execute("DELETE FROM crawler.areas WHERE id='area'")  # fixture's default area
    areas = md.list_areas(conn)
    assert [a["id"] for a in areas] == ["old-active", "new-idle", "unmapped"]
    first = areas[0]
    assert (first["photos"], first["finished"], first["remaining"], first["dead"]) == (3, 1, 1, 1)
    assert md.run_state(first) == "processing-errors"
    assert areas[2]["photos"] == 0 and areas[2]["last_activity"] is not None
    assert md.resolve_area(areas, "ring") == "old-active"
