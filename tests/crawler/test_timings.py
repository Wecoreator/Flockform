from contextlib import contextmanager
from threading import Event

import pytest

from flockform.crawler.worker import stages
from flockform.crawler.worker.timings import TimedConnection, Timings, _stage, enabled, sql_kind


def test_average_p95_bounded_samples_and_window_reset():
    clock = [0.0]
    output = []
    t = Timings(every=2, clock=lambda: clock[0], output=lambda text, **kwargs: output.append(text))
    for i in range(1, 21):
        t.record("example", i / 1000)
    t.finished()
    assert not output
    clock[0] = 2
    t.finished()
    assert t.latest["rows"]["example"] == dict(calls=20, total_s=0.21, avg_ms=10.5, p95_ms=19.0)
    assert t.latest["window_completed"] == 2 and t.latest["window_seconds"] == 2
    assert not t.stats
    for _ in range(5000):
        t.record("bounded", 0.01)
    assert len(t.stats["bounded"][2]) == 4096
    assert "do not sum" in output[0]


def test_failure_is_measured_and_propagated():
    t = Timings()
    with pytest.raises(ValueError, match="unchanged"):
        with t.span("failure"):
            raise ValueError("unchanged")
    assert t.stats["failure"][0] == 1


@pytest.mark.parametrize("failure", [False, True])
def test_connection_cursor_and_transaction_semantics_are_preserved(failure):
    events = []

    class Cursor:
        def execute(self, query, params):
            events.append((query, params))
            return self

        def fetchone(self):
            return ("row",)

    class Raw:
        def cursor(self, **kwargs):
            assert kwargs == {"row_factory": "tuple"}
            return Cursor()

        def execute(self, query, params):
            return Cursor().execute(query, params)

        @contextmanager
        def transaction(self):
            events.append("begin")
            try:
                yield "transaction"
            except BaseException:
                events.append("rollback")
                raise
            else:
                events.append("commit")

    t = Timings()
    conn = TimedConnection(Raw(), t)
    token = _stage.set("persist")
    try:

        def work():
            with conn.transaction() as tx:
                assert tx == "transaction"
                assert conn.execute("SELECT example", ("private",)).fetchone() == ("row",)
                assert conn.cursor(row_factory="tuple").execute("INSERT INTO graffiti_tags", (1,)).fetchone() == (
                    "row",
                )
                if failure:
                    raise ValueError("preserve error")

        if failure:
            with pytest.raises(ValueError, match="preserve error"):
                work()
        else:
            work()
    finally:
        _stage.reset(token)
    assert events[-1] == ("rollback" if failure else "commit")
    assert t.stats["sql.persist.read"][0] == 1
    assert t.stats["sql.persist.mask_write"][0] == 1
    assert ("sql.persist.rollback_or_release" if failure else "sql.persist.commit_or_release") in t.stats
    assert "private" not in str(t.stats)


def test_timing_mode_preserves_stage_results_queues_and_restores_wrappers(capsys):
    original = stages.advance
    reports, jobs = [], iter(range(3))

    def job():
        yield "prepare"
        yield "detect"
        yield "source"
        yield "segment"
        yield "persist"
        return True

    def claim():
        return job() if next(jobs, None) is not None else None

    with enabled(every=2) as t:
        result = stages.pump(
            claim,
            capacity=2,
            cpu_threads=2,
            io_threads=2,
            idle_seconds=0.1,
            stop=Event(),
            limit=3,
            metrics=reports.append,
        )
        assert result["completed"] == 3
        assert t.completed == 3
        assert any("timings" in r for r in reports)
        assert "queue.persist" in t.latest["rows"]
        assert "stage.detect" in t.latest["rows"]
    assert stages.advance is original
    assert t.latest["completed"] == 3 and t.latest["window_completed"] == 1
    assert _stage.get() is None
    output = capsys.readouterr().out
    assert "[TIMINGS]" in output
    assert set(t.latest["gpu"]) == {
        "gpu.busy_fraction",
        "gpu.idle.starved_upstream",
        "gpu.idle.blocked_on_persist",
        "gpu.idle.no_work",
    }
    assert "gpu.busy_fraction" in output and "gpu.idle.no_work" in output


def test_gpu_rows_report_window_deltas_of_cumulative_pump_counters():
    output = []
    t = Timings(output=lambda text, **kwargs: output.append(text))

    def pump_metrics(elapsed, busy, starved, blocked, idle):
        t.gpu(
            dict(
                pump_elapsed_seconds=elapsed,
                gpu_busy_seconds=busy,
                gpu_idle_seconds=dict(starved_upstream=starved, blocked_on_persist=blocked, no_work=idle),
            )
        )

    t.gpu({"completed": 0})  # metrics without GPU counters are ignored
    pump_metrics(10, 4, 3, 2, 1)
    t.record("example", 0.1)
    t.report()
    assert t.latest["gpu"]["gpu.busy_fraction"] == dict(fraction=0.4, total_s=4)
    assert t.latest["gpu"]["gpu.idle.starved_upstream"] == dict(fraction=0.3, total_s=3)
    pump_metrics(20, 12, 3, 4, 1)
    t.record("example", 0.1)
    t.report()
    assert t.latest["gpu"]["gpu.busy_fraction"] == dict(fraction=0.8, total_s=8)
    assert t.latest["gpu"]["gpu.idle.blocked_on_persist"] == dict(fraction=0.2, total_s=2)
    assert t.latest["gpu"]["gpu.idle.no_work"] == dict(fraction=0.0, total_s=0)
    assert "gpu.idle.blocked_on_persist" in output[-1]


def test_context_restores_wrappers_after_failure():
    original = stages.pump
    with pytest.raises(RuntimeError, match="stop"):
        with enabled():
            assert stages.pump is not original
            raise RuntimeError("stop")
    assert stages.pump is original


def test_sql_classification_never_contains_sql_or_parameters():
    assert sql_kind("SELECT pg_advisory_xact_lock(1)") == "lock_roundtrip"
    assert sql_kind("INSERT INTO crawler.crops VALUES (%s)") == "crop_write"
    assert sql_kind("SELECT * FROM secret_table") == "read"


def test_opt_in_wrappers_are_restored_on_exit():
    from flockform.crawler import db
    from flockform.crawler.worker import runner as worker

    original = (db.connect, stages.pump, worker.WorkerClients.download)
    with enabled():
        assert db.connect is not original[0]
    assert (db.connect, stages.pump, worker.WorkerClients.download) == original
