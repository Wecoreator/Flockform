from contextlib import contextmanager
from decimal import Decimal
from threading import Event
from types import SimpleNamespace

import psycopg
import pytest
from psycopg.pq import TransactionStatus

from flockform.crawler.discovery import mapillary
from flockform.crawler.worker import io_optimizations as io
from flockform.crawler.worker import stages
from flockform.storage.database import ExtractionStore


def client(conn):
    value = mapillary.Client.__new__(mapillary.Client)
    value.conn, value.rate_key, value.interval = conn, "private-key", 0.2
    return value


def test_atomic_reservation_is_one_statement_before_sleep(monkeypatch):
    events = []

    def execute(sql, params):
        events.append(("reserve", sql, params))
        return SimpleNamespace(fetchone=lambda: {"wait": Decimal(".4")})

    conn = SimpleNamespace(
        autocommit=True,
        info=SimpleNamespace(transaction_status=TransactionStatus.IDLE, pipeline_status=0),
        execute=execute,
    )
    monkeypatch.setattr(io, "time", SimpleNamespace(sleep=lambda seconds: events.append(("sleep", seconds))))
    with io.enabled(rate_limit=True, pipeline_writes=False):
        client(conn).rate_limit()
    assert len(events) == 2 and events[1] == ("sleep", 0.4)
    assert events[0][2] == ("private-key", 0.2, 0.2, 0.2)
    sql = events[0][1]
    assert "ON CONFLICT (key) DO UPDATE" in sql
    assert "greatest(limits.next_request,now())" in sql


@pytest.mark.parametrize(
    "autocommit,status,pipeline",
    [
        (False, TransactionStatus.IDLE, 0),
        (True, TransactionStatus.INTRANS, 0),
        (True, TransactionStatus.IDLE, 1),
    ],
)
def test_unusual_connection_keeps_original_limiter(monkeypatch, autocommit, status, pipeline):
    called = []
    monkeypatch.setattr(mapillary.Client, "rate_limit", lambda self: called.append("original"))
    conn = SimpleNamespace(
        autocommit=autocommit, info=SimpleNamespace(transaction_status=status, pipeline_status=pipeline)
    )
    with io.enabled(rate_limit=True, pipeline_writes=False):
        client(conn).rate_limit()
    assert called == ["original"]


def test_failed_reservation_does_not_sleep_or_retry(monkeypatch):
    def execute(*args):
        raise ValueError("reservation failed")

    conn = SimpleNamespace(
        autocommit=True,
        info=SimpleNamespace(transaction_status=TransactionStatus.IDLE, pipeline_status=0),
        execute=execute,
    )
    monkeypatch.setattr(io, "time", SimpleNamespace(sleep=lambda seconds: pytest.fail("must not sleep")))
    with io.enabled(rate_limit=True, pipeline_writes=False):
        with pytest.raises(ValueError, match="reservation failed"):
            client(conn).rate_limit()


@pytest.mark.parametrize("failure", [False, True])
@pytest.mark.parametrize("method", ["ensure_photo", "save"])
def test_pipeline_keeps_order_and_surfaces_deferred_error(monkeypatch, failure, method):
    events = []

    class Conn:
        info = SimpleNamespace(transaction_status=TransactionStatus.INTRANS)

        def cursor(self, **kwargs):
            return self

        def execute(self, sql, params=None):
            events.append(sql)
            return self

        @contextmanager
        def pipeline(self):
            events.append("pipeline enter")
            yield
            events.append("flush")
            if failure:
                raise RuntimeError("deferred write failure")

        def transaction(self):
            pytest.fail("fake save does not need a transaction")

    def save(self, *args, **kwargs):
        self.conn.execute("first")
        self.conn.execute("second")
        return "result"

    monkeypatch.setattr(ExtractionStore, method, save)
    with io.enabled(rate_limit=False, pipeline_writes=True):
        store = ExtractionStore.from_connection(Conn())
        if failure:
            with pytest.raises(RuntimeError, match="deferred write failure"):
                getattr(store, method)()
        else:
            assert getattr(store, method)() == "result"
    assert events == ["pipeline enter", "first", "second", "flush"]
    assert getattr(ExtractionStore, method) is save


def test_no_pipeline_for_standalone_caller_or_missing_outer_transaction(monkeypatch):
    calls = []
    monkeypatch.setattr(ExtractionStore, "save", lambda self: calls.append("save"))
    with io.enabled(rate_limit=False, pipeline_writes=True):
        ExtractionStore.__new__(ExtractionStore).save()
        conn = SimpleNamespace(info=SimpleNamespace(transaction_status=TransactionStatus.IDLE))
        ExtractionStore.from_connection(conn).save()
    assert calls == ["save", "save"]


def test_unsupported_pipeline_fails_explicitly_but_rate_only_is_available(monkeypatch):
    monkeypatch.setattr(type(psycopg.capabilities), "has_pipeline", lambda self: False)
    with pytest.raises(RuntimeError, match="does not support pipeline"):
        with io.enabled():
            pytest.fail("must not enter")
    with io.enabled(rate_limit=True, pipeline_writes=False):
        conn = SimpleNamespace(autocommit=True, info=SimpleNamespace(transaction_status=TransactionStatus.IDLE))
        assert io.idle_autocommit(conn)


def test_modes_restore_all_wrappers():
    original = (
        mapillary.Client.rate_limit,
        ExtractionStore.from_connection.__func__,
        ExtractionStore.ensure_photo,
        ExtractionStore.save,
        stages.pump,
    )
    with pytest.raises(ValueError):
        with io.enabled():
            raise ValueError("stop")
    after = (
        mapillary.Client.rate_limit,
        ExtractionStore.from_connection.__func__,
        ExtractionStore.ensure_photo,
        ExtractionStore.save,
        stages.pump,
    )
    assert original == after


def test_mode_is_reported_with_timings_without_changing_task_result():
    from flockform.crawler.worker.timings import enabled as measure

    snapshots = []
    jobs = iter(range(2))

    def job():
        yield "persist"
        return True

    def claim():
        return job() if next(jobs, None) is not None else None

    with io.enabled(rate_limit=True, pipeline_writes=True), measure(every=1):
        result = stages.pump(
            claim,
            capacity=2,
            cpu_threads=1,
            io_threads=1,
            idle_seconds=0.1,
            stop=Event(),
            limit=2,
            metrics=snapshots.append,
        )
    assert result["completed"] == 2
    assert any("timings" in row for row in snapshots)
    assert all(row["io_optimizations"] == dict(rate_limit=True, pipeline_writes=True) for row in snapshots)
