from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
from threading import Barrier, get_ident
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from flockform.crawler import db
from flockform.crawler.worker import dedup
from flockform.crawler.worker import runner as worker


def clients(monkeypatch):
    opened = []

    def connect():
        conn = SimpleNamespace(closed=False, broken=False)
        conn.close = lambda: setattr(conn, "closed", True)
        opened.append(conn)
        return conn

    class Client:
        def __init__(self, conn, interval):
            self.conn, self.session, self.owner = conn, Mock(), get_ident()

        def download(self, image_id, resolution, max_bytes):
            assert self.owner == get_ident()
            if image_id == "fail":
                raise RuntimeError("network failed")
            return self.owner

    monkeypatch.setattr(worker.db, "connect", connect)
    monkeypatch.setattr(worker, "Client", Client)
    return worker.WorkerClients(0.2), opened


def test_clients_reuse_per_thread_and_close_all_resources(monkeypatch):
    pool, opened = clients(monkeypatch)
    barrier = Barrier(2)

    def download():
        barrier.wait()
        first = pool.download("1", 2048, 100)
        assert pool.download("2", "original", 100) == first
        barrier.wait()
        return first

    with ThreadPoolExecutor(max_workers=2) as executor:
        owners = list(executor.map(lambda _: download(), range(2)))
    assert len(set(owners)) == len(opened) == 2
    sessions = [c.session for c in pool.clients.values()]
    pool.close()
    assert all(c.closed for c in opened)
    assert all(s.close.call_count == 1 for s in sessions)


def test_failed_or_broken_client_is_replaced_without_hidden_retry(monkeypatch):
    pool, opened = clients(monkeypatch)
    with pytest.raises(RuntimeError, match="network failed"):
        pool.download("fail", 2048, 100)
    assert len(opened) == 1 and opened[0].closed
    pool.download("ok", 2048, 100)
    assert len(opened) == 2
    opened[-1].broken = True
    pool.download("ok", 2048, 100)
    assert len(opened) == 3 and opened[1].closed
    pool.close()


@pytest.mark.parametrize("first_fails", [False, True])
def test_heartbeat_reuses_connection_and_reconnects_on_failure(monkeypatch, first_fails):
    heart = worker.Heartbeats("worker", "area", "cpu", 180)
    connections = []

    class Stop:
        cycles = 0

        def is_set(self):
            return self.cycles >= 2

        def wait(self, seconds):
            self.cycles += 1

    heart.stop = Stop()

    def connect():
        conn = Mock(closed=False, broken=False)
        if not connections and first_fails:
            conn.execute.side_effect = RuntimeError("disconnected")
        connections.append(conn)
        return conn

    monkeypatch.setattr(worker.db, "connect", connect)
    heart.run()
    assert len(connections) == (2 if first_fails else 1)
    assert all(c.close.call_count == 1 for c in connections)


def commit_setup(monkeypatch, cache_hit=False):
    from flockform.storage.database import ExtractionStore

    state = {"inside": False, "features": [], "finished": []}

    @contextmanager
    def completion(conn, task):
        state["inside"] = True
        try:
            yield
        finally:
            state["inside"] = False

    monkeypatch.setattr(db, "completion", completion)
    monkeypatch.setattr(db, "finish", lambda conn, task, detail: state["finished"].append(detail))

    def features(png):
        state["features"].append((png, state["inside"]))
        return {"phash": "0", "points": [], "descriptors": []}

    monkeypatch.setattr(dedup, "features", features)
    register = Mock()
    monkeypatch.setattr(dedup, "register", register)
    store = Mock()
    store.ensure_photo.return_value = 42
    monkeypatch.setattr(ExtractionStore, "from_connection", lambda conn: store)
    crop_ids = [sha256(f"1:{i}".encode()).hexdigest() for i in range(3)]
    statements = []

    def execute(sql, params=None):
        assert state["inside"]
        if params is not None:
            assert sql.count("%s") == len(params)
        statements.append((sql, params))
        rows = []
        if "SELECT tag_index,normalized_png" in sql:
            rows = [{"tag_index": 0, "normalized_png": b"mask"}]
        if "CROSS JOIN LATERAL" in sql:
            rows = [{"tag_index": 1, "id": "old"}]
        if "INSERT INTO crawler.crops" in sql:
            rows = [{"id": i} for i in crop_ids]
        return SimpleNamespace(fetchall=lambda: rows)

    conn = SimpleNamespace(execute=execute)
    task = {"id": 1, "area_id": "area"}
    source = {"image_id": "123", "captured_at": None, "metadata": {"geometry": {"coordinates": [13, 52]}}}
    result = {
        "cache_hit": cache_hit,
        "version": "v",
        "summary": {},
        "config": {},
        "masks": None if cache_hit else [SimpleNamespace(index=0, normalized=b"mask")],
        "crops": [{"index": i, "jpeg": b"crop", "sha256": str(i), "geometry": {}} for i in range(3)],
    }
    return conn, task, source, result, store, register, state, statements, crop_ids


@pytest.mark.parametrize("cache_hit", [False, True])
def test_commit_batches_crops_lookups_and_reuses_fresh_masks(monkeypatch, cache_hit):
    conn, task, source, result, store, register, state, statements, ids = commit_setup(monkeypatch, cache_hit)
    worker._commit_classic(conn, task, source, b"source", {}, result, "original")
    assert sum("INSERT INTO crawler.crops" in sql for sql, _ in statements) == 1
    assert sum("CROSS JOIN LATERAL" in sql for sql, _ in statements) == 1
    assert sum("SELECT tag_index,normalized_png" in sql for sql, _ in statements) == int(cache_hit)
    assert state["features"] == [(b"mask", cache_hit)]
    if not cache_hit:
        assert store.save.call_args.kwargs == {"photo_id": 42}
    else:
        store.save.assert_not_called()
    assert register.call_count == 2  # Exact duplicate at index 1 is not re-registered.
    assert register.call_args_list[0].kwargs["exclude_ids"] == ids[1:]
    assert state["finished"][0]["accepted_masks"] == 1


def test_stale_commit_never_inserts_crops(monkeypatch):
    conn, task, source, result, store, _, state, statements, _ = commit_setup(monkeypatch)

    @contextmanager
    def stale(conn, task):
        raise db.LeaseLost("expired")
        yield

    monkeypatch.setattr(db, "completion", stale)
    with pytest.raises(db.LeaseLost):
        worker._commit_classic(conn, task, source, b"source", {}, result, "original")
    assert statements == [] and state["finished"] == []
    store.save.assert_not_called()


@pytest.mark.parametrize("matches", [False, True])
def test_native_cache_commit_pins_exact_extraction(monkeypatch, matches):
    conn, task, source, result, _, _, state, statements, _ = commit_setup(monkeypatch, True)
    result["summary"]["native_cache"] = {
        "format": 1,
        "masks": {"0": {"normalized_sha256": sha256(b"mask").hexdigest()}},
    }
    execute = conn.execute

    def checked(sql, params=None):
        if "SELECT summary FROM current_extractions" in sql:
            assert state["inside"] and "FOR SHARE" in sql
            return SimpleNamespace(fetchone=lambda: {"summary": result["summary"]} if matches else None)
        return execute(sql, params)

    conn.execute = checked
    if matches:
        worker.commit(conn, task, source, b"source", {}, result, "original")
        assert state["finished"]
    else:
        with pytest.raises(RuntimeError, match="Cached native extraction changed"):
            worker.commit(conn, task, source, b"source", {}, result, "original")
        assert not statements and not state["finished"]


def test_native_cache_commit_rejects_changed_masks(monkeypatch):
    conn, task, source, result, _, _, state, _, _ = commit_setup(monkeypatch, True)
    result["summary"]["native_cache"] = {"masks": {"0": {"normalized_sha256": "wrong"}}}
    execute = conn.execute

    def checked(sql, params=None):
        if "SELECT summary FROM current_extractions" in sql:
            return SimpleNamespace(fetchone=lambda: {"summary": result["summary"]})
        return execute(sql, params)

    conn.execute = checked
    with pytest.raises(RuntimeError, match="Cached native masks changed"):
        worker.commit(conn, task, source, b"source", {}, result, "original")
    assert not state["finished"]


@pytest.mark.parametrize("compatible", [False, True])
def test_additive_commit_never_replaces_existing_photo_masks(monkeypatch, compatible):
    conn, task, source, result, store, _, state, statements, _ = commit_setup(monkeypatch)
    execute = conn.execute

    def checked(sql, params=None):
        if sql.startswith("SELECT id FROM graffiti_photos"):
            return SimpleNamespace(fetchone=lambda: {"id": 42})
        if "SELECT processing_version,summary FROM current_extractions" in sql:
            return SimpleNamespace(
                fetchone=lambda: {
                    "processing_version": result["version"] if compatible else "other",
                    "summary": {"tags": []},
                }
            )
        return execute(sql, params)

    conn.execute = checked
    finished = Mock()
    monkeypatch.setattr(db, "finish", finished)
    worker._commit_classic(conn, task, source, b"source", {}, result, "original", preserve_existing=True)
    store.save.assert_not_called()
    assert not any("INSERT INTO crawler.crops" in sql for sql, _ in statements)
    assert finished.call_args.kwargs["state"] == ("done" if compatible else "rejected")


def test_review_pairs_are_batched(monkeypatch):
    calls = []
    neighbors = [{"id": str(i), "dedup_features": {}} for i in range(4)]

    def execute(sql, params=None):
        assert sql.count("%s") == len(params)
        calls.append((sql, params))
        return SimpleNamespace(fetchall=lambda: neighbors)

    monkeypatch.setattr(dedup, "verify", lambda a, b: {"verified": True, "phash_distance": 0})
    dedup.register(
        SimpleNamespace(execute=execute),
        "new",
        {"metadata": {"geometry": {"coordinates": [13, 52]}}},
        {"phash": "0"},
        "area",
        exclude_ids=["later"],
    )
    assert sum("INSERT INTO crawler.duplicate_pairs" in sql for sql, _ in calls) == 1
    assert sum("UPDATE crawler.crops" in sql for sql, _ in calls) == 1
    assert calls[1][1][2] == ["later"]
