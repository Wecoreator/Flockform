from contextlib import ExitStack
from threading import Lock, get_ident
from types import SimpleNamespace

import pytest
import torch

import flockform.ingestion.reference
from flockform.crawler.config import Config
from flockform.crawler.worker import runner as worker


@pytest.mark.parametrize("case", ["ordinary", "oom", "reuse", "incompatible"])
@pytest.mark.parametrize("timing_mode", [False, True])
@pytest.mark.parametrize("optimize_io", [False, True])
def test_real_worker_orchestration_fences_commits_retries_and_cleans_up(monkeypatch, case, timing_mode, optimize_io):
    oom = case == "oom"
    reuse = case in {"reuse", "incompatible"}
    main = get_ident()
    config = Config.model_validate(
        dict(
            area=dict(name="test", bbox=[13, 52, 13.1, 52.1]),
            mapping=dict(additive=reuse),
            workers=dict(device="cpu", pipeline_capacity=2, max_batch_claim=2, adaptive=dict(enabled=False)),
        )
    )
    area = dict(status="ready", recipe="test", config=config.model_dump(), avg_yaml="unused")
    states, failures, opened, children = {}, [], [], []
    setups = []

    class Connection:
        closed = broken = False

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

        def close(self):
            self.closed = True

        def execute(self, sql, params=None):
            if "FROM crawler.areas" in sql:
                row = area
            elif "FROM crawler.sources" in sql:
                row = {"image_id": params[1]}
            elif "pg_try_advisory_lock" in sql:
                row = {"locked": True}
            else:
                row = None
            return SimpleNamespace(fetchone=lambda: row)

    def connect():
        conn = Connection()
        opened.append(conn)
        return conn

    def claim(*args):
        index = len(states)
        if index >= (1 if reuse else 2 if oom else 3):
            return None
        states[index] = "leased"
        return dict(id=index, area_id="area", payload={"image_id": str(index)}, lease_token="token")

    def fail(conn, task, message, *args, **kwargs):
        assert not conn.closed
        states[task["id"]] = "retry"
        failures.append(task["id"])

    def commit(conn, task, source, data, quality, result, resolution):
        assert get_ident() != main, "Database commit blocked the GPU owner"
        assert not conn.closed and states[task["id"]] == "leased"
        states[task["id"]] = "done"

    def finish(conn, task, detail, state="done"):
        assert reuse
        assert detail["reused_from_task_id"] == 99
        states[task["id"]] = state

    class Heart:
        def __init__(self, *args):
            self.lock, self.lost, self.metrics = Lock(), set(), {}
            self.thread = SimpleNamespace(start=lambda: None)
            self.tasks = set()

        def add(self, task):
            self.tasks.add(task["id"])

        def remove(self, task):
            self.tasks.remove(task["id"])

        def close(self):
            assert not self.tasks

    class Child:
        closed = False

        def __init__(self):
            self.store = SimpleNamespace(lookup=None)

        def process_steps(self, data, image_id):
            yield "prepare"
            assert get_ident() != main
            yield "detect"
            assert get_ident() == main
            if oom:
                raise torch.cuda.OutOfMemoryError("test OOM")
            yield "source"
            assert get_ident() != main
            yield "segment"
            assert get_ident() == main
            yield "finish"
            assert get_ident() != main
            return dict(masks=[], crops=[], summary={})

        def close(self):
            self.closed = True

    class Owner:
        def __init__(self, *args, **kwargs):
            self.service = SimpleNamespace(cfg=None, _initialize_stages=lambda: setups.append(get_ident()))

        def fork(self):
            child = Child()
            children.append(child)
            return child

        def close(self):
            pass

    def download(task, *args):
        assert not reuse, "Previously completed IDs must not be downloaded/inferred again"
        assert get_ident() != main
        if task["id"] == 0 and not oom:
            raise RuntimeError("download failed")
        return str(task["id"]).encode(), {"accepted": True}

    monkeypatch.setattr(worker.db, "check", lambda: None)
    monkeypatch.setattr(worker.db, "connect", connect)
    monkeypatch.setattr(worker.db, "claim", claim)
    monkeypatch.setattr(worker.db, "claim_many", lambda *args, limit=1, **kwargs: [t for t in (claim(),) if t])
    monkeypatch.setattr(worker.db, "release", lambda conn, task: True)
    monkeypatch.setattr(worker.WorkerClients, "prefetch", lambda self, ids, resolutions: 0)
    monkeypatch.setattr(worker.db, "fail", fail)
    from contextlib import nullcontext

    monkeypatch.setattr(worker.db, "completion", lambda *args: nullcontext())
    monkeypatch.setattr(worker.db, "finish", finish)
    monkeypatch.setattr(worker, "commit", commit)
    monkeypatch.setattr(worker, "download", download)
    monkeypatch.setattr(worker, "Heartbeats", Heart)
    monkeypatch.setattr(worker.signal, "signal", lambda *args: None)
    monkeypatch.setattr(torch, "set_num_threads", lambda *args: None)
    monkeypatch.setattr(torch, "set_num_interop_threads", lambda *args: None)
    monkeypatch.setattr(flockform.ingestion.reference, "ReferencePipeline", Owner)
    if reuse:
        from flockform.crawler.discovery import additive
        from flockform.storage import database as flockform_database

        monkeypatch.setattr(flockform_database, "extraction_config", lambda cfg: {"algorithm": "test"})
        prior = dict(
            task_id=99,
            photo_id=42,
            processing_version="v",
            current_version="v",
            extraction_config={"algorithm": "test" if case == "reuse" else "old"},
            processing=config.processing.model_dump(mode="json"),
        )
        monkeypatch.setattr(additive, "history", lambda conn, ids: {image_id: prior for image_id in ids})

    from flockform.crawler.worker.io_optimizations import enabled as optimize
    from flockform.crawler.worker.timings import enabled

    with ExitStack() as stack:
        if optimize_io:
            stack.enter_context(optimize())
        if timing_mode:
            stack.enter_context(enabled(every=1))
        if oom:
            with pytest.raises(torch.cuda.OutOfMemoryError):
                worker.run("area", limit=2)
            assert failures and all(s == "retry" for s in states.values())
        elif reuse:
            result = worker.run("area", limit=1)
            assert result["completed"] == 1
            assert states == {0: "done" if case == "reuse" else "rejected"}
            assert failures == [] and children == []
        else:
            result = worker.run("area", limit=2)
            assert result["completed"] == 2
            assert states == {0: "retry", 1: "done", 2: "done"}
            assert failures == [0]
    assert setups == [main]
    assert all(conn.closed for conn in opened)
    assert all(child.closed for child in children)
