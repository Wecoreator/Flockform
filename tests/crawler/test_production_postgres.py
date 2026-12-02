"""Real PostgreSQL/PostGIS tests. Never connect to a production database."""

import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import UTC, datetime
from hashlib import sha256
from io import BytesIO

import numpy as np
import psycopg
import pytest
from PIL import Image
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from flockform.crawler import db
from flockform.crawler.schema import SQL
from flockform.crawler.worker.runner import commit
from flockform.storage.database import StoredMask, _png
from flockform.storage.schema import SCHEMA_SQL


class Connection:
    def __init__(self, connection, schema):
        self.real, self.schema = connection, schema

    def __getattr__(self, name):
        return getattr(self.real, name)

    def rewrite(self, query):
        if not isinstance(query, str):
            query = query.as_string(self.real)
        return query.replace("crawler.", f'"{self.schema}".')

    def execute(self, query, params=None):
        return self.real.execute(self.rewrite(query), params)

    def transaction(self):
        return self.real.transaction()

    def cursor(self, **kwargs):
        cursor = self.real.cursor(**kwargs)
        outer = self

        class Cursor:
            def __getattr__(self, name):
                return getattr(cursor, name)

            def execute(self, query, params=None):
                cursor.execute(outer.rewrite(query), params)
                return self

        return Cursor()


@pytest.fixture
def pg():
    dsn = os.getenv("GRAFFITI_TEST_DATABASE_URL")
    if not dsn:
        pytest.skip("Set GRAFFITI_TEST_DATABASE_URL to a disposable PostGIS database")
    if not psycopg.conninfo.conninfo_to_dict(dsn).get("dbname", "").endswith("_test"):
        pytest.fail("Test database name must end in _test")
    admin = psycopg.connect(dsn, autocommit=True, row_factory=dict_row)
    assert admin.execute("SELECT 1 FROM pg_extension WHERE extname='postgis'").fetchone(), "PostGIS required"
    schema = "production_test_" + uuid.uuid4().hex
    admin.execute(psycopg.sql.SQL("CREATE SCHEMA {}").format(psycopg.sql.Identifier(schema)))
    opened = []

    def open_conn():
        conn = psycopg.connect(dsn, autocommit=True, row_factory=dict_row)
        conn.execute(psycopg.sql.SQL("SET search_path TO {},public").format(psycopg.sql.Identifier(schema)))
        opened.append(conn)
        return Connection(conn, schema)

    try:
        first = open_conn()
        first.execute(SCHEMA_SQL)
        first.execute(SQL.replace("CREATE SCHEMA IF NOT EXISTS crawler;", ""))
        first.execute(
            "INSERT INTO crawler.areas(id,name,config,avg_yaml,recipe,status) VALUES ('area','test','{}','test','test','ready')"
        )
        yield open_conn
    finally:
        for conn in opened:
            conn.close()
        admin.execute(psycopg.sql.SQL("DROP SCHEMA {} CASCADE").format(psycopg.sql.Identifier(schema)))
        admin.close()


def task(conn, key="123"):
    conn.execute(
        "INSERT INTO crawler.tasks(area_id,kind,external_key,region,payload) VALUES ('area','process',%s,'r',%s)",
        (key, Jsonb({"image_id": key})),
    )
    return db.claim(conn, "area", "process", uuid.uuid4(), 180, 5)


def test_real_concurrent_claims_are_disjoint(pg):
    a, b = pg(), pg()
    first = task(a, "1")
    second = task(b, "2")
    assert first["id"] != second["id"]
    assert db.claim(a, "area", "process", uuid.uuid4(), 180, 5) is None


def test_real_expired_lease_is_reassigned_and_stale_completion_fenced(pg):
    a, b = pg(), pg()
    old = task(a)
    a.execute("UPDATE crawler.tasks SET lease_until=now()-interval '1 second' WHERE id=%s", (old["id"],))
    new = db.claim(b, "area", "process", uuid.uuid4(), 180, 5)
    assert old["id"] == new["id"] and old["lease_token"] != new["lease_token"]
    with pytest.raises(db.LeaseLost):
        with db.completion(a, old):
            db.finish(a, old, {"stale": True})
    with db.completion(b, new):
        db.finish(b, new, {"valid": True})
    assert b.execute("SELECT result FROM crawler.tasks WHERE id=%s", (new["id"],)).fetchone()["result"] == {
        "valid": True
    }


def payload():
    stream = BytesIO()
    Image.new("RGB", (80, 60), "grey").save(stream, format="JPEG")
    data = stream.getvalue()
    mask = np.zeros((128, 128), np.uint8)
    mask[30:100, 50:60] = 255
    png = _png(mask)
    stored = StoredMask(0, [10, 10, 40, 40], png, png, png, 2, [1, 2, 3], "#010203", True)
    result = {
        "cache_hit": False,
        "version": "a" * 64,
        "summary": {"tags": [], "geometry": {"original_size": [80, 60], "preprocessed_size": [80, 60]}},
        "masks": [stored],
        "config": {},
        "crops": [
            {"index": 0, "jpeg": data, "sha256": sha256(data).hexdigest(), "geometry": {"box_xyxy": [10, 10, 40, 40]}}
        ],
    }
    source = {
        "image_id": "123",
        "captured_at": datetime.now(UTC),
        "metadata": {"geometry": {"coordinates": [2.3, 48.8]}},
    }
    return data, result, source


@pytest.mark.parametrize("optimized", [False, True])
def test_real_atomic_commit_is_avg_compatible_and_never_saves_source_bytes(pg, optimized):
    from flockform.crawler.worker.io_optimizations import enabled

    conn = pg()
    job = task(conn)
    data, result, source = payload()
    conn.execute(
        "INSERT INTO crawler.sources(area_id,image_id,sequence_id,captured_at,location,metadata) VALUES ('area','123','seq',now(),ST_SetSRID(ST_MakePoint(2.3,48.8),4326)::geography,%s)",
        (Jsonb(source["metadata"]),),
    )
    with enabled() if optimized else nullcontext():
        commit(conn, job, source, data, {"accepted": True}, result, 2048)
    asset = conn.execute("SELECT * FROM original_assets").fetchone()
    assert asset["backend"] == "mapillary" and asset["original_bytes"] is None
    assert conn.execute("SELECT latitude,longitude FROM graffiti_photos").fetchone() == {
        "latitude": 48.8,
        "longitude": 2.3,
    }
    assert conn.execute("SELECT count(*) AS n FROM graffiti_tags").fetchone()["n"] == 1
    assert conn.execute("SELECT count(*) AS n FROM crawler.crops").fetchone()["n"] == 1
    tags = conn.execute("SELECT cleaned_png,normalized_png,skeleton_png FROM graffiti_tags").fetchone()
    assert all(bytes(value) == result["masks"][0].normalized for value in tags.values())
    assert conn.execute("SELECT status FROM crawler.tasks WHERE id=%s", (job["id"],)).fetchone()["status"] == "done"
    with enabled() if optimized else nullcontext():
        with pytest.raises(db.LeaseLost):
            commit(conn, job, source, data, {"accepted": True}, result, 2048)
    assert conn.execute("SELECT count(*) AS n FROM crawler.crops").fetchone()["n"] == 1


def test_real_atomic_rate_reservations_coordinate_concurrency_and_cooldown(pg):
    from flockform.crawler.worker.io_optimizations import RESERVE_SLOT

    conn = pg()
    key = "concurrent-rate-test"
    spacing = 0.05
    cooldown = conn.execute(
        """INSERT INTO crawler.rate_limits(key,next_request)
        VALUES (%s,now()+interval '1 hour') RETURNING next_request""",
        (key,),
    ).fetchone()["next_request"]

    def reserve(_):
        current = pg()
        return current.execute(
            RESERVE_SLOT + ",next_request AS slot,now() AS clock", (key, spacing, spacing, spacing)
        ).fetchone()

    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(reserve, range(8)))
    slots = sorted(r["slot"] for r in rows)
    assert abs((slots[0] - cooldown).total_seconds() - spacing) < 0.00001
    assert all(abs((b - a).total_seconds() - spacing) < 0.00001 for a, b in zip(slots, slots[1:]))
    for row in rows:
        expected = max(0, (row["slot"] - row["clock"]).total_seconds() - spacing)
        assert abs(float(row["wait"]) - expected) < 0.00001


@pytest.mark.parametrize("method", ["ensure_photo", "save"])
def test_real_deferred_pipeline_failure_rolls_back_photo_and_completion(pg, monkeypatch, method):
    from flockform.crawler.worker.io_optimizations import enabled
    from flockform.storage.database import ExtractionStore

    conn = pg()
    job = task(conn)
    data, result, source = payload()
    original = getattr(ExtractionStore, method)

    def broken(self, *args, **kwargs):
        value = original(self, *args, **kwargs)
        self.conn.execute("SELECT 1/0")  # Deferred error before the pipeline returns.
        return value

    monkeypatch.setattr(ExtractionStore, method, broken)
    from flockform.crawler.worker.runner import _commit_classic  # injection points exist only there

    with enabled():
        with pytest.raises(psycopg.errors.DivisionByZero):
            _commit_classic(conn, job, source, data, {"accepted": True}, result, 2048)
    assert conn.execute("SELECT status FROM crawler.tasks WHERE id=%s", (job["id"],)).fetchone()["status"] == "leased"
    for table in (
        "original_assets",
        "graffiti_photos",
        "photo_sources",
        "current_extractions",
        "graffiti_tags",
        "crawler.runs",
        "crawler.crops",
    ):
        assert conn.execute("SELECT count(*) AS n FROM " + table).fetchone()["n"] == 0


def test_real_additive_history_and_identical_source_preservation(pg):
    from flockform.crawler.config import Config
    from flockform.crawler.discovery import additive

    config = Config.model_validate({"area": {"name": "test", "bbox": [2, 48, 3, 49]}})
    conn = pg()
    conn.execute("UPDATE crawler.areas SET config=%s WHERE id='area'", (Jsonb(config.model_dump(mode="json")),))
    first = task(conn, "123")
    data, result, source = payload()
    commit(conn, first, source, data, {"accepted": True}, result, 2048)
    previous = additive.history(conn, ["123"])["123"]
    assert additive.decision(previous, {}, config.processing) == "previously-processed"
    original = conn.execute("SELECT normalized_png FROM graffiti_tags").fetchone()["normalized_png"]

    alias = task(conn, "456")
    commit(conn, alias, dict(source, image_id="456"), data, {}, result, 2048, preserve_existing=True)
    assert (
        conn.execute("SELECT result FROM crawler.tasks WHERE id=%s", (alias["id"],)).fetchone()["result"]["additive"]
        == "reused-identical-source"
    )
    assert additive.decision(additive.history(conn, ["456"])["456"], {}, config.processing) == "previously-processed"

    incompatible = task(conn, "789")
    changed = dict(result, version="b" * 64)
    commit(conn, incompatible, dict(source, image_id="789"), data, {}, changed, 2048, preserve_existing=True)
    assert (
        conn.execute("SELECT status FROM crawler.tasks WHERE id=%s", (incompatible["id"],)).fetchone()["status"]
        == "rejected"
    )
    assert (
        additive.decision(additive.history(conn, ["789"])["789"], {}, config.processing) == "prior-result-incompatible"
    )
    assert conn.execute("SELECT count(*) AS n FROM crawler.crops").fetchone()["n"] == 1
    assert conn.execute("SELECT normalized_png FROM graffiti_tags").fetchone()["normalized_png"] == original
    assert (
        conn.execute("SELECT processing_version FROM current_extractions").fetchone()["processing_version"].strip()
        == "a" * 64
    )


def test_real_result_failure_rolls_back_extraction_crops_and_task_ack(pg, monkeypatch):
    conn = pg()
    job = task(conn)
    data, result, source = payload()
    from flockform.crawler.worker import dedup

    def failure(*args, **kwargs):
        raise RuntimeError("injected commit failure")

    monkeypatch.setattr(dedup, "register", failure)
    from flockform.crawler.worker.runner import _commit_classic  # dedup.register is classic-only

    with pytest.raises(RuntimeError, match="injected"):
        _commit_classic(conn, job, source, data, {"accepted": True}, result, 2048)
    assert conn.execute("SELECT count(*) AS n FROM original_assets").fetchone()["n"] == 0
    assert conn.execute("SELECT count(*) AS n FROM crawler.crops").fetchone()["n"] == 0
    assert conn.execute("SELECT status FROM crawler.tasks WHERE id=%s", (job["id"],)).fetchone()["status"] == "leased"


def test_real_fast_commit_deferred_failure_after_ack_rolls_everything_back(pg):
    # Error deferred inside the final pipelined block, AFTER the task 'done' UPDATE was sent.
    conn = pg()
    job = task(conn)
    data, result, source = payload()
    execute = conn.execute

    def failing(query, params=None):
        out = execute(query, params)
        if query.lstrip().startswith("INSERT INTO crawler.events"):
            execute("SELECT 1/0")
        return out

    conn.execute = failing
    with pytest.raises(psycopg.errors.DivisionByZero):
        commit(conn, job, source, data, {"accepted": True}, result, 2048)
    conn.execute = execute
    assert conn.execute("SELECT status FROM crawler.tasks WHERE id=%s", (job["id"],)).fetchone()["status"] == "leased"
    for table in (
        "original_assets",
        "graffiti_photos",
        "photo_sources",
        "current_extractions",
        "graffiti_tags",
        "crawler.runs",
        "crawler.crops",
        "crawler.events",
    ):
        assert conn.execute("SELECT count(*) AS n FROM " + table).fetchone()["n"] == 0, table


def test_real_borrowed_store_does_not_close_or_commit_callers_connection(pg):
    from flockform.storage.database import ExtractionStore

    conn = pg()
    with conn.transaction():
        store = ExtractionStore.from_connection(conn)
        assert store.has_extraction("0" * 64, "a" * 64) is False
    assert conn.execute("SELECT 1 AS ok").fetchone()["ok"] == 1


def test_real_parallel_workers_claim_each_job_once(pg):
    seed = pg()
    for i in range(30):
        seed.execute(
            "INSERT INTO crawler.tasks(area_id,kind,external_key,region,payload) VALUES ('area','process',%s,'r','{}')",
            (str(i),),
        )
    connections = [pg() for _ in range(6)]

    def collect(conn):
        jobs = []
        while True:
            job = db.claim(conn, "area", "process", uuid.uuid4(), 180, 5)
            if job is None:
                return jobs
            jobs.append(job["id"])

    with ThreadPoolExecutor(max_workers=6) as pool:
        ids = [job for group in pool.map(collect, connections) for job in group]
    assert len(ids) == len(set(ids)) == 30


def test_real_heartbeat_cannot_resurrect_an_expired_lease(pg):
    conn = pg()
    job = task(conn)
    assert db.heartbeat(conn, job, 180)
    conn.execute("UPDATE crawler.tasks SET lease_until=now()-interval '1 second' WHERE id=%s", (job["id"],))
    assert not db.heartbeat(conn, job, 180)


def test_real_disconnected_worker_rolls_back_uncommitted_acknowledgement(pg):
    owner, replacement = pg(), pg()
    job = task(owner)
    # Simulate loss of the worker connection during its result transaction.
    owner.execute("BEGIN")
    owner.execute("INSERT INTO crawler.events(area_id,task_id,event) VALUES ('area',%s,'uncommitted')", (job["id"],))
    db.finish(owner, job, {"should_not_survive": True})
    owner.real.close()
    assert (
        replacement.execute("SELECT status FROM crawler.tasks WHERE id=%s", (job["id"],)).fetchone()["status"]
        == "leased"
    )
    assert replacement.execute("SELECT count(*) AS n FROM crawler.events").fetchone()["n"] == 0
    replacement.execute("UPDATE crawler.tasks SET lease_until=now()-interval '1 second' WHERE id=%s", (job["id"],))
    recovered = db.claim(replacement, "area", "process", uuid.uuid4(), 180, 5)
    assert recovered["id"] == job["id"]
    with db.completion(replacement, recovered):
        db.finish(replacement, recovered, {"recovered": True})


def test_real_bootstrap_then_runtime_only_startup(pg, monkeypatch):
    from urllib.parse import urlsplit, urlunsplit

    admin = pg().real
    suffix = uuid.uuid4().hex
    database = "bootstrap_" + suffix + "_test"
    role = "runtime_" + suffix
    password = uuid.uuid4().hex
    parts = urlsplit(os.environ["GRAFFITI_TEST_DATABASE_URL"])
    assert parts.scheme in ("postgres", "postgresql"), "Use a PostgreSQL URL for bootstrap tests"
    admin_url = urlunsplit((parts.scheme, parts.netloc, "/" + database, parts.query, ""))
    host = parts.hostname
    if ":" in host:
        host = "[" + host + "]"
    runtime_url = urlunsplit(
        (
            parts.scheme,
            f"{role}:{password}@{host}" + (f":{parts.port}" if parts.port else ""),
            "/" + database,
            parts.query,
            "",
        )
    )
    try:
        monkeypatch.setenv("DATABASE_ADMIN_URL", admin_url)
        monkeypatch.setenv("DATABASE_URL", runtime_url)
        db.initialize()
        monkeypatch.delenv("DATABASE_ADMIN_URL")
        db.initialize()  # must succeed without administrator credentials or DDL
        with db.connect() as conn:
            assert conn.execute("SELECT max(version) AS v FROM crawler.schema_version").fetchone()["v"] == 1
            conn.execute(
                "INSERT INTO crawler.areas(id,name,config,avg_yaml,recipe) VALUES ('runtime','runtime','{}','test','test')"
            )
            conn.execute(
                "INSERT INTO crawler.tasks(area_id,kind,external_key,region,payload) VALUES ('runtime','map','1','r','{}')"
            )
            assert conn.execute("SELECT count(*) AS n FROM crawler.tasks").fetchone()["n"] == 1
            assert not conn.execute("SELECT rolsuper FROM pg_roles WHERE rolname=current_user").fetchone()["rolsuper"]
    finally:
        admin.execute(
            psycopg.sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(psycopg.sql.Identifier(database))
        )
        admin.execute(psycopg.sql.SQL("DROP ROLE IF EXISTS {}").format(psycopg.sql.Identifier(role)))


def test_real_mapping_page_checkpoint_and_route_finalization(pg, monkeypatch):
    from flockform.crawler.config import Config
    from flockform.crawler.discovery import mapping

    conn = pg()
    config = Config.model_validate(
        {"area": {"name": "test", "bbox": [2.30, 48.80, 2.305, 48.805]}, "mapping": {"max_pages_per_cell": 1}}
    )
    conn.execute("UPDATE crawler.areas SET status='mapping' WHERE id='area'")
    conn.execute(
        "INSERT INTO crawler.tasks(area_id,kind,external_key,region,payload) VALUES ('area','map','cell','cell',%s)",
        (Jsonb({"bbox": [2.30, 48.80, 2.305, 48.805]}),),
    )
    responses = [
        {
            "data": [
                {
                    "id": "123",
                    "sequence": "walk",
                    "geometry": {"coordinates": [2.301, 48.801]},
                    "captured_at": 1730000000000,
                    "on_foot": True,
                    "is_pano": False,
                },
                {
                    "id": "124",
                    "sequence": "walk",
                    "geometry": {"coordinates": [2.302, 48.802]},
                    "captured_at": 1730000001000,
                    "on_foot": True,
                    "is_pano": False,
                },
                {
                    "id": "125",
                    "sequence": "walk",
                    "geometry": {"coordinates": [2.303, 48.803]},
                    "captured_at": 1730000002000,
                    "on_foot": True,
                    "is_pano": False,
                },
            ],
            "paging": {
                "next": "https://graph.mapillary.com/images?after=page2&access_token=never-save",
                "cursors": {"after": "page2"},
            },
        },
        {
            "data": [
                {
                    "id": "124",
                    "sequence": "walk",
                    "geometry": {"coordinates": [2.302, 48.802]},
                    "captured_at": 1730000001000,
                    "on_foot": True,
                    "is_pano": False,
                }
            ]
        },
        {"data": []},
        {"data": []},
        {"data": []},
    ]

    class Client:
        def __init__(self, *args):
            pass

        def images(self, bbox, after):
            assert after is None  # Never rely on undocumented bbox pagination.
            return responses.pop(0)

    monkeypatch.setattr(mapping, "Client", Client)
    first = db.claim(conn, "area", "map", uuid.uuid4(), 180, 5)
    mapping.map_cell(conn, first, config)
    checkpoint = conn.execute("SELECT status,payload FROM crawler.tasks WHERE id=%s", (first["id"],)).fetchone()
    assert checkpoint["status"] == "ready"
    assert len(checkpoint["payload"]["discovery_pending"]) == 4
    assert "after" not in checkpoint["payload"]
    assert "never-save" not in str(checkpoint)
    # One JSON batch inserted all three unique images for the page.
    assert conn.execute("SELECT count(*) AS n FROM crawler.sources").fetchone()["n"] == 3
    assert conn.execute("SELECT count(*) AS n FROM crawler.sources WHERE captured_at IS NOT NULL").fetchone()["n"] == 3
    assert not mapping.finalize(conn, "area", config)
    for remaining in (3, 2, 1, 0):
        resumed = db.claim(conn, "area", "map", uuid.uuid4(), 180, 5)
        mapping.map_cell(conn, resumed, config)
        saved = conn.execute("SELECT payload FROM crawler.tasks WHERE id=%s", (first["id"],)).fetchone()
        assert len(saved["payload"]["discovery_pending"]) == remaining
    # A repeated id across pages upserts instead of failing the batch.
    assert conn.execute("SELECT count(*) AS n FROM crawler.sources").fetchone()["n"] == 3
    assert mapping.finalize(conn, "area", config)
    assert conn.execute("SELECT status FROM crawler.areas WHERE id='area'").fetchone()["status"] == "ready"
    assert conn.execute("SELECT count(*) AS n FROM crawler.tasks WHERE kind='process'").fetchone()["n"] == 3
    assert conn.execute("SELECT count(*) AS n FROM crawler.samples WHERE state='pending'").fetchone()["n"] == 3
    assert conn.execute("SELECT count(*) AS n FROM original_assets").fetchone()["n"] == 0


def test_real_selected_walking_finalization_enforces_gpu_budget(pg):
    from flockform.crawler.config import Config
    from flockform.crawler.discovery import mapping

    conn = pg()
    config = Config.model_validate(
        {
            "area": {"name": "test", "bbox": [2.30, 48.80, 2.305, 48.805]},
            "mapping": {"max_gpu_images": 1, "max_metadata_images": 3, "sample_spacing_m": 50},
        }
    )
    payload = {"bbox": [2.30, 48.80, 2.305, 48.805], "selection_version": 2, "gpu_budget": 1, "metadata_budget": 3}
    conn.execute(
        "INSERT INTO crawler.tasks(area_id,kind,external_key,region,payload,status,result) VALUES ('area','map','tile','tile',%s,'done','{}')",
        (Jsonb(payload),),
    )
    for i, foot in enumerate((True, True, False)):
        coords = [2.301 + i * 0.001, 48.801 + i * 0.001]
        metadata = {
            "geometry": {"coordinates": coords},
            "on_foot": foot,
            "is_pano": False,
            "quality_score": 0.9,
            "compass_angle": 0,
        }
        conn.execute(
            "INSERT INTO crawler.sources(area_id,image_id,sequence_id,captured_at,location,metadata) VALUES ('area',%s,'seq',%s,ST_SetSRID(ST_MakePoint(%s,%s),4326)::geography,%s)",
            (str(i + 100), datetime(2024, 10, 1, tzinfo=UTC), *coords, Jsonb(metadata)),
        )
    assert mapping.finalize(conn, "area", config)
    tasks = conn.execute("SELECT payload FROM crawler.tasks WHERE kind='process'").fetchall()
    assert len(tasks) == 1 and tasks[0]["payload"]["image_id"] in {"100", "101"}
    assert (
        conn.execute("SELECT count(*) AS n FROM crawler.samples WHERE state='not-selected-budget'").fetchone()["n"] == 1
    )


def test_real_batched_claims_are_exclusive_ordered_and_release_refunds(pg):
    seed = pg()
    for i in range(10):
        seed.execute(
            "INSERT INTO crawler.tasks(area_id,kind,external_key,region,payload,ordinal) VALUES ('area','process',%s,'r','{}',%s)",
            (str(i), i),
        )
    a, b = pg(), pg()
    first = db.claim_many(a, "area", "process", uuid.uuid4(), 600, 5, limit=4)
    second = db.claim_many(b, "area", "process", uuid.uuid4(), 600, 5, limit=4)
    assert [t["ordinal"] for t in first] == [0, 1, 2, 3] and [t["ordinal"] for t in second] == [4, 5, 6, 7]
    assert all(t["status"] == "leased" and t["attempts"] == 1 for t in first + second)
    assert db.release(a, first[3]) and not db.release(a, first[3])
    row = seed.execute(
        "SELECT status,attempts,lease_token FROM crawler.tasks WHERE id=%s", (first[3]["id"],)
    ).fetchone()
    assert row["status"] == "retry" and row["attempts"] == 0 and row["lease_token"] is None
    assert [t["ordinal"] for t in db.claim_many(b, "area", "process", uuid.uuid4(), 600, 5, limit=8)] == [3, 8, 9]
