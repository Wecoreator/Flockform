"""The few-round-trip worker.commit() must write exactly what _commit_classic() writes.

Real PostGIS only (creates two scratch databases on the GRAFFITI_TEST_DATABASE_URL
server). Scenario: review pairs, multi-mask photos, additive reuse of identical
bytes, non-additive re-processing (exact-duplicate crops) and a stale lease.
"""

import json
import os
import re
import uuid
from datetime import UTC, datetime
from hashlib import sha256
from io import BytesIO
from urllib.parse import urlsplit, urlunsplit

import numpy as np
import psycopg
import pytest
from PIL import Image
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from flockform.crawler import db
from flockform.crawler.schema import SQL
from flockform.crawler.worker import runner as worker
from flockform.storage.database import StoredMask, _png
from flockform.storage.schema import SCHEMA_SQL

DSN = os.getenv("GRAFFITI_TEST_DATABASE_URL")
if DSN:
    _parts = urlsplit(DSN)
    BASE = urlunsplit(_parts._replace(path="/"))
    BASE_DB = _parts.path.lstrip("/")


def fresh(name):
    admin = psycopg.connect(BASE + BASE_DB, autocommit=True)
    admin.execute(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)")
    admin.execute(f"CREATE DATABASE {name}")
    admin.close()
    conn = psycopg.connect(BASE + name, autocommit=True, row_factory=dict_row)
    conn.execute("CREATE EXTENSION IF NOT EXISTS postgis")
    conn.execute(SCHEMA_SQL)
    conn.execute(SQL)
    conn.execute(
        "INSERT INTO crawler.areas(id,name,config,avg_yaml,recipe,status) VALUES ('area','eq','{}','x','x','ready')"
    )
    return conn


def jpeg(seed):
    rng = np.random.default_rng(seed)
    out = BytesIO()
    Image.fromarray(rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)).save(out, format="JPEG")
    return out.getvalue()


def mask_png(variant):
    m = np.zeros((256, 256), np.uint8)
    rng = np.random.default_rng(variant)
    for _ in range(25):  # textured strokes so ORB finds keypoints
        x, y = rng.integers(10, 230, 2)
        m[y : y + rng.integers(5, 25), x : x + rng.integers(3, 30)] = 255
    return _png(m)


def scenario():
    """List of (image_id, bytes_seed, lon, lat, mask_variants, n_crops)."""
    s = []
    for i in range(14):
        masks = []
        if i % 3 == 0:
            masks = [i % 2]  # identical masks across nearby photos -> review pairs
        if i == 9:
            masks = [0, 1]
        s.append((str(500 + i), i, 13.40 + 0.0001 * i, 52.50, masks, 2 + (i % 2)))
    s.append(("900", 3, 13.40, 52.50, [0], 2))  # same bytes as image 503 -> additive reuse
    return s


def payload(image_id, seed, lon, lat, mask_variants, n_crops):
    data = jpeg(seed)
    crops = []
    for k in range(n_crops):
        blob = (f"crop-{seed}-{k}".encode()) * 50
        crops.append({"index": k, "jpeg": blob, "sha256": sha256(blob).hexdigest(), "geometry": {"k": k}})
    masks = [
        StoredMask(k, [1, 2, 3, 4], mask_png(v), mask_png(v), mask_png(v), 2.5, [1, 2, 3], "#010203", True)
        for k, v in enumerate(mask_variants)
    ]
    result = {
        "cache_hit": False,
        "version": "v" * 64,
        "masks": masks,
        "config": {"c": 1},
        "crops": crops,
        "summary": {"tags": [], "geometry": {"analysis_size": [160, 120]}},
    }
    source = {
        "image_id": image_id,
        "captured_at": datetime(2025, 5, 1, tzinfo=UTC),
        "metadata": {"geometry": {"coordinates": [lon, lat]}},
    }
    return data, result, source


def run(conn_name, fn, worker_dsn, monkeypatch):
    admin = fresh(conn_name)
    monkeypatch.setenv("DATABASE_URL", worker_dsn)
    items = scenario()
    for image_id, _seed, lon, lat, *_ in items:
        admin.execute(
            """INSERT INTO crawler.sources(area_id,image_id,sequence_id,captured_at,location,metadata)
            VALUES ('area',%s,'seq',now(),ST_SetSRID(ST_MakePoint(%s,%s),4326)::geography,%s)""",
            (image_id, lon, lat, Jsonb({"geometry": {"coordinates": [lon, lat]}})),
        )
        admin.execute(
            "INSERT INTO crawler.tasks(area_id,kind,external_key,region,payload) VALUES ('area','process',%s,'r',%s)",
            (image_id, Jsonb({"image_id": image_id})),
        )
    conn = db.connect(worker_dsn)
    outcomes = []
    for item in items:
        task = db.claim(admin, "area", "process", uuid.uuid4(), 600, 5)
        data, result, source = payload(*item)
        fn(conn, task, source, data, {"accepted": True}, result, 2048, preserve_existing=True)
        outcomes.append("ok")
    # non-additive re-processing of image 501 bytes under a new task -> exact-duplicate crops
    admin.execute(
        "INSERT INTO crawler.tasks(area_id,kind,external_key,region,payload) VALUES ('area','process','501b',%s,%s)",
        ("r", Jsonb({"image_id": "501"})),
    )
    task = db.claim(admin, "area", "process", uuid.uuid4(), 600, 5)
    data, result, source = payload(*items[1])
    fn(conn, task, source, data, {"accepted": True}, result, 2048, preserve_existing=False)
    # stale lease must write nothing
    admin.execute(
        "INSERT INTO crawler.tasks(area_id,kind,external_key,region,payload) VALUES ('area','process','stale',%s,%s)",
        ("r", Jsonb({"image_id": "502"})),
    )
    task = db.claim(admin, "area", "process", uuid.uuid4(), 600, 5)
    stale = dict(task, lease_token=uuid.uuid4())
    data, result, source = payload("502", 77, 13.4, 52.5, [0], 2)
    try:
        fn(conn, stale, source, data, {"accepted": True}, result, 2048, preserve_existing=True)
        outcomes.append("stale-not-fenced!")
    except db.LeaseLost:
        outcomes.append("stale-fenced")
    return admin, outcomes


def dump(conn):
    sha_of = {r["id"]: r["content_sha256"] for r in conn.execute("SELECT id, content_sha256 FROM graffiti_photos")}

    def norm(rows, drop=(), photo_cols=()):
        out = []
        for r in rows:
            r = {
                k: (bytes(v).hex()[:64] + f"..{len(bytes(v))}" if isinstance(v, (bytes, memoryview)) else v)
                for k, v in r.items()
                if k not in drop
            }
            for c in photo_cols:
                r[c] = sha_of.get(r[c])
            out.append(json.dumps(r, sort_keys=True, default=str))
        return sorted(out)

    return {
        "original_assets": norm(conn.execute("SELECT * FROM original_assets"), drop=("created_at",)),
        "graffiti_photos": norm(conn.execute("SELECT * FROM graffiti_photos"), drop=("id", "created_at")),
        "photo_sources": norm(
            conn.execute("SELECT * FROM photo_sources"), drop=("created_at", "first_seen_at"), photo_cols=("photo_id",)
        ),
        "current_extractions": norm(
            conn.execute("SELECT * FROM current_extractions"),
            drop=("created_at", "updated_at"),
            photo_cols=("photo_id",),
        ),
        "graffiti_tags": norm(
            conn.execute("SELECT * FROM graffiti_tags"), drop=("created_at",), photo_cols=("photo_id",)
        ),
        "runs": norm(
            conn.execute("SELECT * FROM crawler.runs"), drop=("created_at", "completed_at"), photo_cols=("photo_id",)
        ),
        "crops": norm(conn.execute("SELECT * FROM crawler.crops"), drop=("created_at",), photo_cols=("photo_id",)),
        "tasks": norm(conn.execute("SELECT id,status,result,attempts,error FROM crawler.tasks"), photo_cols=()),
        "events": norm(conn.execute("SELECT task_id,event,detail FROM crawler.events")),
        "duplicate_pairs": norm(conn.execute("SELECT * FROM crawler.duplicate_pairs"), drop=("created_at",)),
    }


def test_fast_commit_writes_exactly_what_classic_commit_writes(monkeypatch):
    if not DSN:
        pytest.skip("Set GRAFFITI_TEST_DATABASE_URL to a disposable PostGIS database")
    a, outcomes_a = run("eq_classic_test", worker._commit_classic, BASE + "eq_classic_test", monkeypatch)
    b, outcomes_b = run("eq_fast_test", worker.commit, BASE + "eq_fast_test", monkeypatch)
    assert outcomes_a == outcomes_b and outcomes_a[-1] == "stale-fenced"
    da, dbb = dump(a), dump(b)
    # Task results/events embed photo_id integers; identity gaps are the one allowed difference.
    ids = lambda rows: sorted(re.sub(r'"photo_id": \d+', "PID", r) for r in rows)
    for table in da:
        if table in ("tasks", "events"):
            assert ids(da[table]) == ids(dbb[table]), table
        else:
            assert da[table] == dbb[table], table
    assert len(da["duplicate_pairs"]) > 0 and any("exact-duplicate" in r for r in da["crops"])
