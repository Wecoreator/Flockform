"""Opt-in durable result-cache checks in an isolated disposable PostgreSQL schema."""
import os
from uuid import uuid4

import pytest
pytest.importorskip("psycopg_pool")
import psycopg
from psycopg import sql
from psycopg_pool import ConnectionPool

from flockform.web.repository import GenerationRepository
from flockform.web.schema import SCHEMA_SQL
from flockform.web.settings import WebSettings


@pytest.fixture
def repository():
    dsn = os.getenv("GRAFFITI_TEST_DATABASE_URL")
    if not dsn:
        pytest.skip("GRAFFITI_TEST_DATABASE_URL is not configured")
    schema = f"web_test_{uuid4().hex}"
    with psycopg.connect(dsn, autocommit=True) as conn:
        conn.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        try:
            conn.execute(sql.SQL("SET search_path TO {}, public").format(sql.Identifier(schema)))
            conn.execute(SCHEMA_SQL)
            with ConnectionPool(dsn, min_size=1, max_size=4,
                                kwargs={"autocommit": True, "options": f"-c search_path={schema},public"}) as pool:
                yield GenerationRepository(pool, WebSettings(dsn)), conn
        finally:
            conn.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


def test_store_first_write_wins_and_find(repository):
    repo, conn = repository
    assert repo.find("a" * 64) is None
    first, created = repo.store("a" * 64, b"first", {"tag_count": 3})
    assert created and first["status"] == "succeeded"
    second, created = repo.store("a" * 64, b"second", {"tag_count": 9})
    assert not created and second["id"] == first["id"] and second["summary"] == {"tag_count": 3}
    found = repo.find("a" * 64)
    assert found["id"] == first["id"]
    assert repo.image(first["id"]) == b"first"
    assert repo.get(first["id"])["summary"] == {"tag_count": 3}


def test_store_replaces_leftover_non_succeeded_row(repository):
    repo, conn = repository
    conn.execute("""INSERT INTO web_generations (id, cache_key, status, public_summary, expires_at)
                    VALUES (%s, %s, 'queued', '{}'::jsonb, now() + interval '1 day')""", (uuid4(), "b" * 64))
    assert repo.find("b" * 64) is None
    job, created = repo.store("b" * 64, b"png", {})
    assert created and job["status"] == "succeeded"
    assert conn.execute("SELECT count(*) FROM web_generations").fetchone()[0] == 1


def test_expired_row_is_replaced_and_pruned(repository):
    repo, conn = repository
    old, _ = repo.store("c" * 64, b"old", {})
    conn.execute("UPDATE web_generations SET expires_at = now() - interval '1 second'")
    assert repo.find("c" * 64) is None and repo.image(old["id"]) is None
    new, created = repo.store("c" * 64, b"new", {})
    assert created and new["id"] != old["id"] and repo.image(new["id"]) == b"new"
    conn.execute("UPDATE web_generations SET expires_at = now() - interval '1 second'")
    repo.prune()
    assert conn.execute("SELECT count(*) FROM web_generations").fetchone()[0] == 0


def test_rate_admission(repository):
    repo, _ = repository
    assert repo.admit("d" * 64, "test", 1)
    assert not repo.admit("d" * 64, "test", 1)


def test_cache_days_none_never_expires_and_survives_prune(repository):
    repo, conn = repository
    forever = GenerationRepository(repo.pool, WebSettings(repo.settings.database_url, cache_days=None))
    job, created = forever.store("e" * 64, b"png", {})
    assert created
    assert conn.execute("SELECT expires_at = 'infinity'::timestamptz FROM web_generations").fetchone()[0]
    forever.prune()
    assert forever.find("e" * 64)["id"] == job["id"]


def test_nearest_picks_closest_with_center_and_skips_expired_and_centreless(repository):
    repo, conn = repository
    assert repo.nearest(52.5, 13.4) is None
    near, _ = repo.store("1" * 64, b"near", {"tag_count": 3}, [52.52, 13.405])
    far, _ = repo.store("2" * 64, b"far", {}, [48.137, 11.575])
    repo.store("3" * 64, b"no-centre", {})
    expired, _ = repo.store("4" * 64, b"expired", {}, [52.5, 13.4])
    conn.execute("UPDATE web_generations SET expires_at = now() - interval '1 second' WHERE id = %s",
                 (expired["id"],))
    found = repo.nearest(52.5, 13.4)
    assert found["id"] == near["id"] and found["status"] == "succeeded"
    assert found["summary"] == {"tag_count": 3} and found["image_url"].endswith("/image")
    assert found["center"] == {"latitude": 52.52, "longitude": 13.405}
    assert 1.5 < found["distance_km"] < 3.0   # about 2.3 km
    assert repo.nearest(48.1, 11.6)["id"] == far["id"]
