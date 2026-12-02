import os
import uuid
from contextlib import contextmanager

import certifi
import psycopg
from psycopg import sql
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from .schema import SQL


class LeaseLost(RuntimeError):
    pass


class SchemaVersionError(RuntimeError):
    pass


def configure_tls(dsn):
    """Supply trusted public roots when verified TLS has no explicit CA setting.

    URL/libpq settings supplied by the operator always take precedence. Do not
    disable verification or replace a private/provider-specific CA bundle.
    """
    options = psycopg.conninfo.conninfo_to_dict(dsn)
    mode = options.get("sslmode") or os.environ.get("PGSSLMODE")
    if (mode in {"verify-full", "verify-ca"}
            and "sslrootcert" not in options and "PGSSLROOTCERT" not in os.environ):
        os.environ["PGSSLROOTCERT"] = certifi.where()


def connect(dsn=None):
    dsn = dsn or os.environ.get("DATABASE_URL")
    if not dsn:
        raise RuntimeError("DATABASE_URL must point to persistent PostgreSQL/PostGIS outside the disposable VM")
    configure_tls(dsn)
    try:
        return psycopg.connect(dsn, autocommit=True, row_factory=dict_row, connect_timeout=10)
    except psycopg.OperationalError:
        raise RuntimeError("PostgreSQL unavailable; verify persistent database credentials, TLS and network access") from None


def initialize():
    if os.environ.get("DATABASE_URL"):
        try:
            check()
            return  # Runtime-only VMs do not need administrator credentials or DDL.
        except SchemaVersionError:
            raise
        except RuntimeError:
            pass
    from flockform.storage.database import ExtractionStore
    dsn = os.environ.get("DATABASE_ADMIN_URL") or os.environ.get("DATABASE_URL")
    if not dsn:
        raise RuntimeError("DATABASE_ADMIN_URL or DATABASE_URL is required for initialization")
    configure_tls(dsn)
    runtime = os.environ.get("DATABASE_URL")
    if runtime and psycopg.conninfo.conninfo_to_dict(runtime).get("dbname") != psycopg.conninfo.conninfo_to_dict(dsn).get("dbname"):
        raise RuntimeError("Admin and runtime URLs must target the same application database")
    # Shared initializer owns the compatible extraction schema, PostGIS and optional DB creation.
    store = ExtractionStore(dsn, initialize_schema=True)
    try:
        with store.conn.transaction():
            store.conn.execute("SELECT pg_advisory_xact_lock(827391024)")
            store.conn.execute(SQL)
            runtime = os.environ.get("DATABASE_URL")
            if runtime:
                user = psycopg.conninfo.conninfo_to_dict(runtime).get("user")
                if user:
                    role = sql.Identifier(user)
                    if not store.conn.execute("SELECT 1 FROM pg_roles WHERE rolname=%s", (user,)).fetchone():
                        password = psycopg.conninfo.conninfo_to_dict(runtime).get("password")
                        if not password:
                            raise RuntimeError("Missing runtime login: DATABASE_URL must include its password for automatic creation")
                        store.conn.execute(sql.SQL(
                            "CREATE ROLE {} LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION PASSWORD {}"
                        ).format(role, sql.Literal(password)))
                    store.conn.execute(sql.SQL("GRANT USAGE ON SCHEMA public,crawler TO {}").format(role))
                    store.conn.execute(sql.SQL("GRANT SELECT,INSERT,UPDATE,DELETE ON ALL TABLES IN SCHEMA crawler TO {}").format(role))
                    for table in ["original_assets", "graffiti_photos", "photo_sources", "current_extractions", "graffiti_tags", "ingestion_errors"]:
                        store.conn.execute(sql.SQL("GRANT SELECT,INSERT,UPDATE,DELETE ON {} TO {}").format(sql.Identifier(table), role))
                    store.conn.execute(sql.SQL("GRANT USAGE,SELECT ON ALL SEQUENCES IN SCHEMA crawler TO {}").format(role))
                    store.conn.execute(sql.SQL("GRANT USAGE,SELECT ON SEQUENCE graffiti_photos_id_seq,ingestion_errors_id_seq TO {}").format(role))
    finally:
        store.conn.close()


def check():
    with connect() as conn:
        row = conn.execute("SELECT to_regclass('crawler.schema_version') AS version").fetchone()
        if not row["version"]:
            raise RuntimeError("Database is not initialized; run flockform-crawl init (or deployment init service)")
        if conn.execute("SELECT max(version) AS v FROM crawler.schema_version").fetchone()["v"] != 1:
            raise SchemaVersionError("Database schema version is incompatible")


def claim(conn, area_id, kind, worker_id, lease_seconds, max_attempts, region=None):
    with conn.transaction():
        conn.execute('''WITH expired AS (SELECT id FROM crawler.tasks WHERE area_id=%s AND kind=%s
            AND status='leased' AND lease_until<now() ORDER BY lease_until FOR UPDATE SKIP LOCKED LIMIT 100)
            UPDATE crawler.tasks t SET status=CASE WHEN attempts >= %s THEN 'dead' ELSE 'retry' END,
            lease_token=NULL,worker_id=NULL,lease_until=NULL,updated_at=now(),error='Worker lease expired'
            FROM expired WHERE t.id=expired.id''', (area_id, kind,max_attempts))
        token = uuid.uuid4()
        return conn.execute('''WITH picked AS (
            SELECT id FROM crawler.tasks WHERE area_id=%s AND kind=%s AND status IN ('ready','retry')
            AND attempts < %s AND available_at <= now() AND (%s::text IS NULL OR region=%s)
            ORDER BY ordinal,id FOR UPDATE SKIP LOCKED LIMIT 1)
            UPDATE crawler.tasks t SET status='leased',attempts=attempts+1,worker_id=%s,lease_token=%s,
            lease_until=now()+%s*interval '1 second',updated_at=now() FROM picked WHERE t.id=picked.id RETURNING t.*''',
            (area_id, kind, max_attempts, region, region, worker_id, token, lease_seconds)).fetchone()


def claim_many(conn, area_id, kind, worker_id, lease_seconds, max_attempts, region=None, limit=1):
    """Lease up to `limit` tasks in ONE transaction (same predicate/order as claim()).

    At ~160 ms per round trip a single-task claim (4 round trips) on the one
    control thread capped a worker at ~1.5 photos/s. Each task still has its own
    lease token; callers heartbeat every returned task and release() unstarted ones.
    """
    with conn.transaction():
        conn.execute('''WITH expired AS (SELECT id FROM crawler.tasks WHERE area_id=%s AND kind=%s
            AND status='leased' AND lease_until<now() ORDER BY lease_until FOR UPDATE SKIP LOCKED LIMIT 100)
            UPDATE crawler.tasks t SET status=CASE WHEN attempts >= %s THEN 'dead' ELSE 'retry' END,
            lease_token=NULL,worker_id=NULL,lease_until=NULL,updated_at=now(),error='Worker lease expired'
            FROM expired WHERE t.id=expired.id''', (area_id, kind, max_attempts))
        token = uuid.uuid4()
        rows = conn.execute('''WITH picked AS (
            SELECT id FROM crawler.tasks WHERE area_id=%s AND kind=%s AND status IN ('ready','retry')
            AND attempts < %s AND available_at <= now() AND (%s::text IS NULL OR region=%s)
            ORDER BY ordinal,id FOR UPDATE SKIP LOCKED LIMIT %s)
            UPDATE crawler.tasks t SET status='leased',attempts=attempts+1,worker_id=%s,lease_token=%s,
            lease_until=now()+%s*interval '1 second',updated_at=now() FROM picked WHERE t.id=picked.id RETURNING t.*''',
            (area_id, kind, max_attempts, region, region, max(1, int(limit)), worker_id, token, lease_seconds)).fetchall()
    return sorted(rows, key=lambda r: (r['ordinal'], r['id']))


def release(conn, task):
    """Return a claimed-but-never-started task immediately, refunding its attempt."""
    return conn.execute('''UPDATE crawler.tasks SET status='retry',attempts=greatest(0,attempts-1),
        available_at=now(),lease_token=NULL,worker_id=NULL,lease_until=NULL,updated_at=now()
        WHERE id=%s AND lease_token=%s AND status='leased' ''', (task['id'], task['lease_token'])).rowcount == 1


def heartbeat(conn, task, lease_seconds):
    return conn.execute('''UPDATE crawler.tasks SET lease_until=now()+%s*interval '1 second',updated_at=now()
        WHERE id=%s AND lease_token=%s AND status='leased' AND lease_until>now()''',
        (lease_seconds, task["id"], task["lease_token"])).rowcount == 1


@contextmanager
def completion(conn, task):
    with conn.transaction():
        row = conn.execute('''SELECT id FROM crawler.tasks WHERE id=%s AND lease_token=%s
            AND status='leased' AND lease_until>now() FOR UPDATE''', (task["id"], task["lease_token"])).fetchone()
        if row is None:
            raise LeaseLost("Task lease expired or was reassigned; results discarded")
        yield


def finish(conn, task, result, state="done"):
    if state not in {"done", "rejected"}:
        raise ValueError("Invalid completion state")
    changed = conn.execute('''UPDATE crawler.tasks SET status=%s,result=%s,lease_token=NULL,worker_id=NULL,
        lease_until=NULL,updated_at=now() WHERE id=%s AND lease_token=%s AND status='leased' ''',
        (state, Jsonb(result), task["id"], task["lease_token"])).rowcount
    if not changed:
        raise LeaseLost("Completion no longer owned")
    conn.execute("INSERT INTO crawler.events(area_id,task_id,event,detail) VALUES (%s,%s,%s,%s)",
        (task["area_id"], task["id"], state, Jsonb(result)))


def fail(conn, task, message, max_attempts, retry_after=None):
    delay = max(0, retry_after if retry_after is not None else min(900, 2**task["attempts"]*5))
    return conn.execute('''UPDATE crawler.tasks SET status=CASE WHEN attempts >= %s THEN 'dead' ELSE 'retry' END,
        error=%s,available_at=now()+%s*interval '1 second',lease_token=NULL,worker_id=NULL,lease_until=NULL,
        updated_at=now() WHERE id=%s AND lease_token=%s AND status='leased' ''',
        (max_attempts, message[:2000], delay, task["id"], task["lease_token"])).rowcount == 1
