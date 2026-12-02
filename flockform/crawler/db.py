"""PostgreSQL access for the crawler: connections, schema bootstrap and the task lease protocol.

Workers never hold a transaction while working. A task is *leased* (``claim``), kept alive by
``heartbeat``, and finished with ``finish`` or ``fail``. Every write is conditioned on the lease
token, so a worker whose lease expired and was reassigned cannot overwrite the new owner's results.
"""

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
    """The task lease expired or was reassigned; the worker must discard its uncommitted results."""


class SchemaVersionError(RuntimeError):
    """The database has a ``crawler`` schema version this code cannot work with."""


def configure_tls(dsn: str) -> None:
    """Supply trusted public roots when verified TLS has no explicit CA setting.

    URL/libpq settings supplied by the operator always take precedence. Do not
    disable verification or replace a private/provider-specific CA bundle.
    """
    options = psycopg.conninfo.conninfo_to_dict(dsn)
    mode = options.get('sslmode') or os.environ.get('PGSSLMODE')
    if mode in {'verify-full', 'verify-ca'} and 'sslrootcert' not in options and 'PGSSLROOTCERT' not in os.environ:
        os.environ['PGSSLROOTCERT'] = certifi.where()


def connect(dsn: str | None = None) -> psycopg.Connection:
    """Open an autocommit connection (default ``DATABASE_URL``) with dict rows."""
    dsn = dsn or os.environ.get('DATABASE_URL')
    if not dsn:
        raise RuntimeError('DATABASE_URL must point to persistent PostgreSQL/PostGIS outside the disposable VM')
    configure_tls(dsn)
    try:
        return psycopg.connect(dsn, autocommit=True, row_factory=dict_row, connect_timeout=10)
    except psycopg.OperationalError:
        raise RuntimeError(
            'PostgreSQL unavailable; verify persistent database credentials, TLS and network access'
        ) from None


def initialize() -> None:
    """Make sure the Flockform and crawler schemas exist and the runtime role can use them.

    Runtime-only VMs that already see a compatible schema return early, so they never
    need administrator credentials. Otherwise ``DATABASE_ADMIN_URL`` (or ``DATABASE_URL``)
    is used to create the schema, and the runtime role from ``DATABASE_URL`` is created and granted access.
    """
    runtime_dsn = os.environ.get('DATABASE_URL')
    if runtime_dsn:
        try:
            check()
            return
        except SchemaVersionError:
            raise
        except RuntimeError:
            pass  # Not initialized yet (or unreachable): fall through to full initialization.
    from flockform.storage.database import ExtractionStore

    dsn = os.environ.get('DATABASE_ADMIN_URL') or runtime_dsn
    if not dsn:
        raise RuntimeError('DATABASE_ADMIN_URL or DATABASE_URL is required for initialization')
    configure_tls(dsn)
    if runtime_dsn:
        runtime_db = psycopg.conninfo.conninfo_to_dict(runtime_dsn).get('dbname')
        if runtime_db != psycopg.conninfo.conninfo_to_dict(dsn).get('dbname'):
            raise RuntimeError('Admin and runtime URLs must target the same application database')
    # The shared initializer owns the compatible extraction schema, PostGIS and optional DB creation.
    store = ExtractionStore(dsn, initialize_schema=True)
    try:
        with store.conn.transaction():
            # Serialise concurrent initializers (several VMs may start at once).
            store.conn.execute('SELECT pg_advisory_xact_lock(827391024)')
            store.conn.execute(SQL)
            if runtime_dsn:
                _grant_runtime_access(store.conn, runtime_dsn)
    finally:
        store.conn.close()


def _grant_runtime_access(conn, runtime_dsn: str) -> None:
    """Create the login role named in ``runtime_dsn`` if missing and grant it the privileges workers need."""
    settings = psycopg.conninfo.conninfo_to_dict(runtime_dsn)
    user = settings.get('user')
    if not user:
        return
    role = sql.Identifier(user)
    if not conn.execute('SELECT 1 FROM pg_roles WHERE rolname=%s', (user,)).fetchone():
        password = settings.get('password')
        if not password:
            raise RuntimeError('Missing runtime login: DATABASE_URL must include its password for automatic creation')
        conn.execute(
            sql.SQL('CREATE ROLE {} LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION PASSWORD {}').format(
                role, sql.Literal(password)
            )
        )
    conn.execute(sql.SQL('GRANT USAGE ON SCHEMA public,crawler TO {}').format(role))
    conn.execute(sql.SQL('GRANT SELECT,INSERT,UPDATE,DELETE ON ALL TABLES IN SCHEMA crawler TO {}').format(role))
    # Tables owned by the shared Flockform extraction store, which workers also write to.
    shared_tables = [
        'original_assets',
        'graffiti_photos',
        'photo_sources',
        'current_extractions',
        'graffiti_tags',
        'ingestion_errors',
    ]
    for table in shared_tables:
        conn.execute(sql.SQL('GRANT SELECT,INSERT,UPDATE,DELETE ON {} TO {}').format(sql.Identifier(table), role))
    conn.execute(sql.SQL('GRANT USAGE,SELECT ON ALL SEQUENCES IN SCHEMA crawler TO {}').format(role))
    conn.execute(
        sql.SQL('GRANT USAGE,SELECT ON SEQUENCE graffiti_photos_id_seq,ingestion_errors_id_seq TO {}').format(role)
    )


def check() -> None:
    """Raise unless the crawler schema exists at the supported version."""
    with connect() as conn:
        row = conn.execute("SELECT to_regclass('crawler.schema_version') AS version").fetchone()
        if not row['version']:
            raise RuntimeError('Database is not initialized; run flockform-crawl init (or deployment init service)')
        if conn.execute('SELECT max(version) AS v FROM crawler.schema_version').fetchone()['v'] != 1:
            raise SchemaVersionError('Database schema version is incompatible')


def _expire_leases(conn, area_id: str, kind: str, max_attempts: int) -> None:
    """Free tasks whose worker stopped heartbeating: retry them, or mark them dead once attempts run out."""
    conn.execute(
        """WITH expired AS (SELECT id FROM crawler.tasks WHERE area_id=%s AND kind=%s
        AND status='leased' AND lease_until<now() ORDER BY lease_until FOR UPDATE SKIP LOCKED LIMIT 100)
        UPDATE crawler.tasks t SET status=CASE WHEN attempts >= %s THEN 'dead' ELSE 'retry' END,
        lease_token=NULL,worker_id=NULL,lease_until=NULL,updated_at=now(),error='Worker lease expired'
        FROM expired WHERE t.id=expired.id""",
        (area_id, kind, max_attempts),
    )


def claim(conn, area_id, kind, worker_id, lease_seconds, max_attempts, region=None):
    """Lease the next ready task of ``kind`` for ``worker_id``, or return None when nothing is available.

    Expired leases are recycled first. ``SKIP LOCKED`` lets many workers claim concurrently
    without blocking each other. ``region`` restricts the claim to one region.
    """
    with conn.transaction():
        _expire_leases(conn, area_id, kind, max_attempts)
        token = uuid.uuid4()
        return conn.execute(
            """WITH picked AS (
            SELECT id FROM crawler.tasks WHERE area_id=%s AND kind=%s AND status IN ('ready','retry')
            AND attempts < %s AND available_at <= now() AND (%s::text IS NULL OR region=%s)
            ORDER BY ordinal,id FOR UPDATE SKIP LOCKED LIMIT 1)
            UPDATE crawler.tasks t SET status='leased',attempts=attempts+1,worker_id=%s,lease_token=%s,
            lease_until=now()+%s*interval '1 second',updated_at=now() FROM picked WHERE t.id=picked.id RETURNING t.*""",
            (area_id, kind, max_attempts, region, region, worker_id, token, lease_seconds),
        ).fetchone()


def claim_many(conn, area_id, kind, worker_id, lease_seconds, max_attempts, region=None, limit=1):
    """Lease up to `limit` tasks in ONE transaction (same predicate/order as claim()).

    At ~160 ms per round trip a single-task claim (4 round trips) on the one
    control thread capped a worker at ~1.5 photos/s. Each task still has its own
    lease token; callers heartbeat every returned task and release() unstarted ones.
    """
    with conn.transaction():
        _expire_leases(conn, area_id, kind, max_attempts)
        token = uuid.uuid4()
        rows = conn.execute(
            """WITH picked AS (
            SELECT id FROM crawler.tasks WHERE area_id=%s AND kind=%s AND status IN ('ready','retry')
            AND attempts < %s AND available_at <= now() AND (%s::text IS NULL OR region=%s)
            ORDER BY ordinal,id FOR UPDATE SKIP LOCKED LIMIT %s)
            UPDATE crawler.tasks t SET status='leased',attempts=attempts+1,worker_id=%s,lease_token=%s,
            lease_until=now()+%s*interval '1 second',updated_at=now() FROM picked WHERE t.id=picked.id RETURNING t.*""",
            (area_id, kind, max_attempts, region, region, max(1, int(limit)), worker_id, token, lease_seconds),
        ).fetchall()
    return sorted(rows, key=lambda r: (r['ordinal'], r['id']))


def release(conn, task):
    """Return a claimed-but-never-started task immediately, refunding its attempt."""
    return (
        conn.execute(
            """UPDATE crawler.tasks SET status='retry',attempts=greatest(0,attempts-1),
        available_at=now(),lease_token=NULL,worker_id=NULL,lease_until=NULL,updated_at=now()
        WHERE id=%s AND lease_token=%s AND status='leased' """,
            (task['id'], task['lease_token']),
        ).rowcount
        == 1
    )


def heartbeat(conn, task, lease_seconds):
    """Extend the lease; False means the lease was already lost."""
    return (
        conn.execute(
            """UPDATE crawler.tasks SET lease_until=now()+%s*interval '1 second',updated_at=now()
        WHERE id=%s AND lease_token=%s AND status='leased' AND lease_until>now()""",
            (lease_seconds, task['id'], task['lease_token']),
        ).rowcount
        == 1
    )


@contextmanager
def completion(conn, task):
    """Transaction that is only entered while the lease is still held (row-locked), else raise ``LeaseLost``.

    Wrap result writes in this so a worker that lost its lease commits nothing.
    """
    with conn.transaction():
        row = conn.execute(
            """SELECT id FROM crawler.tasks WHERE id=%s AND lease_token=%s
            AND status='leased' AND lease_until>now() FOR UPDATE""",
            (task['id'], task['lease_token']),
        ).fetchone()
        if row is None:
            raise LeaseLost('Task lease expired or was reassigned; results discarded')
        yield


def finish(conn, task, result, state='done'):
    """Mark a leased task ``done`` or ``rejected``, store its result and log an event."""
    if state not in {'done', 'rejected'}:
        raise ValueError('Invalid completion state')
    changed = conn.execute(
        """UPDATE crawler.tasks SET status=%s,result=%s,lease_token=NULL,worker_id=NULL,
        lease_until=NULL,updated_at=now() WHERE id=%s AND lease_token=%s AND status='leased' """,
        (state, Jsonb(result), task['id'], task['lease_token']),
    ).rowcount
    if not changed:
        raise LeaseLost('Completion no longer owned')
    conn.execute(
        'INSERT INTO crawler.events(area_id,task_id,event,detail) VALUES (%s,%s,%s,%s)',
        (task['area_id'], task['id'], state, Jsonb(result)),
    )


def fail(conn, task, message, max_attempts, retry_after=None):
    """Release a failed task for retry with exponential backoff (or ``dead`` after ``max_attempts``)."""
    delay = max(0, retry_after if retry_after is not None else min(900, 2 ** task['attempts'] * 5))
    return (
        conn.execute(
            """UPDATE crawler.tasks SET status=CASE WHEN attempts >= %s THEN 'dead' ELSE 'retry' END,
        error=%s,available_at=now()+%s*interval '1 second',lease_token=NULL,worker_id=NULL,lease_until=NULL,
        updated_at=now() WHERE id=%s AND lease_token=%s AND status='leased' """,
            (max_attempts, message[:2000], delay, task['id'], task['lease_token']),
        ).rowcount
        == 1
    )
