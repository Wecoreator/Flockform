"""Additive web schema initialization. Never modifies ingestion tables."""
import logging

logger = logging.getLogger(__name__)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS web_generations (
    id uuid PRIMARY KEY,
    cache_key char(64) NOT NULL UNIQUE,
    status text NOT NULL CHECK (status IN ('queued', 'running', 'succeeded', 'failed')),
    payload jsonb,
    public_summary jsonb NOT NULL,
    result_png bytea,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    expires_at timestamptz NOT NULL,
    attempts integer NOT NULL DEFAULT 0,
    lease_token uuid,
    lease_until timestamptz,
    CHECK (status <> 'succeeded' OR result_png IS NOT NULL)
);
CREATE INDEX IF NOT EXISTS web_generations_queue ON web_generations(status, created_at);
CREATE INDEX IF NOT EXISTS web_generations_expiry ON web_generations(expires_at);
CREATE TABLE IF NOT EXISTS web_rate_limits (
    client_hash char(64) NOT NULL,
    bucket text NOT NULL,
    window_start bigint NOT NULL,
    requests integer NOT NULL,
    PRIMARY KEY (client_hash, bucket, window_start)
);
"""


def ensure_web_schema(conn):
    """Create missing queue tables, without requiring DDL privileges on normal starts."""
    with conn.transaction():
        present = conn.execute(
            "SELECT to_regclass('web_generations'), to_regclass('web_rate_limits')"
        ).fetchone()
        if all(present):
            logger.info("Web queue/cache tables ready")
            return
        logger.info("Missing web queue/cache tables; creating them without changing ingestion data")
        conn.execute("SET LOCAL lock_timeout = '5s'")
        conn.execute("SET LOCAL statement_timeout = '30s'")
        # Serialize API/worker startup to avoid concurrent CREATE TABLE races.
        conn.execute("SELECT pg_advisory_xact_lock(712438902)")
        conn.execute(SCHEMA_SQL)
    logger.info("Web queue/cache tables created; existing data preserved")
