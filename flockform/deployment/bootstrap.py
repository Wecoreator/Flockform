"""Explicit full-stack setup: schemas plus separate least-privilege runtime roles."""
import os

import psycopg
from psycopg import sql

from flockform.storage_schema import SCHEMA_SQL as EXTRACTION_SQL
from flockform.web.schema import SCHEMA_SQL as WEB_SQL

RUNTIME_ROLES = ("graffiti_ingestion", "graffiti_web", "graffiti_synthesis")
STORAGE_TABLES = ("original_assets", "graffiti_photos", "photo_sources",
                  "current_extractions", "graffiti_tags", "ingestion_errors")
WEB_TABLES = ("web_generations", "web_rate_limits")


def initialize(conn, passwords):
    """Caller owns the transaction. This does not migrate or drop existing data."""
    if set(passwords) != set(RUNTIME_ROLES) or any(len(value) < 32 or value.startswith("CHANGE_ME")
                                                for value in passwords.values()):
        raise ValueError("Supply a distinct strong password for every runtime role")
    if len(set(passwords.values())) != len(passwords):
        raise ValueError("Runtime role passwords must be different")
    if conn.execute("SELECT to_regclass('processed_images')").fetchone()[0]:
        raise RuntimeError("Legacy extraction storage found. Back up and explicitly migrate it first.")
    conn.execute("SELECT pg_advisory_xact_lock(712438902)")
    conn.execute("CREATE EXTENSION IF NOT EXISTS postgis")
    conn.execute(EXTRACTION_SQL)
    conn.execute(WEB_SQL)
    for role, password in passwords.items():
        existing = conn.execute("""
            SELECT rolsuper OR rolcreatedb OR rolcreaterole OR rolreplication OR rolbypassrls
            FROM pg_roles WHERE rolname = %s
        """, (role,)).fetchone()
        if existing and existing[0]:
            raise RuntimeError(f"Refusing to reuse privileged runtime role {role}")
        if conn.execute("""
            SELECT 1 FROM pg_auth_members m JOIN pg_roles r ON r.oid = m.member
            WHERE r.rolname = %s LIMIT 1
        """, (role,)).fetchone():
            raise RuntimeError(f"Refusing to reuse runtime role {role} with inherited memberships")
        if not existing:
            conn.execute(sql.SQL("CREATE ROLE {} LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION NOBYPASSRLS").format(sql.Identifier(role)))
        conn.execute(sql.SQL("ALTER ROLE {} LOGIN PASSWORD {}").format(sql.Identifier(role), sql.Literal(password)))
        conn.execute(sql.SQL("GRANT CONNECT ON DATABASE {} TO {}").format(
            sql.Identifier(conn.info.dbname), sql.Identifier(role)))
        conn.execute(sql.SQL("GRANT USAGE ON SCHEMA public TO {}").format(sql.Identifier(role)))

    storage = sql.SQL(", ").join(sql.Identifier(name) for name in STORAGE_TABLES)
    web_tables = sql.SQL(", ").join(sql.Identifier(name) for name in WEB_TABLES)
    conn.execute(sql.SQL("GRANT SELECT, INSERT, UPDATE, DELETE ON {} TO graffiti_ingestion").format(storage))
    conn.execute("GRANT USAGE, SELECT ON SEQUENCE graffiti_photos_id_seq, ingestion_errors_id_seq TO graffiti_ingestion")
    # The web/CLI roles cannot read originals, summaries, errors, or source paths.
    for role in ("graffiti_web", "graffiti_synthesis"):
        conn.execute(sql.SQL("REVOKE ALL ON {} FROM {}").format(storage, sql.Identifier(role)))
        conn.execute(sql.SQL("GRANT SELECT (id, latitude, longitude, location) ON graffiti_photos TO {}").format(sql.Identifier(role)))
        conn.execute(sql.SQL("GRANT SELECT (photo_id, processing_version) ON current_extractions TO {}").format(sql.Identifier(role)))
        conn.execute(sql.SQL("""
            GRANT SELECT (photo_id, tag_index, normalized_png, skeleton_png,
                          average_stroke_width_px, dominant_color_rgb, graph_usable)
            ON graffiti_tags TO {}
        """).format(sql.Identifier(role)))
    # Existing private CLI reports include filenames; the HTTP service never reads them.
    conn.execute("GRANT SELECT (original_filename) ON graffiti_photos TO graffiti_synthesis")
    conn.execute(sql.SQL("GRANT SELECT, INSERT, UPDATE, DELETE ON {} TO graffiti_web").format(web_tables))
    # Refuse unexpected owner/PUBLIC/old column grants rather than silently weaken
    # the privacy boundary or revoke unrelated administrators' work.
    unsafe = conn.execute("""
        SELECT has_any_column_privilege('graffiti_web', 'original_assets', 'SELECT')
            OR has_any_column_privilege('graffiti_synthesis', 'original_assets', 'SELECT')
            OR has_any_column_privilege('graffiti_web', 'photo_sources', 'SELECT')
            OR has_column_privilege('graffiti_web', 'graffiti_photos', 'original_filename', 'SELECT')
            OR has_column_privilege('graffiti_web', 'current_extractions', 'summary', 'SELECT')
    """).fetchone()[0]
    if unsafe:
        raise RuntimeError("Unexpected source-asset privileges remain on a runtime role; review database grants")


def main():
    names = {"graffiti_ingestion": "INGESTION_DB_PASSWORD", "graffiti_web": "WEB_DB_PASSWORD",
             "graffiti_synthesis": "SYNTHESIS_DB_PASSWORD"}
    passwords = {role: os.environ.get(key, "") for role, key in names.items()}
    # libpq reads PGHOST/PGDATABASE/PGUSER/PGPASSWORD without URI interpolation.
    with psycopg.connect(connect_timeout=5) as conn:
        conn.execute("SET LOCAL lock_timeout = '15s'")
        conn.execute("SET LOCAL statement_timeout = '120s'")
        initialize(conn, passwords)
    print("Extraction/web schemas and private runtime roles are ready.")


if __name__ == "__main__":
    main()
