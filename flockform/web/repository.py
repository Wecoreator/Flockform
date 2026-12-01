"""PostgreSQL-backed result cache and rate limiting. No server-side job queue."""
from uuid import uuid4

from psycopg.types.json import Jsonb


class GenerationRepository:
    def __init__(self, pool, settings):
        self.pool, self.settings = pool, settings

    def admit(self, client_hash, bucket, limit):
        with self.pool.connection() as conn:
            row = conn.execute("""
                INSERT INTO web_rate_limits (client_hash, bucket, window_start, requests)
                VALUES (%s, %s, floor(extract(epoch FROM now()) / 60)::bigint, 1)
                ON CONFLICT (client_hash, bucket, window_start)
                DO UPDATE SET requests = web_rate_limits.requests + 1
                RETURNING requests
            """, (client_hash, bucket)).fetchone()
            return row[0] <= limit

    def find(self, key):
        """The unexpired finished result for a recipe, or None."""
        with self.pool.connection() as conn:
            row = conn.execute("""
                SELECT id, status, public_summary FROM web_generations
                WHERE cache_key = %s AND status = 'succeeded' AND expires_at > now()
            """, (key,)).fetchone()
            return self.public(row) if row else None

    def store(self, key, png, summary, center=None):
        """Publish a browser-computed PNG. The first result for a recipe wins.

        Returns (job, created). Leftover rows from the retired server-side queue
        (queued/running/failed) or expired rows for the same key are replaced.
        """
        with self.pool.connection() as conn, conn.transaction():
            conn.execute("SELECT pg_advisory_xact_lock(712438901)")
            conn.execute("""
                DELETE FROM web_generations
                WHERE cache_key = %s AND (expires_at <= now() OR status <> 'succeeded')
            """, (key,))
            row = conn.execute("""
                INSERT INTO web_generations (id, cache_key, status, result_png, public_summary, payload, expires_at)
                VALUES (%s, %s, 'succeeded', %s, %s, %s,
                        CASE WHEN %s::float8 IS NULL THEN 'infinity'::timestamptz
                             ELSE now() + %s::float8 * interval '1 day' END)
                ON CONFLICT (cache_key) DO NOTHING
                RETURNING id, status, public_summary
            """, (uuid4(), key, png, Jsonb(summary), Jsonb({"center": center}) if center else None,
                  self.settings.cache_days, self.settings.cache_days)).fetchone()
            if row:
                return self.public(row), True
            row = conn.execute("SELECT id, status, public_summary FROM web_generations WHERE cache_key = %s",
                               (key,)).fetchone()
            return self.public(row), False

    def nearest(self, latitude, longitude):
        """The finished result whose pin was closest to (latitude, longitude), with its centre and distance.

        The pin location lives in the otherwise unused `payload` column (no schema change needed).
        A sequential scan is fine for a cache of this size; add an index if it grows to millions.
        """
        with self.pool.connection() as conn:
            row = conn.execute("""
                SELECT id, status, public_summary, lat, lon,
                       6371 * 2 * asin(sqrt(
                           power(sin(radians(lat - %(lat)s) / 2), 2) +
                           cos(radians(%(lat)s)) * cos(radians(lat)) * power(sin(radians(lon - %(lon)s) / 2), 2)
                       )) AS distance_km
                FROM (SELECT id, status, public_summary,
                             (payload->'center'->>0)::float8 AS lat, (payload->'center'->>1)::float8 AS lon
                      FROM web_generations
                      WHERE status = 'succeeded' AND expires_at > now() AND jsonb_typeof(payload->'center') = 'array') t
                ORDER BY distance_km LIMIT 1
            """, {"lat": latitude, "lon": longitude}).fetchone()
        if not row:
            return None
        return {**self.public(row[:3]), "center": {"latitude": row[3], "longitude": row[4]},
                "distance_km": round(float(row[5]), 2)}

    @staticmethod
    def public(row):
        result = {"id": str(row[0]), "status": row[1], "summary": row[2]}
        if row[1] == "succeeded":
            result["image_url"] = f"/api/generations/{row[0]}/image"
        return result

    def get(self, job_id):
        with self.pool.connection() as conn:
            row = conn.execute("""
                SELECT id, status, public_summary FROM web_generations
                WHERE id = %s AND status = 'succeeded' AND expires_at > now()
            """, (job_id,)).fetchone()
            return self.public(row) if row else None

    def image(self, job_id):
        with self.pool.connection() as conn:
            row = conn.execute("""
                SELECT result_png FROM web_generations
                WHERE id = %s AND status = 'succeeded' AND expires_at > now()
            """, (job_id,)).fetchone()
            return bytes(row[0]) if row else None

    def prune(self):
        with self.pool.connection() as conn:
            conn.execute("DELETE FROM web_generations WHERE expires_at <= now()")
            conn.execute("DELETE FROM web_rate_limits WHERE window_start < floor(extract(epoch FROM now()) / 60) - 2")
