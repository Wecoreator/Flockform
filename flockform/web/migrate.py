"""Optionally pre-create web tables with a migration role."""
import psycopg

from .schema import ensure_web_schema
from .settings import WebSettings


def main():
    settings = WebSettings.from_environment()
    with psycopg.connect(settings.database_url, connect_timeout=5) as conn:
        ensure_web_schema(conn)
    print("Web job/cache and rate-limit tables are ready.")


if __name__ == "__main__":
    main()
