"""Construct credential-safe URLs from private PG variables, then exec a service."""
import os
import re
import sys
from urllib.parse import quote, urlencode


def database_url(environment):
    required = ("PGHOST", "PGDATABASE", "PGUSER", "PGPASSWORD")
    if any(not environment.get(key) for key in required):
        raise ValueError("Container requires PGHOST, PGDATABASE, PGUSER, and PGPASSWORD")
    name = environment["PGDATABASE"]
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,62}", name):
        raise ValueError("Container database name must be a simple PostgreSQL identifier")
    host = environment["PGHOST"]
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    port = int(environment.get("PGPORT", "5432"))
    if not 1 <= port <= 65535:
        raise ValueError("PGPORT must be between 1 and 65535")
    sslmode = environment.get("PGSSLMODE", "prefer")
    if sslmode not in {"disable", "allow", "prefer", "require", "verify-ca", "verify-full"}:
        raise ValueError("Invalid PGSSLMODE")
    user = quote(environment["PGUSER"], safe="")
    password = quote(environment["PGPASSWORD"], safe="")
    return f"postgresql://{user}:{password}@{host}:{port}/{name}?{urlencode({'sslmode': sslmode})}"


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if not args:
        raise SystemExit("Specify a service command")
    dsn = database_url(os.environ)
    os.environ["DATABASE_URL"] = dsn
    os.environ["DATABASE_SCHEMA_MANAGED"] = "1"
    # Replace PID 1, preserving Docker's shutdown signals. Never print the DSN.
    os.execvp(args[0], args)


if __name__ == "__main__":
    main()
