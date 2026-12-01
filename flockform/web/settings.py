from dataclasses import dataclass
import math
import os
from pathlib import Path
from urllib.parse import urlsplit


@dataclass(frozen=True)
class WebSettings:
    database_url: str
    config_path: Path = Path("flockform/config.yaml")
    frontend_dir: Path = Path("web/dist")
    max_radius_km: float = 10.0
    cache_days: float | None = 7   # None = results never expire
    result_token_seconds: int = 1800
    max_result_bytes: int = 262144
    rate_limit_secret: str = "local-development-only"
    production: bool = False
    # Public OSM-derived service, not the community OSM tile servers.
    map_style_url: str = "https://tiles.openfreemap.org/styles/positron"

    def __post_init__(self):
        database = urlsplit(self.database_url)
        if database.scheme not in ("postgresql", "postgres") or not database.hostname:
            raise ValueError("DATABASE_URL must be a PostgreSQL URL with a host")
        if not database.path.strip("/") or "/" in database.path.lstrip("/"):
            raise ValueError("DATABASE_URL must specify a database name")
        if not math.isfinite(self.max_radius_km) or not 0 < self.max_radius_km <= 1000:
            raise ValueError("WEB_MAX_RADIUS_KM must be in (0, 1000]")
        if self.cache_days is not None and not (math.isfinite(self.cache_days) and self.cache_days > 0):
            raise ValueError("WEB_CACHE_DAYS must be a positive number of days, or 'never'")
        if min(self.result_token_seconds, self.max_result_bytes) < 1:
            raise ValueError("Upload token and upload size settings must be positive")
        if self.production and (len(self.rate_limit_secret) < 32 or self.rate_limit_secret.startswith("CHANGE_ME")):
            raise ValueError("Production requires a random WEB_RATE_LIMIT_SECRET of at least 32 characters")
        if urlsplit(self.map_style_url).scheme != "https" or not urlsplit(self.map_style_url).netloc:
            raise ValueError("WEB_MAP_STYLE_URL must be a public HTTPS map style URL")

    @staticmethod
    def parse_cache_days(value: str) -> float | None:
        """Days as a number (fractions allowed), or never/none/off/0 for no expiry."""
        text = value.strip().lower()
        if text in ("never", "none", "off", "forever", "0"):
            return None
        try:
            return float(text)
        except ValueError:
            raise ValueError("WEB_CACHE_DAYS must be a number of days or 'never'") from None

    @classmethod
    def from_environment(cls):
        from flockform.environment import load_project_environment
        load_project_environment()
        dsn = os.environ.get("DATABASE_URL")
        if not dsn:
            raise ValueError("DATABASE_URL is required")
        return cls(
            database_url=dsn,
            config_path=Path(os.getenv("WEB_CONFIG", "flockform/config.yaml")),
            frontend_dir=Path(os.getenv("WEB_FRONTEND_DIR", "web/dist")),
            max_radius_km=float(os.getenv("WEB_MAX_RADIUS_KM", "10")),
            result_token_seconds=int(os.getenv("WEB_RESULT_TOKEN_SECONDS", "1800")),
            max_result_bytes=int(os.getenv("WEB_MAX_RESULT_BYTES", "262144")),
            cache_days=cls.parse_cache_days(os.getenv("WEB_CACHE_DAYS") or "7"),
            rate_limit_secret=os.getenv("WEB_RATE_LIMIT_SECRET", "local-development-only"),
            production=os.getenv("WEB_ENVIRONMENT", "development") == "production",
            map_style_url=os.getenv("WEB_MAP_STYLE_URL", "https://tiles.openfreemap.org/styles/positron"),
        )
