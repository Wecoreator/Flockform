"""Export the public graffiti data as static files for the GitHub Pages site.

    python -m flockform.web.export_static [--out web/public/data] [--coordinate-decimals 4]
    python -m flockform.web.export_static --demo --out web/demo-data     # synthetic, no database

Output (all JSON compact, UTF-8):

  index.json   {"format": 1, "shard_zoom": 10,
                "photos": [[photo_id, lat, lon], ...],   # only photos with a graph-usable tag
                "tags":   [[photo_row, tag_index], ...]} # photo_row = position in "photos"
  masks/<z>-<x>-<y>.json   one shard per Web-Mercator tile at shard_zoom:
                {"<photo_id>:<tag_index>": {"n": b64 normalized PNG, "s": b64 skeleton PNG,
                                            "c": [r, g, b] | null}}
  config.json  frontend config (sample_count, max_radius_km, map_style_url, settings,
               code_url, generated_at)
  code-<digest>.zip   the Pyodide synthesis bundle

Tile of a photo (standard slippy map, computed from the ROUNDED lat/lon stored in index.json):
  n = 2**z;  x = floor((lon + 180) / 360 * n);  lat clamped to +-85.0511287798
  y = floor((1 - asinh(tan(radians(lat))) / pi) / 2 * n);  x, y clamped to [0, n - 1]
"""
import argparse
import base64
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from urllib.parse import urlsplit

SHARD_ZOOM = 10
FORMAT = 1
MAX_LATITUDE = 85.0511287798
# Public OSM-derived service, not the community OSM tile servers.
DEFAULT_MAP_STYLE_URL = "https://tiles.openfreemap.org/styles/positron"


def _packaged_config() -> Path:
    from flockform import config_path
    return Path(str(config_path()))


@dataclass(frozen=True)
class ExportSettings:
    """Inputs of the export. From the environment: DATABASE_URL (required),
    FLOCKFORM_CONFIG, FLOCKFORM_MAX_RADIUS_KM and FLOCKFORM_MAP_STYLE_URL."""
    database_url: str
    config_path: Path = field(default_factory=_packaged_config)
    max_radius_km: float = 10.0
    map_style_url: str = DEFAULT_MAP_STYLE_URL

    def __post_init__(self):
        database = urlsplit(self.database_url)
        if database.scheme not in ("postgresql", "postgres") or not database.hostname:
            raise ValueError("DATABASE_URL must be a PostgreSQL URL with a host")
        if not database.path.strip("/") or "/" in database.path.lstrip("/"):
            raise ValueError("DATABASE_URL must specify a database name")
        if not math.isfinite(self.max_radius_km) or not 0 < self.max_radius_km <= 1000:
            raise ValueError("FLOCKFORM_MAX_RADIUS_KM must be in (0, 1000]")
        style = urlsplit(self.map_style_url)
        if style.scheme != "https" or not style.netloc:
            raise ValueError("FLOCKFORM_MAP_STYLE_URL must be a public HTTPS map style URL")

    @classmethod
    def from_environment(cls):
        from flockform.environment import load_project_environment
        load_project_environment()
        dsn = os.environ.get("DATABASE_URL")
        if not dsn:
            raise ValueError("DATABASE_URL is required")
        return cls(
            database_url=dsn,
            config_path=Path(os.getenv("FLOCKFORM_CONFIG") or _packaged_config()),
            max_radius_km=float(os.getenv("FLOCKFORM_MAX_RADIUS_KM", "10")),
            map_style_url=os.getenv("FLOCKFORM_MAP_STYLE_URL", DEFAULT_MAP_STYLE_URL),
        )


def tile_for(lat: float, lon: float, zoom: int = SHARD_ZOOM) -> tuple[int, int]:
    n = 2 ** zoom
    lat = max(-MAX_LATITUDE, min(MAX_LATITUDE, lat))
    x = math.floor((lon + 180) / 360 * n)
    y = math.floor((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)
    return max(0, min(n - 1, x)), max(0, min(n - 1, y))


def _dump(path: Path, data) -> int:
    text = json.dumps(data, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    path.write_text(text, encoding="utf-8", newline="\n")
    return len(text.encode())


class DatabaseSource:
    """Read-only view of the extraction tables."""

    def __init__(self, dsn: str):
        import psycopg
        self.conn = psycopg.connect(dsn, autocommit=True, connect_timeout=10)
        self.tx = self.conn.transaction()
        self.tx.__enter__()
        self.conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")

    def tags(self):
        """(photo_id, latitude, longitude, tag_index), ordered by photo then tag."""
        return self.conn.execute("""
            SELECT p.id, p.latitude, p.longitude, t.tag_index
            FROM graffiti_photos p
            JOIN current_extractions e ON e.photo_id = p.id
            JOIN graffiti_tags t ON t.photo_id = p.id AND t.graph_usable
            WHERE p.location IS NOT NULL
            ORDER BY p.id, t.tag_index""").fetchall()

    def masks(self, photo_ids):
        """(photo_id, tag_index, normalized_png, skeleton_png, color_rgb)."""
        return self.conn.execute("""
            SELECT t.photo_id, t.tag_index, t.normalized_png, t.skeleton_png, t.dominant_color_rgb
            FROM graffiti_tags t JOIN current_extractions e ON e.photo_id = t.photo_id
            WHERE t.photo_id = ANY(%s::bigint[]) AND t.graph_usable
            ORDER BY t.photo_id, t.tag_index""", (list(photo_ids),)).fetchall()

    def close(self):
        self.tx.__exit__(None, None, None)
        self.conn.close()


def export(source, out: Path, config: dict, decimals: int | None = 4) -> dict:
    from flockform.web.bundle import build_code_bundle
    out = Path(out)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    for stale in (out / "masks").glob("*.json"):
        stale.unlink()

    rnd = (lambda v: round(v, decimals)) if decimals else (lambda v: v)
    photos, tags, row_of, tiles = [], [], {}, {}
    for photo_id, lat, lon, tag_index in source.tags():
        if photo_id not in row_of:
            lat, lon = rnd(float(lat)), rnd(float(lon))
            row_of[photo_id] = len(photos)
            photos.append([int(photo_id), lat, lon])
            tiles.setdefault(tile_for(lat, lon), []).append(int(photo_id))
        tags.append([row_of[photo_id], int(tag_index)])
    sizes = {"index.json": _dump(out / "index.json", {
        "format": FORMAT, "shard_zoom": SHARD_ZOOM, "photos": photos, "tags": tags})}

    shard_bytes = 0
    for (x, y), ids in sorted(tiles.items()):
        shard = {f"{pid}:{idx}": {"n": base64.b64encode(bytes(n)).decode(),
                                  "s": base64.b64encode(bytes(s)).decode(),
                                  "c": list(c) if c is not None else None}
                 for pid, idx, n, s, c in source.masks(ids)}
        shard_bytes += _dump(out / "masks" / f"{SHARD_ZOOM}-{x}-{y}.json", shard)

    code, digest = build_code_bundle()
    bundle = out / f"code-{digest}.zip"
    bundle.write_bytes(code)
    config = {**config, "code_url": bundle.name,
              "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    sizes["config.json"] = _dump(out / "config.json", config)
    for stale in out.glob("code-*.zip"):
        if stale != bundle:
            stale.unlink()
    print(f"photos={len(photos)} tags={len(tags)} shards={len(tiles)}")
    print(f"index.json {sizes['index.json']:,} B; masks {shard_bytes:,} B in {len(tiles)} files; "
          f"code zip {len(code):,} B; config {sizes['config.json']:,} B")
    return config


def site_config(cfg, web: ExportSettings, sample_count: int | None = None) -> dict:
    """The frontend's config.json content (sample count, radius, map style, synthesis settings)."""
    graph = cfg.average_tag_weighted_graph
    if sample_count:
        graph = replace(graph, sample_count=sample_count)
    return {"sample_count": graph.sample_count, "max_radius_km": web.max_radius_km,
            "map_style_url": web.map_style_url, "settings": asdict(graph)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("web/public/data"))
    parser.add_argument("--coordinate-decimals", type=int, default=4,
                        help="round photo coordinates (4 = ~11 m); 0 = no rounding")
    parser.add_argument("--demo", action="store_true", help="write a tiny synthetic dataset, no database")
    args = parser.parse_args(argv)

    from flockform.config import load_pipeline_config
    if args.demo:
        from flockform.web.demo_data import DemoSource
        web = ExportSettings("postgresql://demo.invalid/demo")
        cfg, _ = load_pipeline_config(web.config_path)
        export(DemoSource(), args.out, site_config(cfg, web, sample_count=6), decimals=4)
        return
    web = ExportSettings.from_environment()
    cfg, _ = load_pipeline_config(web.config_path)
    source = DatabaseSource(web.database_url)
    try:
        export(source, args.out, site_config(cfg, web), decimals=args.coordinate_decimals or None)
    finally:
        source.close()


if __name__ == "__main__":
    main()
