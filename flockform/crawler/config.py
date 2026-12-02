"""Validated crawler configuration (the area YAML passed to ``flockform-crawl map --config``).

The whole ``Config`` is stored as JSON on ``crawler.areas`` when an area is registered, so
workers read the same settings from PostgreSQL without needing the local file.
"""

import hashlib
import json
import math
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from shapely.geometry import box, shape
from shapely.geometry.base import BaseGeometry


class Strict(BaseModel):
    """Base model that rejects unknown keys, so typos in the YAML fail loudly."""

    model_config = ConfigDict(extra="forbid")


class Area(Strict):
    """The region to map: exactly one of a WGS84 bounding box (west, south, east, north) or a GeoJSON geometry."""

    name: str = Field(min_length=1, max_length=100)
    bbox: tuple[float, float, float, float] | None = None
    geometry: dict | None = None

    @model_validator(mode="after")
    def valid(self):
        if (self.bbox is None) == (self.geometry is None):
            raise ValueError("Specify exactly one area bbox or GeoJSON geometry")
        if self.bbox is not None:
            w, s, e, n = self.bbox
            if not all(math.isfinite(v) for v in self.bbox) or not (-180 <= w < e <= 180 and -85 <= s < n <= 85):
                raise ValueError("Invalid bbox order or bounds")
        geom = self.polygon()
        w, s, e, n = geom.bounds
        if (
            not geom.is_valid
            or geom.is_empty
            or geom.geom_type not in {"Polygon", "MultiPolygon"}
            or not (-180 <= w < e <= 180 and -85 <= s < n <= 85)
        ):
            raise ValueError("Area must be a valid WGS84 polygon/bbox without dateline wrapping")
        return self

    def polygon(self) -> BaseGeometry:
        """The area as a shapely polygon."""
        return box(*self.bbox) if self.bbox is not None else shape(self.geometry)


class Mapping(Strict):
    """Discovery settings: which Mapillary images are kept and how the area is split into cells."""

    selection_mode: Literal["coverage", "budgeted"] = "coverage"
    additive: bool = True
    include_roads: bool = False
    cell_degrees: float = Field(0.008, gt=0, le=0.009)
    sample_spacing_m: float = Field(20, ge=5, le=100)
    view_heading_tolerance_deg: float = Field(30, ge=0, le=90)
    corridor_m: float = Field(30, ge=5, le=100)
    max_sequence_gap_m: float = Field(60, ge=10, le=500)
    prefer_latest_days: float = Field(1, ge=0, le=365)
    minimum_quality: float = Field(0.5, ge=0, le=1)
    minimum_capture_year: int = Field(2022, ge=2000, le=2100)
    max_pages_per_cell: int = Field(20, ge=1, le=1000)
    request_interval_seconds: float = Field(0.2, ge=0.05, le=60)
    road_query_url: str = "https://overpass-api.de/api/interpreter"
    max_metadata_images: int | None = Field(None, ge=1, le=1_000_000)
    max_gpu_images: int | None = Field(None, ge=1, le=100_000)
    max_views_per_cell: int = Field(2, ge=1, le=4)
    candidates_per_view: int = Field(2, ge=1, le=5)
    minimum_image_width: int = Field(1024, ge=256, le=10000)


class Processing(Strict):
    """Extraction settings applied to every image; part of the area identity for additive reuse."""

    resolution: int = 2048
    high_resolution_crops: bool = True
    original_max_image_bytes: int = Field(128 * 1024**2, ge=1024, le=128 * 1024**2)
    original_max_image_pixels: int = Field(100_000_000, ge=1000, le=100_000_000)
    min_sharpness: float = Field(50, ge=0)
    max_exposure_fraction: float = Field(0.4, ge=0, le=1)
    max_image_bytes: int = Field(32 * 1024**2, ge=1024, le=256 * 1024**2)
    max_image_pixels: int = Field(40_000_000, ge=1000, le=100_000_000)

    @model_validator(mode="after")
    def valid(self):
        if self.resolution not in {512, 1024, 2048}:
            raise ValueError(
                "Detector analysis resolution must be 512, 1024 or 2048; high_resolution_crops controls native crop sources"
            )
        return self


class Adaptive(Strict):
    """Limits for the adaptive in-flight controller, which tunes concurrency to memory/CPU/GPU pressure."""

    enabled: bool = True
    min_inflight: int = Field(2, ge=1, le=32)
    max_inflight: int = Field(12, ge=1, le=32)
    sample_seconds: float = Field(5, ge=1, le=60)
    cooldown_seconds: float = Field(15, ge=1, le=300)
    max_memory_fraction: float = Field(0.80, ge=0.25, le=0.95)
    min_available_memory_bytes: int = Field(2 * 1024**3, ge=0)
    max_cpu_percent: float = Field(90, ge=10, le=100)
    target_gpu_ready: int = Field(2, ge=1, le=8)
    max_persist_backlog: int = Field(4, ge=1, le=32)
    max_cpu_backlog: int = Field(4, ge=1, le=32)

    @model_validator(mode="after")
    def valid(self):
        if self.min_inflight > self.max_inflight:
            raise ValueError("min_inflight must not exceed max_inflight")
        return self


class Workers(Strict):
    """Worker runtime settings: threads, queues, leases and device policy."""

    device: str = "auto"
    download_threads: int = Field(8, ge=1, le=64)
    prefetch: int = Field(4, ge=1, le=32)
    cpu_workers: int = Field(2, ge=1, le=16)
    pipeline_capacity: int = Field(4, ge=1, le=16)
    persistence_workers: int = Field(2, ge=1, le=8)
    adaptive: Adaptive = Adaptive()
    lease_seconds: int = Field(180, ge=30, le=3600)
    max_attempts: int = Field(5, ge=1, le=20)
    cpu_threads: int = Field(4, ge=1, le=64)
    # Ignored: the supervisor always runs one worker per GPU. The key stays because
    # area IDs hash the full config, and removing it would orphan already-mapped areas.
    max_gpu_processes: int = Field(4, ge=1, le=8)
    max_batch_claim: int = Field(8, ge=1, le=64)
    # Tasks leased per claim transaction (one round trip set for N tasks).
    claim_batch: int = Field(4, ge=1, le=32)
    # Model precision on CUDA only ('fp16' = autocast). CPU always runs fp32.
    # Treated like `device`: not part of additive-reuse identity.
    precision: str = "fp32"
    gpu_memory_fraction: float = Field(0.85, gt=0.1, le=0.95)
    idle_exit_seconds: int = Field(120, ge=10, le=86400)

    @model_validator(mode="after")
    def valid(self):
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device must be auto, cpu or cuda")
        if self.precision not in {"fp32", "fp16"}:
            raise ValueError("precision must be fp32 or fp16")
        return self


class Config(Strict):
    """Complete crawler configuration for one area."""

    area: Area
    mapping: Mapping = Mapping()
    processing: Processing = Processing()
    workers: Workers = Workers()

    def digest(self) -> str:
        """Stable SHA-256 of the configuration, independent of key order."""
        return hashlib.sha256(json.dumps(self.model_dump(mode="json"), sort_keys=True).encode()).hexdigest()


def load(path: str | Path) -> Config:
    """Read and validate a YAML configuration file."""
    return Config.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
