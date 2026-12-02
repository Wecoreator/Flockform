"""A single crawler worker process: lease, fetch, staged GPU pipeline, commit.

``run`` is the entry point (called directly by the CLI or by the supervisor).
Each worker loops over this pipeline for every image task:

1. Lease: ``next_job`` claims a batch of ``crawler.tasks`` rows from PostgreSQL.
   A ``Heartbeats`` thread keeps the leases alive and reports metrics; a lost
   lease aborts the image between stages.
2. Fetch: signed thumbnail URLs are prefetched in bulk, then ``WorkerClients``
   downloads the image on an I/O thread and ``quality`` gates it.
3. Staged pipeline: ``image_job`` is a generator whose yields name the next
   stage (download, detect, segment, persist, ...). ``stages.pump`` runs the GPU
   stages on one owner thread and everything else on thread pools, so
   downloads, CPU work and commits overlap with inference.
4. Commit: ``commit`` writes the photo, masks, crops and duplicate-review
   pairs in one fenced transaction and marks the task done. If the lease was
   lost, nothing is written.

Layout of this file: telemetry and heartbeats, HTTP/DB client pools, the two
commit implementations, small lookups, then ``run`` itself.
"""

import hashlib
import logging
import os
import signal
import socket
import threading
import time
import uuid
from collections import deque
from contextlib import nullcontext
from datetime import UTC
from pathlib import Path
from queue import Empty, LifoQueue

from psycopg import capabilities
from psycopg.types.json import Jsonb

from .. import db
from ..config import Config
from ..discovery.mapillary import Client, RateLimited
from .quality import check as quality_check

# Fence-aware statements shared by the commit paths. Each is the exact SQL that
# used to be repeated inline.
INSERT_RUN = """INSERT INTO crawler.runs(task_id,image_id,photo_id,source_sha256,processing_version,summary,quality)
    VALUES (%s,%s,%s,%s,%s,%s,%s) ON CONFLICT(task_id) DO NOTHING"""
RETRY_LATER = """UPDATE crawler.tasks SET status='retry',attempts=greatest(0,attempts-1),
    available_at=now()+interval '10 seconds',lease_token=NULL,worker_id=NULL,lease_until=NULL
    WHERE id=%s AND lease_token=%s"""
TRY_SOURCE_LOCK = "SELECT pg_try_advisory_lock(hashtextextended(%s,42)) AS locked"


# ---- telemetry and heartbeats -------------------------------------------------


def gpu_metrics(device: str) -> dict:
    """GPU utilisation and memory for the heartbeat; ``{}`` on CPU, flagged if NVML fails."""
    if not device.startswith("cuda"):
        return {}
    try:
        import pynvml
        import torch

        pynvml.nvmlInit()
        index = int(device.split(":")[1]) if ":" in device else 0
        gpu_uuid = getattr(torch.cuda.get_device_properties(device), "uuid", None)
        if gpu_uuid:
            handle = pynvml.nvmlDeviceGetHandleByUUID(str(gpu_uuid))
        elif os.getenv("CUDA_VISIBLE_DEVICES"):
            return {"gpu_telemetry_unavailable": True}
        else:
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
        memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return {
            "gpu_utilization": pynvml.nvmlDeviceGetUtilizationRates(handle).gpu,
            "gpu_free_bytes": memory.free,
            "gpu_total_bytes": memory.total,
            "model_peak_bytes": torch.cuda.max_memory_allocated(),
            "gpu_index": index,
        }
    except Exception:
        return {"gpu_telemetry_unavailable": True}


class Heartbeats:
    """Background thread that renews task leases and publishes worker metrics.

    It owns a private DB connection. Tasks whose lease could not be renewed are
    collected in ``lost`` so ``leased_steps`` can stop working on them.
    """

    def __init__(self, worker_id, area_id, device, seconds):
        self.id = worker_id
        self.area = area_id
        self.device = device
        self.seconds = seconds
        self.tasks = {}  # task id -> task row currently leased
        self.lost = set()  # task ids whose lease renewal failed
        self.metrics = {}
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        conn = None
        try:
            while not self.stop.is_set():
                try:
                    if conn is None or conn.closed or conn.broken:
                        if conn is not None:
                            conn.close()
                        conn = db.connect()
                    with self.lock:
                        tasks = list(self.tasks.values())
                        metrics = dict(self.metrics, **gpu_metrics(self.device))
                    for task in tasks:
                        if not db.heartbeat(conn, task, self.seconds):
                            with self.lock:
                                self.lost.add(task["id"])
                    conn.execute(
                        """INSERT INTO crawler.workers(id,area_id,hostname,device,metrics)
                        VALUES (%s,%s,%s,%s,%s) ON CONFLICT(id) DO UPDATE SET heartbeat_at=now(),metrics=excluded.metrics""",
                        (self.id, self.area, socket.gethostname(), self.device, Jsonb(metrics)),
                    )
                except Exception:
                    # Reconnect next cycle; do not acknowledge work without fencing.
                    if conn is not None:
                        conn.close()
                    conn = None
                self.stop.wait(min(15, self.seconds / 3))
        finally:
            if conn is not None:
                try:
                    if self.stop.is_set():
                        with self.lock:
                            metrics = dict(self.metrics, stopped=True)
                        conn.execute(
                            "UPDATE crawler.workers SET heartbeat_at=now(),metrics=%s WHERE id=%s",
                            (Jsonb(metrics), self.id),
                        )
                except Exception:
                    pass  # Stale heartbeats still age out if the DB is unavailable.
                finally:
                    conn.close()

    def add(self, task):
        with self.lock:
            self.tasks[task["id"]] = task

    def remove(self, task):
        with self.lock:
            self.tasks.pop(task["id"], None)

    def close(self):
        self.stop.set()
        self.thread.join(timeout=20)


# ---- HTTP and database client pools -----------------------------------------


class WorkerClients:
    """One DB connection/HTTP session per active thread, bounded by worker threads.

    No shared connection is used concurrently. Failed clients are discarded;
    the queue owns retries (never retry an ambiguous database commit here).
    """

    URL_TTL_SECONDS = 600  # signed CDN URLs live far longer; stay well inside that

    def __init__(self, interval):
        self.interval = interval
        self.local = threading.local()
        self.clients = {}
        self.lock = threading.Lock()
        self.errors = 0
        self.throttles = 0
        self.urls = {}  # image_id -> (fetched monotonic, {graph field: signed url})

    def prefetch(self, image_ids, resolutions):
        """Batch-resolve thumbnail URLs for claimed tasks.

        Best effort: on any failure downloads fall back to a per-image Graph
        lookup. Returns the number of URLs resolved.
        """
        fields = [f"thumb_{r}_url" for r in resolutions]
        try:
            found = self._get().image_urls(image_ids, fields)
        except Exception as error:
            logging.warning("Batched URL lookup failed (%s); using per-image lookups", type(error).__name__)
            with self.lock:
                self.throttles += int(isinstance(error, RateLimited))
            return 0
        now = time.monotonic()
        with self.lock:
            for image_id in [k for k, (t, _) in self.urls.items() if now - t > self.URL_TTL_SECONDS]:
                del self.urls[image_id]
            for image_id, urls in found.items():
                self.urls[image_id] = (now, urls)
        return len(found)

    def _cached_url(self, image_id, resolution):
        with self.lock:
            entry = self.urls.get(str(image_id))
            if entry is None or time.monotonic() - entry[0] > self.URL_TTL_SECONDS:
                return None
            return entry[1].get(f"thumb_{resolution}_url")

    def health(self) -> dict:
        """Cumulative error/throttle counts, read by the adaptive controller."""
        with self.lock:
            return dict(errors=self.errors, throttles=self.throttles)

    def _discard(self, client):
        self.local.client = None
        with self.lock:
            self.clients.pop(id(client), None)
        try:
            client.session.close()
        finally:
            client.conn.close()

    def _get(self) -> Client:
        """This thread's client, created (or replaced if its connection died) on demand."""
        client = getattr(self.local, "client", None)
        if client is not None and (client.conn.closed or client.conn.broken):
            self._discard(client)
            client = None
        if client is None:
            conn = db.connect()
            try:
                client = Client(conn, self.interval)
            except Exception:
                conn.close()
                raise
            self.local.client = client
            with self.lock:
                self.clients[id(client)] = client
        return client

    def download(self, image_id, resolution, max_bytes):
        """Download one image, preferring a prefetched URL; discard the client on failure."""
        client = self._get()
        url = self._cached_url(image_id, resolution)
        try:
            return (
                client.download(image_id, resolution, max_bytes, url=url)
                if url
                else client.download(image_id, resolution, max_bytes)
            )
        except Exception as error:
            with self.lock:
                self.errors += 1
                self.throttles += int(isinstance(error, RateLimited))
            self._discard(client)
            raise

    def close(self):
        # The worker joins download threads before closing these idle resources.
        with self.lock:
            clients = list(self.clients.values())
            self.clients.clear()
        for client in clients:
            try:
                client.session.close()
            finally:
                client.conn.close()
        self.local.client = None


def download(task, source, config, clients=None):
    """Download a task's image and run the quality gate; returns ``(bytes, quality)``."""
    owned = clients is None
    clients = clients or WorkerClients(config.mapping.request_interval_seconds)
    try:
        data = clients.download(
            task["payload"]["image_id"], config.processing.resolution, config.processing.max_image_bytes
        )
    finally:
        if owned:
            clients.close()
    quality = quality_check(data, config.processing)
    return data, quality


# ---- commit: classic (cache hits) and pipelined --------------------------------


def _commit_classic(conn, task, source, data, quality, result, resolution, *, preserve_existing=False):
    """Original ~22-round-trip commit; still used for cache-hit results.

    Goes through ``ExtractionStore`` so it stays the reference implementation
    that ``commit`` must match row for row.
    """
    from flockform.storage.database import ExtractionStore
    from flockform.storage.mapillary_storage import MapillaryOriginalStorage

    from . import dedup

    digest = hashlib.sha256(data).hexdigest()
    masks = None if result["cache_hit"] else {mask.index: mask.normalized for mask in result["masks"]}
    # Fresh inference already supplied the PNGs. Avoid a read-back and do CPU
    # feature extraction before acquiring the fenced completion/photo locks.
    features = {index: dedup.features(png) for index, png in masks.items()} if masks is not None else None
    with db.completion(conn, task):
        store = ExtractionStore.from_connection(conn)
        store.register_original_backend(
            "mapillary", MapillaryOriginalStorage(source["image_id"], resolution), use_for_uploads=True
        )
        name = Path("mapillary") / (source["image_id"] + f"@{resolution}.jpg")
        coords = source["metadata"]["geometry"]["coordinates"]
        captured = source["captured_at"]
        overrides = {"latitude": coords[1], "longitude": coords[0]}
        if captured:
            overrides.update(
                captured_at_local=captured.astimezone(UTC).replace(tzinfo=None), capture_utc_offset="+00:00"
            )
        photo_id = store.ensure_photo(name, data, metadata_overrides=overrides)
        if preserve_existing:
            # Serialize against ordinary ExtractionStore writers too. Identical
            # bytes under another Mapillary ID must not replace existing masks.
            conn.execute("SELECT id FROM graffiti_photos WHERE id=%s FOR UPDATE", (photo_id,))
            existing = conn.execute(
                """SELECT processing_version,summary FROM current_extractions
                WHERE photo_id=%s FOR SHARE""",
                (photo_id,),
            ).fetchone()
            if existing is not None:
                compatible = existing["processing_version"].strip() == result["version"] and existing["summary"].get(
                    "geometry", {}
                ).get("analysis_size") == result["summary"].get("geometry", {}).get("analysis_size")
                if compatible:
                    conn.execute(
                        INSERT_RUN,
                        (
                            task["id"],
                            source["image_id"],
                            photo_id,
                            digest,
                            result["version"],
                            Jsonb(existing["summary"]),
                            Jsonb(quality),
                        ),
                    )
                db.finish(
                    conn,
                    task,
                    {
                        "photo_id": photo_id,
                        "additive": "reused-identical-source" if compatible else "prior-result-incompatible",
                    },
                    state="done" if compatible else "rejected",
                )
                return
        if result["cache_hit"] and "native_cache" in result["summary"]:
            # Pin the exact extraction until the fenced commit finishes. A
            # concurrent replacement must not mix cached crops with new masks.
            current = conn.execute(
                """SELECT summary FROM current_extractions
                WHERE photo_id=%s AND processing_version=%s FOR SHARE""",
                (photo_id, result["version"]),
            ).fetchone()
            if current is None or current["summary"] != result["summary"]:
                raise RuntimeError("Cached native extraction changed; retry with fresh lookup")
        if not result["cache_hit"]:
            store.save(
                digest,
                result["version"],
                name,
                data,
                result["summary"],
                result["masks"],
                result["config"],
                photo_id=photo_id,
            )
        conn.execute(
            INSERT_RUN,
            (
                task["id"],
                source["image_id"],
                photo_id,
                digest,
                result["version"],
                Jsonb(result["summary"]),
                Jsonb(quality),
            ),
        )
        if masks is None:
            # Cache hits have no in-memory StoredMasks; only this path reads them.
            mask_rows = conn.execute(
                "SELECT tag_index,normalized_png FROM graffiti_tags WHERE photo_id=%s", (photo_id,)
            ).fetchall()
            masks = {r["tag_index"]: bytes(r["normalized_png"]) for r in mask_rows}
            if "native_cache" in result["summary"]:
                expected = result["summary"]["native_cache"]["masks"]
                if {str(index) for index in masks} != set(expected) or any(
                    hashlib.sha256(png).hexdigest() != expected[str(index)]["normalized_sha256"]
                    for index, png in masks.items()
                ):
                    raise RuntimeError("Cached native masks changed; retry with fresh lookup")
            features = {index: dedup.features(png) for index, png in masks.items()}
        crops = result["crops"]
        old_by_index = {}
        if crops:
            old_rows = conn.execute(
                """SELECT incoming.tag_index, old.id
                FROM unnest(%s::integer[],%s::text[]) AS incoming(tag_index,crop_sha256)
                CROSS JOIN LATERAL (
                    SELECT c.id FROM crawler.crops c JOIN crawler.runs r ON r.task_id=c.task_id
                    WHERE c.photo_id=%s AND c.tag_index=incoming.tag_index AND c.crop_sha256=incoming.crop_sha256
                    AND r.processing_version=%s AND c.duplicate_of IS NULL AND c.task_id<>%s
                    ORDER BY c.id LIMIT 1
                ) old""",
                ([c["index"] for c in crops], [c["sha256"] for c in crops], photo_id, result["version"], task["id"]),
            ).fetchall()
            old_by_index = {r["tag_index"]: r["id"] for r in old_rows}
        rows = []
        for crop in crops:
            crop_id = hashlib.sha256(f"{task['id']}:{crop['index']}".encode()).hexdigest()
            mask_features = features.get(crop["index"])
            old_id = old_by_index.get(crop["index"])
            rows.append(
                (
                    crop_id,
                    task["id"],
                    crop["index"],
                    photo_id,
                    crop["jpeg"],
                    crop["sha256"],
                    Jsonb(crop["geometry"]),
                    crop["index"] in masks,
                    Jsonb(mask_features) if mask_features else None,
                    old_id,
                    "exact-duplicate" if old_id else "provisional",
                )
            )
        inserted = set()
        for start in range(0, len(rows), 500):
            batch = rows[start : start + 500]
            saved = conn.execute(
                """INSERT INTO crawler.crops(id,task_id,tag_index,photo_id,crop_jpeg,crop_sha256,geometry,mask_accepted,dedup_features,duplicate_of,identity_state)
                VALUES """
                + ",".join(["(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)"] * len(batch))
                + " ON CONFLICT DO NOTHING RETURNING id",
                [value for row in batch for value in row],
            ).fetchall()
            inserted.update(r["id"] for r in saved)
        for position, row in enumerate(rows):
            if row[0] in inserted and row[9] is None:
                # Match sequential-insert visibility: do not compare against later
                # crops from this same new batch, or create reverse review pairs.
                dedup.register(
                    conn,
                    row[0],
                    source,
                    features.get(row[2]),
                    task["area_id"],
                    exclude_ids=[r[0] for r in rows[position + 1 :]],
                )
        db.finish(
            conn,
            task,
            {
                "photo_id": photo_id,
                "detection_crops": len(result["crops"]),
                "accepted_masks": len(masks),
                "cache_hit": result["cache_hit"],
            },
        )


def _pipeline(conn):
    """psycopg pipeline when libpq supports it; otherwise plain sequential execution."""
    return conn.pipeline() if capabilities.has_pipeline() else nullcontext()


FENCE = """SELECT id FROM crawler.tasks WHERE id=%s AND lease_token=%s
    AND status='leased' AND lease_until>now() FOR UPDATE"""
NEIGHBORS = """SELECT c.id,c.dedup_features,s.sequence_id,s.captured_at
    FROM crawler.crops c JOIN crawler.runs r ON r.task_id=c.task_id
    JOIN crawler.sources s ON s.area_id=%s AND s.image_id=r.image_id
    WHERE c.mask_accepted AND c.duplicate_of IS NULL AND c.id<>%s AND c.dedup_features IS NOT NULL
    AND NOT (c.id = ANY(%s::text[]))
    AND ST_DWithin(s.location,ST_SetSRID(ST_MakePoint(%s,%s),4326)::geography,75)
    ORDER BY c.id LIMIT 100"""
CROPS = """INSERT INTO crawler.crops(id,task_id,tag_index,photo_id,crop_jpeg,crop_sha256,geometry,
                                   mask_accepted,dedup_features,duplicate_of,identity_state)
    SELECT v.id, %s, v.tag_index, %s, v.jpeg, v.sha, v.geometry, v.accepted, v.features, old.id,
           CASE WHEN old.id IS NULL THEN 'provisional' ELSE 'exact-duplicate' END
    FROM (VALUES {values}) AS v(id,tag_index,jpeg,sha,geometry,accepted,features)
    LEFT JOIN LATERAL (
        SELECT c.id FROM crawler.crops c JOIN crawler.runs r ON r.task_id=c.task_id
        WHERE c.photo_id=%s AND c.tag_index=v.tag_index AND c.crop_sha256=v.sha
        AND r.processing_version=%s AND c.duplicate_of IS NULL AND c.task_id<>%s
        ORDER BY c.id LIMIT 1) old ON true
    ON CONFLICT DO NOTHING RETURNING id, duplicate_of"""
CROP_ROW = "(%s,%s::integer,%s::bytea,%s,%s::jsonb,%s::boolean,%s::jsonb)"


def _photo_metadata(data, source):
    """EXIF metadata for the photo, overridden by Mapillary's position and capture time."""
    import math
    from dataclasses import replace

    from flockform.storage.image_metadata import extract_image_metadata

    meta = extract_image_metadata(data)
    coords = source["metadata"]["geometry"]["coordinates"]
    overrides = {"latitude": coords[1], "longitude": coords[0]}
    if source["captured_at"]:
        overrides.update(
            captured_at_local=source["captured_at"].astimezone(UTC).replace(tzinfo=None), capture_utc_offset="+00:00"
        )
    meta = replace(meta, **overrides)
    if (meta.latitude is None) != (meta.longitude is None) or (
        meta.latitude is not None
        and (
            not math.isfinite(meta.latitude)
            or not math.isfinite(meta.longitude)
            or not -90 <= meta.latitude <= 90
            or not -180 <= meta.longitude <= 180
        )
    ):
        raise ValueError("Invalid source coordinates")
    return meta


def commit(conn, task, source, data, quality, result, resolution, *, preserve_existing=False):
    """Fenced, atomic commit in 4 round trips (6 with masks) instead of ~22.

    Writes exactly the rows of _commit_classic (10-table equivalence test).
    Large payloads (crop JPEGs, mask PNGs) are deliberately NOT pipelined:
    pipelining a ~1 MB bind message stalled psycopg in testing. Cache hits use
    the classic path. graffiti_photos ids may have sequence gaps.
    """
    if result["cache_hit"]:
        return _commit_classic(
            conn, task, source, data, quality, result, resolution, preserve_existing=preserve_existing
        )
    import json
    import mimetypes

    from flockform.storage.asset_storage import verify_original
    from flockform.storage.mapillary_storage import MapillaryOriginalStorage

    from . import dedup

    digest = hashlib.sha256(data).hexdigest()
    name = Path("mapillary") / (source["image_id"] + f"@{resolution}.jpg")
    masks = {m.index: m.normalized for m in result["masks"]}
    features = {i: dedup.features(png) for i, png in masks.items()}
    meta = _photo_metadata(data, source)
    asset = MapillaryOriginalStorage(source["image_id"], resolution).put(
        data, mimetypes.guess_type(name.name)[0] or "application/octet-stream"
    )
    verify_original(data, asset)
    lon, lat = source["metadata"]["geometry"]["coordinates"]

    with conn.transaction():
        # ---- round trip 1 (pipelined): fence + photo registration + photo lock ----
        with _pipeline(conn):
            fence = conn.execute(FENCE, (task["id"], task["lease_token"]))
            conn.execute(
                """INSERT INTO original_assets (content_sha256, backend, storage_key, byte_size, media_type)
                VALUES (%s, %s, %s, %s, %s) ON CONFLICT (content_sha256) DO NOTHING""",
                (asset.sha256, asset.backend, asset.key, asset.byte_size, asset.media_type),
            )
            conn.execute(
                """INSERT INTO graffiti_photos
                    (content_sha256, original_filename, width, height, latitude, longitude, altitude_m,
                     captured_at_local, capture_utc_offset, camera_make, camera_model, orientation, location)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                        CASE WHEN %s::double precision IS NOT NULL AND %s::double precision IS NOT NULL
                        THEN ST_SetSRID(ST_MakePoint(%s, %s), 4326)::geography END)
                ON CONFLICT (content_sha256) DO NOTHING""",
                (
                    asset.sha256,
                    name.name,
                    meta.width,
                    meta.height,
                    meta.latitude,
                    meta.longitude,
                    meta.altitude_m,
                    meta.captured_at_local,
                    meta.capture_utc_offset,
                    meta.camera_make,
                    meta.camera_model,
                    meta.orientation,
                    meta.latitude,
                    meta.longitude,
                    meta.longitude,
                    meta.latitude,
                ),
            )
            conn.execute(
                """INSERT INTO photo_sources (photo_id, source_path)
                SELECT id, %s FROM graffiti_photos WHERE content_sha256=%s ON CONFLICT DO NOTHING""",
                (str(name), digest),
            )
            photo = conn.execute(
                """SELECT p.id, e.processing_version, e.summary FROM graffiti_photos p
                LEFT JOIN current_extractions e ON e.photo_id=p.id WHERE p.content_sha256=%s FOR UPDATE OF p""",
                (digest,),
            )
        if fence.fetchone() is None:
            raise db.LeaseLost("Task lease expired or was reassigned; results discarded")
        row = photo.fetchone()
        photo_id = row["id"]

        if preserve_existing and row["processing_version"] is not None:
            compatible = row["processing_version"].strip() == result["version"] and row["summary"].get(
                "geometry", {}
            ).get("analysis_size") == result["summary"].get("geometry", {}).get("analysis_size")
            if compatible:
                conn.execute(
                    INSERT_RUN,
                    (
                        task["id"],
                        source["image_id"],
                        photo_id,
                        digest,
                        result["version"],
                        Jsonb(row["summary"]),
                        Jsonb(quality),
                    ),
                )
            db.finish(
                conn,
                task,
                {
                    "photo_id": photo_id,
                    "additive": "reused-identical-source" if compatible else "prior-result-incompatible",
                },
                state="done" if compatible else "rejected",
            )
            return

        # ---- large payloads, normal mode: masks (only ~13% of photos), crops ----
        def save_extraction():
            conn.execute(
                """INSERT INTO current_extractions (photo_id, processing_version, extraction_config, summary)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (photo_id) DO UPDATE SET processing_version = EXCLUDED.processing_version,
                    extraction_config = EXCLUDED.extraction_config, summary = EXCLUDED.summary, updated_at = now()""",
                (photo_id, result["version"], json.dumps(result["config"] or {}), json.dumps(result["summary"])),
            )

        stored = result["masks"]
        if stored:
            with _pipeline(conn):  # tags reference current_extractions (FK): extraction first
                save_extraction()
                conn.execute("DELETE FROM graffiti_tags WHERE photo_id = %s", (photo_id,))
            for start in range(0, len(stored), 500):
                batch, values = stored[start : start + 500], []
                for m in batch:
                    values.extend(
                        (
                            photo_id,
                            m.index,
                            json.dumps(m.box_xyxy),
                            m.cleaned,
                            m.normalized,
                            m.skeleton,
                            m.stroke_width_px,
                            json.dumps(m.color_rgb) if m.color_rgb is not None else None,
                            m.color_hex,
                            m.graph_usable,
                        )
                    )
                conn.execute(
                    """INSERT INTO graffiti_tags
                        (photo_id, tag_index, box_xyxy, cleaned_png, normalized_png, skeleton_png,
                         average_stroke_width_px, dominant_color_rgb, dominant_color_hex, graph_usable)
                    VALUES """
                    + ",".join(["(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)"] * len(batch)),
                    values,
                )
        crops = result["crops"]
        ids = [hashlib.sha256(f"{task['id']}:{c['index']}".encode()).hexdigest() for c in crops]
        fresh = set()
        for start in range(0, len(crops), 500):
            part = list(zip(ids, crops))[start : start + 500]
            values = []
            for crop_id, crop in part:
                f = features.get(crop["index"])
                values.extend(
                    (
                        crop_id,
                        crop["index"],
                        crop["jpeg"],
                        crop["sha256"],
                        Jsonb(crop["geometry"]),
                        crop["index"] in masks,
                        Jsonb(f) if f else None,
                    )
                )
            rows = conn.execute(
                CROPS.format(values=",".join([CROP_ROW] * len(part))),
                [task["id"], photo_id] + values + [photo_id, result["version"], task["id"]],
            ).fetchall()
            fresh |= {r["id"] for r in rows if r["duplicate_of"] is None}

        # ---- one pipelined round trip: small writes, dedup candidates, finish ----
        candidates = []
        finish_result = {
            "photo_id": photo_id,
            "detection_crops": len(crops),
            "accepted_masks": len(masks),
            "cache_hit": False,
        }
        with _pipeline(conn):
            if not stored:
                save_extraction()
                conn.execute("DELETE FROM graffiti_tags WHERE photo_id = %s", (photo_id,))
            conn.execute(
                INSERT_RUN,
                (
                    task["id"],
                    source["image_id"],
                    photo_id,
                    digest,
                    result["version"],
                    Jsonb(result["summary"]),
                    Jsonb(quality),
                ),
            )
            if any(features.get(c["index"]) is not None and i in fresh for i, c in zip(ids, crops)):
                conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s,7))", (task["area_id"],))
                for position, (crop_id, crop) in enumerate(zip(ids, crops)):
                    if features.get(crop["index"]) is None or crop_id not in fresh:
                        continue
                    candidates.append(
                        (
                            crop_id,
                            crop["index"],
                            conn.execute(NEIGHBORS, (task["area_id"], crop_id, ids[position + 1 :], lon, lat)),
                        )
                    )
            finished = conn.execute(
                """UPDATE crawler.tasks SET status='done',result=%s,lease_token=NULL,worker_id=NULL,
                lease_until=NULL,updated_at=now() WHERE id=%s AND lease_token=%s AND status='leased' RETURNING id""",
                (Jsonb(finish_result), task["id"], task["lease_token"]),
            )
            conn.execute(
                "INSERT INTO crawler.events(area_id,task_id,event,detail) VALUES (%s,%s,%s,%s)",
                (task["area_id"], task["id"], "done", Jsonb(finish_result)),
            )
        if finished.fetchone() is None:
            raise db.LeaseLost("Completion no longer owned")
        pairs, review_ids = [], set()
        for crop_id, index, cursor in candidates:
            found, ids_for_crop = [], {crop_id}
            for old in cursor.fetchall():
                evidence = dedup.verify(features[index], old["dedup_features"])
                if evidence.get("phash_distance", 64) > 12:
                    continue
                found.append(
                    (
                        crop_id,
                        old["id"],
                        Jsonb(evidence),
                        "review-strong-match" if evidence["verified"] else "review-weak-match",
                    )
                )
                ids_for_crop.add(old["id"])
            if found:
                pairs.extend(found)
                review_ids |= ids_for_crop
        if pairs:
            with _pipeline(conn):
                conn.execute(
                    "INSERT INTO crawler.duplicate_pairs(candidate_id,reference_id,evidence,decision) VALUES "
                    + ",".join(["(%s,%s,%s,%s)"] * len(pairs))
                    + " ON CONFLICT DO NOTHING",
                    [v for pair in pairs for v in pair],
                )
                conn.execute(
                    "UPDATE crawler.crops SET identity_state='review' WHERE id=ANY(%s::text[])", (sorted(review_ids),)
                )
    # transaction exit = COMMIT (final round trip)


# ---- per-image connection pool and lookups ----------------------------------


class JobConnections:
    """Connections are borrowed by one image across its serial stage handoffs."""

    def __init__(self):
        self.idle = LifoQueue()

    def acquire(self):
        while True:
            try:
                conn = self.idle.get_nowait()
            except Empty:
                return db.connect()
            if not conn.closed and not conn.broken:
                return conn
            conn.close()

    def release(self, conn):
        if conn.closed or conn.broken:
            conn.close()
        else:
            self.idle.put(conn)

    def close(self):
        while True:
            try:
                self.idle.get_nowait().close()
            except Empty:
                break


def lookup(conn, digest, version):
    """Existing extraction for identical image bytes at this processing version, if any."""
    return conn.execute(
        """SELECT p.id AS photo_id,e.summary FROM graffiti_photos p
        JOIN current_extractions e ON e.photo_id=p.id
        WHERE p.content_sha256=%s AND e.processing_version=%s""",
        (digest, version),
    ).fetchone()


def native_lookup(conn, image_id, analysis_digest, version):
    """Cached native-resolution masks for an image already analysed at this version, if any."""
    with conn.transaction():
        row = conn.execute(
            """SELECT p.id,p.content_sha256 AS digest,e.summary
            FROM current_extractions e JOIN graffiti_photos p ON p.id=e.photo_id
            WHERE e.processing_version=%s AND e.summary->'native_cache'->>'analysis_sha256'=%s
            AND EXISTS (SELECT 1 FROM crawler.runs r WHERE r.photo_id=p.id AND r.image_id=%s)
            ORDER BY p.id DESC LIMIT 1 FOR SHARE OF e""",
            (version, analysis_digest, image_id),
        ).fetchone()
        if row is None:
            return None
        masks = conn.execute(
            """SELECT tag_index,cleaned_png,normalized_png
            FROM graffiti_tags WHERE photo_id=%s ORDER BY tag_index""",
            (row["id"],),
        ).fetchall()
        return dict(
            digest=row["digest"],
            summary=row["summary"],
            masks=[
                dict(index=m["tag_index"], cleaned=bytes(m["cleaned_png"]), normalized=bytes(m["normalized_png"]))
                for m in masks
            ],
        )


# ---- worker entry point ---------------------------------------------------------


def resolve_device(requested: str, cuda_available: bool) -> str:
    """Map ``auto``/``cuda`` to a concrete device; never fall back silently to CPU."""
    device = ("cuda:0" if cuda_available else "cpu") if requested == "auto" else requested
    if device == "cuda":
        device = "cuda:0"
    if device.startswith("cuda") and not cuda_available:
        raise RuntimeError("CUDA requested but unavailable; no silent CPU fallback")
    return device


def leased_steps(steps, task, heart):
    """Do not spend another stage on a task whose heartbeat already lost it."""
    try:
        while True:
            with heart.lock:
                lost = task["id"] in heart.lost
            if lost:
                raise db.LeaseLost("Lease lost between image stages")
            try:
                stage = next(steps)
            except StopIteration as done:
                return done.value
            yield stage
    finally:
        steps.close()


def load_area(area_id) -> dict:
    """Fetch a mapped area for a worker. Code provenance is logged, never compared."""
    from ..provenance import code_provenance

    db.check()
    with db.connect() as conn:
        area = conn.execute("SELECT * FROM crawler.areas WHERE id=%s", (area_id,)).fetchone()
    if not area or area["status"] != "ready":
        raise RuntimeError("Area mapping is not complete; finish mapping before launching inference")
    logging.info("Code provenance: %s", code_provenance())
    return area


def run(area_id, region=None, device_override=None, limit=0, scheduling_profile=None):
    """Run one worker process until the queue is idle, stopped or ``limit`` images are done.

    ``scheduling_profile`` may override scheduling settings of the mapped area
    but not numerics (precision). Returns the pump's summary dict.
    """
    import torch

    from flockform.ingestion import ReferencePipeline

    from .adaptive import Controller
    from .stages import pump

    area = load_area(area_id)
    config = Config.model_validate(area["config"])
    if scheduling_profile:
        from ..config import load

        profile = load(scheduling_profile).workers
        if profile.precision != config.workers.precision:
            # Precision changes numerics: it belongs to the mapped area, not to scheduling.
            raise RuntimeError(
                f"Scheduling profile precision {profile.precision!r} differs from the mapped "
                f"area ({config.workers.precision!r}); map a new area to change precision"
            )
        config = config.model_copy(update={"workers": profile})
    device = resolve_device(device_override or config.workers.device, torch.cuda.is_available())
    if device.startswith("cuda"):
        torch.cuda.set_device(device)
        torch.cuda.set_per_process_memory_fraction(config.workers.gpu_memory_fraction)
    torch.set_num_threads(config.workers.cpu_threads)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    clients = WorkerClients(config.mapping.request_interval_seconds)
    connections = JobConnections()

    def original_source(image_id):
        return clients.download(image_id, "original", config.processing.original_max_image_bytes)

    owner = ReferencePipeline(
        area["avg_yaml"],
        device,
        high_resolution_loader=original_source if config.processing.high_resolution_crops else None,
        max_source_pixels=config.processing.original_max_image_pixels,
    )
    reuse_identity = None
    if config.mapping.additive:
        from flockform.storage.database import extraction_config

        from ..discovery.additive import normalized

        # Identity of this run's extraction settings, to recognise earlier results.
        reuse_identity = normalized(extraction_config(owner.service.cfg))
    worker_id = uuid.uuid4()
    heart = Heartbeats(worker_id, area_id, device, config.workers.lease_seconds)
    stopping = threading.Event()
    # First SIGINT/SIGTERM asks the pump to drain gracefully instead of killing it.
    previous_signals = {}
    for signum in (signal.SIGINT, signal.SIGTERM):
        previous_signals[signum] = signal.signal(signum, lambda *args: stopping.set())
    started = time.monotonic()
    control_conn = db.connect()
    heart.thread.start()

    def image_job(task):
        """Generator for one image. Each yield names the stage about to run.

        Returns True when the task was durably completed, False when it was
        failed, retried or rejected. The ``finally`` block always releases the
        source lock, forked pipeline, DB connection and heartbeat entry.
        """
        conn = child = source_lock = None
        acknowledged = False
        try:
            yield "download"
            conn = connections.acquire()
            error = None
            try:
                source = conn.execute(
                    "SELECT * FROM crawler.sources WHERE area_id=%s AND image_id=%s",
                    (area_id, task["payload"]["image_id"]),
                ).fetchone()
                source_lock = "mapillary-image:" + source["image_id"]
                if config.mapping.additive:
                    # The same immutable image ID can be present in several
                    # additive revisions; lock it BEFORE download/inference.
                    locked = conn.execute(TRY_SOURCE_LOCK, (source_lock,)).fetchone()["locked"]
                    if not locked:
                        source_lock = None
                        # Contended sources are explicitly retried, not inferred twice.
                        conn.execute(RETRY_LATER, (task["id"], task["lease_token"]))
                        acknowledged = True
                        return False
                    from ..discovery import additive

                    prior = additive.history(conn, [source["image_id"]]).get(source["image_id"])
                    state = additive.decision(prior, reuse_identity, config.processing)
                    if state != "new":
                        yield "persist"
                        with db.completion(conn, task):
                            db.finish(
                                conn,
                                task,
                                {
                                    "additive": state,
                                    "reused_from_task_id": prior["task_id"],
                                    "photo_id": prior["photo_id"],
                                },
                                state="done" if state == "previously-processed" else "rejected",
                            )
                        acknowledged = True
                        print(f"Additive {state}: task {task['id']} references {prior['task_id']}", flush=True)
                        return True
                else:
                    source_lock = None
                data, quality = download(task, source, config, clients)
                if task["id"] in heart.lost:
                    raise db.LeaseLost("Lease lost during download")
                if quality["accepted"]:
                    if not config.mapping.additive:
                        source_lock = hashlib.sha256(data).hexdigest()
                        locked = conn.execute(TRY_SOURCE_LOCK, (source_lock,)).fetchone()["locked"]
                        if not locked:
                            source_lock = None
                            conn.execute(RETRY_LATER, (task["id"], task["lease_token"]))
                            acknowledged = True
                            return False
                    child = owner.fork()
                    child.store.lookup = lambda digest, version: lookup(conn, digest, version)
                    child.native_cache_lookup = lambda image_id, digest, version: native_lookup(
                        conn, image_id, digest, version
                    )
                    # GPU/CPU stages happen inside these steps; see stages.pump.
                    result = yield from leased_steps(child.process_steps(data, source["image_id"]), task, heart)
            except Exception as exc:
                error = exc
            yield "persist"
            if error is not None:
                if not isinstance(error, db.LeaseLost):
                    logging.exception("Image task %s failed: %s", task["id"], type(error).__name__, exc_info=error)
                    db.fail(conn, task, f"{type(error).__name__}: {str(error)[:1000]}", config.workers.max_attempts)
                acknowledged = True
                if isinstance(error, torch.cuda.OutOfMemoryError):
                    # Shared models cannot be replaced while other images hold
                    # stage contexts. End this process; the queue/supervisor retries.
                    raise error
                return False
            if quality["accepted"]:
                persist_source = result.pop("source_bytes", data)
                resolution = result.pop("source_resolution", config.processing.resolution)
                if config.mapping.additive:
                    commit(conn, task, source, persist_source, quality, result, resolution, preserve_existing=True)
                else:
                    commit(conn, task, source, persist_source, quality, result, resolution)
            else:
                with db.completion(conn, task):
                    db.finish(conn, task, {"quality": quality}, state="rejected")
            acknowledged = True
            print(f"Committed task {task['id']} ({source['image_id']})", flush=True)
            return True
        finally:
            clean = False
            try:
                if conn is None and not acknowledged:
                    conn = connections.acquire()
                if conn is not None:
                    if not acknowledged:
                        db.fail(
                            conn,
                            task,
                            "Stage worker interrupted/failed; task released",
                            config.workers.max_attempts,
                            retry_after=0,
                        )
                    if source_lock is not None:
                        conn.execute("SELECT pg_advisory_unlock(hashtextextended(%s,42))", (source_lock,))
                clean = True
            finally:
                try:
                    if child is not None:
                        child.close()
                finally:
                    try:
                        if conn is not None:
                            # Never pool a session whose lock cleanup failed.
                            if not clean:
                                conn.close()
                            connections.release(conn)
                    finally:
                        heart.remove(task)

    # ---- lease: claim tasks in batches and hand them to the pump ----
    claimed = deque()  # leased, heartbeated, not yet started
    resolutions = [config.processing.resolution] + (["original"] if config.processing.high_resolution_crops else [])

    def next_job():
        """Pop the next leased task as a started generator, claiming a new batch if needed."""
        if not claimed:
            batch = config.workers.claim_batch
            if limit:
                batch = max(1, min(batch, limit))
            tasks = db.claim_many(
                control_conn,
                area_id,
                "process",
                worker_id,
                config.workers.lease_seconds,
                config.workers.max_attempts,
                region,
                limit=batch,
            )
            for task in tasks:
                heart.add(task)
            claimed.extend(tasks)
            if tasks:
                clients.prefetch([t["payload"]["image_id"] for t in tasks], resolutions)
        if not claimed:
            return None
        task = claimed.popleft()
        steps = image_job(task)
        next(steps)  # Enter its cleanup scope even if shutdown precedes dispatch.
        return steps

    def metrics(value):
        """Pump callback: publish throughput through the heartbeat thread."""
        value["images_per_second"] = value["completed"] / max(1.0, time.monotonic() - started)
        with heart.lock:
            heart.metrics.update(value)

    # ---- staged GPU pipeline ----
    try:
        # Model setup occurs once on the GPU owner thread. All per-image
        # contexts borrow these exact stages, never new GPU model replicas.
        with torch.inference_mode():
            owner.service._initialize_stages()
        from . import precision

        effective_precision = precision.apply(owner.service, config.workers.precision, device)
        with heart.lock:
            heart.metrics["precision"] = effective_precision
        adaptive = config.workers.adaptive
        controller = (
            Controller(
                adaptive,
                initial=config.workers.pipeline_capacity,
                maximum=config.workers.max_batch_claim,
                cpu_max=config.workers.cpu_workers,
                io_max=config.workers.download_threads,
                persist_max=config.workers.persistence_workers,
                health=clients.health,
            )
            if adaptive.enabled
            else None
        )
        result = pump(
            next_job,
            capacity=min(config.workers.pipeline_capacity, config.workers.max_batch_claim),
            cpu_threads=config.workers.cpu_workers,
            io_threads=config.workers.download_threads,
            idle_seconds=config.workers.idle_exit_seconds,
            stop=stopping,
            limit=limit,
            gpu_context=torch.inference_mode,
            metrics=metrics,
            controller=controller,
            persistence_threads=config.workers.persistence_workers,
        )
        print(f"Stage worker finished: {result}", flush=True)
        return result
    finally:
        while claimed:  # never started: hand back now instead of waiting for lease expiry
            task = claimed.popleft()
            try:
                db.release(control_conn, task)
            except Exception:
                logging.exception("Could not release unstarted task %s; its lease will expire", task["id"])
            heart.remove(task)
        heart.close()
        owner.close()
        clients.close()
        connections.close()
        control_conn.close()
        for signum, handler in previous_signals.items():
            signal.signal(signum, handler)
