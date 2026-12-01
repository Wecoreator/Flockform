"""Public HTTP API. Only generated PNGs and aggregated counts are publishable.

Synthesis runs in the visitor's browser (Pyodide). The server selects sources, hands a
snapshot to capable browsers on a cache miss, and stores the PNG they send back.
"""
import asyncio
from collections import OrderedDict
from contextlib import asynccontextmanager, suppress
from dataclasses import replace
from hashlib import sha256
import hmac
import logging
import mimetypes
import re
from threading import Lock
import time
from uuid import UUID

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
import psycopg
from psycopg_pool import ConnectionPool, PoolTimeout

from flockform.config import load_pipeline_config
from . import tokens
from .bundle import build_code_bundle
from .cache import recipe_key, recipe_snapshot, recipe_summary
from .repository import GenerationRepository
from .result_png import InvalidResult, expectation_from_snapshot, normalize_result_png
from .settings import WebSettings
from .sources import WebSources, snap_selection_point

logger = logging.getLogger(__name__)
mimetypes.add_type("application/wasm", ".wasm")
CACHE_KEY = re.compile(r"^[a-f0-9]{64}$")


class ImmutableStaticFiles(StaticFiles):
    """Versioned vendor files (the Pyodide runtime) never change under the same URL."""
    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        if response.status_code == 200:
            response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return response


class LocationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    latitude: float = Field(ge=-90, le=90, strict=True)
    longitude: float = Field(ge=-180, le=180, strict=True)
    sample_count: int | None = Field(default=None, ge=3, le=100, strict=True)
    # Only capable browsers ask for the source masks needed to synthesize locally.
    include_snapshot: bool = Field(default=False, strict=True)


class BodyLimit:
    """Bound actual bytes, not just the untrusted Content-Length header."""
    def __init__(self, app, result_limit: int = 262144):
        self.app, self.result_limit = app, result_limit

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        body = bytearray()
        limit = self.result_limit if scope["method"] == "PUT" and scope["path"].startswith("/api/results/") else 8192
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            body.extend(message.get("body", b""))
            if len(body) > limit:
                return await JSONResponse({"detail": "Request too large"}, status_code=413)(scope, receive, send)
            if not message.get("more_body", False):
                break
        delivered = False

        async def replay():
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return await receive()

        await self.app(scope, replay, send)


def create_app(settings: WebSettings | None = None, *, pool=None) -> FastAPI:
    settings = settings or WebSettings.from_environment()
    cfg, _ = load_pipeline_config(settings.config_path)
    if not 3 <= cfg.average_tag_weighted_graph.sample_count <= 100:
        raise ValueError("Web default sample count must be between 3 and 100")
    if cfg.average_tag_weighted_graph.canvas_size != 512:
        raise ValueError("The current synthesis algorithm requires a 512px canvas")
    owned_pool = pool is None
    pool = pool or ConnectionPool(settings.database_url, min_size=1, max_size=8, open=False,
                                  timeout=5, kwargs={"autocommit": True, "connect_timeout": 5,
                                                     "options": "-c statement_timeout=15000 -c lock_timeout=5000"})
    jobs = GenerationRepository(pool, settings)
    code_bundle, code_digest = build_code_bundle()

    async def prune_loop():
        while True:
            await asyncio.sleep(60)
            try:
                await run_in_threadpool(jobs.prune)
            except Exception:
                logger.exception("Pruning expired results failed")

    @asynccontextmanager
    async def lifespan(app):
        pruner = None
        try:
            if owned_pool:
                # Surface the original TLS/authentication error instead of
                # burying it under repeated pool retries and a generic timeout.
                logger.info("Checking PostgreSQL connection before opening the web pool")
                try:
                    with psycopg.connect(settings.database_url, connect_timeout=5) as conn:
                        from .schema import ensure_web_schema
                        ensure_web_schema(conn)
                except psycopg.OperationalError:
                    logger.error(
                        "PostgreSQL startup connection failed. Check DATABASE_URL and TLS settings. "
                        "For certificate verification, configure sslrootcert=system or a trusted CA file "
                        "and use the database certificate's hostname. TLS verification was not disabled."
                    )
                    raise
                pool.open(wait=True, timeout=5)
                logger.info("Web PostgreSQL pool ready")
                pruner = asyncio.create_task(prune_loop())
            yield
        finally:
            if pruner:
                pruner.cancel()
                with suppress(asyncio.CancelledError):
                    await pruner
            if owned_pool:
                pool.close()

    app = FastAPI(title="Average Graffiti", lifespan=lifespan, docs_url=None, redoc_url=None,
                  openapi_url=None)
    app.add_middleware(BodyLimit, result_limit=settings.max_result_bytes)
    app.state.jobs = jobs
    coverage_cache = OrderedDict()
    coverage_lock = Lock()

    @app.middleware("http")
    async def security_headers(request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = "geolocation=(), camera=(), microphone=()"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data: blob: https:; connect-src 'self' https:; "
            "worker-src 'self' blob:; font-src 'self'; object-src 'none'; "
            "base-uri 'self'; frame-ancestors 'none'"
        )
        if (request.url.path.startswith("/api/") or request.url.path == "/health") and "cache-control" not in response.headers:
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(psycopg.Error)
    @app.exception_handler(PoolTimeout)
    async def database_error(request, exc):
        logger.exception("Web database operation failed")
        return JSONResponse({"detail": "Service temporarily unavailable"}, status_code=503)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        return JSONResponse({"detail": "Invalid coordinates, bounds, or sample count"}, status_code=422)

    def limit(request: Request, *, submission=False):
        # Only trust proxy headers when uvicorn is configured with trusted proxy IPs.
        client = request.client.host if request.client else "unknown"
        digest = hmac.new(settings.rate_limit_secret.encode(), client.encode(), "sha256").hexdigest()
        if not jobs.admit(digest, "submission" if submission else "read", 10 if submission else 180):
            raise HTTPException(429, "Too many requests. Try again shortly.", headers={"Retry-After": "60"})

    def select(body):
        selected_cfg = replace(cfg.average_tag_weighted_graph,
                               sample_count=body.sample_count or cfg.average_tag_weighted_graph.sample_count)
        latitude, longitude = snap_selection_point(body.latitude, body.longitude)
        with pool.connection() as conn:
            rows = WebSources(conn).nearby(latitude, longitude, selected_cfg.sample_count,
                                          selected_cfg.selection_seed, settings.max_radius_km)
        if len(rows) < selected_cfg.sample_count:
            raise HTTPException(409, {"message": "Not enough local data for this selection",
                                      "available_count": len(rows), "required_count": selected_cfg.sample_count,
                                      "max_radius_km": settings.max_radius_km})
        return rows, selected_cfg, (latitude, longitude)

    @app.get("/api/config")
    def configuration():
        return {"sample_count": cfg.average_tag_weighted_graph.sample_count,
                "max_radius_km": settings.max_radius_km, "map_style_url": settings.map_style_url,
                "cache_days": settings.cache_days,
                "synthesis_code_url": f"/api/synthesis/code-{code_digest}.zip"}

    @app.get("/api/synthesis/code-{digest}.zip")
    def synthesis_code(digest: str):
        if digest != code_digest:
            raise HTTPException(404, "Synthesis code version not found")
        return Response(code_bundle, media_type="application/zip",
                        headers={"Cache-Control": "public, max-age=31536000, immutable"})

    @app.get("/health", include_in_schema=False)
    @app.get("/api/health")
    def health():
        with pool.connection() as conn:
            conn.execute("SELECT 1 FROM web_generations LIMIT 1")
            conn.execute("SELECT 1 FROM graffiti_tags LIMIT 1")
        return {"status": "ok"}

    @app.get("/api/coverage")
    def coverage(request: Request, west: float = Query(ge=-180, le=180),
                 south: float = Query(ge=-90, le=90), east: float = Query(ge=-180, le=180),
                 north: float = Query(ge=-90, le=90), zoom: int = Query(default=10, ge=0, le=22)):
        limit(request)
        if south >= north:
            raise HTTPException(422, "South must be below north")
        key = (west, south, east, north, zoom)
        with coverage_lock:
            cached = coverage_cache.get(key)
            if cached and cached[0] > time.monotonic():
                return JSONResponse(cached[1], headers={"Cache-Control": "public, max-age=60"})
        with pool.connection() as conn:
            result = WebSources(conn).coverage(*key)
        with coverage_lock:
            coverage_cache[key] = (time.monotonic() + 60, result)
            coverage_cache.move_to_end(key)
            while len(coverage_cache) > 128:
                coverage_cache.popitem(last=False)
        return JSONResponse(result, headers={"Cache-Control": "public, max-age=60"})

    @app.post("/api/locations/assess")
    def assess(body: LocationRequest, request: Request):
        limit(request, submission=True)
        rows, _, _ = select(body)
        return {"available": True, "summary": recipe_summary(rows), "max_radius_km": settings.max_radius_km}

    @app.post("/api/generations")
    def generate(body: LocationRequest, request: Request):
        limit(request, submission=True)
        rows, selected_cfg, point = select(body)
        key = recipe_key(rows, selected_cfg)
        cached = jobs.find(key)
        if cached:
            # Reused results retain the original generation's summary and weights.
            # The current pin may differ while the ordered source selection is identical.
            return {**cached, "cache_hit": True}
        summary = recipe_summary(rows)
        result = {"status": "needs_compute", "summary": summary, "cache_hit": False}
        if body.include_snapshot:
            # The token binds the upload to this recipe: what a genuine result looks like, and the pin
            # (rounded to ~100 m) so weak devices can later be pointed at the nearest cached result.
            snapshot = recipe_snapshot(rows, selected_cfg)
            extra = {"expect": expectation_from_snapshot(snapshot), "center": [round(point[0], 3), round(point[1], 3)]}
            result.update(key=key, snapshot=snapshot, result_token=tokens.issue(
                settings.rate_limit_secret, key, summary, settings.result_token_seconds, extra=extra))
        return result

    @app.get("/api/cached/nearest")
    def nearest_cached(request: Request, latitude: float = Query(ge=-90, le=90), longitude: float = Query(ge=-180, le=180)):
        """For devices that cannot build new marks: the finished result closest to the pin."""
        limit(request)
        found = jobs.nearest(latitude, longitude)
        if found is None:
            raise HTTPException(404, "Nothing has been generated yet")
        return found

    @app.put("/api/results/{key}")
    async def publish_result(key: str, request: Request):
        if not CACHE_KEY.match(key):
            raise HTTPException(422, "Invalid result key")
        await run_in_threadpool(limit, request, submission=True)
        claims = tokens.verify_claims(settings.rate_limit_secret, request.headers.get("x-result-token", ""), key)
        if claims is None:
            raise HTTPException(403, "Upload token is invalid or expired. Generate again.")
        extra = claims.get("x") or {}
        try:
            png = normalize_result_png(await request.body(), settings.max_result_bytes, extra.get("expect"))
        except InvalidResult as exc:
            raise HTTPException(422, str(exc))
        job, created = await run_in_threadpool(jobs.store, key, png, claims["s"], extra.get("center"))
        return JSONResponse({**job, "cache_hit": not created}, status_code=201 if created else 200)

    @app.get("/api/generations/{job_id}")
    def status(job_id: UUID, request: Request):
        limit(request)
        result = jobs.get(job_id)
        if result is None:
            raise HTTPException(404, "Generation not found or expired")
        return result

    @app.get("/api/generations/{job_id}/image")
    def image(job_id: UUID, request: Request):
        limit(request)
        png = jobs.image(job_id)
        if png is None:
            raise HTTPException(404, "Generated image not found")
        etag = '"' + sha256(png).hexdigest() + '"'
        headers = {"Cache-Control": "public, max-age=3600", "ETag": etag,
                   "Content-Disposition": 'inline; filename="average-graffiti.png"'}
        if request.headers.get("if-none-match") == etag:
            return Response(status_code=304, headers=headers)
        return Response(png, media_type="image/png", headers=headers)

    # Never mount repository root, runs/, data/, or private job storage.
    assets = settings.frontend_dir / "assets"
    if assets.is_dir():
        app.mount("/assets", StaticFiles(directory=assets, follow_symlink=False), name="frontend-assets")

    pyodide = settings.frontend_dir / "pyodide"
    if pyodide.is_dir():
        app.mount("/pyodide", ImmutableStaticFiles(directory=pyodide, follow_symlink=False), name="pyodide")

    @app.get("/")
    def index():
        path = settings.frontend_dir / "index.html"
        if not path.is_file():
            raise HTTPException(503, "Frontend has not been built")
        return FileResponse(path, headers={"Cache-Control": "no-cache"})

    return app
