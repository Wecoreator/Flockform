"""The ``flockform-crawl`` command line.

Subcommands follow the pipeline: ``init`` creates the schema, ``map`` discovers images and queues
them, ``worker``/``run`` lease queued tasks and process them on the GPU, ``status``/``serve``/
``monitor`` report progress and ``retry`` requeues dead tasks. Heavy imports (torch, models,
uvicorn) are deferred into the subcommand that needs them so ``--help`` and ``monitor`` stay fast.
"""

import argparse
import json
import os
import sys
import uuid
from contextlib import ExitStack
from pathlib import Path

from dotenv import load_dotenv

from . import db
from .config import Config, load


def area_id(value: str | None) -> str:
    """Resolve ``--area`` (an area ID or name) to an area ID.

    Without a value the database must hold exactly one named area; the newest revision of it is used.
    """
    with db.connect() as conn:
        if not value:
            rows = conn.execute(
                "SELECT DISTINCT ON(name) id,name FROM crawler.areas ORDER BY name,created_at DESC"
            ).fetchall()
            if len(rows) != 1:
                raise RuntimeError("Specify --area when the database contains zero or multiple named areas")
            return rows[0]["id"]
        row = conn.execute(
            "SELECT id FROM crawler.areas WHERE id=%s OR name=%s ORDER BY created_at DESC LIMIT 1", (value, value)
        ).fetchone()
    if not row:
        raise RuntimeError("Area not found; run mapping first")
    return row["id"]


def run_mapping(args: argparse.Namespace) -> None:
    """Run the ``map`` subcommand with a live progress display; Ctrl-C leaves resumable state."""
    from .discovery.mapping_console import MappingConsole

    with MappingConsole() as progress:
        try:
            _run_mapping(args, progress)
        except KeyboardInterrupt:
            progress.notify(
                "Interrupted. Committed progress is saved; resume using the area ID printed above. In-flight leases expire automatically."
            )
            raise SystemExit(130) from None


def _run_mapping(args: argparse.Namespace, progress) -> None:
    """Register (or resume) an area, work through its map tasks, then plan routes once all are done."""
    from .discovery.mapping import finalize, map_cell, register
    from .worker.runner import Heartbeats

    progress.notify("Loading area configuration and extraction pipeline")
    config = load(args.config) if args.config else None
    if config:
        aid = register(config, notify=progress.notify, refresh=getattr(args, "refresh", False))
    else:
        aid = area_id(args.area)
    print(json.dumps({"area_id": aid}), flush=True)
    with db.connect() as conn:
        progress.refresh(conn, aid)
        if config is None:
            config = Config.model_validate(
                conn.execute("SELECT config FROM crawler.areas WHERE id=%s", (aid,)).fetchone()["config"]
            )
        worker_id = uuid.uuid4()
        heart = Heartbeats(worker_id, aid, "mapping", config.workers.lease_seconds)
        heart.thread.start()
        batches = 0
        try:
            while not args.max_tasks or batches < args.max_tasks:
                task = db.claim(
                    conn, aid, "map", worker_id, config.workers.lease_seconds, config.workers.max_attempts, args.region
                )
                if not task:
                    break
                progress.notify(f"Mapping cell {task['ordinal'] + 1:,} | attempt {task['attempts']}")
                heart.add(task)
                try:
                    map_cell(conn, task, config, notify=progress.notify)
                except db.LeaseLost:
                    progress.notify("Lease lost; this worker's uncommitted results were discarded")
                except Exception as exc:
                    db.fail(conn, task, f"{type(exc).__name__}: {str(exc)[:1000]}", config.workers.max_attempts)
                    progress.notify(f"ERROR: {type(exc).__name__}: {str(exc)[:500]} | retry state saved to database")
                finally:
                    heart.remove(task)
                batches += 1
                progress.refresh(conn, aid)
            ready = finalize(conn, aid, config, notify=progress.notify)
            progress.refresh(conn, aid)
            progress.notify(
                "Mapping READY; route planning complete"
                if ready
                else "Mapping INCOMPLETE. Pending, delayed, leased or failed tasks remain; resume with --area " + aid
            )
        finally:
            heart.close()
    print(json.dumps({"area_id": aid, "mapping_ready": ready, "task_batches": batches}), flush=True)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="flockform-crawl", description="PostgreSQL-backed Mapillary to full Flockform ingestion"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init", help="Auto-create compatible schemas/PostGIS; uses DATABASE_ADMIN_URL if supplied")
    map_parser = commands.add_parser("map", help="Map area first, checkpointing every metadata page to PostgreSQL")
    source = map_parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config")
    source.add_argument("--area", help="Resume from the DB snapshot; no local config required")
    map_parser.add_argument(
        "--max-tasks",
        type=int,
        default=20,
        help="Mapping task/page batches; 0 explicitly processes all available tasks",
    )
    map_parser.add_argument("--region")
    map_parser.add_argument(
        "--refresh",
        action="store_true",
        help="Create a new additive discovery revision; keep all existing queues/results",
    )
    worker = commands.add_parser(
        "worker", help="One persistent full-ingestion worker; may run concurrently on multiple VMs"
    )
    worker.add_argument("--area")
    worker.add_argument("--region")
    worker.add_argument("--limit", type=int, default=0)
    worker.add_argument(
        "--device", choices=["cpu", "cuda", "auto"], help="Override the saved device policy for this worker only"
    )
    worker.add_argument(
        "--scheduling-profile", help="Use ONLY the workers section of this profile; keep saved selection/processing"
    )
    worker.add_argument(
        "--timings",
        action="store_true",
        help="Print bounded stage/SQL timing summaries; no extraction settings changed",
    )
    worker.add_argument(
        "--timings-every",
        type=int,
        default=100,
        help="Acknowledged tasks per timing summary (default: 100; requires --timings)",
    )
    worker.add_argument(
        "--optimize-io",
        action="store_true",
        help="Ordered persistence pipelines (rate reservations are already atomic by default)",
    )
    worker.add_argument(
        "--optimize-rate-limit",
        action="store_true",
        help="Single-statement rate reservations (already the default; kept for compatibility)",
    )
    worker.add_argument(
        "--pipeline-writes",
        action="store_true",
        help="Opt in only to ordered photo/mask write pipelines (for A/B testing)",
    )
    run = commands.add_parser("run", help="Run one worker per detected GPU (or one CPU worker) until the area is done")
    run.add_argument("--area")
    run.add_argument(
        "--device", choices=["cpu", "cuda", "auto"], help="Override the area's saved device policy for this run only"
    )
    status = commands.add_parser("status", help="Database-derived progress; no local logs needed")
    status.add_argument("--area")
    status.add_argument("--watch", action="store_true")
    status.add_argument("--json", action="store_true")
    serve = commands.add_parser("serve", help="Authenticated dashboard/API; requires MANAGEMENT_TOKEN")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8080)
    commands.add_parser(
        "monitor",
        add_help=False,
        help="Interactive read-only run monitor TUI (coverage, quality, workers); see flockform-crawl monitor --help",
    )
    retry = commands.add_parser("retry", help="Explicitly requeue dead tasks after correcting the cause")
    retry.add_argument("--area", required=True)
    regate = commands.add_parser(
        "regate",
        help="Replay the CLIP gate's hard negatives on stored crops; dry run unless --apply",
    )
    regate.add_argument("--apply", action="store_true", help="Mark matching tags as not graph-usable")
    regate.add_argument("--limit", type=int, default=0, help="Score at most this many tags (0 = all)")
    regate.add_argument("--device", default="auto", help="Torch device for CLIP (auto, cpu, cuda:0, ...)")
    regate.add_argument("--out", help="Write the full report (every rejected tag) to this JSON file")
    return parser


def _run_worker(args: argparse.Namespace) -> None:
    """Run one ingestion worker, optionally wrapped in the opt-in I/O optimisations and timing instrumentation."""
    import logging

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(
        f"Starting worker | device: {args.device or 'saved area policy'} | photo limit: {args.limit or 'all remaining'} | loading full ingestion models on demand",
        flush=True,
    )
    from .worker.runner import run

    options = {}
    if args.scheduling_profile:
        options["scheduling_profile"] = args.scheduling_profile
    aid = area_id(args.area)
    with ExitStack() as stack:
        if args.optimize_io or args.optimize_rate_limit or args.pipeline_writes:
            from .worker.io_optimizations import enabled as optimize_io

            stack.enter_context(
                optimize_io(
                    rate_limit=args.optimize_io or args.optimize_rate_limit,
                    pipeline_writes=args.optimize_io or args.pipeline_writes,
                )
            )
        # Install timing wrappers last so function totals include pipeline flushes.
        if args.timings:
            from .worker.timings import enabled

            stack.enter_context(enabled(args.timings_every))
        run(aid, region=args.region, limit=args.limit, device_override=args.device, **options)


def main() -> None:
    """Entry point of ``flockform-crawl``."""
    load_dotenv(Path.cwd() / ".env", override=False)
    if sys.argv[1:2] == ["monitor"]:
        # Read-only TUI: skip schema initialization (which may need admin credentials).
        from .monitoring.monitor import main as monitor_main

        raise SystemExit(monitor_main(sys.argv[2:]))
    parser = _build_parser()
    args = parser.parse_args()
    if getattr(args, "max_tasks", 0) < 0 or getattr(args, "limit", 0) < 0:
        parser.error("Limits must be nonnegative")
    if getattr(args, "refresh", False) and not args.config:
        parser.error("--refresh requires --config; resume interrupted mapping with --area instead")
    if getattr(args, "timings_every", 100) < 1:
        parser.error("--timings-every must be positive")
    if args.command == "init":
        db.initialize()
        print("PostgreSQL/PostGIS and Flockform/crawler schemas ready")
        return
    if args.command == "map":
        from rich.console import Console

        console = Console()
        console.print("Starting mapping: connecting to PostgreSQL and checking/initializing tables...", markup=False)
        with console.status("PostgreSQL setup (verified TLS, schema and permissions)..."):
            db.initialize()
        console.print("PostgreSQL ready.", markup=False)
    else:
        db.initialize()  # Idempotent fast check; first startup bootstraps with admin URL.
    if args.command == "map":
        run_mapping(args)
    elif args.command == "worker":
        _run_worker(args)
    elif args.command == "run":
        from .worker.supervisor import run_supervisor

        run_supervisor(area_id(args.area), device_override=args.device)
    elif args.command == "status":
        from .monitoring.progress import display, snapshot

        aid = area_id(args.area) if args.area else None
        if args.json:
            print(json.dumps(snapshot(aid), default=str, indent=2))
        else:
            display(aid, args.watch)
    elif args.command == "serve":
        if not os.getenv("MANAGEMENT_TOKEN"):
            parser.error("MANAGEMENT_TOKEN is required; never expose the database/dashboard without authentication")
        import uvicorn

        uvicorn.run("flockform.crawler.monitoring.api:public", host=args.host, port=args.port)
    elif args.command == "retry":
        with db.connect() as conn:
            result = conn.execute(
                "UPDATE crawler.tasks SET status='retry',attempts=0,available_at=now(),error=NULL WHERE area_id=%s AND status='dead'",
                (area_id(args.area),),
            )
            print(f"Requeued {result.rowcount} tasks")
    elif args.command == "regate":
        from .regate import run as regate

        report = regate(apply=args.apply, limit=args.limit or None, device=args.device, out=args.out)
        summary = {k: v for k, v in report.items() if k != "rejections"}
        print(json.dumps(summary, indent=2))
        if not args.apply:
            print("Dry run: nothing changed. Re-run with --apply to mark these tags unusable.")


if __name__ == "__main__":
    main()
