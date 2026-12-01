"""Image ingestion entry point, independent of synthesis."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
from uuid import uuid4

from .environment import load_project_environment

from .artifacts import RunArtifactWriter
from .config import load_pipeline_config
from .ingestion import IngestionService
from .power import prevent_system_sleep

logger = logging.getLogger(__name__)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Ingest images without running synthesis.")
    parser.add_argument("--config", default="flockform/config.yaml")
    parser.add_argument("--stdin-images", action="store_true", help="Read one image path per line; reuse loaded models.")
    parser.add_argument("--no-progress", action="store_true", help="Disable console progress bars.")
    parser.add_argument("--verbose", action="store_true", help="Show detailed per-stage timing and HTTP logs.")
    parser.add_argument("images", nargs="*", help="Image paths; otherwise scan configured in_dir.")
    args = parser.parse_args(argv)
    if args.stdin_images and args.images:
        parser.error("--stdin-images cannot be combined with image arguments")
    return args


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    logging.getLogger("flockform.ingestion").setLevel(logging.INFO if args.verbose or args.no_progress else logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.INFO if args.verbose else logging.WARNING)
    load_project_environment()
    config_path = Path(args.config).resolve()
    cfg, raw_yaml = load_pipeline_config(config_path)
    run_root = cfg.runs_root / cfg.resolved_run_name()
    writer = RunArtifactWriter(cfg, run_root)
    writer.write_run_metadata(config_path, raw_yaml)
    with prevent_system_sleep():
        service = IngestionService(cfg, run_root, writer)
        service.show_progress = not args.no_progress
        try:
            if args.stdin_images:
                logger.info("Ingestion idle: waiting for one local image path per stdin line; no folder scan will run")
            if not args.stdin_images and not args.images:
                logger.info("Batch ingestion: %s; progress bars %s", cfg.in_dir, "disabled" if args.no_progress else "enabled")
                ids = service.run()
                print(json.dumps({"status": "ok", "photo_ids": ids,
                                  "output_dir": str(run_root) if cfg.debug else None}), flush=True)
                return
            names = sys.stdin if args.stdin_images else args.images
            failed = False
            for line in names:
                name = line.strip()
                if not name:
                    continue
                try:
                    image_path = Path(name).expanduser().resolve()
                    result = service.ingest_image(image_path, image_id=f"{image_path.stem}_{uuid4().hex[:12]}")
                    result.update(image=name, status="ok")
                except Exception as exc:
                    failed = True
                    logger.exception("Upload extraction failed: %s", name)
                    result = {"image": name, "status": "error", "error": f"{type(exc).__name__}: {exc}"}
                print(json.dumps(result), flush=True)
            if failed and not args.stdin_images:
                raise SystemExit(1)
        finally:
            if service.store is not None:
                service.store.conn.close()


if __name__ == "__main__":
    main()
