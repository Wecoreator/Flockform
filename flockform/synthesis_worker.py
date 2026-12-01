"""Generate graffiti from stored extractions without GPU dependencies."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
from uuid import uuid4

from .environment import load_project_environment

from .config import load_pipeline_config
from .synthesis import SynthesisService

logger = logging.getLogger(__name__)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Synthesize graffiti from completed extractions.")
    parser.add_argument("--config", default="flockform/config.yaml")
    parser.add_argument("--latitude", type=float)
    parser.add_argument("--longitude", type=float)
    parser.add_argument("--photo-ids", nargs="+", type=int, help="Photo IDs returned by ingestion.")
    parser.add_argument("--stdin-jobs", action="store_true", help="Read one JSON request per line.")
    args = parser.parse_args(argv)
    if (args.latitude is None) != (args.longitude is None):
        parser.error("--latitude and --longitude must be given together")
    if sum((args.latitude is not None, args.photo_ids is not None, args.stdin_jobs)) != 1:
        parser.error("Choose a location query, --photo-ids, or --stdin-jobs")
    return args


def run_request(service: SynthesisService, request: dict) -> dict:
    if not isinstance(request, dict):
        raise ValueError("Synthesis request must be a JSON object")
    location = "latitude" in request or "longitude" in request
    if location == ("photo_ids" in request):
        raise ValueError("Provide either latitude/longitude or photo_ids")
    if location:
        if "latitude" not in request or "longitude" not in request:
            raise ValueError("latitude and longitude must be given together")
        report = service.run_at_location(float(request["latitude"]), float(request["longitude"]))
    else:
        ids = request["photo_ids"]
        if not isinstance(ids, list) or not ids or any(type(i) is not int or i <= 0 for i in ids):
            raise ValueError("photo_ids must be a non-empty list of positive integers")
        report = service.run_for_photos(ids)
    if report is None:
        raise ValueError("Not enough usable tags to synthesize; at least three graphs are required")
    return {"status": "ok", "output_dir": str(service.run_root),
            "final_render": report["outputs"]["final_rendered_average_tag"],
            "journey": report["outputs"].get("journey")}


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    load_project_environment()
    cfg, _ = load_pipeline_config(Path(args.config).resolve())
    run_root = cfg.runs_root / cfg.resolved_run_name()
    service = SynthesisService.from_environment(cfg, run_root)
    try:
        if not args.stdin_jobs:
            request = ({"photo_ids": args.photo_ids} if args.photo_ids is not None else
                       {"latitude": args.latitude, "longitude": args.longitude})
            print(json.dumps(run_request(service, request)), flush=True)
            return
        logger.info("CLI synthesis idle: waiting for JSON on stdin. This does not consume website jobs; "
                    "the website builds marks in the visitor's browser.")
        for line in sys.stdin:
            if not line.strip():
                continue
            # Always isolate each request's outputs, including retries of client IDs.
            job_id = uuid4().hex
            service.run_root = run_root / job_id
            try:
                result = run_request(service, json.loads(line))
            except Exception as exc:
                logger.exception("Synthesis job failed: %s", job_id)
                result = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
            result["job_id"] = job_id
            print(json.dumps(result), flush=True)
    finally:
        service.store.conn.close()


if __name__ == "__main__":
    main()
