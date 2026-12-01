from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Optional
from uuid import uuid4

from flockform.artifacts import RunArtifactWriter
from flockform.config import load_pipeline_config
from flockform.environment import load_project_environment
from flockform.power import prevent_system_sleep
from flockform.progress import timed_action

logger = logging.getLogger(__name__)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Flockform graffiti pipeline.")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to the pipeline config.")
    parser.add_argument("--stdin-images", action="store_true",
                        help="Keep models loaded; read one image path per line from stdin and extract each upload.")
    parser.add_argument("--latitude", type=float, help="Generate from nearest geotagged database images.")
    parser.add_argument("--longitude", type=float, help="Generate from nearest geotagged database images.")
    args = parser.parse_args(argv)
    if (args.latitude is None) != (args.longitude is None):
        parser.error("--latitude and --longitude must be given together")
    if args.stdin_images and args.latitude is not None:
        parser.error("--stdin-images cannot be combined with a location query")
    return args


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    logger.info("Starting graffiti pipeline: config=%s mode=%s", args.config,
                "location query" if args.latitude is not None else
                "persistent upload worker" if args.stdin_images else "batch")
    with prevent_system_sleep():
        with timed_action(logger, "load configuration"):
            load_project_environment()
            config_path = Path(args.config).resolve()
            if not config_path.exists():
                raise FileNotFoundError(f"Config file not found: {config_path}")
            cfg, raw_yaml = load_pipeline_config(config_path)
        run_root = cfg.runs_root / cfg.resolved_run_name()
        logger.info("Input=%s output=%s weighted-graph=%s", cfg.in_dir, run_root,
                    cfg.average_tag_weighted_graph.enabled)

        with timed_action(logger, "initialize run artifacts"):
            artifact_writer = RunArtifactWriter(cfg=cfg, run_root=run_root)
            artifact_writer.write_run_metadata(config_path, raw_yaml)

        if args.latitude is not None:
            from flockform.synthesis import SynthesisService
            service = SynthesisService.from_environment(cfg, run_root)
            try:
                report = service.run_at_location(args.latitude, args.longitude)
            finally:
                service.store.conn.close()
            print(json.dumps({"output_dir": str(run_root), "final_render":
                               report["outputs"]["final_rendered_average_tag"],
                                "journey": report["outputs"].get("journey")}), flush=True)
            return
        from flockform.pipeline import GraffitiPipeline
        with timed_action(logger, "initialize pipeline"):
            pipeline = GraffitiPipeline(cfg=cfg, run_root=run_root, artifacts=artifact_writer)
        if args.stdin_images:
            logger.info("Upload worker ready; waiting for image paths on stdin")
            for line in sys.stdin:
                name = line.strip()
                if not name:
                    continue
                try:
                    image_path = Path(name).expanduser().resolve()
                    image_id = f"{image_path.stem}_{uuid4().hex[:12]}"
                    image_root = pipeline.process_image(image_path, image_id=image_id)
                    result = {"image": name, "status": "ok", "output_dir": str(image_root) if image_root else None}
                except Exception as exc:
                    logging.exception("Upload extraction failed: %s", name)
                    result = {"image": name, "status": "error", "error": f"{type(exc).__name__}: {exc}"}
                print(json.dumps(result), flush=True)
        else:
            pipeline.run()
            logger.info("Pipeline finished: output=%s", run_root)


if __name__ == "__main__":
    main()
