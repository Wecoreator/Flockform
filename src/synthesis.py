"""CPU-only synthesis of existing extractions; never loads ingestion models."""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path

from .config import PipelineConfig
from .tag_metrics import representative_color

logger = logging.getLogger(__name__)


@dataclass
class SynthesisService:
    cfg: PipelineConfig
    run_root: Path
    store: object = None

    @classmethod
    def from_environment(cls, cfg: PipelineConfig, run_root: Path) -> SynthesisService:
        dsn = os.environ.get("DATABASE_URL")
        if not dsn:
            raise ValueError("Synthesis requires DATABASE_URL and finished masks in PostgreSQL")
        from .database import ExtractionStore
        return cls(cfg, run_root, ExtractionStore(dsn))

    def _require_store(self):
        if self.store is None:
            raise ValueError("Synthesis requires DATABASE_URL and finished masks in PostgreSQL")
        return self.store

    def _render(self, graphs, weights, sources, *, color=None) -> dict:
        from .average_tag_weighted_graph import synthesize_weighted_graph
        cfg = self.cfg.average_tag_weighted_graph
        kwargs = {"color_rgb": color} if color is not None else {}
        report = synthesize_weighted_graph(
            graphs, weights, self.run_root / cfg.out_dir_name, sources=sources,
            seam_gap_px=cfg.seam_gap_px,
            min_detached_length_px=cfg.min_detached_length_px,
            max_components=cfg.max_components,
            detached_clearance_px=cfg.detached_clearance_px,
            debug=self.cfg.debug, **kwargs,
        )
        logger.info("Weighted graph synthesis complete: %s",
                    report["outputs"]["final_rendered_average_tag"])
        return report

    def _render_batch(self, graphs, sources) -> dict | None:
        from .weighted_graph_inputs import default_graph_weights
        cfg = self.cfg.average_tag_weighted_graph
        if len(graphs) < 3:
            logger.warning("Weighted graph synthesis needs three images, found %d", len(graphs))
            return None
        if len(graphs) < cfg.sample_count:
            logger.warning("Weighted graph synthesis uses %d of requested %d images", len(graphs), cfg.sample_count)
        return self._render(graphs, default_graph_weights(graphs), sources)

    def run_for_photos(self, photo_ids: list[int]) -> dict | None:
        """Synthesize a specific ingestion batch using its stable photo IDs."""
        from .weighted_graph_inputs import nearby_graph_inputs
        cfg = self.cfg.average_tag_weighted_graph
        rows = self._require_store().masks_for_photos(photo_ids, cfg.sample_count, cfg.selection_seed)
        graphs, sources = nearby_graph_inputs(rows, limit=cfg.sample_count)
        return self._render_batch(graphs, sources)

    def run_from_local_masks(self, source_root: Path) -> dict | None:
        """Retain local debug synthesis without sharing ingestion state."""
        from .weighted_graph_inputs import local_graph_inputs
        cfg = self.cfg.average_tag_weighted_graph
        graphs, sources = local_graph_inputs(source_root, cfg.pattern, cfg.sample_count, cfg.selection_seed)
        return self._render_batch(graphs, sources)

    def run_at_location(self, latitude: float, longitude: float) -> dict:
        from .database import location_weights
        from .weighted_graph_inputs import nearby_graph_inputs
        cfg = self.cfg.average_tag_weighted_graph
        rows = self._require_store().nearest_masks(latitude, longitude, cfg.sample_count,
                                                   selection_seed=cfg.selection_seed)
        if len(rows) < cfg.sample_count:
            raise ValueError(f"Only {len(rows)} usable geotagged database tags are available; "
                             f"requested {cfg.sample_count}")
        graphs, sources = nearby_graph_inputs(rows, limit=cfg.sample_count)
        if len(graphs) < cfg.sample_count:
            raise ValueError(f"Only {len(graphs)} of {cfg.sample_count} nearby masks produced graphs")
        weights = location_weights([s["distance_km"] for s in sources],
                                   cfg.distance_scale_km, cfg.distance_weight_floor)
        colors = [(s["color_rgb"], weights[i]) for i, s in enumerate(sources)
                  if isinstance(s["color_rgb"], list) and len(s["color_rgb"]) == 3]
        color = tuple(representative_color([c for c, _ in colors], [w for _, w in colors])) if colors else (123, 108, 113)
        report = self._render(graphs, weights, sources, color=color)
        report["query"] = {"latitude": latitude, "longitude": longitude,
                           "nearest_count": cfg.sample_count,
                           "distance_scale_km": cfg.distance_scale_km,
                           "distance_weight_floor": cfg.distance_weight_floor}
        if self.cfg.debug:
            report_path = self.run_root / cfg.out_dir_name / "report.json"
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
