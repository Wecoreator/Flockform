"""Compatibility facade for the former combined pipeline.

New callers should use IngestionService or SynthesisService directly.
"""

from .ingestion import IngestionService
from .synthesis import SynthesisService


class GraffitiPipelineV2(IngestionService):
    def _synthesis(self) -> SynthesisService:
        return SynthesisService(self.cfg, self.run_root, store=self.store)

    def run(self) -> None:
        super().run()
        if self.cfg.average_tag_weighted_graph.enabled:
            self._run_average_tag_weighted_graph()

    def _run_average_tag_weighted_graph(self) -> dict | None:
        service = self._synthesis()
        if self.store is None:
            return service.run_from_local_masks(self.run_root)
        return service.run_for_photos(self.photo_ids)

    def run_at_location(self, latitude: float, longitude: float) -> dict:
        return self._synthesis().run_at_location(latitude, longitude)
