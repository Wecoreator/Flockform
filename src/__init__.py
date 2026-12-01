"""Refactored v2 graffiti pipeline package."""

from .config import PipelineConfig, load_pipeline_config

__all__ = ["GraffitiPipelineV2", "IngestionService", "SynthesisService", "PipelineConfig", "load_pipeline_config"]


def __getattr__(name):
    # Importing synthesis/configuration must not pull in GPU model dependencies.
    if name == "GraffitiPipelineV2":
        from .pipeline import GraffitiPipelineV2
        return GraffitiPipelineV2
    if name == "IngestionService":
        from .ingestion import IngestionService
        return IngestionService
    if name == "SynthesisService":
        from .synthesis import SynthesisService
        return SynthesisService
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
