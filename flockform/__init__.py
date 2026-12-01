"""Flockform: location-weighted average graffiti tags."""

from .config import PipelineConfig, load_pipeline_config

__all__ = ["config_path", "GraffitiPipeline", "IngestionService", "SynthesisService", "PipelineConfig", "load_pipeline_config"]


def config_path():
    """Path of the packaged default pipeline configuration."""
    from importlib.resources import files
    return files("flockform").joinpath("config.yaml")


def __getattr__(name):
    # Importing synthesis/configuration must not pull in GPU model dependencies.
    if name == "GraffitiPipeline":
        from .pipeline import GraffitiPipeline
        return GraffitiPipeline
    if name == "IngestionService":
        from .ingestion import IngestionService
        return IngestionService
    if name == "SynthesisService":
        from .synthesis import SynthesisService
        return SynthesisService
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
