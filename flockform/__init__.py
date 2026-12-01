"""Flockform: location-weighted average graffiti tags."""

from .config import PipelineConfig, load_pipeline_config

__all__ = ["config_path", "GraffitiPipelineV2", "IngestionService", "SynthesisService", "PipelineConfig", "load_pipeline_config"]


def config_path():
    """Path of the packaged default pipeline configuration."""
    from importlib.resources import files
    return files("flockform").joinpath("config.yaml")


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
