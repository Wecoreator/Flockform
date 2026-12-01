"""Flockform: GPU ingestion library, location-weighted synthesis, static export and website bundle.

    flockform.ingestion   GPU worker library driven by a deployment (ReferencePipeline)
    flockform.storage     PostgreSQL extraction store, schema, original-asset backends
    flockform.synthesis   CPU synthesis service/CLI, graph modules, browser recipe
    flockform.masks       pure mask helpers shared by ingestion and synthesis
    flockform.web         static export, demo data and the Pyodide code bundle
    flockform.config      shared configuration (config.yaml)
"""

from .config import PipelineConfig, load_pipeline_config

__all__ = ["config_path", "IngestionService", "ReferencePipeline", "SynthesisService",
           "PipelineConfig", "load_pipeline_config"]


def config_path():
    """Path of the packaged default pipeline configuration."""
    from importlib.resources import files
    return files("flockform").joinpath("config.yaml")


def __getattr__(name):
    # Importing synthesis/configuration must not pull in the ingestion library.
    if name in ("IngestionService", "ReferencePipeline"):
        from . import ingestion
        return getattr(ingestion, name)
    if name == "SynthesisService":
        from .synthesis.service import SynthesisService
        return SynthesisService
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
