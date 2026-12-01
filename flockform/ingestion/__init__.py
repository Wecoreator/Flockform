"""GPU ingestion worker library (GroundingDINO + CLIP + BiRefNet), driven by a host application.

Public API
    ReferencePipeline   one-image-at-a-time pipeline with a deferred store and durable crops;
                        the entry point a deployment drives (``process_steps`` generators,
                        ``fork`` for per-image contexts, ``close``).
    IngestionService    the staged per-image extraction ReferencePipeline wraps.
    DeferredStore       the store a ReferencePipeline hands to its IngestionService.
    resolve_device      "auto" / "cpu" / "cuda[:N]" resolution used by every model stage.
    config_path, load_pipeline_config, PipelineConfig
                        the packaged default configuration and its loader.

Heavy dependencies (torch, transformers) are imported only when a model stage is constructed, so
importing this package is cheap; exports are resolved lazily for the same reason.
"""
from importlib import import_module

from .. import config_path
from ..config import PipelineConfig, load_pipeline_config

_LAZY = {
    "ReferencePipeline": "reference",
    "DeferredStore": "reference",
    "IngestionService": "service",
    "resolve_device": "stages.device",
}

__all__ = ["ReferencePipeline", "IngestionService", "DeferredStore", "resolve_device",
           "config_path", "load_pipeline_config", "PipelineConfig"]


def __getattr__(name):
    if name in _LAZY:
        return getattr(import_module(f".{_LAZY[name]}", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
