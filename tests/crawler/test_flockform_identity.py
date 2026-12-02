"""Extraction identity must stay stable for existing databases.

The constants below were computed with the previous shared library (ReferencePipeline(...).version for its
shipped config.yaml). They are the keys of every cached extraction in existing databases. Never edit them to make a test pass: a change invalidates the caches.
"""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from flockform import config_path
from flockform.config import load_pipeline_config
from flockform.crawler.discovery import additive
from flockform.ingestion import ReferencePipeline
from flockform.storage.database import extraction_config, processing_version

FIXTURES = Path(__file__).parent / "fixtures"
OLD_YAML = (FIXTURES / "legacy_config_v1.yaml").read_text(encoding="utf-8")
OLD_EXTRACTION_CONFIG = json.loads((FIXTURES / "extraction_config_cuda0_v1.json").read_text(encoding="utf-8"))
# Same, for a pipeline with a high_resolution_loader (native crops: BiRefNet fast path disabled).
OLD_NATIVE_EXTRACTION_CONFIG = json.loads(
    (FIXTURES / "extraction_config_cuda0_native_v1.json").read_text(encoding="utf-8")
)

OLD_VERSION = {
    ("cuda:0", False): "08cd305ee7c8be7ac46d962fb3d083be86fc74771472988e7d84d0101dbccf4f",
    ("cuda:0", True): "2b024369f90c27c9647be5a4c0202caae3e668770a4542913ea161ec8d786819",  # native-crops-v2 suffix
    ("cpu", False): "3cb0dc211f8c6b91ee8db5bb7e6ab9fa314324a78c7f3708cc4c34a6a6d8ea64",
    ("cpu", True): "e53edb57d687dee045d312a6699fa05e20d60d327003017d315aa9026d4e033b",
}
YAMLS = {"frozen-legacy-yaml": OLD_YAML, "shipped-flockform-yaml": config_path().read_text(encoding="utf-8")}


@pytest.mark.parametrize("yaml_name", YAMLS)
@pytest.mark.parametrize("device,native", sorted(OLD_VERSION))
def test_processing_version_matches_the_value_computed_by_the_old_library(yaml_name, device, native):
    pipeline = ReferencePipeline(
        YAMLS[yaml_name], device, high_resolution_loader=(lambda image_id: None) if native else None
    )
    try:
        assert pipeline.version == OLD_VERSION[(device, native)]
        assert pipeline.service.processing_version == OLD_VERSION[(device, native)]
    finally:
        pipeline.close()


def test_extraction_config_of_the_old_yaml_equals_the_old_library_output():
    pipeline = ReferencePipeline(OLD_YAML, "cuda:0")
    try:
        # JSON round trip: the fixture is JSON (tuples are lists); the hash is computed over JSON as well.
        assert json.loads(json.dumps(extraction_config(pipeline.service.cfg))) == OLD_EXTRACTION_CONFIG
        assert processing_version(pipeline.service.cfg) == OLD_VERSION[("cuda:0", False)]
    finally:
        pipeline.close()


@pytest.mark.parametrize("native", [False, True])
def test_additive_reuse_identity_is_unchanged_for_areas_that_froze_the_old_yaml(native):
    additive.extraction_identity.cache_clear()
    identity = additive.extraction_identity(OLD_YAML, native)
    expected = OLD_NATIVE_EXTRACTION_CONFIG if native else OLD_EXTRACTION_CONFIG
    assert json.loads(json.dumps(identity)) == additive.normalized(expected)


def test_legacy_yaml_text_is_accepted_by_the_flockform_loader(tmp_path):
    """Older areas carry a previous config.yaml text in crawler.areas.avg_yaml."""
    path = tmp_path / "config.yaml"
    path.write_text(OLD_YAML, encoding="utf-8")
    cfg, _ = load_pipeline_config(path, environment_overrides=False)
    # Keys that no longer exist upstream (save_config_snapshot, in_dir, average_tag_force_deform, ...) are
    # ignored; device policy values "cuda" and "auto" are both valid.
    assert cfg.birefnet.device == "cuda"
    assert replace(cfg, debug=False).clip_gate.enabled in (True, False)
    assert (
        processing_version(
            replace(
                cfg, proposals=replace(cfg.proposals, device="cuda:0"), birefnet=replace(cfg.birefnet, device="cuda:0")
            )
        )
        == OLD_VERSION[("cuda:0", False)]
    )
