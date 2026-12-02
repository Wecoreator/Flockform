"""Extraction identity must stay stable for existing databases.

The constants below were computed with the previous shared library (ReferencePipeline(...).version for its
shipped config.yaml). They are the keys of every cached extraction in existing databases. Never edit them to make a test pass: a change invalidates the caches.
"""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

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
# The shipped config.yaml deliberately left OLD_VERSION when it enabled the CLIP gate's hard
# negatives (pedestrians, painted bike-lane symbols). Areas keep the YAML they were registered
# with, so only newly registered areas use these; for photos that already have an older
# extraction they preserve it (additive "prior-result-incompatible"), so nothing is recomputed.
# Existing tags were cleaned with `flockform-crawl regate --apply` instead. Changing these values
# is a deliberate algorithm change, never a way to make the test pass.
SHIPPED_VERSION = {
    ("cuda:0", False): "959dc1c125e6bf7e3095f0beda55af985ecaa7e083b3f6437c8d2549ab32782b",
    ("cuda:0", True): "e8b124c335f906ebf989705c76bbfc1e4110b0e995c9f2d07d8f28d3be76975d",
    ("cpu", False): "643754d4dde6fd2ddceb94ccfb2a81da703c0f81b3c9a46067f0e55cf8ac90ec",
    ("cpu", True): "60110d3e2a0f27f5225b9827e498d2de1f8d2731ccf83d3d3f739a630833954a",
}
YAMLS = {
    "frozen-legacy-yaml": (OLD_YAML, OLD_VERSION),
    "shipped-flockform-yaml": (config_path().read_text(encoding="utf-8"), SHIPPED_VERSION),
}


@pytest.mark.parametrize("yaml_name", YAMLS)
@pytest.mark.parametrize("device,native", sorted(OLD_VERSION))
def test_processing_version_matches_the_pinned_value(yaml_name, device, native):
    text, versions = YAMLS[yaml_name]
    pipeline = ReferencePipeline(text, device, high_resolution_loader=(lambda image_id: None) if native else None)
    try:
        assert pipeline.version == versions[(device, native)]
        assert pipeline.service.processing_version == versions[(device, native)]
    finally:
        pipeline.close()


def test_shipped_yaml_differs_from_the_old_library_only_by_the_hard_negatives():
    from flockform.config import RECOMMENDED_HARD_NEGATIVE_TEXTS

    shipped, _ = load_pipeline_config(config_path(), environment_overrides=False)
    assert shipped.clip_gate.hard_negative_texts == RECOMMENDED_HARD_NEGATIVE_TEXTS
    raw = yaml.safe_load(config_path().read_text(encoding="utf-8"))
    del raw["clip_gate"]["hard_negative_texts"], raw["clip_gate"]["hard_negative_margin"]
    for (device, native), expected in OLD_VERSION.items():
        pipeline = ReferencePipeline(
            yaml.safe_dump(raw), device, high_resolution_loader=(lambda image_id: None) if native else None
        )
        try:
            assert pipeline.version == expected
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
