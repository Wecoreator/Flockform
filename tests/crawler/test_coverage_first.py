from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from test_view_selection import encode_tile, tile_config

from flockform.crawler.config import Config
from flockform.crawler.discovery import additive, mapping
from flockform.crawler.discovery.coverage_selection import sequence_routes
from flockform.crawler.discovery.coverage_tiles import select_tile_ids


def cfg(**kwargs):
    return Config.model_validate(
        dict(area=dict(name="test", bbox=[13, 52, 13.1, 52.1]), mapping=dict(sample_spacing_m=20, **kwargs))
    )


def row(index, metres=0, heading=0, sequence="sequence"):
    return dict(
        image_id=str(index),
        sequence_id=sequence,
        captured_at=datetime(2025, 1, 1, tzinfo=UTC) + timedelta(seconds=index),
        metadata=dict(compass_angle=heading, geometry=dict(coordinates=[13.05, 52.05 + metres / 111320])),
    )


def test_20m_sampling_occurs_only_within_same_sequence_similar_heading():
    rows = [
        row(0),
        row(1, 5),
        row(2, 21),
        row(3, 5, 90),
        row(4, 5, 180),
        row(5, 5, 270),
        row(6, 5, sequence="another-pass"),
        row(7, 5, heading=None),
        row(8, 5, sequence=None),
    ]
    samples, routes = sequence_routes(rows, cfg())
    assert {r["image_id"] for r in routes} == {"0", "2", "3", "4", "5", "6", "7", "8"}
    assert [s["image_id"] for s in samples if s["state"] == "same-sequence-nearby-view"] == ["1"]
    assert sequence_routes(list(reversed(rows)), cfg()) == (samples, routes)


def test_missing_heading_or_sequence_evidence_never_discards_frames():
    rows = [row(0, heading=None), row(1, heading=None), row(2, sequence=None), row(3, sequence=None)]
    assert len(sequence_routes(rows, cfg())[1]) == 4


def test_more_than_four_distinct_headings_and_old_capture_passes_are_retained():
    rows = [row(i, heading=i * 45) for i in range(8)]
    rows.append(dict(row(9, sequence="older-pass"), captured_at=datetime(2024, 1, 1, tzinfo=UTC)))
    assert len(sequence_routes(rows, cfg())[1]) == 9


def test_refresh_is_a_new_revision_not_a_reset_of_existing_rows(monkeypatch):
    statements = []

    class Conn:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def transaction(self):
            return nullcontext()

        def execute(self, sql, params):
            statements.append(sql)

    monkeypatch.setattr(mapping.db, "connect", lambda: Conn())
    first = mapping.register(cfg())
    assert mapping.register(cfg()) == first
    assert mapping.register(cfg(), refresh=True) != first
    assert all(sql.startswith("INSERT") for sql in statements)
    # Provenance is informational: a different code version does not change the area id.
    monkeypatch.setattr("flockform.crawler.provenance.code_provenance", lambda: "flockform 9+abc")
    assert mapping.register(cfg()) == first


def test_coverage_tile_discovery_does_not_apply_cell_heading_or_photo_quotas():
    tile, config = tile_config()
    props = [
        dict(id=i, foot=True, is_pano=False, captured_at=1730000000000, quality_score=0.9, compass_angle=(i * 45) % 360)
        for i in range(30)
    ]
    ids, stats = select_tile_ids(encode_tile(props), tile, config, None)
    assert len(ids) == 30
    assert stats["sampling_phase"] == "after-entity-verification"


def test_coverage_mode_refuses_silently_retaining_old_caps(monkeypatch):
    config = cfg(max_gpu_images=2000, max_metadata_images=10000)
    with pytest.raises(ValueError, match="Coverage mode has no photo budgets"):
        mapping.register(config)


def previous(config, identity):
    return dict(
        task_id=42,
        photo_id=7,
        processing_version="v",
        current_version="v",
        extraction_config=identity,
        processing=config.processing.model_dump(mode="json"),
    )


def test_exact_id_reuse_is_policy_compatible_and_does_not_merge_physical_objects():
    config = cfg()
    identity = dict(algorithm="test", proposals=dict(device="cuda:0", threshold=0.5))
    prior = previous(config, identity)
    desired = additive.normalized(dict(algorithm="test", proposals=dict(device="cpu", threshold=0.5)))
    assert additive.decision(prior, desired, config.processing) == "previously-processed"
    assert additive.decision(None, desired, config.processing) == "new"
    prior["extraction_config"]["proposals"]["threshold"] = 0.6
    assert additive.decision(prior, desired, config.processing) == "prior-result-incompatible"
    prior["current_version"] = None
    assert additive.decision(prior, desired, config.processing) == "prior-result-incompatible"


def test_real_extraction_config_nesting_ignores_device_without_mutating_saved_config():
    prior = {"algorithm": "extraction-v3", "stages": {"proposals": {"device": "cuda:0", "threshold": 0.5}}}
    current = {"algorithm": "extraction-v3", "stages": {"proposals": {"device": "cpu", "threshold": 0.5}}}
    assert additive.normalized(prior) == additive.normalized(current)
    assert prior["stages"]["proposals"]["device"] == "cuda:0"


def test_finalize_reuses_old_results_without_second_thinning_or_budget(monkeypatch):
    config = cfg()
    sources = [row(1, 0), row(2, 25), row(3, 50)]
    identity = {"algorithm": "test"}
    prior = previous(config, identity)
    incompatible = previous(config, {"algorithm": "old"})
    monkeypatch.setattr(additive, "extraction_identity", lambda *args: identity)
    monkeypatch.setattr(additive, "history", lambda conn, ids: {"1": prior, "3": incompatible})
    monkeypatch.setattr(mapping, "select_route_samples", lambda *args: pytest.fail("Second thinning is forbidden"))
    tasks, samples = [], []
    cell = dict(id=1, ordinal=0, region="tile", payload=dict(bbox=[13, 52, 13.1, 52.1], selection_version=3))

    class Conn:
        planned = False

        def transaction(self):
            return nullcontext()

        def execute(self, query, params=None):
            one, many = None, []
            if "ORDER BY ordinal FOR UPDATE" in query:
                one = None if self.planned else cell
                self.planned = True
            elif "FROM crawler.sources" in query:
                assert params[-1] == 0
                many = sources
            elif "SELECT avg_yaml" in query:
                one = {"avg_yaml": "test"}
            elif "INSERT INTO crawler.tasks" in query:
                tasks.extend(params[1].obj)
            elif "INSERT INTO crawler.samples" in query:
                samples.extend(params[1].obj)
            return SimpleNamespace(fetchone=lambda: one, fetchall=lambda: many)

    assert mapping.finalize(Conn(), "area", config)
    assert [t["external_key"] for t in tasks] == ["2"]
    assert {s["image_id"]: s["state"] for s in samples} == {
        "1": "previously-processed",
        "2": "pending",
        "3": "prior-result-incompatible",
    }
    assert next(s for s in samples if s["image_id"] == "1")["details"]["prior_task_id"] == 42
