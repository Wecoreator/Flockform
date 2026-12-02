from pathlib import Path

from flockform.crawler.config import load

ROOT = Path(__file__).resolve().parents[2]


def test_outer_dense_profile_matches_ring_policy_and_excludes_ring():
    outer = load(ROOT / "areas" / "berlin-outer-dense.yaml")
    ring = load(ROOT / "areas" / "berlin-ring.yaml")
    assert outer.area.name == "berlin-outer-dense"
    assert outer.mapping == ring.mapping and outer.processing == ring.processing
    assert outer.area.polygon().is_valid
    assert outer.area.polygon().intersection(ring.area.polygon()).area < 1e-6  # deg², ~10 m²-scale slivers
