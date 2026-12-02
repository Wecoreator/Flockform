from pathlib import Path

from shapely.geometry import Point

from flockform.crawler.config import load
from flockform.crawler.worker.supervisor import should_scale


def test_ring_profile_is_bounded_valid_inner_city_polygon():
    config = load(Path(__file__).resolve().parents[2] / "areas" / "berlin-ring.yaml")
    polygon = config.area.polygon()
    assert polygon.is_valid and polygon.geom_type == "Polygon"
    assert polygon.contains(Point(13.405, 52.52))  # Alexanderplatz vicinity
    assert polygon.contains(Point(13.43, 52.48))  # Inner Neukoelln
    assert not polygon.contains(Point(13.13, 52.39))  # Potsdam
    assert not polygon.contains(Point(13.44, 52.43))  # Outside southern Ringbahn
    assert config.mapping.max_metadata_images is None
    assert config.mapping.max_gpu_images is None
    assert config.mapping.sample_spacing_m == 20
    assert config.mapping.selection_mode == "coverage" and config.mapping.additive
    assert config.processing.high_resolution_crops
    assert config.workers.pipeline_capacity == 6 and config.workers.persistence_workers == 8
    assert config.workers.adaptive.max_persist_backlog == 8 and config.workers.claim_batch == 4
    assert config.workers.max_gpu_processes == 1


def test_supervisor_does_not_replicate_staged_gpu_model_owners():
    assert not should_scale(
        [
            dict(
                pipeline_capacity=4,
                gpu_utilization=0,
                prefetched=8,
                model_peak_bytes=1,
                gpu_free_bytes=1000,
                gpu_total_bytes=1000,
            )
        ],
        1,
        4,
        0.85,
    )
