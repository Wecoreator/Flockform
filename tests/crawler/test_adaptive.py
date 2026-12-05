import time
from threading import Event
from types import SimpleNamespace

import pytest

from flockform.crawler.config import Adaptive
from flockform.crawler.worker.adaptive import Controller, Resources


def control(**overrides):
    values = dict(
        now=0.0,
        health={},
        resources=dict(memory_fraction=0.25, memory_total=16 * 1024**3, memory_available=12 * 1024**3, cpu_percent=20),
    )
    state = SimpleNamespace(**values)
    config = Adaptive(**overrides)
    controller = Controller(
        config,
        initial=4,
        maximum=12,
        cpu_max=4,
        io_max=8,
        persist_max=2,
        clock=lambda: state.now,
        health=lambda: dict(state.health),
        resources=lambda: dict(state.resources),
    )
    return controller, state


def update(controller, state, seconds=15, **queues):
    state.now += seconds
    controller.update(dict(upstream=6, gpu=0, io_waiting=2, cpu_waiting=1, **queues), starvation=0.8, completed=10)


def test_growth_is_additive_cooled_and_bounded_without_gpu_utilization_samples():
    controller, state = control()
    update(controller, state)
    assert (controller.capacity, controller.io_limit, controller.cpu_limit) == (5, 5, 3)
    update(controller, state, seconds=5)
    assert controller.capacity == 5
    for _ in range(20):
        update(controller, state)
    assert (controller.capacity, controller.io_limit, controller.cpu_limit) == (12, 8, 4)


def test_memory_pressure_pauses_admission_and_decreases_without_waiting_for_cooldown():
    controller, state = control()
    update(controller, state)
    state.resources.update(memory_fraction=0.94, memory_available=100 * 1024**2)
    update(controller, state, seconds=5)
    assert controller.capacity == 2 and not controller.admit({})
    assert controller.reason == "memory_pressure"
    state.resources.update(memory_fraction=0.25, memory_available=12 * 1024**3)
    update(controller, state, seconds=5)
    assert controller.admit({}) and controller.capacity == 2


def test_initial_memory_pressure_blocks_claims_before_first_sample():
    config = Adaptive()
    controller = Controller(
        config,
        initial=4,
        maximum=12,
        cpu_max=4,
        io_max=8,
        persist_max=2,
        resources=lambda: dict(memory_fraction=0.99, memory_available=0),
    )
    assert not controller.admit({})


def test_throttles_reduce_io_and_admission_but_not_raise_db_writer_concurrency():
    controller, state = control()
    state.health = dict(errors=1, throttles=1)
    update(controller, state, seconds=5)
    assert (controller.capacity, controller.io_limit) == (2, 2)
    assert controller.reason == "api_throttle"
    assert controller.persist_limit == 2


def test_backlogs_block_new_admission_immediately_but_do_not_cancel_active_work():
    controller, state = control()
    assert not controller.admit({"persist_waiting": 4})
    assert not controller.admit({"cpu_waiting": 4})
    update(controller, state, persist_waiting=4)
    assert controller.capacity == 3 and controller.reason == "persistence_backpressure"


def test_running_work_is_not_backlog():
    # 8 writers busy with nothing queued must neither pause claims nor shrink capacity.
    controller, state = control()
    assert controller.admit({"persist": 8, "persist_waiting": 0, "cpu": 4, "cpu_waiting": 0})
    update(controller, state, persist=8, persist_waiting=0)
    assert controller.reason != "persistence_backpressure"


def test_cpu_pressure_reduces_cpu_gate_and_missing_telemetry_disables_growth():
    controller, state = control()
    state.resources["cpu_percent"] = 99
    update(controller, state)
    assert controller.cpu_limit == 1 and controller.capacity == 3
    controller, state = control()
    state.resources = {}
    for _ in range(3):
        update(controller, state)
    assert controller.capacity == 4 and controller.reason == "telemetry_unavailable"


def test_resource_sampler_respects_container_memory_and_cpu_quota(tmp_path, monkeypatch):
    (tmp_path / "memory.max").write_text("1000")
    (tmp_path / "memory.current").write_text("800")
    (tmp_path / "cpu.max").write_text("200000 100000")
    (tmp_path / "cpu.stat").write_text("usage_usec 1000000\n")
    sampler = Resources(tmp_path)
    sampler.psutil = SimpleNamespace(
        virtual_memory=lambda: SimpleNamespace(total=10000, available=9000), cpu_count=lambda: 64
    )
    sampler.process = SimpleNamespace(
        cpu_affinity=lambda: list(range(64)),
        cpu_times=lambda: SimpleNamespace(user=0, system=0),
        memory_info=lambda: SimpleNamespace(rss=100),
    )
    clock = iter([1.0, 2.0])
    monkeypatch.setattr("flockform.crawler.worker.adaptive.time.monotonic", lambda: next(clock))
    first = sampler()
    assert first["memory_total"] == 1000 and first["memory_available"] == 200
    assert first["memory_fraction"] == pytest.approx(0.8)
    (tmp_path / "cpu.stat").write_text("usage_usec 2000000\n")
    assert sampler()["cpu_percent"] == pytest.approx(50.0)


def test_invalid_adaptive_bounds_are_rejected():
    with pytest.raises(ValueError):
        Adaptive(min_inflight=8, max_inflight=4)


def test_controller_integrates_with_pump_and_drains_after_memory_backoff():
    from flockform.crawler.worker.stages import pump

    config = Adaptive(
        min_inflight=1, max_inflight=4, sample_seconds=1, cooldown_seconds=1, min_available_memory_bytes=0
    )
    state = SimpleNamespace(now=0.0, bad_until=None)
    sample = dict(memory_fraction=0.1, memory_available=10**10, cpu_percent=10)
    controller = Controller(
        config,
        initial=2,
        maximum=4,
        cpu_max=2,
        io_max=3,
        persist_max=1,
        resources=lambda: dict(sample),
        clock=lambda: state.now,
    )
    claimed, reports = [], []

    def image():
        yield "download"
        time.sleep(0.03)
        yield "detect"
        yield "finish"
        yield "persist"
        return True

    def claim():
        claimed.append(True)
        return image()

    def metrics(report):
        reports.append(report)
        state.now += 1.1
        if report["pipeline_capacity"] > 2 and state.bad_until is None:
            state.bad_until = state.now + 3
        bad = state.bad_until is not None and state.now < state.bad_until
        sample.update(memory_fraction=0.99 if bad else 0.1, memory_available=0 if bad else 10**10)

    result = pump(
        claim,
        capacity=2,
        cpu_threads=2,
        io_threads=3,
        persistence_threads=1,
        idle_seconds=0.1,
        stop=Event(),
        limit=8,
        controller=controller,
        metrics=metrics,
    )
    assert result["completed"] == len(claimed) == 8
    # Commits waiting in the commit buffer do not hold GPU capacity.
    assert max(r["pending"] - r["commit_buffer"] for r in reports) <= 4
    assert max(r["pipeline_capacity"] for r in reports) > 2
    assert any(r["admission_paused"] for r in reports)
