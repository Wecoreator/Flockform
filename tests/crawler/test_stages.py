import time
from threading import Event, Lock, Thread, get_ident
from types import SimpleNamespace

import pytest

from flockform.crawler import db
from flockform.crawler.worker.runner import leased_steps, resolve_device
from flockform.crawler.worker.stages import pump


def test_gpu_overlaps_source_download_and_postprocessing_with_bounded_admission():
    main = get_ident()
    detected_second, finished_second = Event(), Event()
    images = iter(range(3))
    closed, reports, gpu_calls = [], [], []

    def job(index):
        try:
            yield "download"
            assert get_ident() != main
            yield "detect"
            assert get_ident() == main
            gpu_calls.append(("detect", index))
            if index == 1:
                detected_second.set()
            yield "source"
            assert get_ident() != main
            if index == 0:
                assert detected_second.wait(3), "Source I/O blocked the next GPU detection"
            yield "segment"
            assert get_ident() == main
            gpu_calls.append(("segment", index))
            yield "finish"
            assert get_ident() != main
            if index == 0:
                assert finished_second.wait(3), "CPU processing blocked the next image"
            elif index == 1:
                finished_second.set()
            yield "persist"
            assert get_ident() != main
            return True
        finally:
            closed.append(index)

    def claim():
        assert get_ident() != main
        index = next(images, None)
        return job(index) if index is not None else None

    result = pump(
        claim, capacity=2, cpu_threads=2, io_threads=2, idle_seconds=0.1, stop=Event(), limit=3, metrics=reports.append
    )
    assert result["completed"] == 3
    assert len(gpu_calls) == 6 and sorted(closed) == [0, 1, 2]
    # Capacity bounds images outside the commit buffer; the buffer is bounded separately.
    assert max(r["pending"] - r["commit_buffer"] for r in reports) <= 2
    assert set(result["stage_seconds"]) >= {"detect", "segment", "source", "finish", "persist"}


def test_limit_counts_durable_completions_not_claims_or_failed_images():
    claims = []

    def job(index):
        yield "persist"
        return index != 0

    def claim():
        index = len(claims)
        claims.append(index)
        return job(index)

    result = pump(claim, capacity=4, cpu_threads=1, io_threads=2, idle_seconds=0.1, stop=Event(), limit=3)
    assert result["completed"] == 3 and len(claims) == 4


def test_graceful_stop_drains_admitted_images():
    stop = Event()
    admitted, persisted = [], []

    def job(index):
        yield "detect"
        stop.set()
        yield "persist"
        persisted.append(index)
        return True

    def claim():
        index = len(admitted)
        admitted.append(index)
        return job(index)

    result = pump(claim, capacity=3, cpu_threads=1, io_threads=2, idle_seconds=0.1, stop=stop)
    assert sorted(persisted) == admitted
    assert result["completed"] == len(admitted) <= 3


def test_fatal_gpu_error_joins_other_steps_before_generator_cleanup():
    running, finished = Event(), Event()
    closed = []
    calls = iter(range(2))

    def job(index):
        try:
            yield "download"
            if index == 0:
                assert running.wait(3)
            else:
                running.set()
                time.sleep(0.1)
                finished.set()
            yield "segment"
            if index == 0:
                raise RuntimeError("GPU failed")
            return True
        finally:
            if index == 1:
                assert finished.is_set()
            closed.append(index)

    def claim():
        index = next(calls, None)
        return job(index) if index is not None else None

    with pytest.raises(RuntimeError, match="GPU failed"):
        pump(claim, capacity=2, cpu_threads=1, io_threads=2, idle_seconds=0.1, stop=Event())
    assert sorted(closed) == [0, 1]


def test_unindexed_cuda_is_normalized_and_never_silently_falls_back():
    assert resolve_device("cuda", True) == "cuda:0"
    assert resolve_device("cuda:1", True) == "cuda:1"
    assert resolve_device("auto", True) == "cuda:0"
    assert resolve_device("auto", False) == "cpu"
    with pytest.raises(RuntimeError, match="no silent CPU fallback"):
        resolve_device("cuda", False)


def test_lost_lease_cancels_before_next_gpu_stage_and_closes_context():
    closed = []

    def image():
        try:
            yield "segment"
            pytest.fail("A known-lost task must not execute segmentation")
        finally:
            closed.append(True)

    heart = SimpleNamespace(lock=Lock(), lost=set())
    steps = leased_steps(image(), {"id": 1}, heart)
    assert next(steps) == "segment"
    heart.lost.add(1)
    with pytest.raises(db.LeaseLost):
        next(steps)
    assert closed == [True]


def test_slow_persistence_does_not_take_the_only_download_thread():
    persisted, second_downloaded = Event(), Event()
    indices = iter(range(2))

    def image(index):
        yield "download"
        if index == 1:
            assert persisted.wait(3)
            second_downloaded.set()
        yield "persist"
        if index == 0:
            persisted.set()
            assert second_downloaded.wait(3), "DB write occupied the download executor"
        return True

    def claim():
        index = next(indices, None)
        return image(index) if index is not None else None

    result = pump(
        claim, capacity=2, cpu_threads=1, io_threads=1, persistence_threads=1, idle_seconds=0.1, stop=Event(), limit=2
    )
    assert result["completed"] == 2


def test_pump_keeps_claiming_while_commits_wait_in_a_non_full_buffer():
    """A committing image holds no GPU slot: capacity 1 still admits the next image."""
    second_detected = Event()
    claims = []

    def image(index):
        yield "persist" if index == 0 else "detect"
        if index == 0:
            assert second_detected.wait(3), "A pending commit blocked admission of the next image"
            return True
        second_detected.set()
        yield "persist"
        return True

    def claim():
        index = len(claims)
        claims.append(index)
        return image(index)

    result = pump(
        claim, capacity=1, cpu_threads=1, io_threads=1, persistence_threads=1, idle_seconds=0.1, stop=Event(), limit=2
    )
    assert result["completed"] == 2 and claims == [0, 1]


def test_pump_stops_claiming_when_the_commit_buffer_is_full():
    """Without a controller the buffer holds 2 waiting commits per writer."""
    release, stop = Event(), Event()
    claims, reports, seen = [], [], []

    def image():
        yield "persist"
        assert release.wait(5)
        return True

    def claim():
        claims.append(True)
        return image()

    def check():
        deadline = time.monotonic() + 3
        while len(claims) < 3 and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(0.3)  # would-be extra claims have time to happen
        seen.append(len(claims))
        stop.set()
        release.set()

    checker = Thread(target=check)
    checker.start()
    result = pump(
        claim,
        capacity=1,
        cpu_threads=1,
        io_threads=1,
        persistence_threads=1,
        idle_seconds=0.1,
        stop=stop,
        metrics=reports.append,
    )
    checker.join()
    # One commit running on the single writer, two waiting: the buffer is full.
    assert seen == [3]
    assert result["completed"] == len(claims) == 3
    assert any(r["commit_buffer_full"] and r["commit_buffer"] == 3 for r in reports)


def test_gpu_busy_and_idle_causes_are_accounted():
    claims, reports = [], []

    def image():
        yield "download"
        time.sleep(0.3)  # GPU waits for input: starved_upstream
        yield "detect"
        time.sleep(0.2)  # GPU busy
        yield "persist"
        time.sleep(0.3)  # nothing on its way, image committing: blocked_on_persist
        return True

    def claim():
        claims.append(True)
        return image() if len(claims) == 1 else None

    result = pump(
        claim, capacity=2, cpu_threads=1, io_threads=1, idle_seconds=0.3, stop=Event(), metrics=reports.append
    )
    idle = result["gpu_idle_seconds"]
    assert set(idle) == {"starved_upstream", "blocked_on_persist", "no_work"}
    assert 0.25 <= idle["starved_upstream"] < 0.6
    assert 0.25 <= idle["blocked_on_persist"] < 0.6
    assert idle["no_work"] >= 0.25  # after the commit, until idle_seconds ends the pump
    assert result["gpu_busy_seconds"] >= 0.2
    assert result["gpu_busy_seconds"] + sum(idle.values()) <= result["elapsed_seconds"] + 0.01
    assert result["gpu_busy_fraction"] == pytest.approx(
        result["gpu_busy_seconds"] / result["elapsed_seconds"], abs=0.02
    )
    assert 0 < result["gpu_busy_fraction"] < 1
    last = reports[-1]
    assert 0 <= last["gpu_busy_fraction"] <= 1
    assert set(last["gpu_idle_seconds"]) == set(idle)


@pytest.mark.parametrize("full", [False, True])
def test_waiting_on_commits_is_starvation_only_with_room_in_the_buffer(full):
    seen, claims = [], []

    class Controller:
        capacity, cpu_limit, io_limit, persist_limit = 2, 1, 1, 1

        def update(self, pressure, *, starvation, completed):
            if pressure["persist"]:
                seen.append(starvation)
            return False

        def commit_buffer_full(self, pressure):
            return full and pressure["persist"] > 0

        def admit(self, pressure):
            return True

        def snapshot(self):
            return dict(pipeline_capacity=self.capacity)

    def image():
        yield "persist"
        time.sleep(0.4)
        return True

    def claim():
        claims.append(True)
        return image() if len(claims) == 1 else None

    result = pump(
        claim,
        capacity=2,
        cpu_threads=1,
        io_threads=1,
        persistence_threads=1,
        idle_seconds=0.1,
        stop=Event(),
        controller=Controller(),
    )
    assert result["gpu_idle_seconds"]["blocked_on_persist"] >= 0.3
    if full:
        assert seen[-1] < 0.2
    else:
        assert seen[-1] > 0.5
