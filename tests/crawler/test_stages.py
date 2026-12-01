import time
from threading import Event, Lock, get_ident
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
            yield 'download'
            assert get_ident() != main
            yield 'detect'
            assert get_ident() == main
            gpu_calls.append(('detect', index))
            if index == 1:
                detected_second.set()
            yield 'source'
            assert get_ident() != main
            if index == 0:
                assert detected_second.wait(3), 'Source I/O blocked the next GPU detection'
            yield 'segment'
            assert get_ident() == main
            gpu_calls.append(('segment', index))
            yield 'finish'
            assert get_ident() != main
            if index == 0:
                assert finished_second.wait(3), 'CPU processing blocked the next image'
            elif index == 1:
                finished_second.set()
            yield 'persist'
            assert get_ident() != main
            return True
        finally:
            closed.append(index)
    def claim():
        assert get_ident() != main
        index = next(images, None)
        return job(index) if index is not None else None
    result = pump(claim, capacity=2, cpu_threads=2, io_threads=2, idle_seconds=.1,
                  stop=Event(), limit=3, metrics=reports.append)
    assert result['completed'] == 3
    assert len(gpu_calls) == 6 and sorted(closed) == [0, 1, 2]
    assert max(r['pending'] for r in reports) <= 2
    assert set(result['stage_seconds']) >= {'detect', 'segment', 'source', 'finish', 'persist'}


def test_limit_counts_durable_completions_not_claims_or_failed_images():
    claims = []
    def job(index):
        yield 'persist'
        return index != 0
    def claim():
        index = len(claims)
        claims.append(index)
        return job(index)
    result = pump(claim, capacity=4, cpu_threads=1, io_threads=2,
                  idle_seconds=.1, stop=Event(), limit=3)
    assert result['completed'] == 3 and len(claims) == 4


def test_graceful_stop_drains_admitted_images():
    stop = Event()
    admitted, persisted = [], []
    def job(index):
        yield 'detect'
        stop.set()
        yield 'persist'
        persisted.append(index)
        return True
    def claim():
        index = len(admitted)
        admitted.append(index)
        return job(index)
    result = pump(claim, capacity=3, cpu_threads=1, io_threads=2,
                  idle_seconds=.1, stop=stop)
    assert sorted(persisted) == admitted
    assert result['completed'] == len(admitted) <= 3


def test_fatal_gpu_error_joins_other_steps_before_generator_cleanup():
    running, finished = Event(), Event()
    closed = []
    calls = iter(range(2))
    def job(index):
        try:
            yield 'download'
            if index == 0:
                assert running.wait(3)
            else:
                running.set()
                time.sleep(.1)
                finished.set()
            yield 'segment'
            if index == 0:
                raise RuntimeError('GPU failed')
            return True
        finally:
            if index == 1:
                assert finished.is_set()
            closed.append(index)
    def claim():
        index = next(calls, None)
        return job(index) if index is not None else None
    with pytest.raises(RuntimeError, match='GPU failed'):
        pump(claim, capacity=2, cpu_threads=1, io_threads=2,
             idle_seconds=.1, stop=Event())
    assert sorted(closed) == [0, 1]


def test_unindexed_cuda_is_normalized_and_never_silently_falls_back():
    assert resolve_device('cuda', True) == 'cuda:0'
    assert resolve_device('cuda:1', True) == 'cuda:1'
    assert resolve_device('auto', True) == 'cuda:0'
    assert resolve_device('auto', False) == 'cpu'
    with pytest.raises(RuntimeError, match='no silent CPU fallback'):
        resolve_device('cuda', False)


def test_lost_lease_cancels_before_next_gpu_stage_and_closes_context():
    closed = []
    def image():
        try:
            yield 'segment'
            pytest.fail('A known-lost task must not execute segmentation')
        finally:
            closed.append(True)
    heart = SimpleNamespace(lock=Lock(), lost=set())
    steps = leased_steps(image(), {'id': 1}, heart)
    assert next(steps) == 'segment'
    heart.lost.add(1)
    with pytest.raises(db.LeaseLost):
        next(steps)
    assert closed == [True]


def test_slow_persistence_does_not_take_the_only_download_thread():
    persisted, second_downloaded = Event(), Event()
    indices = iter(range(2))
    def image(index):
        yield 'download'
        if index == 1:
            assert persisted.wait(3)
            second_downloaded.set()
        yield 'persist'
        if index == 0:
            persisted.set()
            assert second_downloaded.wait(3), 'DB write occupied the download executor'
        return True
    def claim():
        index = next(indices, None)
        return image(index) if index is not None else None
    result = pump(claim, capacity=2, cpu_threads=1, io_threads=1, persistence_threads=1,
                  idle_seconds=.1, stop=Event(), limit=2)
    assert result['completed'] == 2
