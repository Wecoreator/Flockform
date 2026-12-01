import re
import subprocess
from contextlib import contextmanager
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from flockform.crawler.worker import stages
from flockform.crawler.worker.timings import TimedConnection, Timings, _stage, enabled, sql_kind


def test_average_p95_bounded_samples_and_window_reset():
    clock = [0.]
    output = []
    t = Timings(every=2, clock=lambda: clock[0], output=lambda text, **kwargs: output.append(text))
    for i in range(1, 21):
        t.record('example', i/1000)
    t.finished()
    assert not output
    clock[0] = 2
    t.finished()
    assert t.latest['rows']['example'] == dict(calls=20, total_s=.21, avg_ms=10.5, p95_ms=19.)
    assert t.latest['window_completed'] == 2 and t.latest['window_seconds'] == 2
    assert not t.stats
    for _ in range(5000):
        t.record('bounded', .01)
    assert len(t.stats['bounded'][2]) == 4096
    assert 'do not sum' in output[0]


def test_failure_is_measured_and_propagated():
    t = Timings()
    with pytest.raises(ValueError, match='unchanged'):
        with t.span('failure'):
            raise ValueError('unchanged')
    assert t.stats['failure'][0] == 1


@pytest.mark.parametrize('failure', [False, True])
def test_connection_cursor_and_transaction_semantics_are_preserved(failure):
    events = []
    class Cursor:
        def execute(self, query, params):
            events.append((query, params))
            return self
        def fetchone(self): return ('row',)
    class Raw:
        def cursor(self, **kwargs):
            assert kwargs == {'row_factory': 'tuple'}
            return Cursor()
        def execute(self, query, params): return Cursor().execute(query, params)
        @contextmanager
        def transaction(self):
            events.append('begin')
            try:
                yield 'transaction'
            except BaseException:
                events.append('rollback')
                raise
            else:
                events.append('commit')
    t = Timings()
    conn = TimedConnection(Raw(), t)
    token = _stage.set('persist')
    try:
        def work():
            with conn.transaction() as tx:
                assert tx == 'transaction'
                assert conn.execute('SELECT example', ('private',)).fetchone() == ('row',)
                assert conn.cursor(row_factory='tuple').execute('INSERT INTO graffiti_tags', (1,)).fetchone() == ('row',)
                if failure:
                    raise ValueError('preserve error')
        if failure:
            with pytest.raises(ValueError, match='preserve error'):
                work()
        else:
            work()
    finally:
        _stage.reset(token)
    assert events[-1] == ('rollback' if failure else 'commit')
    assert t.stats['sql.persist.read'][0] == 1
    assert t.stats['sql.persist.mask_write'][0] == 1
    assert ('sql.persist.rollback_or_release' if failure else 'sql.persist.commit_or_release') in t.stats
    assert 'private' not in str(t.stats)


def test_timing_mode_preserves_stage_results_queues_and_restores_wrappers(capsys):
    original = stages.advance
    reports, jobs = [], iter(range(3))
    def job():
        yield 'prepare'
        yield 'detect'
        yield 'source'
        yield 'segment'
        yield 'persist'
        return True
    def claim():
        return job() if next(jobs, None) is not None else None
    with enabled(every=2) as t:
        result = stages.pump(claim, capacity=2, cpu_threads=2, io_threads=2,
            idle_seconds=.1, stop=Event(), limit=3, metrics=reports.append)
        assert result['completed'] == 3
        assert t.completed == 3
        assert any('timings' in r for r in reports)
        assert 'queue.persist' in t.latest['rows']
        assert 'stage.detect' in t.latest['rows']
    assert stages.advance is original
    assert t.latest['completed'] == 3 and t.latest['window_completed'] == 1
    assert _stage.get() is None
    assert '[TIMINGS]' in capsys.readouterr().out


def test_context_restores_wrappers_after_failure():
    original = stages.pump
    with pytest.raises(RuntimeError, match='stop'):
        with enabled():
            assert stages.pump is not original
            raise RuntimeError('stop')
    assert stages.pump is original


def test_sql_classification_never_contains_sql_or_parameters():
    assert sql_kind('SELECT pg_advisory_xact_lock(1)') == 'lock_roundtrip'
    assert sql_kind('INSERT INTO crawler.crops VALUES (%s)') == 'crop_write'
    assert sql_kind('SELECT * FROM secret_table') == 'read'


def test_timing_guide_cells_are_complete_python():
    guide = Path(__file__).resolve().parents[2] / 'docs' / 'CRAWLER_TIMINGS.md'
    blocks = re.findall(r'```python\n(.*?)\n```', guide.read_text(encoding='utf-8'), re.S)
    assert len(blocks) == 2
    for i, block in enumerate(blocks):
        compile(block, f'timing-guide-cell-{i}', 'exec')


def test_opt_in_wrappers_are_restored_on_exit():
    from flockform.crawler import db
    from flockform.crawler.worker import runner as worker
    original = (db.connect, stages.pump, worker.WorkerClients.download)
    with enabled():
        assert db.connect is not original[0]
    assert (db.connect, stages.pump, worker.WorkerClients.download) == original


@pytest.mark.parametrize('timeout', [False, True])
def test_timing_notebook_drains_worker_or_aborts_before_restart(monkeypatch, timeout):
    guide = Path(__file__).resolve().parents[2] / 'docs' / 'CRAWLER_TIMINGS.md'
    start = re.findall(r'```python\n(.*?)\n```', guide.read_text(encoding='utf-8'), re.S)[0]
    shutdown = start.split("\nsubprocess.run(\n    [state['python']", 1)[0]
    events = []
    def wait(timeout):
        events.append(('wait', timeout))
        if fail:
            raise subprocess.TimeoutExpired('old-worker', timeout)
    fail = timeout
    worker = SimpleNamespace(args=['python', 'worker', '--area', 'area'],
        poll=lambda: None, terminate=lambda: events.append('terminate'), wait=wait)
    def scan(*args, **kwargs):
        events.append('scan')
        return SimpleNamespace(stdout='')
    monkeypatch.setattr(subprocess, 'run', scan)
    if timeout:
        with pytest.raises(RuntimeError, match='No new worker started'):
            exec(compile(shutdown, 'timing-shutdown', 'exec'), {'worker': worker, 'AREA_ID': 'area'})
        assert events == ['terminate', ('wait', 300)]
    else:
        exec(compile(shutdown, 'timing-shutdown', 'exec'), {'worker': worker, 'AREA_ID': 'area'})
        assert events == ['terminate', ('wait', 300), 'scan']
