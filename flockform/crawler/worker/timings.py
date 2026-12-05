"""Opt-in, bounded wall-clock diagnostics for the worker.

``enabled()`` wraps database calls, downloads, commits and the stage pump with
timers and prints a periodic table (average and p95 per operation). Nothing
about extraction or scheduling changes.

Wrappers are installed only inside one worker process and restored on exit.
SQL parameters, image bytes, credentials and source URLs are never recorded.
"""

import math
import sys
import time
from collections import deque
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from functools import wraps
from threading import Lock
from unittest.mock import patch

_stage = ContextVar("timing_stage", default=None)


class Timings:
    """Thread-safe collector of per-operation durations, reported every N tasks."""

    def __init__(self, every: int = 100, *, clock=time.monotonic, output=print):
        self.every = every
        self.clock = clock
        self.output = output
        self.lock = Lock()
        self.started = self.window_started = clock()
        self.completed = self.window_completed = 0
        self.stats = {}  # name -> [calls, total seconds, recent samples for p95]
        self.latest = None
        # Cumulative GPU-thread counters from the pump: (elapsed, busy, idle by cause).
        self.gpu_now = self.gpu_reported = None

    def gpu(self, metrics: dict) -> None:
        """Remember the pump's cumulative GPU busy/idle counters for the next report."""
        if "gpu_idle_seconds" not in metrics:
            return
        with self.lock:
            self.gpu_now = (
                metrics["pump_elapsed_seconds"],
                metrics["gpu_busy_seconds"],
                dict(metrics["gpu_idle_seconds"]),
            )

    def _gpu_window(self):
        """GPU busy/idle seconds and their share of pump time since the last report."""
        if self.gpu_now is None:
            return None
        elapsed, busy, idle = self.gpu_now
        if self.gpu_reported is not None and self.gpu_reported[0] <= elapsed:
            before_elapsed, before_busy, before_idle = self.gpu_reported
            elapsed, busy = elapsed - before_elapsed, busy - before_busy
            idle = {cause: seconds - before_idle.get(cause, 0.0) for cause, seconds in idle.items()}
        self.gpu_reported = self.gpu_now
        share = (lambda seconds: round(seconds / elapsed, 4)) if elapsed > 0 else (lambda seconds: 0.0)
        rows = {"gpu.busy_fraction": dict(fraction=share(busy), total_s=round(busy, 4))}
        for cause, seconds in idle.items():
            rows[f"gpu.idle.{cause}"] = dict(fraction=share(seconds), total_s=round(seconds, 4))
        return rows

    def record(self, name: str, seconds: float) -> None:
        with self.lock:
            row = self.stats.setdefault(name, [0, 0.0, deque(maxlen=4096)])
            row[0] += 1
            row[1] += seconds
            row[2].append(seconds)

    @contextmanager
    def span(self, name: str):
        """Time the body of a ``with`` block under ``name``."""
        start = self.clock()
        try:
            yield
        finally:
            self.record(name, self.clock() - start)

    def wrap(self, function, name: str):
        """Return ``function`` wrapped so each call is timed under ``name``."""

        @wraps(function)
        def measured(*args, **kwargs):
            with self.span(name):
                return function(*args, **kwargs)

        return measured

    def finished(self) -> None:
        """Count one acknowledged task and print a report when the window is full."""
        with self.lock:
            self.completed += 1
            self.window_completed += 1
            due = self.window_completed >= self.every
        if due:
            self.report()

    def report(self) -> None:
        """Print and reset the current window's timing table."""
        with self.lock:
            if not self.stats:
                return
            now = self.clock()
            rows = {}
            for name, (count, total, samples) in sorted(self.stats.items()):
                values = sorted(samples)
                rows[name] = dict(
                    calls=count,
                    total_s=round(total, 4),
                    avg_ms=round(1000 * total / count, 2),
                    p95_ms=round(1000 * values[math.ceil(0.95 * len(values)) - 1], 2),
                )
            summary = dict(
                completed=self.completed,
                window_completed=self.window_completed,
                window_seconds=round(now - self.window_started, 3),
                rows=rows,
            )
            gpu = self._gpu_window()
            if gpu is not None:
                summary["gpu"] = gpu
            self.latest = summary
            self.stats = {}
            self.window_completed = 0
            self.window_started = now
        lines = [
            f"\n[TIMINGS] {summary['completed']} acknowledged tasks; "
            f"window {summary['window_completed']} tasks / {summary['window_seconds']:.1f}s",
            f"{'Operation':<43} {'calls':>6} {'avg ms':>10} {'p95 ms':>10} {'total s':>10}",
        ]
        for name, row in rows.items():
            lines.append(
                f"{name:<43} {row['calls']:>6} {row['avg_ms']:>10.2f} {row['p95_ms']:>10.2f} {row['total_s']:>10.2f}"
            )
        if gpu is not None:
            lines.append(
                f"{'GPU owner thread (share of pump time)':<43} {'':>6} {'fraction':>10} {'':>10} {'total s':>10}"
            )
            for name, row in gpu.items():
                lines.append(f"{name:<43} {'':>6} {row['fraction']:>10.3f} {'':>10} {row['total_s']:>10.2f}")
        lines.append(
            "Nested/parallel timings overlap: do not sum rows. GPU rows are host wall time, not CUDA-event time."
        )
        lines.append("With write pipelines, SQL execute rows may be enqueue time; compare full persistence spans.")
        lines.append("p95 uses up to the last 4096 calls per row in this window. Failed calls are included.\n")
        self.output("\n".join(lines), flush=True)


def sql_kind(query) -> str:
    """Coarsely classify SQL (read, write, lock, ...) without recording its text."""
    if isinstance(query, bytes):
        query = query.decode("utf-8", errors="replace")
    if not isinstance(query, str):
        return "other"
    text = query.strip().upper()
    if "PG_ADVISORY" in text or "FOR UPDATE" in text or "FOR SHARE" in text:
        return "lock_roundtrip"
    if text.startswith("SELECT"):
        return "read"
    if text.startswith(("INSERT", "UPDATE", "DELETE", "WITH")):
        if "CRAWLER.CROPS" in text:
            return "crop_write"
        if "GRAFFITI_TAGS" in text:
            return "mask_write"
        return "write"
    return "other"


class TimedCursor:
    """Cursor proxy that times ``execute`` while a stage is active."""

    def __init__(self, raw, timings):
        self.raw = raw
        self.timings = timings

    def __getattr__(self, name):
        return getattr(self.raw, name)

    def execute(self, query, *args, **kwargs):
        phase = _stage.get()
        if phase is None:
            self.raw.execute(query, *args, **kwargs)
        else:
            with self.timings.span(f"sql.{phase}.{sql_kind(query)}"):
                self.raw.execute(query, *args, **kwargs)
        return self

    def __enter__(self):
        self.raw.__enter__()
        return self

    def __exit__(self, *args):
        return self.raw.__exit__(*args)


class TimedConnection:
    """Connection proxy that times queries and transaction boundaries per stage."""

    def __init__(self, raw, timings):
        self.raw = raw
        self.timings = timings

    def __getattr__(self, name):
        return getattr(self.raw, name)

    def execute(self, query, *args, **kwargs):
        phase = _stage.get()
        if phase is None:
            return self.raw.execute(query, *args, **kwargs)
        with self.timings.span(f"sql.{phase}.{sql_kind(query)}"):
            return self.raw.execute(query, *args, **kwargs)

    def cursor(self, *args, **kwargs):
        return TimedCursor(self.raw.cursor(*args, **kwargs), self.timings)

    @contextmanager
    def transaction(self, *args, **kwargs):
        tx = self.raw.transaction(*args, **kwargs)
        phase = _stage.get()
        if phase is None:
            with tx as value:
                yield value
            return
        # Preserve psycopg's actual commit/savepoint/rollback and suppression semantics.
        with self.timings.span(f"sql.{phase}.transaction_begin"):
            value = tx.__enter__()
        try:
            yield value
        except BaseException:
            with self.timings.span(f"sql.{phase}.rollback_or_release"):
                suppressed = tx.__exit__(*sys.exc_info())
            if not suppressed:
                raise
        else:
            with self.timings.span(f"sql.{phase}.commit_or_release"):
                tx.__exit__(None, None, None)

    def __enter__(self):
        self.raw.__enter__()
        return self

    def __exit__(self, *args):
        return self.raw.__exit__(*args)


@contextmanager
def enabled(every=100):
    """Instrument the existing worker without changing extraction settings."""
    from flockform.storage.database import ExtractionStore

    from .. import db
    from . import dedup, stages
    from . import runner as worker

    timings = Timings(every)
    original_connect = db.connect
    original_pump = stages.pump
    original_download = worker.WorkerClients.download

    def connect(*args, **kwargs):
        with timings.span("db.connect"):
            raw = original_connect(*args, **kwargs)
        return TimedConnection(raw, timings)

    def download(self, image_id, resolution, max_bytes):
        label = "original" if resolution == "original" else "thumbnail"
        with timings.span(f"download.{label}"):
            return original_download(self, image_id, resolution, max_bytes)

    def pump(next_job, **kwargs):
        ready = {}  # steps -> (next stage, time it became ready)
        admitted = {}  # steps -> time it was claimed
        original_advance = stages.advance
        original_metrics = kwargs.get("metrics", lambda value: None)

        def claim():
            with timings.span("task.claim"):
                steps = next_job()
            if steps is not None:
                now = timings.clock()
                ready[steps] = ("start", now)
                admitted[steps] = now
            return steps

        def advance(steps):
            phase, queued = ready.pop(steps)
            now = timings.clock()
            timings.record(f"queue.{phase}", now - queued)
            token = _stage.set(phase)
            try:
                with timings.span(f"stage.{phase}"):
                    following, done, value = original_advance(steps)
            except BaseException:
                admitted.pop(steps, None)
                raise
            finally:
                _stage.reset(token)
            now = timings.clock()
            if done:
                timings.record("photo.admitted_to_release", now - admitted.pop(steps))
                if value:
                    timings.finished()
            else:
                ready[steps] = (following, now)
            return following, done, value

        def metrics(value):
            timings.gpu(value)
            if timings.latest is not None:
                value["timings"] = timings.latest
            original_metrics(value)

        kwargs["metrics"] = metrics
        try:
            with patch.object(stages, "advance", advance):
                return original_pump(claim, **kwargs)
        finally:
            ready.clear()
            admitted.clear()

    with ExitStack() as stack:
        stack.enter_context(patch.object(db, "connect", connect))
        stack.enter_context(patch.object(stages, "pump", pump))
        stack.enter_context(patch.object(worker.WorkerClients, "download", download))
        for owner, attribute, label in (
            (worker, "quality_check", "input.decode_quality"),
            (worker, "commit", "persist.total"),
            (ExtractionStore, "ensure_photo", "persist.photo_registration"),
            (ExtractionStore, "save", "persist.mask_save"),
            (dedup, "features", "persist.duplicate_features"),
            (dedup, "register", "persist.duplicate_review"),
            (dedup, "verify", "persist.duplicate_compare"),
        ):
            stack.enter_context(patch.object(owner, attribute, timings.wrap(getattr(owner, attribute), label)))
        print(
            f"Timing mode enabled: summaries every {every} acknowledged tasks and on exit; no CUDA synchronization added.",
            flush=True,
        )
        try:
            yield timings
        finally:
            timings.report()
