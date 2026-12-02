"""Opt-in database transport optimizations for the worker.

``enabled()`` temporarily patches two things in the current process:

- the Mapillary rate limiter, replaced by a single-statement slot reservation
  (``reserve_slot``) instead of a multi-step transaction, and
- ``ExtractionStore`` writes, which run inside a psycopg pipeline so the
  round trips of one commit are batched.

It lives apart from extraction policy so an existing queue can be benchmarked
without resetting results or silently approving an inference upgrade. Fencing,
locks, durable commits and extraction settings are unchanged.
"""

import time
from contextlib import ExitStack, contextmanager
from functools import wraps
from unittest.mock import patch

from psycopg import capabilities
from psycopg.pq import PipelineStatus, TransactionStatus

RESERVE_SLOT = """INSERT INTO crawler.rate_limits AS limits (key,next_request)
    VALUES (%s,now()+%s*interval '1 second')
    ON CONFLICT (key) DO UPDATE
    SET next_request=greatest(limits.next_request,now())+%s*interval '1 second'
    RETURNING greatest(0,extract(epoch FROM next_request-now())-%s) AS wait"""


def reserve_slot(conn, key: str, interval: float) -> float:
    """Reserve the next request slot for ``key`` and return seconds to wait.

    One autocommitted statement: the slot is reserved globally before sleeping
    or doing HTTP. The caller checks that no enclosing transaction/pipeline can
    defer the commit. Uses the same DB-clock/next_request arithmetic as the
    original limiter.
    """
    row = conn.execute(RESERVE_SLOT, (key, interval, interval, interval)).fetchone()
    return float(row['wait'])


def idle_autocommit(conn) -> bool:
    """True if ``conn`` is autocommit with no open transaction or pipeline."""
    return (
        conn.autocommit
        and conn.info.transaction_status == TransactionStatus.IDLE
        and (not capabilities.has_pipeline() or conn.info.pipeline_status == PipelineStatus.OFF)
    )


@contextmanager
def enabled(*, rate_limit: bool = True, pipeline_writes: bool = True):
    """Optional per-process wrappers; no SQL/quality/lease checks are removed."""
    from flockform.storage.database import ExtractionStore

    from ..discovery import mapillary
    from . import stages

    if pipeline_writes and not capabilities.has_pipeline():
        raise RuntimeError(
            'This libpq does not support pipeline mode. '
            'Use only --optimize-rate-limit or update the environment explicitly.'
        )
    original_rate_limit = mapillary.Client.rate_limit
    original_factory = ExtractionStore.from_connection.__func__
    original_pump = stages.pump

    def rate_limit_call(self):
        # Preserve the original transaction semantics for any unusual caller.
        # Normal worker HTTP sessions use independent idle autocommit connections.
        if not idle_autocommit(self.conn):
            return original_rate_limit(self)
        wait = reserve_slot(self.conn, self.rate_key, self.interval)
        time.sleep(wait)

    def from_connection(cls, conn):
        store = original_factory(cls, conn)
        store._production_pipeline_connection = conn
        return store

    def pipelined(function):
        @wraps(function)
        def call(self, *args, **kwargs):
            conn = getattr(self, '_production_pipeline_connection', None)
            # Production commit already owns its fenced outer transaction.
            # Do not create implicit transactions or alter standalone ExtractionStore callers.
            if conn is None or conn.info.transaction_status != TransactionStatus.INTRANS:
                return function(self, *args, **kwargs)
            with conn.pipeline():
                result = function(self, *args, **kwargs)
            # All errors must surface before returning to the task-completion path.
            return result

        return call

    def pump(next_job, **kwargs):
        previous = kwargs.get('metrics', lambda value: None)

        def metrics(value):
            value['io_optimizations'] = dict(rate_limit=rate_limit, pipeline_writes=pipeline_writes)
            previous(value)

        kwargs['metrics'] = metrics
        return original_pump(next_job, **kwargs)

    with ExitStack() as stack:
        stack.enter_context(patch.object(stages, 'pump', pump))
        if rate_limit:
            stack.enter_context(patch.object(mapillary.Client, 'rate_limit', rate_limit_call))
        if pipeline_writes:
            stack.enter_context(patch.object(ExtractionStore, 'from_connection', classmethod(from_connection)))
            for name in ('ensure_photo', 'save'):
                stack.enter_context(patch.object(ExtractionStore, name, pipelined(getattr(ExtractionStore, name))))
        print(
            f'I/O optimizations enabled: rate-limit upsert={rate_limit}, '
            f'ordered persistence pipelines={pipeline_writes}. '
            'Fencing, locks, durable commits and extraction settings unchanged.',
            flush=True,
        )
        yield
