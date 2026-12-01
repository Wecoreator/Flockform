"""Console timing for single operations alongside tqdm's multi-item progress."""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from time import perf_counter


@contextmanager
def timed_action(logger: logging.Logger, name: str) -> Iterator[None]:
    logger.info("Starting %s", name)
    started = perf_counter()
    try:
        yield
    except Exception:
        logger.error("Failed %s after %.1fs", name, perf_counter() - started)
        raise
    else:
        logger.info("Finished %s in %.1fs", name, perf_counter() - started)
