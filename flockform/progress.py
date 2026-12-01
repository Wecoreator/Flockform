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


class StageProgress:
    """Pair an existing stage bar with start/end timing for each stage."""

    def __init__(self, bar, logger: logging.Logger):
        self.bar = bar
        self.logger = logger
        self.name: str | None = None
        self.started = 0.0
        self.completed = 0

    def set_postfix_str(self, name: str, *, refresh: bool = False) -> None:
        self.name = name
        self.started = perf_counter()
        self.logger.info("Starting force-deform stage: %s (%d/%d)",
                         name, self.completed + 1, self.bar.total)
        self.bar.set_postfix_str(name, refresh=refresh)

    def update(self) -> None:
        self.bar.update()
        self.completed += 1
        self.logger.info("Finished force-deform stage: %s in %.1fs (%d/%d)",
                         self.name, perf_counter() - self.started, self.completed, self.bar.total)
        self.name = None

    def failed(self) -> None:
        if self.name is not None:
            self.logger.error("Failed force-deform stage: %s after %.1fs",
                              self.name, perf_counter() - self.started)
