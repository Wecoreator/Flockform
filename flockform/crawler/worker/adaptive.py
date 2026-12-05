"""Conservative additive-increase/multiplicative-decrease admission control.

The ``Controller`` is consulted by ``stages.pump`` to decide how many images may
be in flight and how many threads each CPU/I/O/persistence lane may use. It
grows slowly while the GPU is starved of input and shrinks quickly on memory,
CPU, API-throttle or database pressure.

It never scales GPU model replicas. Missing resource telemetry disables growth;
backpressure and hard maxima apply independently of the sampling cooldown.
"""

import logging
import time
from collections.abc import Callable
from pathlib import Path


class Resources:
    """Sample memory and CPU, honouring container (cgroup v1/v2) limits.

    Calling an instance returns a dict of metrics, or ``{}`` when sampling
    fails, which the controller treats as "telemetry unavailable".
    """

    def __init__(self, root: Path = Path("/sys/fs/cgroup")):
        import psutil

        self.psutil = psutil
        self.process = psutil.Process()
        self.root = Path(root)
        self.previous = None

    def read(self, name: str) -> str | None:
        """Return a stripped cgroup file, or None if it does not exist."""
        try:
            return (self.root / name).read_text().strip()
        except OSError:
            return None

    def _memory(self) -> tuple[int, int]:
        """Return (total, available) bytes, capped by any cgroup limit."""
        memory = self.psutil.virtual_memory()
        total, available = memory.total, memory.available
        limit, current = self.read("memory.max"), self.read("memory.current")
        if limit and limit != "max" and current:  # cgroup v2
            total = min(total, int(limit))
            available = min(available, max(0, int(limit) - int(current)))
        else:  # cgroup v1
            limit = self.read("memory/memory.limit_in_bytes")
            current = self.read("memory/memory.usage_in_bytes")
            if limit and current and int(limit) < total:
                total = int(limit)
                available = min(available, max(0, total - int(current)))
        return total, available

    def _cpu_count(self) -> float:
        """CPUs usable by this process: affinity and cgroup quota, whichever is lower."""
        cpus = self.psutil.cpu_count() or 1
        try:
            cpus = min(cpus, len(self.process.cpu_affinity()))
        except (AttributeError, OSError):
            pass
        quota = self.read("cpu.max")
        if quota and quota.split()[0] != "max":  # cgroup v2
            amount, period = map(int, quota.split())
            cpus = min(cpus, amount / period)
        elif self.read("cpu/cpu.cfs_quota_us"):  # cgroup v1
            amount = int(self.read("cpu/cpu.cfs_quota_us"))
            period = int(self.read("cpu/cpu.cfs_period_us"))
            if amount > 0:
                cpus = min(cpus, amount / period)
        return cpus

    def _cpu_seconds(self) -> float:
        """Cumulative CPU seconds: the whole cgroup when visible, else this process."""
        cpu_times = self.process.cpu_times()
        usage = cpu_times.user + cpu_times.system
        stat = self.read("cpu.stat")
        if stat and any(line.startswith("usage_usec ") for line in stat.splitlines()):
            usage = int(dict(line.split() for line in stat.splitlines())["usage_usec"]) / 1e6
        elif self.read("cpuacct/cpuacct.usage"):
            usage = int(self.read("cpuacct/cpuacct.usage")) / 1e9
        return usage

    def __call__(self) -> dict:
        try:
            total, available = self._memory()
            cpus = self._cpu_count()
            now = time.monotonic()
            usage = self._cpu_seconds()
            cpu = None
            if self.previous is not None:
                elapsed = now - self.previous[0]
                if elapsed > 0:
                    cpu = max(0.0, min(100.0, 100 * (usage - self.previous[1]) / elapsed / max(0.01, cpus)))
            self.previous = now, usage
            return dict(
                memory_total=total,
                memory_available=available,
                memory_fraction=1 - available / max(1, total),
                cpu_percent=cpu,
                process_rss=self.process.memory_info().rss,
            )
        except Exception:
            return {}  # Fail closed for scaling, not for the worker itself.


def backlog(queues, lane):
    """Work WAITING for a lane, not work already running in it.

    Running work is bounded by that lane's own thread limit. Counting it here
    made e.g. 8 persistence writers pause admission once 4 commits were merely
    running.
    """
    return queues.get(f"{lane}_waiting", 0)


class Controller:
    """Decides pipeline capacity and per-lane thread limits from live pressure."""

    def __init__(
        self,
        config,
        *,
        initial,
        maximum,
        cpu_max,
        io_max,
        persist_max,
        resources=None,
        health: Callable[[], dict] = dict,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.cfg = config
        self.clock = clock
        self.minimum = min(config.min_inflight, maximum)
        self.maximum = max(self.minimum, min(config.max_inflight, maximum))
        self.capacity = min(self.maximum, max(self.minimum, initial))
        self.cpu_max = cpu_max
        self.io_max = io_max
        self.persist_max = persist_max
        # Start small on CPU/I/O and let starvation earn more threads.
        self.cpu_limit = min(2, cpu_max)
        self.io_limit = min(4, io_max)
        self.persist_limit = persist_max
        self.resources = resources or Resources()
        self.health = health
        self.last_sample = clock()
        self.last_change = self.last_sample
        self.last_completed = 0
        self.last_health = health()
        self.smoothed = {}
        self.last_resources = self.resources()
        self.pressure = "memory_fraction" in self.last_resources and (
            self.last_resources["memory_fraction"] >= config.max_memory_fraction
            or self.last_resources.get("memory_available", 0) < config.min_available_memory_bytes
        )
        self.reason = "warming_up"
        if self.pressure:
            self.capacity = self.minimum
            self.reason = "memory_pressure"

    def update(self, queues, *, starvation, completed):
        """Re-evaluate limits; return True if a new sample was taken.

        Samples are rate-limited by ``sample_seconds``. ``starvation`` is the
        fraction of time the GPU owner waited for input (``stages.pump`` counts
        waiting on commits only while the commit buffer is not full),
        ``completed`` the running count of finished images.
        """
        now = self.clock()
        if now - self.last_sample < self.cfg.sample_seconds:
            return False
        elapsed = now - self.last_sample
        self.last_sample = now
        resources, health = self.resources(), self.health()
        rate = max(0, completed - self.last_completed) / max(0.001, elapsed)
        self.last_completed = completed
        signals = dict(
            cpu=resources.get("cpu_percent"), starvation=starvation, throughput=rate, gpu_ready=queues.get("gpu", 0)
        )
        for key, value in signals.items():
            if value is not None:
                # Exponential moving average; the first sample seeds it.
                self.smoothed[key] = 0.35 * value + 0.65 * self.smoothed.get(key, value)
        self.last_resources = resources
        errors = max(0, health.get("errors", 0) - self.last_health.get("errors", 0))
        throttles = max(0, health.get("throttles", 0) - self.last_health.get("throttles", 0))
        self.last_health = health
        memory_ok = (
            resources.get("memory_fraction", 1) < self.cfg.max_memory_fraction
            and resources.get("memory_available", 0) >= self.cfg.min_available_memory_bytes
        )
        cpu_ok = self.smoothed.get("cpu", 100) < self.cfg.max_cpu_percent
        memory_known = "memory_fraction" in resources
        memory_pressure = memory_known and not memory_ok
        cpu_pressure = not cpu_ok and "cpu" in self.smoothed
        db_pressure = self.commit_buffer_full(queues)
        if memory_known:
            self.pressure = memory_pressure
        previous = self.capacity, self.cpu_limit, self.io_limit, self.persist_limit
        if memory_pressure:
            self.capacity = max(self.minimum, self.capacity // 2)
            self.io_limit = max(1, self.io_limit // 2)
            self.reason = "memory_pressure"
        elif now - self.last_change < self.cfg.cooldown_seconds:
            self.reason = "cooldown"
            # A recent throttle/error must still prevent new admissions.
            if throttles or errors:
                self.capacity = max(self.minimum, self.capacity // 2)
                self.io_limit = max(1, self.io_limit // 2)
                self.reason = "api_throttle" if throttles else "io_errors"
        elif throttles or errors:
            self.capacity = max(self.minimum, self.capacity // 2)
            self.io_limit = max(1, self.io_limit // 2)
            self.reason = "api_throttle" if throttles else "io_errors"
        elif db_pressure:
            # Do not add database writers in response to a slow database.
            self.capacity = max(self.minimum, self.capacity - 1)
            self.reason = "persistence_backpressure"
        elif cpu_pressure:
            self.capacity = max(self.minimum, self.capacity - 1)
            self.cpu_limit = max(1, self.cpu_limit - 1)
            self.reason = "cpu_pressure"
        elif (
            memory_ok
            and cpu_ok
            and self.smoothed.get("starvation", 0) > 0.15
            and self.smoothed.get("gpu_ready", 0) < self.cfg.target_gpu_ready
            and (
                queues.get("upstream", 0) > 0
                # Idle while commits drain counts only with room in the buffer.
                or (queues.get("persist", 0) > 0 and not db_pressure)
            )
        ):
            self.capacity = min(self.maximum, self.capacity + 1)
            if queues.get("io_waiting", 0):
                self.io_limit = min(self.io_max, self.io_limit + 1)
            if queues.get("cpu_waiting", 0):
                self.cpu_limit = min(self.cpu_max, self.cpu_limit + 1)
            self.reason = "gpu_input_starvation"
        else:
            self.reason = "steady" if memory_ok and cpu_ok else "telemetry_unavailable"
        changed = previous != (self.capacity, self.cpu_limit, self.io_limit, self.persist_limit)
        if changed:
            self.last_change = now
            logging.info(
                "Adaptive limits: images=%d cpu=%d io=%d persist=%d reason=%s",
                self.capacity,
                self.cpu_limit,
                self.io_limit,
                self.persist_limit,
                self.reason,
            )
        return True

    def commit_buffer_full(self, queues) -> bool:
        """Whether ``max_persist_backlog`` commits already wait for a writer.

        Images in the persist lane sit in the pump's commit buffer rather than
        in GPU capacity; once it is full, no new image is admitted.
        """
        return backlog(queues, "persist") >= self.cfg.max_persist_backlog

    def admit(self, queues) -> bool:
        """Whether a new image may be claimed given current backlogs."""
        return (
            not self.pressure
            and not self.commit_buffer_full(queues)
            and backlog(queues, "cpu") < self.cfg.max_cpu_backlog
        )

    def snapshot(self) -> dict:
        """Current limits and last telemetry, for worker heartbeat metrics."""
        return dict(
            adaptive=True,
            pipeline_capacity=self.capacity,
            pipeline_max_capacity=self.maximum,
            cpu_limit=self.cpu_limit,
            io_limit=self.io_limit,
            persistence_limit=self.persist_limit,
            adaptive_reason=self.reason,
            admission_paused=self.pressure,
            resource_sample=dict(self.last_resources),
            smoothed=dict(self.smoothed),
        )
