"""Bounded image-stage pump: one GPU owner, asynchronous CPU/I/O lanes.

This is the scheduler behind ``runner.run``. Each admitted image is a
generator ("steps"). Every ``yield`` names the stage it will run next, which
decides where that step executes:

- GPU stages (``GPU_STAGES``) run on the caller's thread, one at a time, so a
  single owner uses the models and no replicas are created.
- I/O stages (downloads, lookups, source reads) run on a small thread pool.
- ``persist`` runs on its own pool so slow commits never starve downloads.
- Anything else is CPU work on a third pool.

A generator returns True only after a durable completion. No generator is
advanced concurrently or by two owners. An optional ``adaptive.Controller``
adjusts capacity and per-lane limits while the pump runs.

Capacity counts only images that still need the GPU or are being prepared or
post-processed. Images in the ``persist`` lane (running or waiting for a
writer) hold only encoded crops/masks and live in a separate **commit buffer**:
a slow database fills that buffer instead of the GPU's in-flight slots. The
buffer is full once ``max_persist_backlog`` commits wait for a writer (without a
controller: ``2 * persistence_threads``); then admission stops, as before.

GPU-thread accounting (``metrics()`` and the return value):

- ``gpu_busy_seconds``: cumulative wall time the owner thread spent in GPU stages.
- ``gpu_busy_fraction``: ``gpu_busy_seconds / pump_elapsed_seconds`` over the
  whole pump lifetime (not a rolling window), 0..1.
- ``gpu_idle_seconds``: cumulative seconds the owner thread waited, by cause:
  ``starved_upstream`` (an image is on its way to the GPU, or a claim is in
  flight), ``blocked_on_persist`` (nothing is on its way while images sit in the
  commit buffer) and ``no_work`` (neither). Loop bookkeeping is in none of them.
"""

import logging
import sys
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import nullcontext

from .adaptive import backlog

GPU_STAGES = {"setup", "detect", "segment"}
IO_STAGES = {"start", "download", "lookup", "source", "persist"}
IDLE_CAUSES = ("starved_upstream", "blocked_on_persist", "no_work")


def advance(steps):
    """Run one step; return ``(next_stage, finished, return_value)``."""
    try:
        return next(steps), False, None
    except StopIteration as done:
        return None, True, done.value


def pump(
    next_job,
    *,
    capacity,
    cpu_threads,
    io_threads,
    idle_seconds,
    stop,
    limit=0,
    gpu_context=nullcontext,
    metrics=lambda value: None,
    controller=None,
    persistence_threads=2,
) -> dict:
    """Claim off-thread, prioritize ready segmentation, drain on graceful stop.

    Capacity bounds admitted images that are not yet in the commit buffer
    (downloads, GPU and CPU stages); the commit buffer is bounded separately.
    ``limit`` still counts every admitted image. GPU work runs only on the
    caller's thread. Fatal errors join running steps before closing image
    generators (which release their leases).
    """
    active = set()  # every admitted image generator, whatever lane it is in
    futures = {}  # in-flight pool future -> (steps, stage, lane)
    gpu_ready = deque()  # (steps, stage) waiting for the GPU owner thread
    claim = None  # pending future from next_job, at most one at a time
    completed = 0
    started = last_work = time.monotonic()
    next_claim = 0.0  # back off briefly after an empty claim
    totals = {}  # stage -> cumulative seconds
    waiting_lanes = {lane: deque() for lane in ("cpu", "io", "persist")}
    sample_start = started
    starved_seconds = 0.0  # controller signal: GPU idle that more capacity could fill
    gpu_busy = 0.0  # cumulative seconds in GPU stages on this thread
    gpu_idle = dict.fromkeys(IDLE_CAUSES, 0.0)  # cumulative idle seconds by cause
    # Without a controller, let each writer have two commits queued behind it:
    # enough to keep writers busy across one commit's latency, small in memory.
    default_buffer = 2 * persistence_threads
    cpu = ThreadPoolExecutor(max_workers=cpu_threads, thread_name_prefix="image-cpu")
    io = ThreadPoolExecutor(max_workers=io_threads, thread_name_prefix="image-io")
    persistence = ThreadPoolExecutor(max_workers=persistence_threads, thread_name_prefix="image-persist")
    # A single thread claims tasks so the DB round trip never blocks the GPU owner.
    control = ThreadPoolExecutor(max_workers=1, thread_name_prefix="queue-control")

    def schedule(steps, stage):
        """Queue ``steps`` for the lane that runs ``stage``."""
        if stage in GPU_STAGES:
            gpu_ready.append((steps, stage))
        else:
            lane = "persist" if stage == "persist" else "io" if stage in IO_STAGES else "cpu"
            waiting_lanes[lane].append((steps, stage))

    def queues():
        """Snapshot queue depths per lane, used for admission and metrics."""
        stages = [stage for _, stage, _ in futures.values()]
        stages += [stage for queue in waiting_lanes.values() for _, stage in queue]
        counts = {
            lane: len(waiting_lanes[lane]) + sum(tag == lane for _, _, tag in futures.values())
            for lane in waiting_lanes
        }
        return dict(
            counts,
            gpu=len(gpu_ready),
            upstream=sum(s not in {"finish", "persist"} for s in stages),
            cpu_waiting=len(waiting_lanes["cpu"]),
            io_waiting=len(waiting_lanes["io"]),
            persist_waiting=len(waiting_lanes["persist"]),
        )

    def dispatch():
        """Submit waiting steps to their pools, up to each lane's current limit."""
        limits = dict(
            cpu=controller.cpu_limit if controller else cpu_threads,
            io=controller.io_limit if controller else io_threads,
            persist=controller.persist_limit if controller else persistence_threads,
        )
        pools = (("cpu", cpu), ("io", io), ("persist", persistence))
        for lane, pool in pools:
            running = sum(tag == lane for _, _, tag in futures.values())
            while waiting_lanes[lane] and running < limits[lane]:
                steps, stage = waiting_lanes[lane].popleft()
                futures[pool.submit(timed_advance, steps, stage)] = steps, stage, lane
                running += 1

    def commit_buffer_full(pressure):
        """Whether enough commits wait for a writer that admission must stop."""
        if controller:
            return controller.commit_buffer_full(pressure)
        return backlog(pressure, "persist") >= default_buffer

    def gpu_stats():
        elapsed = time.monotonic() - started
        return dict(
            gpu_busy_seconds=gpu_busy,
            gpu_busy_fraction=min(1.0, gpu_busy / elapsed) if elapsed > 0 else 0.0,
            gpu_idle_seconds=dict(gpu_idle),
            pump_elapsed_seconds=elapsed,
        )

    def timed_advance(steps, stage):
        step_started = time.monotonic()
        result = advance(steps)
        return result, time.monotonic() - step_started

    def received(steps, stage, outcome):
        """Record a finished step and route the image to its next stage."""
        nonlocal completed, last_work
        (following, done, value), seconds = outcome
        totals[stage] = totals.get(stage, 0.0) + seconds
        last_work = time.monotonic()
        if done:
            active.remove(steps)
            completed += int(bool(value))
        else:
            schedule(steps, following)

    try:
        while True:
            # Snapshot before GPU dispatch so finished downloads/commits never
            # wait for another database round trip on the GPU owner thread.
            for future in list(futures):
                if future.done():
                    steps, stage, _ = futures.pop(future)
                    received(steps, stage, future.result())
            if claim is not None and claim.done():
                steps = claim.result()
                claim = None
                if steps is not None:
                    active.add(steps)
                    schedule(steps, "start")
                    last_work = time.monotonic()
                else:
                    next_claim = time.monotonic() + 0.5
            pressure = queues()
            buffer_full = commit_buffer_full(pressure)
            # Images in the persist lane are in the commit buffer, not GPU slots.
            slots = len(active) - pressure["persist"] + int(claim is not None)
            admitted = len(active) + int(claim is not None)
            now = time.monotonic()
            starvation = starved_seconds / max(0.001, now - sample_start)
            if controller and controller.update(pressure, starvation=starvation, completed=completed):
                sample_start, starved_seconds = now, 0.0
            current_capacity = controller.capacity if controller else capacity
            if (
                claim is None
                and not stop.is_set()
                and slots < current_capacity
                and not buffer_full
                and (controller is None or controller.admit(pressure))
                and (not limit or completed + admitted < limit)
                and time.monotonic() >= next_claim
            ):
                claim = control.submit(next_job)
            dispatch()
            limits = controller.snapshot() if controller else dict(pipeline_capacity=capacity)
            if controller:
                limits["admission_paused"] = not controller.admit(pressure)
            metrics(
                dict(
                    pending=len(active),
                    prefetched=sum(s == "segment" for _, s in gpu_ready),
                    gpu_ready=len(gpu_ready),
                    cpu_io_pending=sum(pressure[k] for k in waiting_lanes),
                    stage_queues=pressure,
                    completed=completed,
                    stage_seconds=dict(totals),
                    commit_buffer=pressure["persist"],
                    commit_buffer_full=buffer_full,
                    **gpu_stats(),
                    **limits,
                )
            )
            if gpu_ready:
                # Finish native crops already in memory before admitting more
                # detector results, while still allowing source I/O to overlap.
                item = next((x for x in gpu_ready if x[1] == "segment"), gpu_ready[0])
                gpu_ready.remove(item)
                steps, stage = item
                busy_started = time.monotonic()
                try:
                    with gpu_context():
                        received(steps, stage, timed_advance(steps, stage))
                finally:
                    gpu_busy += time.monotonic() - busy_started
                continue
            if not active and claim is None:
                if stop.is_set() or (limit and completed >= limit):
                    break
                if time.monotonic() - last_work >= idle_seconds:
                    break
            # gpu_ready is empty here: classify why the GPU is about to wait.
            if pressure["upstream"] or claim is not None:
                cause = "starved_upstream"
            elif pressure["persist"]:
                cause = "blocked_on_persist"
            else:
                cause = "no_work"
            waiting = list(futures) + ([claim] if claim is not None else [])
            wait_started = time.monotonic()
            if waiting:
                wait(waiting, timeout=0.05, return_when=FIRST_COMPLETED)
            else:
                stop.wait(0.05)
            idle = time.monotonic() - wait_started
            gpu_idle[cause] += idle
            # Waiting on commits is starvation only while the buffer could still
            # take more images; a full buffer is database-bound, not input-bound.
            if cause == "starved_upstream" or (cause == "blocked_on_persist" and not buffer_full):
                starved_seconds += idle
        return dict(
            completed=completed,
            stage_seconds=totals,
            elapsed_seconds=time.monotonic() - started,
            gpu_owner_seconds=sum(totals.get(stage, 0.0) for stage in GPU_STAGES),
            **gpu_stats(),
        )
    finally:
        already_failing = sys.exc_info()[0] is not None
        # Never close an executing generator or return a borrowed connection
        # while one of its stages is still using it.
        control.shutdown(wait=True)
        cpu.shutdown(wait=True)
        io.shutdown(wait=True)
        persistence.shutdown(wait=True)
        if claim is not None and claim.done() and not claim.cancelled():
            try:
                unstarted = claim.result()
                if unstarted is not None:
                    active.add(unstarted)
            except Exception:
                pass
        cleanup_error = None
        for steps in active:
            try:
                steps.close()
            except Exception as error:
                cleanup_error = cleanup_error or error
                logging.exception("Unable to fully release an interrupted image")
        if cleanup_error is not None and not already_failing:
            raise cleanup_error
