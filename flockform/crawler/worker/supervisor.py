"""Process supervisor: one worker process per device, restarted on crashes.

``run_supervisor`` spawns exactly one ``runner.run`` process per CUDA device (or a
single CPU process), watches the queue in PostgreSQL, restarts crashed workers up
to ``workers.max_attempts`` times and stops once every process task is finished.

Each worker already overlaps downloads, CPU work and persistence with its GPU
stage (see ``stages.py``), so one model owner per GPU keeps the GPU busy without
loading duplicate model copies.
"""

import multiprocessing as mp
import time

from .. import db
from ..config import Config
from .runner import run


def run_supervisor(area_id, device_override: str | None = None) -> None:
    """Run workers for a mapped area until its process tasks are all finished.

    ``device_override`` (``cpu``, ``cuda`` or ``auto``) replaces the area's saved
    ``workers.device`` policy for this run only, e.g. to run a CUDA area on a CPU host.
    """
    import torch

    with db.connect() as conn:
        row = conn.execute("SELECT config,status FROM crawler.areas WHERE id=%s", (area_id,)).fetchone()
        if not row or row["status"] != "ready":
            raise RuntimeError("Complete mapping first")
        config = Config.model_validate(row["config"])
    policy = device_override or config.workers.device
    cuda = policy != "cpu" and torch.cuda.is_available()
    if policy == "cuda" and not cuda:
        raise RuntimeError("CUDA requested but unavailable")
    devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] if cuda else ["cpu"]
    ctx = mp.get_context("spawn")
    processes = {d: [] for d in devices}
    failures_seen = set()
    restarts = {d: 0 for d in devices}
    finished = False

    def spawn(device):
        process = ctx.Process(target=run, args=(area_id, None, device))
        process.start()
        processes[device].append(process)

    for device in devices:
        spawn(device)
    try:
        while True:
            time.sleep(30)
            with db.connect() as conn:
                outstanding = conn.execute(
                    "SELECT count(*) AS n FROM crawler.tasks WHERE area_id=%s AND kind='process' AND status IN ('ready','retry','leased')",
                    (area_id,),
                ).fetchone()["n"]
            if not outstanding:
                finished = True
                break
            for device in devices:
                for process in processes[device]:
                    if (
                        not process.is_alive()
                        and process.exitcode not in (0, None)
                        and process.pid not in failures_seen
                    ):
                        failures_seen.add(process.pid)
                        restarts[device] += 1
                        if restarts[device] >= config.workers.max_attempts:
                            raise RuntimeError(
                                "Worker repeatedly exited before completing work; queued tasks are preserved. Check model access, GPU setup and database connectivity"
                            )
            if not any(p.is_alive() for group in processes.values() for p in group):
                if not outstanding:
                    break
                for device in devices:
                    spawn(device)
    except KeyboardInterrupt:
        pass
    finally:
        for group in processes.values():
            for process in group:
                if process.is_alive():
                    process.terminate()
            for process in group:
                process.join(timeout=90)
                if process.is_alive():
                    process.kill()
                    process.join(timeout=10)
    failures = [p.exitcode for group in processes.values() for p in group if p.exitcode not in (0, None)]
    if failures and not finished:
        raise RuntimeError("A worker exited unexpectedly. Leased tasks remain recoverable in PostgreSQL")
