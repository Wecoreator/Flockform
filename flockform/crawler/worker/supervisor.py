"""Process supervisor: starts workers per device and restarts or scales them.

``run_supervisor`` spawns one ``runner.run`` process per device, watches the
queue and worker heartbeats in PostgreSQL, restarts crashed workers up to a
limit, and (only for non-staged workers) adds GPU processes when telemetry
shows spare memory and idle GPU time. Concurrency is measured, never assumed:
no unbounded model copies and no promise of 100% utilization.
"""

import multiprocessing as mp
import time

from .. import db
from ..config import Config
from .runner import run


def should_scale(metrics, processes, max_processes, memory_fraction) -> bool:
    """Decide whether to start another GPU process from worker heartbeat metrics."""
    # Staged workers already overlap CPU/I/O with one GPU model owner. Do not
    # interpret bursty utilization as permission to replicate all models again.
    if any(m.get("pipeline_capacity") for m in metrics):
        return False
    if not metrics or processes >= max_processes:
        return False
    usable = [m for m in metrics if "gpu_utilization" in m and m.get("model_peak_bytes", 0) > 0]
    if len(usable) < processes or any(time.time() - m.get("oom_at", 0) < 300 for m in metrics):
        return False
    first = usable[0]
    peak_bytes = max(m["model_peak_bytes"] for m in usable)
    # Leave 50% headroom over the largest observed model peak.
    memory_ok = first["gpu_free_bytes"] - peak_bytes * 1.5 > first["gpu_total_bytes"] * (1 - memory_fraction)
    # Ready downloads must exist before interpreting idle GPU time as room for
    # model replicas. No telemetry means one worker, never guess-and-OOM.
    return (
        memory_ok
        and sum(m.get("prefetched", 0) for m in metrics) >= processes * 2
        and sum(m["gpu_utilization"] for m in usable) / len(usable) < 70
    )


def run_supervisor(area_id) -> None:
    """Run workers for a mapped area until its process tasks are all finished."""
    import psutil
    import torch

    with db.connect() as conn:
        row = conn.execute("SELECT config,status FROM crawler.areas WHERE id=%s", (area_id,)).fetchone()
        if not row or row["status"] != "ready":
            raise RuntimeError("Complete mapping first")
        config = Config.model_validate(row["config"])
    cuda = config.workers.device != "cpu" and torch.cuda.is_available()
    if config.workers.device == "cuda" and not cuda:
        raise RuntimeError("CUDA requested but unavailable")
    devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] if cuda else ["cpu"]
    ctx = mp.get_context("spawn")
    processes = {d: [] for d in devices}
    last_spawn = {d: 0.0 for d in devices}
    failures_seen = set()
    restarts = {d: 0 for d in devices}
    finished = False

    def spawn(device):
        process = ctx.Process(target=run, args=(area_id, None, device))
        process.start()
        processes[device].append(process)
        last_spawn[device] = time.monotonic()

    for device in devices:
        spawn(device)
    try:
        while True:
            time.sleep(30)
            with db.connect() as conn:
                workers = conn.execute(
                    "SELECT device,metrics FROM crawler.workers WHERE area_id=%s AND heartbeat_at>now()-interval '45 seconds'",
                    (area_id,),
                ).fetchall()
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
            for device in devices:
                alive = [p for p in processes[device] if p.is_alive()]
                metrics = [r["metrics"] for r in workers if r["device"] == device]
                if (
                    device.startswith("cuda")
                    and time.monotonic() - last_spawn[device] > 60
                    and psutil.cpu_percent() < 90
                    and should_scale(
                        metrics, len(alive), config.workers.max_gpu_processes, config.workers.gpu_memory_fraction
                    )
                ):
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
