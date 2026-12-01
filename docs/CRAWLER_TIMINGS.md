# Simple pipeline timing run (Camber or Colab)

Opt-in timers, no profiling services or new dependencies. Uses the same queue,
models, settings, leases and fenced commits. Does not reset/reprocess completed
tasks, buffer results locally, change concurrency or add CUDA synchronizations.
No library files are modified. Timing wrappers are applied only inside this
worker process and removed on exit; extraction settings are unchanged.

## 1. Update the running source, not the dependencies

1. If setup refuses to proceed because a worker is running, execute the shutdown
   portion at the top of the timing start cell first, then rerun setup. Do not
   force-clear leases.
2. Upload the rebuilt `test-results/camber-worker-source.zip` to the same place
   as before. Run your guide's setup cell with dependency installation disabled
   for an existing healthy environment. A genuinely new Colab VM still needs its
   normal first installation.
3. No remapping, baseline ZIP or change to saved area settings.

## 2. Run a timing sample

The only new worker arguments are **`--timings --timings-every 100`**.
Optional transport optimizations can now be tested individually using `IO_MODE`
in the start cell below; see [IO_OPTIMIZATIONS.md](IO_OPTIMIZATIONS.md). Leave
`IO_MODE = 'baseline'` for the unchanged reference path.
Keep your previous scheduling-profile flag if you used a custom profile; otherwise
you would be comparing different concurrency settings. Do not tune scheduling
while collecting the initial baseline.

Here is a complete replacement start cell after the normal setup cell. It works
with the `state`, `env`, `command` and `AREA_ID` variables from either notebook.
It processes **300 additional tasks**, providing three reporting windows. At
0.4 photos/s this takes about 12.5 minutes plus setup/drain time; actual duration
depends on inputs and infrastructure. This isn't an API/spending cap.

When the notebook's current `worker` is still running, this cell requests a
graceful stop and waits up to five minutes for in-flight work to drain/save.
Timeout aborts the cell: **no force-kill and no second worker**. If notebook
variables were lost and a matching worker remains, the process check refuses to
start; use the recovery monitor to identify and stop that process first. This
cell does not stop workers on other nodes or supervisors.

```python
from datetime import datetime, timezone
from pathlib import Path
import subprocess

# Gracefully replace the current notebook worker, not force-kill it.
if 'worker' in globals() and worker.poll() is None:
    assert AREA_ID in worker.args, 'Current worker belongs to a different area. Stop here.'
    print('Requesting graceful shutdown; waiting for in-flight saves...', flush=True)
    worker.terminate()  # SIGTERM: stop new claims, drain current work.
    try:
        worker.wait(timeout=300)
    except subprocess.TimeoutExpired:
        raise RuntimeError(
            'Worker is still draining. No new worker started. '
            'Check its logs and retry this cell after it exits.'
        ) from None
    print('Previous worker exited. Starting the timing run next.', flush=True)

# Refuse duplicate workers if notebook variables were lost or a supervisor respawned one.
processes = subprocess.run(
    ['ps', '-eo', 'pid=,args='], capture_output=True, text=True,
    check=True, timeout=15,
)
assert not any(
    AREA_ID in line and 'worker' in line and '--device' in line
    for line in processes.stdout.splitlines()
), 'Another matching worker is running. Use the recovery monitor to stop it first.'

subprocess.run(
    [state['python'], '-u', '-c',
     "import torch; assert torch.cuda.is_available(), 'No usable CUDA GPU'; "
     "print('GPU:', torch.cuda.get_device_name(0), flush=True)"],
    cwd=state['project'], env=env, check=True, timeout=120,
)

PHOTO_LIMIT = 300  # Use 0 instead to keep processing all remaining tasks.
IO_MODE = 'baseline'  # 'rate' = atomic limiter, 'writes' = pipelines, 'all' = both.
arguments = [
    'worker', '--area', AREA_ID, '--device', 'cuda',
    '--limit', str(PHOTO_LIMIT), '--timings', '--timings-every', '100',
]
arguments += {
    'baseline': [],
    'rate': ['--optimize-rate-limit'],
    'writes': ['--pipeline-writes'],
    'all': ['--optimize-io'],
}[IO_MODE]
# If your previous start cell used a custom scheduling profile, keep it here:
# arguments += ['--scheduling-profile', '/absolute/path/to/schedule-10.yaml']

stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
log_path = Path(state['log']).with_name(f'timings-{stamp}.log')
with log_path.open('a', encoding='utf-8') as log:
    log.write(f'--- Timing run: area={AREA_ID}, limit={PHOTO_LIMIT}, io={IO_MODE} ---\n')
    log.flush()
    worker = subprocess.Popen(
        command(state, *arguments), cwd=state['project'],
        env={**env, 'PYTHONUNBUFFERED': '1'},
        stdout=log, stderr=subprocess.STDOUT,
    )

# Also lets the Colab recovery-safe monitor locate this run after variable loss.
helper['atomic_json'](
    Path(state['env_file']).parent / 'colab-run.json',
    {'pid': worker.pid, 'area_id': AREA_ID, 'log': str(log_path)},
)
print('Timing worker PID:', worker.pid)
print('Log:', log_path)
```

Equivalent CLI on an already prepared machine:

```text
graffiti worker --area de9303ac538eb70b02929f26876775300bb61aab0e31c721e1f3595ca4bf3037 --device cuda --limit 300 --timings --timings-every 100
```

## 3. View the results

- Run the existing notebook monitor. Logs contain `[TIMINGS]` tables after every
  100 acknowledged tasks and a final partial window on orderly exit.
- Restart the laptop `watch_progress.cmd`. It displays selected average/p95 rows
  from the most recent summary published in the worker heartbeat. Allow the next
  heartbeat (normally within 15 seconds). The final partial window is printed in
  the log; it may not reach a heartbeat if the worker has already stopped.
- To read just the timing blocks in a notebook:

```python
from collections import deque

with log_path.open(encoding='utf-8', errors='replace') as stream:
    tail = list(deque(stream, maxlen=30000))
starts = [i for i, line in enumerate(tail) if line.startswith('[TIMINGS]')]
if starts:
    for line in tail[starts[-1]:]:
        print(line, end='')
else:
    print('No summary yet. Wait for 100 acknowledged tasks or an orderly exit.')
```

Copy the timing table back for analysis. The table contains aggregate durations,
not SQL text/parameters, credentials, photos or source URLs. Normal application
logs can contain image IDs; review logs before sharing them publicly.

## What the rows mean

| Row | Measures |
| --- | --- |
| `download.thumbnail` / `.original` | Download path wall time, including API lookup/pacing/retries where applicable. |
| `input.decode_quality` | Thumbnail decoding/verification and input quality check. |
| `stage.prepare` | Shared image decoding and preprocessing. |
| `stage.detect` / `.segment` | Detector / CLIP + segmentation stage host wall time, including work inside those stages. |
| `stage.lookup` | Shared cache lookup stage. |
| `persist.total` | Complete persistence call, including nested operations below. |
| `persist.photo_registration` | Original-reference/photo/source registration. |
| `persist.mask_save` | Shared extraction/mask saving, including its SQL and nested transaction. |
| `persist.duplicate_features` / `.duplicate_compare` | CPU feature extraction / per-neighbour comparison. |
| `persist.duplicate_review` | Neighbour selection, area lock roundtrip, comparisons and review writes. |
| `sql.persist.read` / `.write` | SQL execute wall time during persistence. |
| `sql.persist.crop_write` / `.mask_write` | Crop/mask SQL execution including transfer; per statement/batch, not per crop. |
| `sql.persist.lock_roundtrip` | Lock-bearing SQL call, including network/server/lock wait—not isolated lock-wait time. |
| `sql.persist.commit_or_release` | Transaction context exit: outer commit or nested savepoint release. |
| `queue.detect` / `.segment` / `.persist` | Time from stage readiness until that stage actually starts. |
| `photo.admitted_to_release` | Photo wall time after claim through completion/cleanup, including stage queue waits. |

Each table reports calls, mean, p95 and total seconds **within its reporting
window**. Memory is bounded: p95 uses at most the last 4,096 observations per row
in that window; mean/count/total cover all observations. Windows can include
operations from photos still in flight. Failed operations are included.

**Do not sum rows:** stage, function and SQL timings nest and images overlap.
SQL timings include network/server/transfer time; they do not isolate server CPU
or Python result-decoding time. With write pipelines enabled, individual execute
timers may measure enqueue time; responses/errors are drained at fetch/transaction
or pipeline exit. Compare the complete `persist.total`, photo-registration/mask-save
and queue timings, not just individual SQL execute times. No GPU synchronization is added, so GPU rows
are **not** precise kernel execution measurements. Acknowledged task counts follow
the existing worker counter (including quality rejection or compatible reuse),
not necessarily images with fresh inference. The first window can include cold
model setup/download time in its elapsed time; compare later steady-state windows.

No controlled GPU overhead benchmark or live inference acceptance has been run
for this feature. Use the short sample first. An abrupt node loss can lose the
latest unreported timings, but cannot turn uncommitted results into completed
tasks; ordinary retry/reuse guarantees remain in force.
