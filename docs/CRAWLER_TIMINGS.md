# Simple pipeline timing run

Opt-in timers, no profiling services or new dependencies. Uses the same queue,
models, settings, leases and fenced commits. Does not reset/reprocess completed
tasks, buffer results locally, change concurrency or add CUDA synchronizations.
No library files are modified. Timing wrappers are applied only inside this
worker process and removed on exit; extraction settings are unchanged.

## 1. Update the running source, not the dependencies

1. Stop the current worker gracefully so the host can be updated. The worker
   finishes and saves in-flight work; the command waits up to five minutes and
   never force-kills. Do not force-clear leases.

   ```text
   python host_setup.py stop
   ```

2. Build a fresh bundle (`python deploy/build_bundle.py`), copy it to the worker
   host and prepare it **without** `--install-dependencies` for an existing healthy
   environment. A genuinely new host still needs its normal first installation.

   ```text
   python host_setup.py prepare --bundle crawler-bundle.zip
   ```

3. No remapping, baseline ZIP or change to saved area settings.

## 2. Run a timing sample

The only new worker arguments are **`--timings --timings-every 100`**. Optional
transport optimizations can be tested individually with the worker flags
`--optimize-rate-limit` (atomic limiter), `--pipeline-writes` (ordered write
pipelines) or `--optimize-io` (both); see [CRAWLER.md](CRAWLER.md). Leave them
off for the unchanged reference path. Keep your previous scheduling-profile flag
(`--scheduling-profile`) if you used a custom profile; otherwise you would be
comparing different concurrency settings. Do not tune scheduling while
collecting the initial baseline.

This processes **300 additional tasks**, providing three reporting windows. At
0.4 photos/s this takes about 12.5 minutes plus setup/drain time; actual duration
depends on inputs and infrastructure. This is not an API/spending cap. Use `0`
instead of `300` to keep processing all remaining tasks.

```text
python host_setup.py start --area AREA_ID --device cuda -- --limit 300 --timings --timings-every 100
```

`start` refuses to launch a second worker for the same host. It does not stop
workers on other hosts or supervisors. Output goes to `.runtime/worker.log` under
the host root.

Equivalent CLI where the package is installed directly:

```text
flockform-crawl worker --area AREA_ID --device cuda --limit 300 --timings --timings-every 100
```

## 3. View the results

- Run `python host_setup.py status --area AREA_ID`, or `flockform-crawl monitor`
  from any machine with read-only database access. Logs contain `[TIMINGS]`
  tables after every 100 acknowledged tasks and a final partial window on
  orderly exit.
- The monitor displays selected average/p95 rows from the most recent summary
  published in the worker heartbeat. Allow the next heartbeat (normally within
  15 seconds). The final partial window is printed in the log; it may not reach
  a heartbeat if the worker has already stopped.
- To read just the latest timing block from the worker log:

```text
start=$(grep -n '^\[TIMINGS\]' .runtime/worker.log | tail -1 | cut -d: -f1)
[ -n "$start" ] && tail -n +"$start" .runtime/worker.log || echo 'No summary yet. Wait for 100 acknowledged tasks or an orderly exit.'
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
