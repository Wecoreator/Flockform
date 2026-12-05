# Timing a crawler worker

An opt-in way to see where a worker spends its time: bounded timers around the existing stages,
downloads and SQL calls. It needs no profiling service and no extra dependency. It uses the same
queue, models, settings, leases and fenced commits, does not reprocess finished tasks, does not
change concurrency and adds no CUDA synchronisation. The timing wrappers live only inside the one
worker process and are removed when it exits; extraction settings are unchanged.

Read [CRAWLER.md](CRAWLER.md) for the worker pipeline these numbers describe, and
[CRAWLER_DEPLOYMENT.md](CRAWLER_DEPLOYMENT.md) for starting and updating workers.

## 1. Update the running source, not the dependencies

Skip this if the worker already runs the code you want to measure.

1. Stop the current worker gracefully. It finishes and saves in-flight work; the command waits up
   to five minutes and never force-kills. Do not force-clear leases.

   ```bash
   python3 host_setup.py stop
   ```

2. Build a fresh bundle on your machine (`python deploy/build_bundle.py`), copy it to the worker
   host and prepare it **without** `--install-dependencies` for an existing healthy environment. A
   genuinely new host still needs its normal first installation.

   ```bash
   python3 host_setup.py prepare --bundle crawler-bundle.zip
   ```

3. No remapping and no change to the saved area settings is needed.

With Docker, rebuild the image instead and restart the `worker` service. See
[Updating a running host](CRAWLER_DEPLOYMENT.md#6-updating-a-running-host).

## 2. Run a timing sample

The worker flags are **`--timings --timings-every 100`**. Optional transport optimisations can be
compared one at a time with `--optimize-rate-limit`, `--pipeline-writes` or `--optimize-io` (both);
see [CRAWLER.md](CRAWLER.md#9-scheduling-and-performance). Leave them off for the reference path.
If you normally use a scheduling profile (`--scheduling-profile`), keep using the same one;
otherwise you would be comparing different concurrency settings. Do not tune scheduling while you
collect the first baseline.

This processes **300 additional tasks**, which gives three reporting windows. At 0.4 photos/s that
takes about 12.5 minutes plus setup and drain time; the real duration depends on the inputs and
the infrastructure. `--limit` is not an API or spending cap. Use `0` instead of `300` to keep
processing all remaining tasks.

```bash
python3 host_setup.py start --area AREA_ID --device cuda -- --limit 300 --timings --timings-every 100
```

`start` refuses to launch a second worker on the same host and does not stop workers on other hosts.
Output goes to `.runtime/worker.log` under the host root.

Where the package is installed directly (or in a container), run the CLI itself:

```bash
flockform-crawl worker --area AREA_ID --device cuda --limit 300 --timings --timings-every 100
```

## 3. View the results

- Run `python3 host_setup.py status --area AREA_ID`, or `flockform-crawl monitor` from any machine with
  read-only database access. The log contains a `[TIMINGS]` table after every 100 acknowledged tasks
  and a final partial window on an orderly exit.
- The monitor shows selected average and p95 rows from the most recent summary that the worker
  published in its heartbeat. Allow the next heartbeat (normally within 15 seconds). The final
  partial window is printed in the log; it may not reach a heartbeat if the worker has already
  stopped.
- To print only the latest timing block from the worker log:

  ```bash
  start=$(grep -n '^\[TIMINGS\]' .runtime/worker.log | tail -1 | cut -d: -f1)
  [ -n "$start" ] && tail -n +"$start" .runtime/worker.log || echo 'No summary yet. Wait for 100 acknowledged tasks or an orderly exit.'
  ```

Copy the table back for analysis. It contains aggregate durations only: no SQL text or
parameters, credentials, photos or source URLs. Normal application logs can contain image ids;
review them before sharing them publicly.

## What the rows mean

| Row | Measures |
| --- | --- |
| `db.connect` | Opening a database connection. |
| `task.claim` | One claim of a batch of tasks on the queue-control thread, including its transaction. |
| `download.thumbnail` / `download.original` | Download wall time for the analysis image and the original, including API lookup, rate-limit pacing and retries. |
| `stage.<name>` | Wall time of one step of a photo in the named stage, including work nested inside it. I/O stages: `start`, `download`, `lookup`, `source`, `persist`. GPU owner stages: `setup`, `detect`, `segment`. CPU stages use the pipeline's own step names. |
| `queue.<name>` | Time from a stage becoming ready until it actually starts, that is, waiting for a free worker thread or the GPU thread. |
| `gpu.busy_fraction` | Share of wall time the GPU owner thread spent running GPU steps, from 0 to 1. |
| `gpu.idle.<cause>` | Seconds the GPU owner thread idled, by cause: `starved_upstream` (waiting for downloads or CPU work), `blocked_on_persist` (no image is on its way to the GPU, only commits to the database are in flight), `no_work` (nothing to do). |
| `sql.<stage>.read` / `.write` | SQL execute time for reads and for other writes while that stage was active. |
| `sql.<stage>.crop_write` / `.mask_write` | Writes to `crawler.crops` and `graffiti_tags`, including data transfer; per statement or batch, not per crop. |
| `sql.<stage>.lock_roundtrip` | A call that takes a lock (advisory lock, `FOR UPDATE`, `FOR SHARE`): network, server and lock wait together, not isolated lock-wait time. |
| `sql.<stage>.transaction_begin` / `.commit_or_release` / `.rollback_or_release` | Transaction boundaries: begin, and the outer commit or nested savepoint release or rollback. |
| `photo.admitted_to_release` | Photo wall time from being claimed to completion and cleanup, including all queue waits. |

Each table reports calls, mean, p95 and total seconds **within its reporting window**. Memory is
bounded: p95 uses at most the last 4,096 observations per row in that window, while mean, count and
total cover all observations. A window can include operations from photos still in flight. Failed
operations are included.

**Do not sum rows.** Stage, function and SQL timings nest, and images overlap. SQL timings include
network, server and transfer time; they do not isolate server CPU or Python result-decoding time.
With `--pipeline-writes`, individual execute timers can measure just the enqueue; the responses
and errors are drained at the next fetch or at transaction or pipeline exit. Compare
`stage.persist`, `photo.admitted_to_release` and the queue waits rather than single SQL rows.

No GPU synchronisation is added, so GPU rows are **not** kernel execution times. The count of
acknowledged tasks follows the worker counter, which includes quality rejections and compatible
reuse, so it is not necessarily the number of images with fresh inference. The first window can
include cold model setup and download time; compare later steady-state windows.

A common reading: a high `queue.persist` and `stage.persist` with an idle GPU means the worker is
waiting for the database (see the performance notes in [CRAWLER.md](CRAWLER.md#9-scheduling-and-performance)).

Read `gpu.busy_fraction` together with the idle split. A high `gpu.idle.blocked_on_persist` means the
worker is database-bound: the GPU has finished its images and waits for commits. A high `gpu.idle.starved_upstream` means
downloads or CPU work are behind the GPU. For a remote database, use `areas/schedules/fast.yaml`
(more persistence workers and a larger commit backlog), and put the database near the GPU where possible.

No controlled GPU overhead benchmark exists for this feature, so start with the short sample. An
abrupt node loss can lose the latest unreported timings, but it cannot turn uncommitted results into
completed tasks; the usual retry and reuse guarantees stay in force.
