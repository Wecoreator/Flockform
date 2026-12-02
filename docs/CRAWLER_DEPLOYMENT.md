# Crawler deployment guide

How to run `flockform-crawl` workers on real machines. Read [CRAWLER.md](CRAWLER.md) first for what
the crawler does; this guide only covers getting it running. Workers are disposable: all state
lives in PostgreSQL, so you can start, stop, move and add workers whenever you like.

```mermaid
flowchart LR
    subgraph hosts["Disposable worker hosts (any number)"]
        D1["Docker CPU"]
        D2["Docker GPU"]
        D3["Linux GPU host<br/>bundle + host_setup.py"]
    end
    hosts -- "lease tasks,<br/>commit crops and masks" --> PG[("PostgreSQL / PostGIS<br/>persistent, external")]
    hosts -- "fetch photos" --> MAP["Mapillary Graph API"]
    L["Your laptop"] -- "status / monitor / serve" --> PG
```

## 1. What you need

| Need | Notes |
| --- | --- |
| **PostgreSQL with PostGIS**, reachable from every worker | Outside the worker hosts and with backups. Verified TLS is recommended. See [DATABASE.md](DATABASE.md). Put it close to the GPU hosts: the crawler is limited by database round trips ([CRAWLER.md](CRAWLER.md#9-scheduling-and-performance)). |
| **A Mapillary access token** | Create an application at <https://www.mapillary.com/dashboard/developers>. One token is shared fairly by all workers through a database rate limiter. |
| A runtime database URL | `DATABASE_URL`, ideally a limited role. The first `init` can create that role if you also give `DATABASE_ADMIN_URL`. |
| An area file | `areas/*.yaml`, see [AREAS.md](AREAS.md). Start with a small one such as `areas/example.yaml`. |
| (Docker) Docker Engine or Docker Desktop with Compose v2 | GPU: an NVIDIA GPU, a current driver and the NVIDIA Container Toolkit (Linux), or Docker Desktop with WSL2 GPU support. |
| (Host) A Linux x86-64 machine with Python 3.12 or 3.13 and `venv`, an NVIDIA driver, and SSH access | The host script needs only the standard library. |

Choose one path: [Docker CPU](#2-docker-cpu), [Docker GPU](#3-docker-gpu) or
[any Linux GPU host](#4-any-linux-gpu-host-without-docker). Then see
[Secrets](#5-secrets), [Updating](#6-updating-a-running-host),
[constraints.txt](#7-regenerating-deployconstraintstxt) and
[Troubleshooting](#8-troubleshooting).

Mapping an area (one-time, needs no GPU) and starting workers are separate steps. Nothing
starts inference by itself.

## 2. Docker CPU

Good for trying the system, small areas and the test stack. CPU inference is slow.

**1. Create `deploy/.env`.** Compose reads `.env` from the `deploy/` directory (next to
`compose.yaml`). To keep one `.env` at the repository root instead, add `--env-file .env` to
every command below.

```bash
cat > deploy/.env <<'EOF'
DATABASE_URL=postgresql://crawler:CHANGE_ME@db.example.org:5432/flockform?sslmode=verify-full
DATABASE_ADMIN_URL=postgresql://admin:CHANGE_ME@db.example.org:5432/flockform
MAPILLARY_ACCESS_TOKEN=CHANGE_ME
MANAGEMENT_TOKEN=CHANGE_ME_long_random_string
EOF
chmod 600 deploy/.env
```

`DATABASE_URL` is required. `DATABASE_ADMIN_URL` is only used by the `init` step to create the
schemas and the runtime role; delete it afterwards. `MANAGEMENT_TOKEN` is only needed for the
dashboard. See [CRAWLER.md](CRAWLER.md#13-environment-variables) for all variables.

**2. Build the image** (from the repository root; the build context is the whole repository):

```bash
docker compose -f deploy/compose.yaml build
```

**3. Map the area.** This initialises the database, then runs `flockform-crawl map` with the
area file mounted read-only. `AREA_CONFIG` is relative to `deploy/`.

```bash
AREA_CONFIG=../areas/berlin-ring.yaml docker compose -f deploy/compose.yaml --profile mapping run --rm map
```

```powershell
$env:AREA_CONFIG = "../areas/berlin-ring.yaml"
docker compose -f deploy/compose.yaml --profile mapping run --rm map
```

It prints the area id and finishes with `"mapping_ready": true`. If it is interrupted, run the
same command again; it resumes.

**4. Start the worker.** `AREA_NAME` is the `area.name` from the file (or the full area id). The
service runs `flockform-crawl run`, restarts up to five times on failure, and stops by itself
when the queue is empty.

```bash
AREA_NAME=berlin-ring docker compose -f deploy/compose.yaml --profile workers up -d worker
docker compose -f deploy/compose.yaml logs -f worker
```

```powershell
$env:AREA_NAME = "berlin-ring"
docker compose -f deploy/compose.yaml --profile workers up -d worker
```

The CPU compose file starts the worker with `run --device cpu`, so areas whose saved policy is
`device: cuda` (Ring, outer-dense, Neukoelln) also run on a machine without a GPU. Set
`WORKER_DEVICE=auto` or `cuda` to change that; the GPU overlay defaults to `cuda`. For a short
test of a single worker process:

```bash
docker compose -f deploy/compose.yaml --profile workers run --rm worker worker --area berlin-ring --device cpu --limit 10
```

**5. Watch progress.**

```bash
docker compose -f deploy/compose.yaml up -d dashboard      # http://127.0.0.1:8080
docker compose -f deploy/compose.yaml run --rm init status
docker compose -f deploy/compose.yaml run --rm init status --json
```

Open <http://127.0.0.1:8080>, enter `MANAGEMENT_TOKEN`. The dashboard is bound to localhost only.
You can also run the terminal monitor from your laptop with a read-only database role
(`pip install -e ".[monitor]"`, then `flockform-crawl monitor`).

**6. Stop.**

```bash
docker compose -f deploy/compose.yaml stop worker      # graceful: in-flight photos are saved (up to 120 s)
docker compose -f deploy/compose.yaml down              # remove containers, keep the model cache volume
```

The `model_cache` volume only caches downloaded models; deleting it costs a re-download and
nothing else. To add capacity, run the same commands on another machine with the same
`DATABASE_URL`.

## 3. Docker GPU

Identical to Docker CPU with one extra file on **every** command: `-f deploy/compose.gpu.yaml`.
It builds the image with CUDA 12.6 PyTorch wheels (`PYTORCH_INDEX=https://download.pytorch.org/whl/cu126`)
and reserves all GPUs for the `worker` service.

First check that Docker can see the GPU:

```bash
docker run --rm --gpus all nvidia/cuda:12.6.3-base-ubuntu24.04 nvidia-smi
```

```bash
docker compose -f deploy/compose.yaml -f deploy/compose.gpu.yaml build
AREA_CONFIG=../areas/berlin-ring.yaml docker compose -f deploy/compose.yaml -f deploy/compose.gpu.yaml --profile mapping run --rm map
AREA_NAME=berlin-ring docker compose -f deploy/compose.yaml -f deploy/compose.gpu.yaml --profile workers up -d worker
docker compose -f deploy/compose.yaml -f deploy/compose.gpu.yaml up -d dashboard      # http://127.0.0.1:8080
docker compose -f deploy/compose.yaml -f deploy/compose.gpu.yaml logs -f worker
```

The supervisor in the container starts exactly one worker per GPU it can see (`--device cuda`, or `WORKER_DEVICE`). To use only some GPUs, set
`NVIDIA_VISIBLE_DEVICES` or `CUDA_VISIBLE_DEVICES` for the service, or change `count: all` in
`deploy/compose.gpu.yaml`. To use another CUDA version, set `PYTORCH_INDEX` in `.env` and
rebuild (it must match a torch version pinned in `deploy/constraints.txt`).

## 4. Any Linux GPU host, without Docker

For a rented GPU machine, a university node or any SSH host. You ship one small zip and one
helper script; the helper creates a persistent virtual environment, extracts immutable releases,
and starts the worker in the background. It uses only the standard library and needs no root.

**1. Build the bundle on your machine** (repository root). It contains only allow-listed source,
`areas/`, `deploy/*.py`, `deploy/constraints.txt` and this guide, with a SHA-256 manifest. No
`.env`, token, model weight or image can be in it.

```bash
python deploy/build_bundle.py            # writes dist/crawler-bundle.zip
scp dist/crawler-bundle.zip deploy/host_setup.py user@gpu-host:~/
```

**2. Prepare the host** (first time: install dependencies). On the host, in the directory where
you copied the files:

```bash
python3 host_setup.py prepare --bundle crawler-bundle.zip --install-dependencies
```

This verifies the bundle, extracts it to `~/flockform-crawler/releases/<id>/`, creates
`~/flockform-crawler/.runtime/venv`, installs PyTorch and everything else exactly as pinned in
`deploy/constraints.txt` (a few GB; allow several minutes), and checks that the installed
versions and the CUDA build match. It never maps, starts a worker or reads credentials.

Options: `--root DIR` (before the subcommand, default `~/flockform-crawler`),
`--torch-index URL` (default `https://download.pytorch.org/whl/cu126`; use
`https://download.pytorch.org/whl/cpu` for a CPU-only host), `--python PATH` to adopt an existing
virtual environment (Python 3.12 or 3.13).

**3. Add your secrets** to `~/flockform-crawler/.runtime/.env` (create it yourself, mode 600):

```bash
install -m 600 /dev/null ~/flockform-crawler/.runtime/.env
cat >> ~/flockform-crawler/.runtime/.env <<'EOF'
DATABASE_URL=postgresql://crawler:CHANGE_ME@db.example.org:5432/flockform?sslmode=verify-full
MAPILLARY_ACCESS_TOKEN=CHANGE_ME
# Only for the very first map/init, if the runtime role does not exist yet; remove afterwards:
# DATABASE_ADMIN_URL=postgresql://admin:CHANGE_ME@db.example.org:5432/flockform
EOF
```

**4. Map the area** (Mapillary API and database only, no GPU work). The profile path is taken from
your current directory if it exists there, otherwise from inside the release (so
`areas/berlin-ring.yaml` works as is). Copy your own YAML to the host to use another area.

```bash
python3 host_setup.py map --profile areas/berlin-ring.yaml
```

It ends with `Mapping ready: <area id>`; keep that id. Rerun the command to resume an interrupted
mapping. `map --profile FILE --refresh` creates a new additive revision later
([CRAWLER.md](CRAWLER.md#refresh-resume-roads)).

**5. Start, watch, stop.**

```bash
python3 host_setup.py start --area AREA_ID --device cuda      # background worker
python3 host_setup.py status                                  # release, worker PID, database progress
python3 host_setup.py status --area AREA_ID
tail -f ~/flockform-crawler/.runtime/worker.log
python3 host_setup.py stop                                    # graceful, waits up to 5 minutes
```

`start` runs one `flockform-crawl worker` and refuses to start a second one on the same host.
Extra worker flags go after `--`, for example
`start --area AREA_ID --device cuda -- --limit 10 --timings` or
`-- --scheduling-profile areas/schedules/fast.yaml`. `stop` sends SIGTERM and never kills: the
worker finishes and saves what it holds. If it is slow, just call `stop` again. For several GPUs on one
host use Docker (above), or run `flockform-crawl run` yourself inside `.runtime/venv`.

**Layout on the host:**

```
~/flockform-crawler/
  releases/<id>/              immutable extracted bundles
  .runtime/venv/              the one persistent virtual environment
  .runtime/host-state.json    current release, interpreter, paths
  .runtime/.env               your secrets
  .runtime/worker.log         worker output
  .runtime/huggingface/       model cache (or $HF_HOME)
```

## 5. Secrets

- **Where secrets live.** Docker: `deploy/.env` (or `--env-file`). Host: `~/flockform-crawler/.runtime/.env`.
  Both mode 600, never in git (`.env` is git-ignored) and never in a bundle: `build_bundle.py`
  skips every `.env*` file and `host_setup.py` refuses an archive that contains one.
- **Use a limited runtime role** in `DATABASE_URL` (no superuser, no DDL). Only the one-time `init`
  or first `map` needs `DATABASE_ADMIN_URL`; remove it from the file afterwards. Workers check
  the schema and run without it.
- **Use TLS** (`sslmode=verify-full`). Public CA roots are bundled; set `sslrootcert` for a
  private CA.
- **Docker** passes the variables into the container environment, so anyone who can run
  `docker inspect` on the host can read them. The containers run as an unprivileged user with a
  read-only file system and all capabilities dropped.
- **Dashboard**: choose a long random `MANAGEMENT_TOKEN`, keep the default localhost binding, and
  put it behind TLS if you expose it.
- **Mapillary token**: one token is enough for the whole fleet. Revoke and replace it if it leaks.
- Do not paste real URLs or tokens into issues, logs or shell history. Logs contain image ids but no
  credentials.

## 6. Updating a running host

Workers are safe to stop at any time, but stopping gracefully avoids repeating work.

**Code-only update** (no dependency change; seconds, no pip):

```bash
# on your machine
python deploy/build_bundle.py && scp dist/crawler-bundle.zip user@gpu-host:~/
# on the host
python3 host_setup.py stop
python3 host_setup.py prepare --bundle crawler-bundle.zip       # extracts a new release, verifies, runs no pip
python3 host_setup.py start --area AREA_ID --device cuda
```

`prepare` also verifies that the installed packages still match the constraints and that the
current release is what Python imports. No remapping is needed unless the update changes how
photos are selected or processed; then map a new area ([AREAS.md](AREAS.md#4-additive-coverage)).
A running worker keeps using its old release until you restart it.

**Dependency update** (`pyproject.toml` or `deploy/constraints.txt` changed, new torch index, new
Python): stop the worker first. The environment is protected by a lock while a worker runs, so
`prepare` refuses to change it under a live worker.

```bash
python3 host_setup.py stop
python3 host_setup.py prepare --bundle crawler-bundle.zip --install-dependencies
python3 host_setup.py start --area AREA_ID --device cuda
```

Without the flag, `prepare` stops with the list of mismatches and tells you to use it.

**Docker**: `git pull`, `docker compose ... build`, then `up -d worker` (add `-f deploy/compose.gpu.yaml`
on GPU hosts).

Whether a code change is compatible with an existing queue is a separate question: changes to
extraction behaviour bump the processing version and leave older results as
`prior-result-incompatible` ([CRAWLER.md](CRAWLER.md#additive-reuse)).

## 7. Regenerating `deploy/constraints.txt`

`deploy/constraints.txt` pins every Python dependency so that images and hosts install the same
versions. It is a pip *constraints* file: it limits versions but never adds packages. It
deliberately contains neither `flockform` itself nor the NVIDIA, CUDA and Triton wheels; those follow
the torch index (`PYTORCH_INDEX`) chosen at install time. `torch` and `torchvision` are pinned
**without** a local version label (`2.14.1`, not `2.14.1+cu126`) so that CPU and CUDA wheels both
satisfy them. `nvidia-ml-py` stays pinned.

Regenerate it after changing dependency lower bounds in `pyproject.toml` (use a Linux machine,
Python 3.12):

```bash
python3.12 -m venv /tmp/lock-env
/tmp/lock-env/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
/tmp/lock-env/bin/pip install ".[ingestion,crawler]"
{
  /tmp/lock-env/bin/pip freeze | grep -viE '^(flockform|nvidia-|cuda-|triton|pytorch-triton)'
  /tmp/lock-env/bin/pip freeze | grep -iE '^nvidia-ml-py=='
} | sed -E 's/\+(cpu|cu[0-9]+)//' | sort -fu > /tmp/constraints.body
```

Then keep the comment header of `deploy/constraints.txt`, replace the pins below it with
`/tmp/constraints.body`, and verify:

```bash
pytest -q tests/crawler/test_install.py
docker compose -f deploy/compose.yaml build        # installs with the new pins and runs pip check
```

The header in the file also describes an equivalent `uv export` route for people who keep a `uv.lock`.
A changed constraints file changes the dependency fingerprint, so hosts need
`prepare --install-dependencies` once.

## 8. Troubleshooting

- *`DATABASE_URL` variable is not set* when running Compose: `.env` is not in `deploy/`. Create it
  there or pass `--env-file`.
- *`PostgreSQL unavailable; verify persistent database credentials, TLS and network access`*:
  check host, port, firewall, password, and `sslmode`. Test with `psql "$DATABASE_URL" -c 'select 1'`.
  Details are deliberately withheld from the message so they do not leak into logs.
- *`Database is not initialized; run flockform-crawl init`*: run `init` once with
  `DATABASE_ADMIN_URL` set (Docker: `docker compose -f deploy/compose.yaml run --rm init`).
- *`MAPILLARY_ACCESS_TOKEN is required`*: the token is missing from the `.env` that this
  deployment path reads.
- *Mapping is slow*: it is paced by `mapping.request_interval_seconds` (0.2 s) and the Graph API.
  It can be interrupted and resumed at any time.
- *`Complete mapping first` or `Area mapping is not complete`*: the area is not `ready`. Rerun
  `map` (same config) or `map --area ID --max-tasks 0` and wait for `mapping_ready: true`.
- *`Specify --area when the database contains zero or multiple named areas`* or *`Area not found`*:
  pass `--area` (name or id), or set `AREA_NAME`.
- *`CUDA requested but unavailable; no silent CPU fallback`*: the container or host cannot see a
  GPU. Docker: check `nvidia-smi` inside a container, the NVIDIA Container Toolkit and that you
  passed `-f deploy/compose.gpu.yaml`. Host: check the driver, and that `prepare` used a CUDA torch
  index. Or pick a CPU area or `--device cpu`.
- *`Dependency validation failed` / `locked version differs` during `prepare`*: the venv does not
  match the constraints. Stop the worker and rerun with `--install-dependencies`.
- *`Environment is in use. Stop its worker before changing dependencies.`*: a worker is running.
  `python3 host_setup.py stop` first.
- *`A worker is already running (PID ...); run stop first`*: `start` allows one worker per host.
- *`No runtime yet: rerun with --install-dependencies once`*: first install on a new host.
- *`No prepared release under ...; run prepare first`*: wrong `--root`, or `prepare` never ran.
- *`Initial setup requires Python 3.12 or 3.13`*: run `host_setup.py` with a supported interpreter
  (`python3.12 host_setup.py ...`).
- *Worker exits after about two minutes with nothing to do*: that is `idle_exit_seconds`; the queue
  is empty or all remaining tasks are leased by others. Check `status`.
- *Many tasks are `dead`*: read their `error` column or the Errors tab in `flockform-crawl monitor`,
  fix the cause, then `flockform-crawl retry --area AREA`.
- *CUDA out of memory*: lower `workers.pipeline_capacity` / `adaptive.max_inflight`, or
  `gpu_memory_fraction`. The worker exits and is restarted; the photo is retried.
- *Throughput is low and the GPU is idle*: usually database latency. Move the database closer or use
  `areas/schedules/fast.yaml`; measure with `--timings` ([CRAWLER_TIMINGS.md](CRAWLER_TIMINGS.md)).
- *Dashboard shows nothing or 401*: enter the exact `MANAGEMENT_TOKEN`. The container exits at start
  if the token is empty.
- *First start is slow*: the worker downloads the three models once into the model cache
  (`model_cache` volume, `.runtime/huggingface`). Set `HF_TOKEN` if Hugging Face rate-limits you.
