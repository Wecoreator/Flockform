# Local development in PyCharm — no Docker

Use your existing `.venv` (Python 3.12) and local PostgreSQL. Set the working
directory of all Python run configurations to the repository root. The root `.env`
is loaded automatically and reuses the earlier local database credentials.

## One-time web setup

In PyCharm's terminal at the repository root:

```powershell
python -m pip install -r requirements-web.txt
python -m flockform.web.migrate
```

The migration only creates the web cache/rate-limit tables; it does not run
ingestion or replace source data. Ingestion dependencies remain in your existing
environment (`pip install -e ".[ingestion]"` if not already installed).

## Python Run Configurations

Create Python configurations using **Module name**, your `.venv`, and the project
root as working directory:

| Name | Module | Parameters | When to run |
| --- | --- | --- | --- |
| API | `uvicorn` | `flockform.web.api:create_app --factory --host 127.0.0.1 --port 8000 --reload` | While using the website |
| Ingestion — waiting | `flockform.ingestion_worker` | `--config flockform/config.yaml --stdin-images` | Optional: process individual paths entered into its console |
| Ingestion — batch | `flockform.ingestion_worker` | `--config flockform/config.yaml` | Only when you explicitly want to scan the image folder |

**There is no web synthesis worker: the browser builds marks (Pyodide).** You do not need to run it every time
you start the website. The website uses already-ingested usable, geotagged tags.
The batch configuration starts processing the configured folder immediately by
design; the waiting configuration does not scan it or load inference models until
you enter a path. To feed stdin in PyCharm, enable **Emulate terminal in output
console** if your edition exposes it, or run the waiting command in the Terminal.
Enter an absolute local image path, without surrounding quotes, followed by Enter.

Ingestion shows progress bars by default, including batch counts/ETA, cached versus
new images, model-setup stages, and the current image's extraction stages. Bars are
written to stderr even when PyCharm does not report a TTY; enable **Emulate terminal
in output console** for smoothly updating nested bars, or use PyCharm's Terminal.
Stage percentages count completed stages, not estimated time through an inference.
Add `--verbose` for detailed timing/HTTP logs or `--no-progress` to disable bars.
The stdout JSON handoff remains unchanged; no ingestion progress is sent to the browser.

Local Windows ingestion requests idle-sleep and execution-suspension protection
for the worker's lifetime, releasing it on exit. The screen can still turn off.
Keep the laptop plugged in with the lid open: explicit Sleep, lid-close actions,
critical battery, and Windows' battery/Modern Standby limits are not overridden.

For API breakpoints, create a second configuration **without `--reload`** and run
that one in Debug mode. Stop the other API first so the port is free.

## Frontend with live updates — use this during development

In a separate PyCharm terminal:

```powershell
cd web
npm ci
npm run dev
```

Open **http://localhost:5173**. Vite serves the editable frontend with hot reload
and forwards `/api` requests to the Python API on port 8000. Frontend edits apply
without Docker or rebuilding. Keep the API running in its PyCharm configuration. An npm Run Configuration using `web/package.json` and its
`dev` script can replace the frontend terminal. Run `npm run vendor` once in
`web/` (also part of `npm run build`) to download the Pyodide wheels from jsDelivr
into the gitignored `web/public/pyodide`.

**Port 8000 serves the last built frontend, not the live Vite frontend.** If you
intentionally want to use that snapshot, run `npm run build` in `web/`, then hard
refresh port 8000. The build emits the MapLibre worker together with its shared
dependencies; don't manually copy worker files from `node_modules` or use a CDN
worker from a different MapLibre version.

## Editing code

- React/CSS: save; Vite updates the browser on port 5173.
- API Python: save; Uvicorn reloads.
- Synthesis Python: runs in the browser from a bundle built at API startup, so restart the API and reload the page. Bump `SYNTHESIS_VERSION` in
  `flockform/web/cache.py` when changing result-affecting behavior to bypass old results.
- Ingestion Python: rerun your chosen ingestion configuration. If extraction
  semantics change, update `EXTRACTION_ALGORITHM_VERSION` deliberately so stored
  extraction caches do not hide the change.

## Understanding the logs

- `/api/health` and `/health` are equivalent readiness endpoints.
- A MapLibre worker request must return **200 with a JavaScript MIME type**. A worker
  404 is an app/build problem, not evidence that the public map service is down.
- Browser-extension source-map requests and Chrome DevTools metadata 404s are not
  app failures.
- Hugging Face probes for optional processor/chat/audio/safetensors files can
  return 404 before the loader finds the supported files. If model loading finishes
  and extraction proceeds, those probes did not prevent ingestion.
- `CUDA is unavailable` means your current `.venv` cannot use CUDA. Ingestion falls
  back to CPU and can be slow. Set `BIREFNET_DEVICE=cpu` in `.env` to make that choice
  explicit, or install a compatible CUDA-enabled PyTorch build if you have NVIDIA
  hardware. An environment variable alone cannot enable GPU support.

Source photos/masks remain private regardless of using Vite or the built website.
