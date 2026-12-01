/// <reference lib="webworker" />
// Runs Flockform's Python synthesis (numpy + OpenCV) inside Pyodide, off the main thread.
// Flow: candidates (from the page) -> select_rows -> fetch the needed mask shards -> build_recipe -> render_png.
import { loadPyodide, type PyodideInterface } from 'pyodide';
import { loadMasks, type Candidate } from '../data';

export type WorkerRequest = {
  type: 'run';
  base: string;          // Pyodide assets, e.g. https://host/Flockform/pyodide/0.29.5/
  dataBase: string;      // static data dir, e.g. https://host/Flockform/data/
  codeUrl: string;       // URL of the Python code zip
  shardZoom: number;
  candidates: Candidate[];
  count: number;
  settings: Record<string, unknown>;
};
export type Summary = { tag_count: number; photo_count: number; location_count: number; max_distance_km: number };
export type WorkerMessage =
  | { type: 'progress'; stage: string; fraction: number }
  | { type: 'ready' }
  | { type: 'tiles'; tiles: string[]; reachKm: number }
  | { type: 'preview'; stage: 'assembly' | 'relaxed'; png: string }
  | { type: 'done'; png: Uint8Array<ArrayBuffer>; summary: Summary }
  | { type: 'error'; message: string };

const post = (message: WorkerMessage, transfer: Transferable[] = []) => (self as unknown as Worker).postMessage(message, transfer);

let engine: { py: PyodideInterface; codeUrl: string } | null = null;

/** Streams every runtime file once so the bar shows real bytes; the engine then loads from the HTTP cache. */
async function prefetch(base: string) {
  const manifest = await (await fetch(`${base}manifest.json`)).json() as { files: { file: string; bytes: number }[] };
  const total = manifest.files.reduce((sum, f) => sum + f.bytes, 0);
  let loaded = 0;
  for (const { file } of manifest.files) {
    const response = await fetch(`${base}${file}`);
    if (!response.ok || !response.body) throw new Error(`Could not download ${file}`);
    const reader = response.body.getReader();
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      loaded += value.byteLength;
      post({ type: 'progress', stage: 'download', fraction: Math.min(1, loaded / total) });
    }
  }
}

async function boot(base: string, codeUrl: string) {
  if (engine && engine.codeUrl === codeUrl) return engine.py;
  await prefetch(base);
  post({ type: 'progress', stage: 'boot', fraction: 0 });
  const py = await loadPyodide({ indexURL: base });
  post({ type: 'progress', stage: 'boot', fraction: 0.35 });
  await py.loadPackage(['numpy', 'opencv-python', 'pillow', 'tqdm']);
  post({ type: 'progress', stage: 'boot', fraction: 0.8 });
  const code = await fetch(codeUrl);
  if (!code.ok) throw new Error('Could not load the synthesis code');
  py.unpackArchive(await code.arrayBuffer(), 'zip', { extractDir: '/work' });
  py.globals.set('_js_progress', (stage: string, fraction: number) => post({ type: 'progress', stage, fraction }));
  py.globals.set('_js_preview', (stage: 'assembly' | 'relaxed', png: string) => post({ type: 'preview', stage, png }));
  py.runPython(`
import sys, json, base64
sys.path.insert(0, '/work')
from flockform.synthesis.recipe import select_rows, build_recipe
from flockform.synthesis.browser import render_png

def _select(candidates_json, count, settings_json):
    return json.dumps(select_rows(json.loads(candidates_json), count, json.loads(settings_json)))

def _build(candidates_json, masks_json, count, settings_json):
    try:
        return json.dumps(build_recipe(json.loads(candidates_json), json.loads(masks_json), count, json.loads(settings_json)))
    except ValueError as error:
        return json.dumps({"error": str(error)})

def _render(snapshot_json):
    def preview(stage, png):
        _js_preview(stage, base64.b64encode(png).decode("ascii"))
    return render_png(json.loads(snapshot_json), _js_progress, preview)
`);
  post({ type: 'progress', stage: 'boot', fraction: 1 });
  engine = { py, codeUrl };
  return py;
}

function call(py: PyodideInterface, name: string, ...args: unknown[]) {
  const fn = py.globals.get(name);
  try { return fn(...args); } finally { fn.destroy(); }
}

self.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  try {
    const { base, dataBase, codeUrl, shardZoom, candidates, count, settings: configSettings } = event.data;
    const py = await boot(base, codeUrl);
    post({ type: 'ready' });
    const settings = JSON.stringify({ ...configSettings, sample_count: count });
    const candidatesJson = JSON.stringify(candidates);

    post({ type: 'progress', stage: 'fetch', fraction: 0 });
    const selected = JSON.parse(call(py, '_select', candidatesJson, count, settings) as string) as Candidate[];
    if (selected.length < count) {
      throw new Error(`Only ${selected.length} usable tags are available here. Choose fewer samples or another location.`);
    }
    const masks = await loadMasks(selected, shardZoom, dataBase, (fraction) => post({ type: 'progress', stage: 'fetch', fraction }));
    post({ type: 'progress', stage: 'fetch', fraction: 1 });

    const recipe = JSON.parse(call(py, '_build', candidatesJson, JSON.stringify(masks), count, settings) as string) as
      { error?: string; snapshot: { sources: { normalized: string }[] }; summary: Summary };
    if (recipe.error) throw new Error('Not enough usable tags are available here. Choose fewer samples or another location.');
    post({ type: 'tiles', reachKm: recipe.summary.max_distance_km, tiles: recipe.snapshot.sources.map((source) => source.normalized) });

    const result = call(py, '_render', JSON.stringify(recipe.snapshot));
    const png = result.toJs() as Uint8Array<ArrayBuffer>;
    result.destroy();
    post({ type: 'done', png, summary: recipe.summary }, [png.buffer]);
  } catch (error) {
    post({ type: 'error', message: error instanceof Error ? error.message : String(error) });
  }
};
