/// <reference lib="webworker" />
// Runs the server's own Python synthesis (numpy + OpenCV) inside Pyodide, off the main thread.
import { loadPyodide, type PyodideInterface } from 'pyodide';

export type WorkerRequest = {
  type: 'run';
  base: string;          // e.g. /pyodide/0.29.5/
  codeUrl: string;       // server-provided zip of the synthesis modules
  snapshot: unknown;     // masks + weights chosen by the server
};
export type WorkerMessage =
  | { type: 'progress'; stage: string; fraction: number }
  | { type: 'ready' }
  | { type: 'done'; png: Uint8Array<ArrayBuffer> }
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
  py.runPython(`
import sys, json
sys.path.insert(0, '/work')
from flockform.browser_synthesis import render_png

def _run(payload_json):
    return render_png(json.loads(payload_json), _js_progress)
`);
  post({ type: 'progress', stage: 'boot', fraction: 1 });
  engine = { py, codeUrl };
  return py;
}

self.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  try {
    const { base, codeUrl, snapshot } = event.data;
    const py = await boot(base, codeUrl);
    post({ type: 'ready' });
    const run = py.globals.get('_run');
    const result = run(JSON.stringify(snapshot));
    const png = result.toJs() as Uint8Array<ArrayBuffer>;
    result.destroy();
    run.destroy();
    post({ type: 'done', png }, [png.buffer]);
  } catch (error) {
    post({ type: 'error', message: error instanceof Error ? error.message : String(error) });
  }
};
