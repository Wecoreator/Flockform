import SynthWorker from './synth.worker?worker';
import type { Summary, WorkerMessage } from './synth.worker';
import { DATA_URL, type Candidate, type Config } from '../data';

declare const __PYODIDE_VERSION__: string;
export const PYODIDE_BASE = `${import.meta.env.BASE_URL}pyodide/${__PYODIDE_VERSION__}/`;
const WARM_KEY = `engine-warm-${__PYODIDE_VERSION__}`;

export type Progress = { stage: string; fraction: number };
export type SynthesisInput = { config: Config; shardZoom: number; candidates: Candidate[]; count: number };

export const isEngineWarm = () => { try { return localStorage.getItem(WARM_KEY) === '1'; } catch { return false; } };
const markWarm = () => { try { localStorage.setItem(WARM_KEY, '1'); } catch { /* storage unavailable */ } };

let worker: Worker | null = null;
let engineLoaded = false;
export const engineRunning = () => worker !== null && engineLoaded;

/** Stops any running synthesis. The engine restarts (from the browser cache) on the next run. */
export function cancelSynthesis() {
  worker?.terminate();
  worker = null;
  engineLoaded = false;
}

export function runSynthesis(
  input: SynthesisInput,
  onProgress: (p: Progress) => void,
  onTiles: (tiles: string[], reachKm: number) => void,
  onPreview: (stage: 'assembly' | 'relaxed', url: string) => void,
):
    Promise<{ png: Uint8Array<ArrayBuffer>; summary: Summary }> {
  // Keep a loaded engine between runs; start a fresh worker only when none is alive.
  const current = worker ?? (worker = new SynthWorker());
  const absolute = (path: string) => new URL(path, window.location.href).href;
  return new Promise((resolve, reject) => {
    current.onmessage = (event: MessageEvent<WorkerMessage>) => {
      const message = event.data;
      if (message.type === 'progress') onProgress({ stage: message.stage, fraction: message.fraction });
      else if (message.type === 'ready') { engineLoaded = true; markWarm(); }
      else if (message.type === 'tiles') onTiles(message.tiles.map((tile) => `data:image/png;base64,${tile}`), message.reachKm);
      else if (message.type === 'preview') onPreview(message.stage, `data:image/png;base64,${message.png}`);
      else if (message.type === 'done') resolve({ png: message.png, summary: message.summary });
      else if (message.type === 'error') reject(new Error(message.message)); // the engine stays loaded
    };
    current.onerror = () => { cancelSynthesis(); reject(new Error('The rendering engine stopped unexpectedly.')); };
    current.postMessage({
      type: 'run', base: absolute(PYODIDE_BASE), dataBase: absolute(DATA_URL),
      codeUrl: absolute(`${DATA_URL}${input.config.code_url}`), shardZoom: input.shardZoom,
      candidates: input.candidates, count: input.count, settings: input.config.settings,
    });
  });
}
