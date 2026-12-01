import SynthWorker from './synth.worker?worker';
import type { WorkerMessage } from './synth.worker';

declare const __PYODIDE_VERSION__: string;
export const PYODIDE_BASE = `/pyodide/${__PYODIDE_VERSION__}/`;
const WARM_KEY = `engine-warm-${__PYODIDE_VERSION__}`;

export type Progress = { stage: string; fraction: number };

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

export function runSynthesis(snapshot: unknown, codeUrl: string, onProgress: (p: Progress) => void): Promise<Uint8Array<ArrayBuffer>> {
  // Keep a loaded engine between runs; start a fresh worker only when none is alive.
  const current = worker ?? (worker = new SynthWorker());
  return new Promise((resolve, reject) => {
    current.onmessage = (event: MessageEvent<WorkerMessage>) => {
      const message = event.data;
      if (message.type === 'progress') onProgress({ stage: message.stage, fraction: message.fraction });
      else if (message.type === 'ready') { engineLoaded = true; markWarm(); }
      else if (message.type === 'done') resolve(message.png);
      else if (message.type === 'error') { cancelSynthesis(); reject(new Error(message.message)); }
    };
    current.onerror = () => { cancelSynthesis(); reject(new Error('The rendering engine stopped unexpectedly.')); };
    current.postMessage({ type: 'run', base: PYODIDE_BASE, codeUrl, snapshot });
  });
}
