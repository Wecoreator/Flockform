import { useCallback, useEffect, useState } from 'react';
import BenchWorker from './bench.worker?worker';

// Calibrated on the development desktop: bench time (ms) and the measured in-browser render (s).
const REF_BENCH_MS = 130;
const REF_RENDER_S = 20;
const MAX_ESTIMATED_RENDER_S = 90;
const BENCH_PASSES = 600;

export type Capability =
  | { state: 'checking' }
  | { state: 'capable'; estimatedSeconds: number; slowConnection: boolean }
  | { state: 'limited'; reason: string };

type NetworkInformation = { saveData?: boolean; effectiveType?: string };

function connection(): NetworkInformation {
  return (navigator as Navigator & { connection?: NetworkInformation }).connection ?? {};
}

function measure(): Promise<number> {
  return new Promise((resolve, reject) => {
    const worker = new BenchWorker();
    const timer = setTimeout(() => { worker.terminate(); reject(new Error('benchmark timeout')); }, 15000);
    worker.onmessage = (event: MessageEvent<{ ms: number }>) => { clearTimeout(timer); worker.terminate(); resolve(event.data.ms); };
    worker.onerror = () => { clearTimeout(timer); worker.terminate(); reject(new Error('benchmark failed')); };
    worker.postMessage({ passes: BENCH_PASSES, runs: 3 });
  });
}

export async function assessDevice(): Promise<Capability> {
  if (import.meta.env.DEV && new URLSearchParams(window.location.search).get('device') === 'limited') {
    return { state: 'limited', reason: 'Simulated weak device (dev only).' };
  }
  if (typeof WebAssembly !== 'object' || typeof Worker === 'undefined' || typeof ReadableStream === 'undefined') {
    return { state: 'limited', reason: 'This browser cannot run the rendering engine.' };
  }
  const net = connection();
  if (net.saveData) return { state: 'limited', reason: 'Data Saver is on, so the rendering engine will not be downloaded.' };
  if (net.effectiveType === 'slow-2g' || net.effectiveType === '2g') {
    return { state: 'limited', reason: 'Your connection is too slow to download the rendering engine.' };
  }
  const memory = (navigator as Navigator & { deviceMemory?: number }).deviceMemory;
  if (memory !== undefined && memory < 2) return { state: 'limited', reason: 'This device does not have enough memory.' };
  try {
    const ms = await measure();
    const estimatedSeconds = REF_RENDER_S * (ms / REF_BENCH_MS);
    if (estimatedSeconds > MAX_ESTIMATED_RENDER_S) return { state: 'limited', reason: 'This device is too slow to build a new mark.' };
    return { state: 'capable', estimatedSeconds, slowConnection: net.effectiveType === '3g' };
  } catch {
    return { state: 'limited', reason: 'This device could not be tested for rendering.' };
  }
}

/** Starts the probe once the page has settled, so the map's own start-up work does not skew it. */
export function useCapability(): { capability: Capability; retest: () => void } {
  const [capability, setCapability] = useState<Capability>({ state: 'checking' });
  const [round, setRound] = useState(0);
  useEffect(() => {
    let live = true;
    setCapability({ state: 'checking' });
    const run = () => void assessDevice().then((result) => { if (live) setCapability(result); });
    const timer = setTimeout(run, round === 0 ? 3000 : 0);
    return () => { live = false; clearTimeout(timer); };
  }, [round]);
  const retest = useCallback(() => setRound((n) => n + 1), []);
  return { capability, retest };
}

export function speedFactor(capability: Capability): number {
  return capability.state === 'capable' ? Math.max(0.5, capability.estimatedSeconds / REF_RENDER_S) : 1.3;
}
