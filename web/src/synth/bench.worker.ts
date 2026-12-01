// Tiny CPU probe: a float32 stencil loop that behaves like the synthesis' numeric core.
// Runs in its own worker so measuring never janks the map. Returns the best of a few runs in ms.
function kernel(passes: number): number {
  const n = 192;
  let a = new Float32Array(n * n);
  let b = new Float32Array(n * n);
  for (let i = 0; i < a.length; i++) a[i] = ((Math.imul(i, 2654435761) >>> 0) & 1023) / 1023;
  for (let p = 0; p < passes; p++) {
    for (let y = 1; y < n - 1; y++) {
      for (let x = 1; x < n - 1; x++) {
        const i = y * n + x;
        b[i] = Math.sqrt(a[i - 1] * a[i + 1] + a[i - n] * a[i + n] + 0.25) * 0.9 + a[i] * 0.1;
      }
    }
    [a, b] = [b, a];
  }
  return a[n + 1];
}

self.onmessage = (event: MessageEvent<{ passes: number; runs: number }>) => {
  const { passes, runs } = event.data;
  kernel(8); // warm up the JIT
  let best = Infinity;
  for (let r = 0; r < runs; r++) {
    const start = performance.now();
    kernel(passes);
    best = Math.min(best, performance.now() - start);
  }
  (self as unknown as Worker).postMessage({ ms: best });
};
