import React, { useCallback, useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import * as maplibregl from 'maplibre-gl';
import mapWorkerUrl from 'maplibre-gl/dist/maplibre-gl-worker.mjs?worker&url';
import 'maplibre-gl/dist/maplibre-gl.css';
import './style.css';
import { assess, candidates, coverageCells, insufficientMessage, loadConfig, loadIndex, type Config, type Loaded } from './data';
import { DeviceNote, Mosaic, ProgressPanel, type RunState } from './Synthesis';
import { useCapability, speedFactor } from './synth/capability';
import { cancelSynthesis, engineRunning, isEngineWarm, runSynthesis } from './synth/engine';
import { STAGES, planStages, type StageId } from './synth/stages';

// MapLibre 6 ships its worker separately. Let Vite bundle the worker and its
// shared-module imports instead of relying on a sibling file next to our app JS.
maplibregl.setWorkerUrl(mapWorkerUrl);

const GITHUB_URL = 'https://github.com/Wecoreator/Flockform';
type Summary = { tag_count: number; photo_count: number; location_count: number; max_distance_km: number };
type Pin = { latitude: number; longitude: number };
type Result = { url: string; summary: Summary; shareUrl: string };

function MapView({ config, data, pin, onPin }: { config: Config; data: Loaded; pin: Pin | null; onPin: (pin: Pin) => void }) {
  const container = useRef<HTMLDivElement>(null);
  const map = useRef<maplibregl.Map | null>(null);
  const marker = useRef<maplibregl.Marker | null>(null);
  const [error, setError] = useState('');
  const [overview, setOverview] = useState(false);

  useEffect(() => {
    let instance: maplibregl.Map;
    try {
      instance = new maplibregl.Map({
        container: container.current!, style: config.map_style_url,
        center: [13.405, 52.52], zoom: 10, minZoom: 1, maxZoom: 18,
        renderWorldCopies: false, attributionControl: { compact: false },
      });
    } catch {
      setError('This device could not initialize the map. You can still enter coordinates below.');
      return;
    }
    map.current = instance;
    instance.addControl(new maplibregl.NavigationControl(), 'top-right');
    instance.on('click', (event) => onPin({ latitude: event.lngLat.lat, longitude: event.lngLat.lng }));
    let timer: ReturnType<typeof setTimeout>;
    let live = true;
    const coverage = () => {
      const bounds = instance.getBounds();
      try {
        const cells = coverageCells(data, Math.max(-180, bounds.getWest()), Math.max(-90, bounds.getSouth()),
          Math.min(180, bounds.getEast()), Math.min(90, bounds.getNorth()));
        (instance.getSource('coverage') as maplibregl.GeoJSONSource).setData(cells);
        setOverview(cells.grid.aggregated);
        setError('');
      } catch {
        if (live) setError('Coverage could not be computed. You can still choose a location.');
      }
    };
    instance.on('load', () => {
      const belowLabels = instance.getStyle().layers.find((layer) => layer.type === 'symbol')?.id;
      instance.addSource('coverage', { type: 'geojson', data: { type: 'FeatureCollection', features: [] } });
      instance.addLayer({ id: 'coverage-fill', type: 'fill', source: 'coverage', paint: {
        'fill-color': ['step', ['get', 'tag_count'], '#dbeafe', 10, '#93c5fd', 50, '#3b82f6', 150, '#1e40af'],
        'fill-opacity': 0.52,
      } }, belowLabels);
      instance.addLayer({ id: 'coverage-outline', type: 'line', source: 'coverage', paint: {
        'line-color': '#1d4ed8', 'line-opacity': 0.35, 'line-width': 0.6,
      } }, belowLabels);
      coverage();
      instance.on('moveend', () => { clearTimeout(timer); timer = setTimeout(coverage, 250); });
    });
    instance.on('error', () => { if (live) setError('Some map tiles could not load. Coordinate entry remains available.'); });
    return () => { live = false; clearTimeout(timer); marker.current?.remove(); marker.current = null; instance.remove(); map.current = null; };
  }, [config.map_style_url, data, onPin]);

  useEffect(() => {
    if (!map.current || !pin) return;
    if (!marker.current) marker.current = new maplibregl.Marker({ color: '#e77643' }).setLngLat([pin.longitude, pin.latitude]).addTo(map.current);
    marker.current.setLngLat([pin.longitude, pin.latitude]);
    if (!map.current.getBounds().contains([pin.longitude, pin.latitude])) {
      map.current.easeTo({ center: [pin.longitude, pin.latitude], zoom: 10 });
    }
  }, [pin]);

  return <section className="map-region" aria-label="Interactive map. Click to place a pin, or use coordinate entry.">
    <div ref={container} className="map" />
    <div className="map-hint">Click anywhere to explore a local style</div>
    <div className="legend"><strong>Mapped source density</strong><div className="swatches"><i /><i /><i /><i /></div><span>Fewer samples <span aria-hidden="true">→</span> More samples</span><p className="grid-note" aria-live="polite">{overview ? 'Grouped overview · zoom in for local cells' : 'Fixed local cells · zoom does not regroup samples'}</p></div>
    {error && <p className="map-error" role="status">{error}</p>}
  </section>;
}

function shareUrlFor(pin: Pin, count: number) {
  const params = new URLSearchParams({ lat: pin.latitude.toFixed(6), lon: pin.longitude.toFixed(6), n: String(count) });
  return `${window.location.origin}${window.location.pathname}?${params}`;
}

function App() {
  const [config, setConfig] = useState<Config | null>(null);
  const [data, setData] = useState<Loaded | null>(null);
  const [pin, setPin] = useState<Pin | null>(null);
  const [latitude, setLatitude] = useState('');
  const [longitude, setLongitude] = useState('');
  const [count, setCount] = useState(50);
  const [result, setResult] = useState<Result | null>(null);
  const [run, setRun] = useState<RunState | null>(null);
  const [tiles, setTiles] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [reload, setReload] = useState(0);
  const [engineWarm, setEngineWarm] = useState(isEngineWarm);
  const sequence = useRef(0);
  const imageUrl = useRef<string | null>(null);
  const { capability, retest } = useCapability();

  useEffect(() => {
    let live = true;
    Promise.all([loadConfig(), loadIndex()]).then(([cfg, loaded]) => {
      if (!live) return;
      setConfig(cfg); setData(loaded); setCount((current) => (reload === 0 ? cfg.sample_count : current)); setError('');
    }).catch(() => { if (live) setError('Could not load the map data. Please retry.'); });
    return () => { live = false; };
  }, [reload]);

  const clearImage = useCallback(() => {
    if (imageUrl.current) URL.revokeObjectURL(imageUrl.current);
    imageUrl.current = null;
  }, []);

  const reset = useCallback(() => {
    sequence.current++;
    cancelSynthesis();
    clearImage();
    setResult(null); setRun(null); setTiles([]); setBusy(false); setError(''); setNotice('');
  }, [clearImage]);

  const pick = useCallback((value: Pin) => {
    reset();
    setPin(value); setLatitude(value.latitude.toFixed(6)); setLongitude(value.longitude.toFixed(6));
    window.history.replaceState(null, '', window.location.pathname);
  }, [reset]);

  // Share links (?lat=&lon=&n=) set the pin and sample count; the visitor then presses generate.
  useEffect(() => {
    if (!config) return;
    const params = new URLSearchParams(window.location.search);
    const lat = Number(params.get('lat')), lon = Number(params.get('lon')), n = Number(params.get('n'));
    if (!params.has('lat') || !params.has('lon') || !Number.isFinite(lat) || !Number.isFinite(lon)
        || lat < -90 || lat > 90 || lon < -180 || lon > 180) return;
    setPin({ latitude: lat, longitude: lon }); setLatitude(lat.toFixed(6)); setLongitude(lon.toFixed(6));
    if (Number.isInteger(n) && n >= 3 && n <= 100) setCount(n);
    setNotice('Link loaded. Press the button to build this mark.');
  }, [config]);

  useEffect(() => clearImage, [clearImage]);

  function advance(token: number, next: Partial<RunState> & { stage: StageId }) {
    if (sequence.current !== token) return;
    setRun((previous) => previous && previous.plan.includes(next.stage) ? {
      ...previous, fraction: 0, ...next,
      computeStartedAt: previous.computeStartedAt ?? (next.stage === 'boot' || next.stage === 'graphs' ? Date.now() : null),
    } : previous);
  }

  async function generate() {
    if (!pin || !config || !data) return;
    const token = ++sequence.current;
    cancelSynthesis();
    clearImage();
    setBusy(true); setError(''); setResult(null); setNotice(''); setTiles([]);
    const found = candidates(data, pin.latitude, pin.longitude, count, config.max_radius_km);
    const info = assess(found, count);
    if (info.available < count) {
      setBusy(false);
      setError(insufficientMessage(info.available, config.max_radius_km));
      return;
    }
    const plan = planStages({ coldEngine: !isEngineWarm(), engineRunning: engineRunning() });
    setRun({ plan, stage: 'locate', fraction: 0, startedAt: Date.now(), computeStartedAt: null });
    try {
      const { png, summary } = await runSynthesis(
        { config, shardZoom: data.index.shard_zoom, candidates: found, count },
        ({ stage, fraction }) => {
          const id = (stage === 'done' ? 'finish' : stage) as StageId;
          if (id in STAGES) advance(token, { stage: id, fraction });
        },
        (sources) => { if (sequence.current === token) setTiles(sources); });
      if (sequence.current !== token) return;
      setEngineWarm(true);
      imageUrl.current = URL.createObjectURL(new Blob([png], { type: 'image/png' }));
      const shareUrl = shareUrlFor(pin, count);
      setResult({ url: imageUrl.current, summary, shareUrl });
      window.history.replaceState(null, '', shareUrl);
      setRun(null); setBusy(false);
    } catch (err) {
      if (sequence.current === token) { setRun(null); setBusy(false); setError((err as Error).message); }
    }
  }

  function cancel() {
    reset();
    setNotice('Canceled.');
  }

  function enterCoordinates(event: React.FormEvent) {
    event.preventDefault();
    const decimal = /^[+-]?(?:\d+(?:[.,]\d*)?|[.,]\d+)$/;
    const lat = Number(latitude.trim().replace(',', '.')), lon = Number(longitude.trim().replace(',', '.'));
    if (!decimal.test(latitude.trim()) || !decimal.test(longitude.trim()) || !Number.isFinite(lat) || !Number.isFinite(lon) || lat < -90 || lat > 90 || lon < -180 || lon > 180) {
      setError('Enter valid latitude (−90 to 90) and longitude (−180 to 180).'); return;
    }
    pick({ latitude: lat, longitude: lon });
  }

  async function share() {
    if (!result) return;
    try { await navigator.clipboard.writeText(result.shareUrl); setNotice('Share link copied.'); }
    catch { setNotice(`Share this URL: ${result.shareUrl}`); }
  }

  const buttonLabel = busy ? (run ? 'Building your mark…' : 'Working…') : 'Generate average graffiti';

  return <div className="app">
    <header><a className="brand" href={import.meta.env.BASE_URL}>flock<span>form</span></a></header>
    <main>
      {config && data ? <MapView config={config} data={data} pin={pin} onPin={pick} />
        : <div className="map-placeholder">{error || 'Loading the atlas…'} {error && <button onClick={() => setReload((n) => n + 1)}>Retry</button>}</div>}
      <aside>
        <div className="eyebrow">LOCAL EXPRESSION / SYNTHESIZED</div>
        <h1>What does a<br />place look like?</h1>
        <p className="intro">Drop a pin. Discover a new mark shaped by the graffiti around it.</p>
        <form onSubmit={enterCoordinates} className="coordinates">
          <label>Latitude<input type="text" inputMode="decimal" autoComplete="off" value={latitude} onChange={(e) => setLatitude(e.target.value)} placeholder="52.520000" required /></label>
          <label>Longitude<input type="text" inputMode="decimal" autoComplete="off" value={longitude} onChange={(e) => setLongitude(e.target.value)} placeholder="13.405000" required /></label>
          <button className="secondary coordinate-button" type="submit">Place pin</button>
        </form>
        <label className="sample-label">Graffiti samples <input type="number" min="3" max="100" step="1" value={count} disabled={busy} onChange={(e) => { setCount(Number(e.target.value)); clearImage(); setResult(null); }} /></label>
        <p className="small">Up to {config?.max_radius_km ?? '…'} km from your pin. Colored cells show observed samples—not guaranteed availability.</p>
        <button className="primary" disabled={!pin || !config || !data || busy || !Number.isInteger(count) || count < 3 || count > 100} onClick={() => void generate()}>{buttonLabel}<span aria-hidden="true">↗</span></button>
        <DeviceNote capability={capability} engineWarm={engineWarm} onRetest={retest} />
        <div aria-live="polite" aria-atomic="true">{error && config && <p className="error" role="alert">{error}</p>}{notice && <p className="notice">{notice}</p>}</div>
        <div className={`result ${busy ? 'loading' : ''}`} aria-busy={busy}>
          {result ? <img className="final" src={result.url} alt="Location-weighted synthesized graffiti" />
            : run && tiles.length ? <Mosaic tiles={tiles} run={run} />
            : <div className="empty-result"><span aria-hidden="true">∿</span><p>{busy ? 'Looking for nearby tags' : 'Your collective mark appears here'}</p></div>}
        </div>
        {run && <ProgressPanel run={run} speed={speedFactor(capability)} onCancel={cancel} />}
        {result && <>
          <div className="stats"><div><strong>{result.summary.tag_count}</strong><span>tags</span></div><div><strong>{result.summary.photo_count}</strong><span>photos</span></div><div><strong>{result.summary.max_distance_km.toFixed(2)}</strong><span>km reach</span></div></div>
          <div className="result-actions"><a className="secondary" href={result.url} download="flockform.png">Download PNG</a><button className="secondary" onClick={() => void share()}>Copy share link</button></div>
        </>}
        <details><summary>How this works</summary><p>Nearby, usable graffiti shapes contribute to a distance-weighted graph synthesis. This is a creative composite, not a literal pixel average or a census of local graffiti. Original photographs are never served by this site.</p><p>Everything runs in your browser: the site is static, so your device downloads the small outlines of the nearby tags (typically under 1 MB), combines them, and draws the result. Your pin never leaves your device. Only the public map provider receives map requests.</p></details>
        <footer className="site-footer">
          <p>Mask data: <a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a>, contains imagery © Mapillary contributors and own photos · Code: MIT · <a href={GITHUB_URL}>Source on GitHub</a></p>
        </footer>
      </aside>
    </main>
  </div>;
}

createRoot(document.getElementById('root')!).render(<React.StrictMode><App /></React.StrictMode>);
