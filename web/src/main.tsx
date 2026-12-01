import React, { useCallback, useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import * as maplibregl from 'maplibre-gl';
import mapWorkerUrl from 'maplibre-gl/dist/maplibre-gl-worker.mjs?worker&url';
import type { FeatureCollection } from 'geojson';
import 'maplibre-gl/dist/maplibre-gl.css';
import './style.css';
import { DeviceNote, Mosaic, ProgressPanel, type RunState } from './Synthesis';
import { useCapability, speedFactor } from './synth/capability';
import { cancelSynthesis, engineRunning, isEngineWarm, runSynthesis } from './synth/engine';
import { STAGES, planStages, type StageId } from './synth/stages';

// MapLibre 6 ships its worker separately. Let Vite bundle the worker and its
// shared-module imports instead of relying on a sibling file next to our app JS.
maplibregl.setWorkerUrl(mapWorkerUrl);

type Config = { sample_count: number; max_radius_km: number; map_style_url: string; cache_days: number | null; synthesis_code_url: string };
type Summary = { tag_count: number; photo_count: number; location_count: number; max_distance_km: number };
type Snapshot = { sources: { normalized: string; skeleton: string; color_rgb: number[] }[] };
type Job = {
  id?: string; status: 'needs_compute' | 'succeeded'; summary: Summary; image_url?: string; cache_hit?: boolean;
  key?: string; result_token?: string; snapshot?: Snapshot;
  center?: Pin; distance_km?: number; // only on the nearest-cached fallback
};
type Pin = { latitude: number; longitude: number };
type Coverage = FeatureCollection & { grid?: { cell_size_projected_m: number; aggregated: boolean } };

async function api<T>(url: string, options: RequestInit = {}): Promise<T> {
  const response = await fetch(url, { ...options, headers: { 'Content-Type': 'application/json', ...options.headers } });
  const body = await response.json();
  if (!response.ok) {
    const detail = body.detail;
    if (typeof detail === 'object' && detail?.available_count !== undefined) {
      throw new Error(`Only ${detail.available_count} usable tags are available within ${detail.max_radius_km} km. Choose fewer samples or another location.`);
    }
    throw new Error(typeof detail === 'string' ? detail : 'The request could not be completed. Please try again.');
  }
  return body;
}

function MapView({ config, pin, onPin }: { config: Config; pin: Pin | null; onPin: (pin: Pin) => void }) {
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
    let active: AbortController | null = null;
    let timer: ReturnType<typeof setTimeout>;
    let live = true;
    const coverage = async () => {
      active?.abort();
      active = new AbortController();
      const bounds = instance.getBounds();
      const params = new URLSearchParams({
        west: String(Math.max(-180, bounds.getWest())), east: String(Math.min(180, bounds.getEast())),
        south: String(Math.max(-90, bounds.getSouth())), north: String(Math.min(90, bounds.getNorth())),
        zoom: String(Math.round(instance.getZoom())),
      });
      try {
        const data = await api<Coverage>(`/api/coverage?${params}`, { signal: active.signal });
        if (!live) return;
        (instance.getSource('coverage') as maplibregl.GeoJSONSource).setData(data);
        setOverview(data.grid?.aggregated ?? false);
        setError('');
      } catch (err) {
        if ((err as Error).name !== 'AbortError' && live) setError('Coverage is temporarily unavailable. You can still choose a location.');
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
      void coverage();
      instance.on('moveend', () => { clearTimeout(timer); timer = setTimeout(() => void coverage(), 250); });
    });
    instance.on('error', () => { if (live) setError('Some map tiles could not load. Coordinate entry remains available.'); });
    return () => { live = false; clearTimeout(timer); active?.abort(); marker.current?.remove(); marker.current = null; instance.remove(); map.current = null; };
  }, [config.map_style_url, onPin]);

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

function App() {
  const [config, setConfig] = useState<Config | null>(null);
  const [pin, setPin] = useState<Pin | null>(null);
  const [latitude, setLatitude] = useState('');
  const [longitude, setLongitude] = useState('');
  const [count, setCount] = useState(50);
  const [job, setJob] = useState<Job | null>(null);
  const [localImage, setLocalImage] = useState<string | null>(null);
  const [run, setRun] = useState<RunState | null>(null);
  const [tiles, setTiles] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [reload, setReload] = useState(0);
  const [engineWarm, setEngineWarm] = useState(isEngineWarm);
  const sequence = useRef(0);
  const { capability, retest } = useCapability();

  useEffect(() => {
    const controller = new AbortController();
    api<Config>('/api/config', { signal: controller.signal }).then((value) => { setConfig(value); setCount(value.sample_count); setError(''); })
      .catch((err: Error) => { if (err.name !== 'AbortError') setError('Could not connect to the service. Please retry.'); });
    return () => controller.abort();
  }, [reload]);

  const reset = useCallback(() => {
    sequence.current++;
    cancelSynthesis();
    setJob(null); setLocalImage(null); setRun(null); setTiles([]); setBusy(false); setError(''); setNotice('');
  }, []);

  const pick = useCallback((value: Pin) => {
    reset();
    setPin(value); setLatitude(value.latitude.toFixed(6)); setLongitude(value.longitude.toFixed(6));
    window.history.replaceState(null, '', '/');
  }, [reset]);

  // Share links point at a finished result in the shared cache.
  useEffect(() => {
    const id = new URLSearchParams(window.location.search).get('generation');
    if (!id || !/^[a-f0-9-]{36}$/i.test(id)) return;
    const token = ++sequence.current;
    setBusy(true);
    api<Job>(`/api/generations/${encodeURIComponent(id)}`)
      .then((result) => { if (sequence.current === token) setJob(result); })
      .catch((err: Error) => { if (sequence.current === token) setError(err.message); })
      .finally(() => { if (sequence.current === token) setBusy(false); });
    return () => { sequence.current++; };
  }, []);

  function advance(token: number, next: Partial<RunState> & { stage: StageId }) {
    if (sequence.current !== token) return;
    setRun((previous) => previous && previous.plan.includes(next.stage) ? {
      ...previous, fraction: 0, ...next,
      computeStartedAt: previous.computeStartedAt ?? (next.stage === 'boot' || next.stage === 'graphs' ? Date.now() : null),
    } : previous);
  }

  async function generate() {
    if (!pin) return;
    const token = ++sequence.current;
    cancelSynthesis();
    setBusy(true); setError(''); setJob(null); setLocalImage(null); setNotice(''); setTiles([]);
    const canBuild = capability.state === 'capable';
    const plan = planStages({ coldEngine: !isEngineWarm(), engineRunning: engineRunning() });
    if (canBuild) setRun({ plan, stage: 'locate', fraction: 0, startedAt: Date.now(), computeStartedAt: null });
    try {
      const result = await api<Job>('/api/generations', {
        method: 'POST', body: JSON.stringify({ ...pin, sample_count: count, include_snapshot: canBuild }),
      });
      if (sequence.current !== token) return;
      if (result.status === 'succeeded') {
        setRun(null); setJob(result); setBusy(false);
        window.history.replaceState(null, '', `?generation=${result.id}`);
        setNotice('Loaded from the shared cache.');
        return;
      }
      if (!result.snapshot || !result.key || !result.result_token || !config) {
        setRun(null);
        if (capability.state !== 'limited') {
          setBusy(false);
          setError('This spot hasn’t been generated yet. Wait for the device check to finish, then try again.');
          return;
        }
        // This device can't build new marks: show the closest result that already exists and move the pin there.
        const params = new URLSearchParams({ latitude: String(pin.latitude), longitude: String(pin.longitude) });
        const nearest = await api<Job>(`/api/cached/nearest?${params}`).catch(() => null);
        if (sequence.current !== token) return;
        setBusy(false);
        if (!nearest?.center) {
          setError('Nothing has been generated yet, and this device can’t build new marks. Try again from a more powerful device.');
          return;
        }
        setPin(nearest.center);
        setLatitude(nearest.center.latitude.toFixed(6)); setLongitude(nearest.center.longitude.toFixed(6));
        setJob(nearest);
        window.history.replaceState(null, '', `?generation=${nearest.id}`);
        const km = nearest.distance_km ?? 0;
        setNotice(`Nobody has generated this spot yet, and this device can’t build new marks. Showing the closest cached result${km >= 0.05 ? `, ${km.toFixed(1)} km away` : ''}. Your pin moved there.`);
        return;
      }
      setTiles(result.snapshot.sources.map((source) => `data:image/png;base64,${source.normalized}`));
      const png = await runSynthesis(result.snapshot, config.synthesis_code_url, ({ stage, fraction }) => {
        const id = (stage === 'done' ? 'finish' : stage) as StageId;
        if (id in STAGES) advance(token, { stage: id, fraction });
      });
      if (sequence.current !== token) return;
      setEngineWarm(true);
      const url = URL.createObjectURL(new Blob([png], { type: 'image/png' }));
      setLocalImage(url);
      setJob({ status: 'succeeded', summary: result.summary });
      advance(token, { stage: 'save' });
      try {
        const saved = await api<Job>(`/api/results/${result.key}`, {
          method: 'PUT', body: new Blob([png], { type: 'image/png' }), headers: { 'Content-Type': 'image/png', 'X-Result-Token': result.result_token },
        });
        if (sequence.current !== token) return;
        setJob(saved);
        window.history.replaceState(null, '', `?generation=${saved.id}`);
        setNotice('Built on your device and added to the shared cache.');
      } catch {
        if (sequence.current === token) setNotice('Built on your device. It could not be added to the shared cache, so there is no share link.');
      }
      if (sequence.current === token) { setRun(null); setBusy(false); }
    } catch (err) {
      if (sequence.current === token) { setRun(null); setBusy(false); setError((err as Error).message); }
    }
  }

  function cancel() {
    reset();
    setNotice('Canceled. Nothing was saved.');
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
    if (!job?.id) return;
    try { await navigator.clipboard.writeText(`${window.location.origin}/?generation=${job.id}`); setNotice('Share link copied.'); }
    catch { setNotice(`Share this URL: ${window.location.origin}/?generation=${job.id}`); }
  }

  const imageSrc = localImage ?? job?.image_url;
  const limited = capability.state === 'limited';
  const buttonLabel = busy ? (run ? 'Building your mark…' : 'Working…') : limited ? 'Show closest cached result' : 'Generate average graffiti';

  return <div className="app">
    <header><a className="brand" href="/">avg<span>graffiti</span><sup> / atlas</sup></a></header>
    <main>
      {config ? <MapView config={config} pin={pin} onPin={pick} /> : <div className="map-placeholder">Connecting to the atlas… <button onClick={() => setReload((n) => n + 1)}>Retry connection</button></div>}
      <aside>
        <div className="eyebrow">LOCAL EXPRESSION / SYNTHESIZED</div>
        <h1>What does a<br />place look like?</h1>
        <p className="intro">Drop a pin. Discover a new mark shaped by the graffiti around it.</p>
        <form onSubmit={enterCoordinates} className="coordinates">
          <label>Latitude<input type="text" inputMode="decimal" autoComplete="off" value={latitude} onChange={(e) => setLatitude(e.target.value)} placeholder="52.520000" required /></label>
          <label>Longitude<input type="text" inputMode="decimal" autoComplete="off" value={longitude} onChange={(e) => setLongitude(e.target.value)} placeholder="13.405000" required /></label>
          <button className="secondary coordinate-button" type="submit">Place pin</button>
        </form>
        <label className="sample-label">Graffiti samples <input type="number" min="3" max="100" step="1" value={count} disabled={busy} onChange={(e) => { setCount(Number(e.target.value)); setJob(null); setLocalImage(null); }} /></label>
        <p className="small">Up to {config?.max_radius_km ?? '…'} km from your pin. Colored cells show observed samples—not guaranteed availability.</p>
        <button className="primary" disabled={!pin || !config || busy || !Number.isInteger(count) || count < 3 || count > 100} onClick={() => void generate()}>{buttonLabel}<span aria-hidden="true">↗</span></button>
        <DeviceNote capability={capability} engineWarm={engineWarm} onRetest={retest} />
        <div aria-live="polite" aria-atomic="true">{error && <p className="error" role="alert">{error}</p>}{notice && <p className="notice">{notice}</p>}</div>
        <div className={`result ${busy ? 'loading' : ''}`} aria-busy={busy}>
          {imageSrc && job?.status === 'succeeded' ? <img className="final" src={imageSrc} alt="Location-weighted synthesized graffiti" />
            : run && tiles.length ? <Mosaic tiles={tiles} run={run} />
            : <div className="empty-result"><span aria-hidden="true">∿</span><p>{busy ? 'Looking for nearby tags' : 'Your collective mark appears here'}</p></div>}
        </div>
        {run && <ProgressPanel run={run} speed={speedFactor(capability)} onCancel={cancel} />}
        {job?.status === 'succeeded' && imageSrc && <>
          <div className="stats"><div><strong>{job.summary.tag_count}</strong><span>tags</span></div><div><strong>{job.summary.photo_count}</strong><span>photos</span></div><div><strong>{job.summary.max_distance_km.toFixed(2)}</strong><span>km reach</span></div></div>
          <div className="result-actions"><a className="secondary" href={imageSrc} download="average-graffiti.png">Download PNG</a><button className="secondary" disabled={!job.id} onClick={() => void share()}>Copy share link</button></div>
        </>}
        <details><summary>How this works</summary><p>Nearby, usable graffiti shapes contribute to a distance-weighted graph synthesis. This is a creative composite, not a literal pixel average or a census of local graffiti. Original photographs are never served by this app.</p><p>When a mark hasn’t been built yet, your browser builds it: the server sends the small outlines of the nearby tags (about 0.5 MB), your device combines them, and the finished image is added to the shared cache so the next visitor gets it instantly. Nothing else leaves your device.</p><p>{config?.cache_days == null && config ? 'Results and share links do not expire.' : `Results and share links expire after ${config?.cache_days ?? 7} days.`} The public map provider receives map requests; your pin is sent to our API.</p></details>
      </aside>
    </main>
  </div>;
}

createRoot(document.getElementById('root')!).render(<React.StrictMode><App /></React.StrictMode>);
