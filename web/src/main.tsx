import React, { useCallback, useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import * as maplibregl from 'maplibre-gl';
import mapWorkerUrl from 'maplibre-gl/dist/maplibre-gl-worker.mjs?worker&url';
import 'maplibre-gl/dist/maplibre-gl.css';
import './style.css';
import { assess, candidates, coverageCells, insufficientMessage, loadConfig, loadIndex, snapSelectionPoint, type Config, type Loaded } from './data';
import { DeviceNote, Mosaic, ProgressPanel, type RunState } from './Synthesis';
import { useCapability, speedFactor } from './synth/capability';
import { cancelSynthesis, engineRunning, isEngineWarm, runSynthesis } from './synth/engine';
import { STAGES, planStages, type StageId } from './synth/stages';

// MapLibre 6 ships its worker separately. Let Vite bundle the worker and its
// shared-module imports instead of relying on a sibling file next to our app JS.
maplibregl.setWorkerUrl(mapWorkerUrl);

const BRAND = `${import.meta.env.BASE_URL}brand/`;
const COLORS = ['#DCEAF7', '#9FC7EA', '#4E8FCE', '#1F5F9E'] as const;
const MIN_SAMPLES = 5;
const MAX_SAMPLES = 100;
const validCount = (count: number) => Number.isInteger(count) && count >= MIN_SAMPLES && count <= MAX_SAMPLES;
const LABELS = ['1–9', '10–49', '50–149', '150+'];
const GITHUB_URL = 'https://github.com/Wecoreator/Flockform';
type Summary = { tag_count: number; photo_count: number; location_count: number; max_distance_km: number };
type Pin = { latitude: number; longitude: number };
type Result = { url: string; summary: Summary; shareUrl: string };

function decodeImage(url: string) {
  const image = new Image();
  image.src = url;
  return image.decode();
}

function MapView({ config, data, pin, reachKm, onPin }: { config: Config; data: Loaded; pin: Pin | null; reachKm: number | null; onPin: (pin: Pin) => void }) {
  const container = useRef<HTMLDivElement>(null);
  const map = useRef<maplibregl.Map | null>(null);
  const marker = useRef<maplibregl.Marker | null>(null);
  const [error, setError] = useState('');
  const ring = useRef<SVGSVGElement>(null);
  const [visible, setVisible] = useState<number | null>(null);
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
        const west = bounds.getWest(), east = bounds.getEast();
        const fullWorld = east - west >= 360;
        const wrap = (lon: number) => lon >= -180 && lon <= 180 ? lon : ((lon + 180) % 360 + 360) % 360 - 180;
        const { visibleTagCount, ...cells } = coverageCells(
          data, fullWorld ? -180 : wrap(west), bounds.getSouth(),
          fullWorld ? 180 : wrap(east), bounds.getNorth(), instance.getZoom(),
        );
        (instance.getSource('coverage') as maplibregl.GeoJSONSource).setData(cells);
        setOverview(cells.grid.aggregated);
        setVisible(visibleTagCount);
        setError('');
      } catch {
        if (live) setVisible(null);
        if (live) setError('Coverage could not be computed. You can still choose a location.');
      }
    };
    instance.on('load', () => {
      const belowLabels = instance.getStyle().layers.find((layer) => layer.type === 'symbol')?.id;
      instance.addSource('coverage', { type: 'geojson', data: { type: 'FeatureCollection', features: [] } });
      instance.addLayer({ id: 'coverage-fill', type: 'fill', source: 'coverage', paint: {
        'fill-color': ['step', ['get', 'tag_count'], COLORS[0], 10, COLORS[1], 50, COLORS[2], 150, COLORS[3]],
        'fill-opacity': 0.52,
      } }, belowLabels);
      instance.addLayer({ id: 'coverage-outline', type: 'line', source: 'coverage', paint: {
        'line-color': '#2F6FAF', 'line-opacity': 0.35, 'line-width': 0.6,
      } }, belowLabels);
      coverage();
      const schedule = () => { clearTimeout(timer); timer = setTimeout(coverage, 250); };
      instance.on('moveend', schedule);
      instance.on('resize', schedule);
    });
    instance.on('error', () => { if (live) setError('Some map tiles could not load. Coordinate entry remains available.'); });
    return () => { live = false; clearTimeout(timer); marker.current?.remove(); marker.current = null; instance.remove(); map.current = null; };
  }, [config.map_style_url, data, onPin]);

  useEffect(() => {
    if (!map.current || !pin) return;
    if (!marker.current) marker.current = new maplibregl.Marker({ color: '#FF542E' }).setLngLat([pin.longitude, pin.latitude]).addTo(map.current);
    marker.current.setLngLat([pin.longitude, pin.latitude]);
    if (!map.current.getBounds().contains([pin.longitude, pin.latitude])) {
      map.current.easeTo({ center: [pin.longitude, pin.latitude], zoom: 10 });
    }
  }, [pin]);

  useEffect(() => {
    const instance = map.current;
    const overlay = ring.current;
    if (!instance || !overlay || !pin || reachKm === null) return;
    const [lat, lon] = snapSelectionPoint(pin.latitude, pin.longitude);
    const latitude = Math.max(-85.051129, Math.min(85.051129, lat));
    const scale = maplibregl.MercatorCoordinate.fromLngLat([lon, latitude]).meterInMercatorCoordinateUnits();
    const update = () => {
      const radius = Math.max(12, reachKm * 1000 * scale * 512 * 2 ** instance.getZoom());
      [-360, 0, 360].forEach((offset, i) => {
        const { x, y } = instance.project([lon + offset, latitude]);
        const circle = overlay.children[i];
        circle.setAttribute('cx', String(x));
        circle.setAttribute('cy', String(y));
        circle.setAttribute('r', String(radius));
      });
    };
    update();
    instance.on('move', update);
    instance.on('resize', update);
    return () => { instance.off('move', update); instance.off('resize', update); };
  }, [config.map_style_url, data, onPin, pin, reachKm]);

  return <section className="map-region" aria-label="Interactive map. Click to place a pin, or use coordinate entry.">
    <div ref={container} className="map" />
    {reachKm !== null && <svg ref={ring} className="generation-ring" aria-hidden="true"><circle /><circle /><circle /></svg>}
    <div className="map-hint">Click anywhere to explore a local style</div>
    <div className="legend">
      <strong>Mapped tags per cell</strong>
      <div className="swatches">{COLORS.map((color, i) => <span key={color}><i style={{ backgroundColor: color }} />{LABELS[i]}</span>)}</div>
      {visible !== null && <p className="viewport-count">{visible.toLocaleString()} mapped {visible === 1 ? 'tag' : 'tags'} in view</p>}
      {overview && <p className="grid-note">Grouped overview &middot; zoom in for local cells</p>}
    </div>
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
  const [previews, setPreviews] = useState<string[]>([]);
  const [run, setRun] = useState<RunState | null>(null);
  const [tiles, setTiles] = useState<string[]>([]);
  const [reachKm, setReachKm] = useState<number | null>(null);
  const gallery = useRef<HTMLDialogElement>(null);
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
      setConfig(cfg); setData(loaded);
      setCount((current) => reload === 0 ? Math.max(MIN_SAMPLES, Math.min(MAX_SAMPLES, cfg.sample_count)) : current);
      setError('');
    }).catch(() => { if (live) setError('Could not load the map data. Please retry.'); });
    return () => { live = false; };
  }, [reload]);

  const clearImage = useCallback(() => {
    gallery.current?.close();
    if (imageUrl.current) URL.revokeObjectURL(imageUrl.current);
    imageUrl.current = null;
  }, []);

  const reset = useCallback(() => {
    sequence.current++;
    cancelSynthesis();
    clearImage();
    setResult(null); setPreviews([]); setRun(null); setTiles([]); setReachKm(null); setBusy(false); setError(''); setNotice('');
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
    if (validCount(n)) setCount(n);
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
    if (!pin || !config || !data || !validCount(count)) return;
    const token = ++sequence.current;
    cancelSynthesis();
    clearImage();
    setBusy(true); setError(''); setResult(null); setPreviews([]); setNotice(''); setTiles([]);
    const found = candidates(data, pin.latitude, pin.longitude, count, config.max_radius_km);
    const info = assess(found, count);
    if (info.available < count) {
      setBusy(false);
      setError(insufficientMessage(info.available, config.max_radius_km));
      return;
    }
    setReachKm(found[count - 1].distance_km);
    const plan = planStages({ coldEngine: !isEngineWarm(), engineRunning: engineRunning() });
    setRun({ plan, stage: 'locate', fraction: 0, startedAt: Date.now(), computeStartedAt: null });
    let displayedStage = 0;
    let finalReceived = false;
    try {
      const { png, summary } = await runSynthesis(
        { config, shardZoom: data.index.shard_zoom, candidates: found, count },
        ({ stage, fraction }) => {
          const id = (stage === 'done' ? 'finish' : stage) as StageId;
          if (id in STAGES) advance(token, { stage: id, fraction });
        },
        (sources, reach) => {
          if (sequence.current === token) { setTiles(sources); setReachKm(reach); }
        },
        async (stage, url) => {
          if (sequence.current !== token || finalReceived) return;
          try { await decodeImage(url); } catch { return; }
          const order = stage === 'assembly' ? 1 : 2;
          if (sequence.current !== token || finalReceived || order <= displayedStage) return;
          displayedStage = order;
          setPreviews((previous) => [...previous, url]);
        });
      if (sequence.current !== token) return;
      finalReceived = true;
      setEngineWarm(true);
      const url = URL.createObjectURL(new Blob([png], { type: 'image/png' }));
      imageUrl.current = url;
      await decodeImage(url);
      if (sequence.current !== token) return;
      const shareUrl = shareUrlFor(pin, count);
      setResult({ url, summary, shareUrl });
      window.history.replaceState(null, '', shareUrl);
      setReachKm(null); setBusy(false);
    } catch (err) {
      if (sequence.current === token) {
        finalReceived = true;
        clearImage();
        setPreviews([]); setTiles([]); setRun(null); setReachKm(null); setBusy(false); setError((err as Error).message);
      }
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
    <header><a className="brand" href={import.meta.env.BASE_URL}><img src={`${BRAND}header-logo.png`} alt="Flockform" /></a></header>
    <main>
      {config && data ? <MapView config={config} data={data} pin={pin} reachKm={reachKm} onPin={pick} />
        : <div className="map-placeholder">{error || 'Loading the atlas…'} {error && <button onClick={() => setReload((n) => n + 1)}>Retry</button>}</div>}
      <aside>
        <h1>What does an average graffiti look like?</h1>
        <p className="intro">Drop a pin. Discover a new tag shaped by the real graffitis on the street around it.</p>
        <details className="advanced-settings"><summary>Advanced settings</summary>
        <form onSubmit={enterCoordinates} className="coordinates">
          <label>Latitude<input type="text" inputMode="decimal" autoComplete="off" value={latitude} onChange={(e) => setLatitude(e.target.value)} placeholder="52.520000" required /></label>
          <label>Longitude<input type="text" inputMode="decimal" autoComplete="off" value={longitude} onChange={(e) => setLongitude(e.target.value)} placeholder="13.405000" required /></label>
          <button className="secondary coordinate-button" type="submit">Place pin</button>
        </form>
        <label className="sample-label">Graffiti samples <input type="number" min={MIN_SAMPLES} max={MAX_SAMPLES} step="1" value={count || ''} disabled={busy} onChange={(e) => { setCount(Number(e.target.value)); clearImage(); setResult(null); setPreviews([]); setRun(null); setTiles([]); }} /></label>
        </details>
        <p className="small">Up to {config?.max_radius_km ?? '…'} km from your pin. Colored cells show observed samples—not guaranteed availability.</p>
        <button className="primary" style={{ '--map-blue': COLORS[3] } as React.CSSProperties} disabled={!pin || !config || !data || busy || !validCount(count)} onClick={() => void generate()}>{buttonLabel}<span aria-hidden="true">↗</span></button>
        <DeviceNote capability={capability} engineWarm={engineWarm} onRetest={retest} />
        <div aria-live="polite" aria-atomic="true">{error && config && <p className="error" role="alert">{error}</p>}{notice && <p className="notice">{notice}</p>}</div>
        <div className={`result ${busy ? 'loading' : ''}`} aria-busy={busy}>
          {run && tiles.length ? <Mosaic tiles={tiles} run={run} />
            : <div className="empty-result"><img src={`${BRAND}empty-state.svg`} alt="" /><p>{busy ? 'Looking for nearby tags' : 'Your collective mark appears here'}</p></div>}
          {previews.map((url, index) => <img key={index} className="mark-frame" src={url} alt="" aria-hidden="true" />)}
          {result && <button type="button" className="mark-frame image-trigger" aria-label="Maximize generated graffiti" onClick={() => gallery.current?.showModal()}>
            <img src={result.url} alt="Location-weighted synthesized graffiti" />
          </button>}
        </div>
        {busy && run && <ProgressPanel run={run} speed={speedFactor(capability)} onCancel={cancel} />}
        {result && <>
          <div className="stats"><div><strong>{result.summary.tag_count}</strong><span>tags</span></div><div><strong>{result.summary.photo_count}</strong><span>photos</span></div><div><strong>{result.summary.max_distance_km.toFixed(2)}</strong><span>km reach</span></div></div>
          <div className="result-actions"><button type="button" className="secondary" onClick={() => gallery.current?.showModal()}>Maximize image</button><a className="secondary" href={result.url} download="flockform.png">Download PNG</a><button className="secondary" onClick={() => void share()}>Copy share link</button></div>
          <dialog ref={gallery} className="image-dialog" aria-label="Generated graffiti" onClick={(event) => { if (event.target === event.currentTarget) event.currentTarget.close(); }}>
            <button type="button" className="secondary" autoFocus onClick={() => gallery.current?.close()}>Close</button>
            <img src={result.url} alt="Location-weighted synthesized graffiti" />
          </dialog>
        </>}
        <details><summary>How this works</summary><p>Nearby, usable graffiti shapes contribute to a distance-weighted graph synthesis. This is a creative composite, not a literal pixel average or a census of local graffiti. Original photographs are never served by this site.</p><p>Everything runs in your browser: the site is static, so your device downloads the small outlines of the nearby tags (typically under 1 MB), combines them, and draws the result. Your pin never leaves your device. Only the public map provider receives map requests.</p></details>
        <footer className="site-footer">
          <p>Created by Paul Ammann.</p>
          <p>Graffiti used by this non-commercial project is not manually reviewed and may contain offensive or illegal content. Its inclusion is for representation only and does not imply affiliation with or endorsement of its creators or content.</p>
          <p>Mask data: <a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a>, contains imagery © Mapillary contributors and own photos · Code: MIT · <a href={GITHUB_URL}>Source on GitHub</a></p>
        </footer>
      </aside>
    </main>
  </div>;
}

createRoot(document.getElementById('root')!).render(<React.StrictMode><App /></React.StrictMode>);
