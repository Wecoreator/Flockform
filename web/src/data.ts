// Static data access plus TypeScript ports of flockform/web/static_selection.py and the coverage /
// pin helpers in flockform/web/static_selection.py. Keep float operations in the same order as the Python.
import type { FeatureCollection } from 'geojson';

export type Settings = Record<string, unknown> & { sample_count: number };
export type Config = {
  sample_count: number; max_radius_km: number; map_style_url: string; settings: Settings;
  code_url: string; generated_at: string;
};
export type Index = { format: number; shard_zoom: number; photos: [number, number, number][]; tags: [number, number][] };
export type Candidate = { photo_id: number; tag_index: number; latitude: number; longitude: number; distance_km: number };
export type Mask = { n: string; s: string; c: number[] | null };
export type Coverage = FeatureCollection & { visibleTagCount: number; grid: { cell_size_projected_m: number; aggregated: boolean } };
export type Loaded = { index: Index; byPhoto: number[][] };

export const DATA_URL = `${import.meta.env?.BASE_URL ?? '/'}data/`;

// ---- loading (cached, concurrent fetches deduplicated) -------------------------------------

const files = new Map<string, Promise<unknown>>();
function fetchJson<T>(path: string, base = DATA_URL, options?: RequestInit): Promise<T> {
  const key = base + path;
  let promise = files.get(key) as Promise<T> | undefined;
  if (!promise) {
    promise = fetch(key, options).then((response) => {
      if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`);
      return response.json() as Promise<T>;
    });
    files.set(key, promise);
    promise.catch(() => files.delete(key)); // allow a retry after a failure
  }
  return promise;
}

export const loadConfig = (base = DATA_URL) => fetchJson<Config>('config.json', base, { cache: 'no-cache' });

export function buildLoaded(index: Index): Loaded {
  const byPhoto: number[][] = index.photos.map(() => []);
  for (const [row, tag] of index.tags) byPhoto[row].push(tag);
  return { index, byPhoto };
}

const loaded = new Map<string, Promise<Loaded>>();
export function loadIndex(base = DATA_URL): Promise<Loaded> {
  let promise = loaded.get(base);
  if (!promise) {
    promise = fetchJson<Index>('index.json', base).then(buildLoaded);
    loaded.set(base, promise);
    promise.catch(() => loaded.delete(base));
  }
  return promise;
}

const MAX_LATITUDE = 85.0511287798;

/** Slippy-map tile of a photo, see tile_for in export_static.py. */
export function tileFor(lat: number, lon: number, zoom: number): [number, number] {
  const n = 2 ** zoom;
  lat = Math.max(-MAX_LATITUDE, Math.min(MAX_LATITUDE, lat));
  const x = Math.floor((lon + 180) / 360 * n);
  const y = Math.floor((1 - Math.asinh(Math.tan(lat * Math.PI / 180)) / Math.PI) / 2 * n);
  return [Math.max(0, Math.min(n - 1, x)), Math.max(0, Math.min(n - 1, y))];
}

type TagRef = { photo_id: number; tag_index: number; latitude: number; longitude: number };

/** Mask data for the given tags; fetches each needed shard once. */
export async function loadMasks(tags: TagRef[], zoom: number, base = DATA_URL, onProgress?: (fraction: number) => void) {
  const shards = new Map<string, TagRef[]>();
  for (const tag of tags) {
    const [x, y] = tileFor(tag.latitude, tag.longitude, zoom);
    const name = `masks/${zoom}-${x}-${y}.json`;
    const list = shards.get(name) ?? [];
    list.push(tag);
    shards.set(name, list);
  }
  const masks: Record<string, Mask> = {};
  let done = 0;
  await Promise.all([...shards].map(async ([name, wanted]) => {
    const shard = await fetchJson<Record<string, Mask>>(name, base);
    for (const tag of wanted) {
      const key = `${tag.photo_id}:${tag.tag_index}`;
      if (!(key in shard)) throw new Error(`Missing mask data for ${key}`);
      masks[key] = shard[key];
    }
    onProgress?.(++done / shards.size);
  }));
  return masks;
}

// ---- geometry (ports of static_selection.py) ----------------------------------

const MERCATOR_RADIUS = 6378137.0;
const MERCATOR_HALF_WORLD = Math.PI * MERCATOR_RADIUS;
const MERCATOR_WORLD = 2 * MERCATOR_HALF_WORLD;
const MERCATOR_MAX_LATITUDE = Math.atan(Math.sinh(Math.PI)) * 180 / Math.PI;
const LOCAL_COVERAGE_LEVEL = 14;
const SELECTION_CELL_METRES = 10.0;
const EARTH_RADIUS_METRES = 6371008.8;
const WGS84_A = 6378137.0, WGS84_B = 6356752.314245179;
const SPHERE_RADIUS_M = (2 * WGS84_A + WGS84_B) / 3;

const rad = (deg: number) => deg * Math.PI / 180;
const deg = (radians: number) => radians * 180 / Math.PI;

/** Python's round(): halves go to the even integer. */
function roundHalfEven(x: number): number {
  const floor = Math.floor(x), diff = x - floor;
  if (diff < 0.5) return floor;
  if (diff > 0.5) return floor + 1;
  return floor % 2 === 0 ? floor : floor + 1;
}

/** Python's float %: the result takes the sign of the divisor. */
function pyMod(x: number, y: number): number {
  let r = x % y;
  if (r !== 0 && (r < 0) !== (y < 0)) r += y;
  return r;
}

export function snapSelectionPoint(latitude: number, longitude: number): [number, number] {
  const latitudeBands = Math.ceil(Math.PI * EARTH_RADIUS_METRES / SELECTION_CELL_METRES);
  const band = Math.min(latitudeBands - 1, Math.max(0, Math.floor((latitude + 90) / 180 * latitudeBands)));
  const snappedLatitude = -90 + (band + 0.5) * 180 / latitudeBands;
  const longitudeCells = Math.max(1, roundHalfEven(2 * Math.PI * EARTH_RADIUS_METRES *
    Math.cos(rad(snappedLatitude)) / SELECTION_CELL_METRES));
  const wrapped = pyMod(longitude + 180, 360);
  const column = Math.min(longitudeCells - 1, Math.floor(wrapped / 360 * longitudeCells));
  return [snappedLatitude, -180 + (column + 0.5) * 360 / longitudeCells];
}

export function project(longitude: number, latitude: number): [number, number] {
  latitude = Math.max(-MERCATOR_MAX_LATITUDE, Math.min(MERCATOR_MAX_LATITUDE, latitude));
  return [MERCATOR_RADIUS * rad(longitude), MERCATOR_RADIUS * Math.asinh(Math.tan(rad(latitude)))];
}

export function unproject(x: number, y: number): [number, number] {
  return [deg(x / MERCATOR_RADIUS), deg(Math.atan(Math.sinh(y / MERCATOR_RADIUS)))];
}

function coverageGrid(west: number, south: number, east: number, north: number, localLevel: number): [number, number, number, number, number] {
  let level = localLevel;
  const [westX, southY] = project(west, south);
  const [eastX, northY] = project(east, north);
  const width = east >= west ? eastX - westX : MERCATOR_WORLD - westX + eastX;
  let step = MERCATOR_WORLD / (2 ** level);
  while (level > 0 && (width / step + 2) * ((northY - southY) / step + 2) > 5000) { level -= 1; step *= 2; }
  const last = 2 ** level - 1;
  const index = (value: number) => Math.max(0, Math.min(last, Math.floor((value + MERCATOR_HALF_WORLD) / step)));
  return [step, index(westX), index(eastX), index(southY), index(northY)];
}

export function sphereDistanceM(lat1: number, lon1: number, lat2: number, lon2: number): number {
  const p1 = rad(lat1), p2 = rad(lat2), dl = rad(lon2 - lon1);
  const a = Math.hypot(Math.cos(p2) * Math.sin(dl),
    Math.cos(p1) * Math.sin(p2) - Math.sin(p1) * Math.cos(p2) * Math.cos(dl));
  const b = Math.sin(p1) * Math.sin(p2) + Math.cos(p1) * Math.cos(p2) * Math.cos(dl);
  return Math.atan2(a, b) * SPHERE_RADIUS_M;
}

const compare = (a: number, b: number) => (a < b ? -1 : a > b ? 1 : 0);

/** Candidate tags sorted by (distance_km, latitude, longitude, photo_id, tag_index). */
export function candidates(data: Loaded, latitude: number, longitude: number, count: number, radiusKm: number): Candidate[] {
  const { index, byPhoto } = data;
  [latitude, longitude] = snapSelectionPoint(latitude, longitude);
  const radiusM = radiusKm * 1000;
  const near: [number, number, number][] = []; // metres, photo_id, photo_row
  index.photos.forEach(([photoId, lat, lon], row) => {
    if (byPhoto[row].length) {
      const metres = sphereDistanceM(latitude, longitude, lat, lon);
      if (metres <= radiusM) near.push([metres, photoId, row]);
    }
  });
  near.sort((a, b) => compare(a[0], b[0]) || compare(a[1], b[1]) || compare(a[2], b[2]));
  const nearest = near.slice(0, count);
  if (!nearest.length) return [];
  const boundary = Math.min(nearest[nearest.length - 1][0] + 0.000001, radiusM);
  const out: Candidate[] = [];
  for (const [metres, photoId, row] of near) {
    if (metres > boundary) break;
    const [, lat, lon] = index.photos[row];
    for (const tag of byPhoto[row]) out.push({ photo_id: photoId, tag_index: tag, latitude: lat, longitude: lon, distance_km: metres / 1000 });
  }
  out.sort((a, b) => compare(a.distance_km, b.distance_km) || compare(a.latitude, b.latitude)
    || compare(a.longitude, b.longitude) || compare(a.photo_id, b.photo_id) || compare(a.tag_index, b.tag_index));
  return out;
}

/** What a pin can deliver, from the candidate groups (select_location_tags takes groups in order until `count`). */
export function assess(found: Candidate[], count: number) {
  const locations = new Set<string>();
  let maxDistanceKm = 0;
  for (const c of found.slice(0, count)) {
    locations.add(`${c.latitude},${c.longitude}`);
    maxDistanceKm = Math.max(maxDistanceKm, c.distance_km);
  }
  return { available: found.length, tag_count: Math.min(count, found.length), location_count: locations.size,
           max_distance_km: Math.round(maxDistanceKm * 1000) / 1000 };
}

export function insufficientMessage(available: number, radiusKm: number) {
  return `Only ${available} usable tags are available within ${radiusKm} km. Choose fewer samples or another location.`;
}

export function coverageCells(data: Loaded, west: number, south: number, east: number, north: number, zoom = 10): Coverage {
  const { index, byPhoto } = data;
  const localLevel = LOCAL_COVERAGE_LEVEL + (zoom >= 15 ? 1 : 0);
  const [step, left, right, bottom, top] = coverageGrid(west, south, east, north, localLevel);
  const [cellWest, cellSouth] = unproject(left * step - MERCATOR_HALF_WORLD, bottom * step - MERCATOR_HALF_WORLD);
  const [cellEast, cellNorth] = unproject((right + 1) * step - MERCATOR_HALF_WORLD, (top + 1) * step - MERCATOR_HALF_WORLD);
  const cells = new Map<number, { x: number; y: number; tags: number; photos: number }>();
  let visibleTagCount = 0;
  index.photos.forEach(([, lat, lon], row) => {
    const tags = byPhoto[row].length;
    if (!tags) return;
    if (south <= lat && lat <= north && (west <= east ? west <= lon && lon <= east : lon >= west || lon <= east)) {
      visibleTagCount += tags;
    }
    if (!(cellSouth <= lat && lat <= cellNorth)) return;
    const inside = west <= east ? (cellWest <= lon && lon <= cellEast) : (lon >= cellWest || lon <= cellEast);
    if (!inside) return;
    const [px, py] = project(lon, lat);
    const x = Math.floor(Math.min(Math.max(px + MERCATOR_HALF_WORLD, 0), MERCATOR_WORLD - 1e-6) / step);
    const y = Math.floor(Math.min(Math.max(py + MERCATOR_HALF_WORLD, 0), MERCATOR_WORLD - 1e-6) / step);
    const key = x * 4294967296 + y;
    const cell = cells.get(key) ?? { x, y, tags: 0, photos: 0 };
    cell.tags += tags;
    cell.photos += 1;
    cells.set(key, cell);
  });
  const features = [...cells.values()].sort((a, b) => a.x - b.x || a.y - b.y).map(({ x, y, tags, photos }) => {
    const [x0, y0] = unproject(x * step - MERCATOR_HALF_WORLD, y * step - MERCATOR_HALF_WORLD);
    const [x1, y1] = unproject((x + 1) * step - MERCATOR_HALF_WORLD, (y + 1) * step - MERCATOR_HALF_WORLD);
    return { type: 'Feature' as const, properties: { tag_count: tags, photo_count: photos },
             geometry: { type: 'Polygon' as const, coordinates: [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]] } };
  });
  return { type: 'FeatureCollection', features, visibleTagCount,
           grid: { cell_size_projected_m: step, aggregated: step > MERCATOR_WORLD / (2 ** localLevel) } };
}
