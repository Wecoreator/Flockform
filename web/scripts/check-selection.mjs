// Parity test: the TypeScript candidates/coverage/snapping (src/data.ts) must match the Python
// reference (flockform/web/static_selection.py) on the demo data and on a synthetic index.
//   npm test            (Python: $FLOCKFORM_PYTHON, default "python", run from the repo root)
// Needs Node >= 22.6 (runs the .ts source directly via type stripping).
import { spawnSync } from 'node:child_process';
import { mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { buildLoaded, candidates, coverageCells, snapSelectionPoint, tileFor } from '../src/data.ts';

const web = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const repo = resolve(web, '..');

// Deterministic synthetic index: clusters (some sharing coordinates), the antimeridian, high latitudes.
function synthetic() {
  let seed = 12345;
  const rnd = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296;
  const centers = [[52.52, 13.405], [48.8566, 2.3522], [0.0, -179.99], [-0.1, 179.98], [78.2, 15.6], [-54.8, -68.3], [35.68, 139.69]];
  const photos = [], tags = [];
  let id = 1;
  for (const [lat, lon] of centers) {
    for (let i = 0; i < 70; i++) {
      let la = Math.round((lat + (rnd() - 0.5) * 0.3) * 1e4) / 1e4;
      let lo = Math.round((lon + (rnd() - 0.5) * 0.3) * 1e4) / 1e4;
      if (lo > 180) lo -= 360; if (lo < -180) lo += 360;
      if (i % 9 === 0 && photos.length) { [, la, lo] = photos[photos.length - 1]; } // identical coordinates
      photos.push([id++, la, lo]);
      const n = 1 + Math.floor(rnd() * 3);
      for (let t = 0; t < n; t++) tags.push([photos.length - 1, t]);
    }
  }
  photos.push([id++, 12.0, 12.0]); // photo without usable tags
  return { format: 1, shard_zoom: 10, photos, tags };
}

const demo = JSON.parse(readFileSync(join(web, 'demo-data', 'index.json'), 'utf8'));
const datasets = { demo, synthetic: synthetic() };
const pins = [[52.52, 13.405], [52.5165, 13.3779], [52.6, 13.5], [48.86, 2.35], [0.0, 180.0], [0.0, -180.0], [-0.05, 179.995],
  [78.22, 15.62], [-54.8, -68.3], [35.7, 139.7], [89.9, 10], [-89.9, -170], [0.0001, 0.0001], [51.0, 13.0]];
const cases = [];
for (const name of Object.keys(datasets)) {
  for (const [lat, lon] of pins) for (const [count, radius] of [[3, 10], [6, 10], [40, 5], [100, 25]]) cases.push({ name, lat, lon, count, radius });
}
const views = [[13.3, 52.4, 13.5, 52.6], [13.38, 52.51, 13.42, 52.53], [-180, -85, 180, 85], [2.0, 48.5, 2.7, 49.1],
  [170, -5, -170, 5], [-180, -1, -178, 1], [5, 70, 30, 82], [-70, -56, -66, -53], [139.0, 35.0, 140.0, 36.0], [13.38, 52.51, 13.42, 52.53, 15]]; // [west, south, east, north, optional zoom]

const tmp = mkdtempSync(join(tmpdir(), 'flockform-check-'));
writeFileSync(join(tmp, 'input.json'), JSON.stringify({ datasets, pins, cases, views }));
const program = `
import json, sys
from flockform.web.static_selection import candidates, coverage_cells, snap_selection_point, tags_by_photo
data = json.load(open(sys.argv[1]))
out = {"snap": [list(snap_selection_point(lat, lon)) for lat, lon in data["pins"]], "candidates": [], "coverage": []}
by = {name: tags_by_photo(index) for name, index in data["datasets"].items()}
for c in data["cases"]:
    out["candidates"].append(candidates(data["datasets"][c["name"]], c["lat"], c["lon"], c["count"], c["radius"], by[c["name"]]))
for name, index in data["datasets"].items():
    for w, s, e, n, *zoom in data["views"]:
        out["coverage"].append(coverage_cells(index, w, s, e, n, zoom[0] if zoom else 10, by[name]))
json.dump(out, open(sys.argv[2], "w"))
`;
const python = process.env.FLOCKFORM_PYTHON || 'python';
const run = spawnSync(python, ['-c', program, join(tmp, 'input.json'), join(tmp, 'expected.json')], { cwd: repo, encoding: 'utf8' });
if (run.status !== 0) {
  console.error(`Could not run the Python reference with "${python}" (set FLOCKFORM_PYTHON):\n${run.stderr || run.error}`);
  process.exit(2);
}
const expected = JSON.parse(readFileSync(join(tmp, 'expected.json'), 'utf8'));

let failures = 0, checks = 0;
const fail = (message) => { failures++; if (failures <= 15) console.error('FAIL', message); };
const near = (a, b, rel = 1e-9) => Math.abs(a - b) <= rel * Math.max(1, Math.abs(a), Math.abs(b));
const check = (ok, message) => { checks++; if (!ok) fail(message); };

pins.forEach(([lat, lon], i) => {
  const [slat, slon] = snapSelectionPoint(lat, lon);
  check(near(slat, expected.snap[i][0], 1e-12) && near(slon, expected.snap[i][1], 1e-12), `snap ${lat},${lon}: ${slat},${slon} vs ${expected.snap[i]}`);
});

const loaded = Object.fromEntries(Object.entries(datasets).map(([name, index]) => [name, buildLoaded(index)]));
let nonEmpty = 0;
cases.forEach((c, i) => {
  const got = candidates(loaded[c.name], c.lat, c.lon, c.count, c.radius), want = expected.candidates[i];
  const label = `candidates ${JSON.stringify(c)}`;
  if (want.length) nonEmpty++;
  if (got.length !== want.length) return fail(`${label}: ${got.length} vs ${want.length} rows`);
  checks++;
  got.forEach((g, k) => {
    const w = want[k];
    if (g.photo_id !== w.photo_id || g.tag_index !== w.tag_index || g.latitude !== w.latitude || g.longitude !== w.longitude
        || !near(g.distance_km, w.distance_km)) fail(`${label} row ${k}: ${JSON.stringify(g)} vs ${JSON.stringify(w)}`);
  });
});
check(nonEmpty > 20, `only ${nonEmpty} candidate cases returned rows; the test is not exercising anything`);

let index = 0;
for (const name of Object.keys(datasets)) {
  for (const [w, s, e, n, zoom] of views) {
    const got = coverageCells(loaded[name], w, s, e, n, zoom), want = expected.coverage[index++];
    const label = `coverage ${name} ${[w, s, e, n]}`;
    check(got.grid.aggregated === want.grid.aggregated && near(got.grid.cell_size_projected_m, want.grid.cell_size_projected_m, 1e-12), `${label}: grid`);
    if (got.features.length !== want.features.length) { fail(`${label}: ${got.features.length} vs ${want.features.length} cells`); continue; }
    got.features.forEach((f, k) => {
      const x = want.features[k];
      const same = f.properties.tag_count === x.properties.tag_count && f.properties.photo_count === x.properties.photo_count
        && f.geometry.coordinates[0].every((p, j) => near(p[0], x.geometry.coordinates[0][j][0], 1e-12) && near(p[1], x.geometry.coordinates[0][j][1], 1e-12));
      check(same, `${label} cell ${k}`);
    });
  }
}

const edge = buildLoaded({ format: 1, shard_zoom: 10,
  photos: [[1, 0, 0], [2, 0, .001], [3, 0, 179.99], [4, 0, -179.99], [5, 0, 179.95]],
  tags: [[0, 0], [0, 1], [1, 0], [2, 0], [3, 0]],
});
const partial = coverageCells(edge, 0, 0, .0005, .0005);
check(partial.features[0].properties.tag_count === 3 && partial.visibleTagCount === 2, 'viewport excludes tags in the offscreen part of a cell');
check(coverageCells(edge, 179.9, -1, -179.9, 1).visibleTagCount === 2, 'viewport count wraps across the antimeridian');
check(coverageCells(edge, 10, 10, 11, 11).visibleTagCount === 0, 'empty viewport count');

// Tile naming must match export_static.tile_for (the demo shard exists at 10-550-335).
check(tileFor(52.52, 13.405, 10).join('-') === '550-335', `tileFor ${tileFor(52.52, 13.405, 10)}`);

if (failures) { console.error(`${failures} failure(s) in ${checks} checks`); process.exit(1); }
console.log(`OK: ${checks} checks (${cases.length} candidate cases, ${views.length * 2} coverage views, ${pins.length} pins)`);
