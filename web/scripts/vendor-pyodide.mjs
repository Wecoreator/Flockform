// Copies the Pyodide runtime and the few Python wheels the synthesis needs into public/pyodide/<version>/
// so the site serves them itself (strict CSP, no third-party CDN at runtime). Idempotent; verifies hashes.
import { createHash } from 'node:crypto';
import { copyFileSync, existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const pkgDir = join(root, 'node_modules', 'pyodide');
const { version } = JSON.parse(readFileSync(join(pkgDir, 'package.json'), 'utf8'));
const lock = JSON.parse(readFileSync(join(pkgDir, 'pyodide-lock.json'), 'utf8'));
const out = join(root, 'public', 'pyodide', version);
mkdirSync(out, { recursive: true });

const WANTED = ['numpy', 'opencv-python', 'pillow', 'tqdm'];
const wheels = new Set();
const visit = (name) => {
  const pkg = lock.packages[name];
  if (!pkg) throw new Error(`Pyodide ${version} has no package "${name}"`);
  if (wheels.has(name)) return;
  wheels.add(name);
  (pkg.depends ?? []).forEach(visit);
};
WANTED.forEach(visit);

const sha256 = (path) => createHash('sha256').update(readFileSync(path)).digest('hex');
const files = ['pyodide.asm.js', 'pyodide.asm.wasm', 'python_stdlib.zip', 'pyodide-lock.json'];
for (const file of files) copyFileSync(join(pkgDir, file), join(out, file));

for (const name of wheels) {
  const { file_name: file, sha256: expected } = lock.packages[name];
  const target = join(out, file);
  const local = join(pkgDir, file);
  if (existsSync(target) && sha256(target) === expected) continue;
  if (existsSync(local) && sha256(local) === expected) { copyFileSync(local, target); continue; }
  const url = `https://cdn.jsdelivr.net/pyodide/v${version}/full/${file}`;
  console.log(`Downloading ${url}`);
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  writeFileSync(target, Buffer.from(await response.arrayBuffer()));
  if (sha256(target) !== expected) throw new Error(`${file}: checksum mismatch`);
}

const manifest = [...files, ...[...wheels].map((name) => lock.packages[name].file_name)]
  .map((file) => ({ file, bytes: statSync(join(out, file)).size }));
writeFileSync(join(out, 'manifest.json'), JSON.stringify({ version, files: manifest }));
console.log(`Pyodide ${version}: ${manifest.length} files, ${(manifest.reduce((n, f) => n + f.bytes, 0) / 1048576).toFixed(1)} MiB -> ${out}`);
