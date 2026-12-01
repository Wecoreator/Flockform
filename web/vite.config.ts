import { cpSync, existsSync, readFileSync, rmSync, statSync } from 'node:fs';
import { dirname, extname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';
import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';
import pyodidePackage from './node_modules/pyodide/package.json';

const root = dirname(fileURLToPath(import.meta.url));
const realData = join(root, 'public', 'data');
const demoData = join(root, 'demo-data');
const hasRealData = () => existsSync(join(realData, 'index.json'));
const demoOnly = process.env.FLOCKFORM_DEMO === '1';
const TYPES: Record<string, string> = { '.json': 'application/json', '.zip': 'application/zip' };

/** Data for the static site: real export in public/data, demo data as a dev fallback or when FLOCKFORM_DEMO=1. */
function flockformData(): Plugin {
  let outDir = 'dist';
  let base = '/';
  const serveDemo = (middlewares: { use: (fn: (req: any, res: any, next: () => void) => void) => void }) => {
    middlewares.use((req, res, next) => {
      let path: string = (req.url ?? '').split('?')[0];
      if (base !== '/' && path.startsWith(base)) path = '/' + path.slice(base.length);
      if (!path.startsWith('/data/') || (hasRealData() && !demoOnly)) return next();
      const file = resolve(demoData, '.' + decodeURIComponent(path.slice('/data'.length)));
      if (!file.startsWith(demoData) || !existsSync(file) || !statSync(file).isFile()) return next();
      res.setHeader('Content-Type', TYPES[extname(file)] ?? 'application/octet-stream');
      res.end(readFileSync(file));
    });
  };
  return {
    name: 'flockform-data',
    configResolved(config) { outDir = resolve(root, config.build.outDir); base = config.base; },
    configureServer(server) { serveDemo(server.middlewares); },
    buildStart() {
      if (this.meta.watchMode || demoOnly || hasRealData()) return;
      this.error('No data found: web/public/data/index.json is missing. Run "npm run export" (needs the database) '
        + 'to create it, or build with demo data: FLOCKFORM_DEMO=1 npm run build');
    },
    closeBundle() {
      if (demoOnly) {
        rmSync(join(outDir, 'data'), { recursive: true, force: true });
        cpSync(demoData, join(outDir, 'data'), { recursive: true });
      }
      const result = spawnSync(process.env.FLOCKFORM_PYTHON ?? 'python',
        [join(root, 'scripts', 'build-code-bundle.py'), join(outDir, 'data')], { stdio: 'inherit' });
      if (result.error || result.status !== 0) this.error(`Could not build browser synthesis bundle: ${result.error ?? result.status}`);
    },
  };
}

export default defineConfig(({ command, isPreview }) => {
  const raw = process.env.FLOCKFORM_BASE ?? (command === 'build' || isPreview ? '/Flockform/' : '/');
  const base = `/${raw.replace(/^\/+|\/+$/g, '')}/`.replace(/^\/\/$/, '/');
  return {
    base,
    plugins: [react(), flockformData()],
    define: { __PYODIDE_VERSION__: JSON.stringify(pyodidePackage.version) },
    worker: { format: 'es' as const },
    build: { sourcemap: false },
  };
});
