import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import pyodidePackage from './node_modules/pyodide/package.json';

export default defineConfig({
  plugins: [react()],
  define: { __PYODIDE_VERSION__: JSON.stringify(pyodidePackage.version) },
  worker: { format: 'es' },
  server: { proxy: { '/api': 'http://127.0.0.1:8000' } },
  build: { sourcemap: false },
});
