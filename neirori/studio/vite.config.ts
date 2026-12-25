import { defineConfig } from 'vite'
const headers = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
}
export default defineConfig({
  base: './',
  server: { headers },
  preview: { headers },
  worker: { format: 'es' },
  build: { outDir: '../../web', emptyOutDir: true, target: 'es2022', modulePreload: false },
  optimizeDeps: { exclude: ['onnxruntime-web'] },
})
