import { createServer } from 'node:http'
import { readFile } from 'node:fs/promises'
import { resolve, sep } from 'node:path'
import { pathToFileURL } from 'node:url'
export function serve(port = 0, isolate = true) {
  const base = resolve('dist')
  const mime = {
    html: 'text/html; charset=utf-8',
    js: 'text/javascript',
    mjs: 'text/javascript',
    css: 'text/css',
    json: 'application/json',
    svg: 'image/svg+xml',
    png: 'image/png',
    wasm: 'application/wasm',
    wav: 'audio/wav',
    txt: 'text/plain;charset=utf-8',
  }
  const server = createServer(async (req, res) => {
    try {
      const slug = decodeURIComponent(req.url.split('?')[0]).replace(/^\/+/, '')
      const path = resolve(base, slug || 'index.html')
      if (!path.startsWith(base + sep)) throw Error()
      const body = await readFile(path)
      if (isolate) {
        res.setHeader('Cross-Origin-Opener-Policy', 'same-origin')
        res.setHeader('Cross-Origin-Embedder-Policy', 'require-corp')
      }
      res.setHeader('Content-Type', mime[path.split('.').pop()] || 'application/octet-stream')
      res.setHeader('Cache-Control', 'no-store')
      res.end(body)
    } catch {
      res.writeHead(404)
      res.end()
    }
  })
  return new Promise((ok, fail) =>
    server.once('error', fail).listen(port, '127.0.0.1', () => ok(server)),
  )
}
if (import.meta.url === pathToFileURL(process.argv[1]).href)
  await serve(Number(process.argv[2] || 4174))
