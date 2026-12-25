self.addEventListener('install', () => self.skipWaiting())
self.addEventListener('activate', (e) => e.waitUntil(self.clients.claim()))
self.addEventListener('fetch', (e) => {
  const r = e.request
  if (
    new URL(r.url).origin !== location.origin ||
    r.method !== 'GET' ||
    (r.cache === 'only-if-cached' && r.mode !== 'same-origin')
  )
    return
  e.respondWith(
    fetch(r).then((res) => {
      if (!res.ok || res.type === 'opaque') return res
      const h = new Headers(res.headers)
      h.set('Cross-Origin-Embedder-Policy', 'require-corp')
      h.set('Cross-Origin-Opener-Policy', 'same-origin')
      return new Response(res.body, { headers: h, status: res.status, statusText: res.statusText })
    }),
  )
})
