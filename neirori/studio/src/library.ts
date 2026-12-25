import { decode } from './features'
export type Voice = {
  id: string
  name: string
  src?: string
  pcm?: Float32Array
  desc?: string
  seconds: number
  language?: string
}
export function transaction(method: string, v?: Voice): Promise<any> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open('neirori', 1)
    req.onupgradeneeded = () => req.result.createObjectStore('voices', { keyPath: 'id' })
    req.onerror = () => reject(req.error)
    req.onsuccess = () => {
      const db = req.result,
        tx = db.transaction('voices', method === 'all' ? 'readonly' : 'readwrite'),
        os = tx.objectStore('voices')
      const r = method === 'all' ? os.getAll() : method === 'put' ? os.put(v!) : os.delete(v!.id)
      tx.oncomplete = () => {
        db.close()
        resolve(r.result)
      }
      tx.onabort = () => {
        db.close()
        reject(tx.error)
      }
    }
  })
}
export async function clip(file: Blob) {
  const x = await decode(await file.arrayBuffer())
  let at = 0
  for (; at < x.length - 480; at += 480) {
    let power = 0
    for (let i = 0; i < 480; i++) power += x[at + i] ** 2
    if (power > 480 * 0.008 ** 2) break
  }
  const start = Math.min(x.length - 28800, Math.max(0, at - 2880))
  return x.slice(start, start + 144000)
}
export async function voicePCM(v: Voice) {
  if (!v.pcm) v.pcm = await decode(await (await fetch('./presets/' + v.src)).arrayBuffer())
  return v.pcm
}
