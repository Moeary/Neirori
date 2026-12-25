import type { Engine } from './engine'
import { segment, stitch, gap } from './segments'
let engine: Engine,
  slot = 0,
  resume: (() => void) | undefined
const send = (msg: object, transfer: Transferable[] = []) => (self as any).postMessage(msg, transfer)
self.onmessage = async ({ data: m }) => {
  try {
    if (m.type === 'ack') {
      slot++
      resume?.()
      return
    }
    if (m.type === 'forget') {
      engine?.forget(m.id)
      return
    }
    if (m.type === 'load') {
      const { Engine, paths } = await import('./engine')
      paths(m.base, m.models)
      engine = new Engine(m.tier, m.backend, m.threads)
      send({ ready: await engine.load() })
      return
    }
    const sections = m.stream ? segment(m.text) : [m.text]
    if (!sections.length) throw Error('text')
    send({ sections })
    const ref = await engine.setReference(m.pcm, m.id)
    send({ ref })
    slot = 2
    let tail: Float32Array = new Float32Array()
    for (const [i, text] of sections.entries()) {
      if (!slot)
        await new Promise<void>((r) => {
          resume = r
        })
      resume = undefined
      slot--
      const r = await engine.speak(text, m.steps, 91027 + i * 31, m.speed, m.tau)
      const result = m.stream
        ? stitch(r.pcm, tail, i ? gap(sections[i - 1]) : 0, i === sections.length - 1)
        : { pcm: r.pcm, tail }
      tail = result.tail
      send(
        {
          pcm: result.pcm,
          id: i,
          seconds: r.metrics.seconds,
          work: r.metrics.rtf * r.metrics.seconds,
        },
        [result.pcm.buffer],
      )
    }
  } catch (e) {
    send({ error: String(e) })
  }
}
