// The sender tracks acknowledgments. Capacity exceeds three six-second blocks.
class PhrasePlayer extends AudioWorkletProcessor {
  constructor() {
    super()
    this.data = new Float32Array(24000 * 20)
    this.r = 0
    this.w = 0
    this.ends = []
    this.paused = false
    this.port.onmessage = ({ data: m }) => {
      if (m.type === 'pause') this.paused = m.on
      if (m.type === 'stop') {
        this.stopped = true
        this.r = this.w
        this.ends.length = 0
      }
      if (!m.pcm || this.stopped) return
      if (this.w - this.r + m.pcm.length > this.data.length) {
        this.port.postMessage({ error: 'overflow' })
        return
      }
      for (let j = 0; j < m.pcm.length; j++) this.data[this.w++ % this.data.length] = m.pcm[j]
      this.ends.push({
        end: this.w,
        id: m.id,
        from: this.w - m.pcm.length,
        first: m.first,
        last: m.last,
      })
    }
  }
  process(_, outputs) {
    if (this.stopped) return false
    if (this.paused) return true
    const y = outputs[0][0]
    for (let i = 0; i < y.length && this.r < this.w; i++) {
      const item = this.ends[0]
      if (item.first && item.from === this.r) this.port.postMessage({ playing: item.id })
      y[i] = this.data[this.r++ % this.data.length]
      if (this.r === item.end) {
        this.ends.shift()
        this.port.postMessage({ consumed: true, played: item.last ? item.id : null })
      }
    }
    return true
  }
}
registerProcessor('phrase-player', PhrasePlayer)
