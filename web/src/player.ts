export class Player {
  ctx = new AudioContext({ sampleRate: 24000 })
  node?: AudioWorkletNode
  cursor = 0
  stopped = false
  timers: number[] = []
  private pending: { pcm: Float32Array; id: number; offset: number }[] = []
  private outstanding = 0
  // Keep at most three six-second blocks in the worklet, even for an entire book.
  private pump() {
    while (this.node && !this.stopped && this.pending.length && this.outstanding < 3) {
      const item = this.pending[0],
        first = item.offset === 0
      const piece = item.pcm.slice(item.offset, item.offset + 6 * 24000)
      item.offset += piece.length
      const last = item.offset === item.pcm.length
      if (last) this.pending.shift()
      this.outstanding++
      this.node.port.postMessage({ pcm: piece, id: item.id, first, last }, [piece.buffer])
    }
  }
  constructor(public update: (e: any) => void) {}
  async start() {
    await this.ctx.resume()
    if (this.ctx.audioWorklet && !new URLSearchParams(location.search).has('queue'))
      try {
        await this.ctx.audioWorklet.addModule(new URL('worklet.js', document.baseURI))
        this.node = new AudioWorkletNode(this.ctx, 'phrase-player', {
          numberOfInputs: 0,
          outputChannelCount: [1],
        })
        this.node.port.onmessage = (e) => {
          if (this.stopped) return
          if (e.data.consumed) {
            this.outstanding--
            this.pump()
          }
          if (!e.data.consumed || e.data.played != null) this.update(e.data)
        }
        this.node.connect(this.ctx.destination)
      } catch {
        this.node = undefined
      }
  }
  add(pcm: Float32Array, id: number) {
    if (this.node) {
      this.pending.push({ pcm, id, offset: 0 })
      this.pump()
      return
    }
    const src = this.ctx.createBufferSource(),
      buf = this.ctx.createBuffer(1, pcm.length, 24000)
    buf.getChannelData(0).set(pcm)
    src.buffer = buf
    src.connect(this.ctx.destination)
    const at = Math.max(this.ctx.currentTime, this.cursor)
    src.start(at)
    this.cursor = at + buf.duration
    const report = () => {
      if (this.stopped) return
      if (this.ctx.currentTime >= at && this.ctx.state === 'running') this.update({ playing: id })
      else this.timers.push(window.setTimeout(report, 20))
    }
    report()
    src.onended = () => {
      if (!this.stopped) this.update({ played: id })
    }
  }
  pause(on: boolean) {
    if (this.node) this.node.port.postMessage({ type: 'pause', on })
    return on ? this.ctx.suspend() : this.ctx.resume()
  }
  close() {
    this.stopped = true
    this.pending.length = 0
    this.node?.port.postMessage({ type: 'stop' })
    this.node?.disconnect()
    this.timers.forEach((t) => clearTimeout(t))
    if (this.ctx.state !== 'closed') void this.ctx.close()
  }
}
