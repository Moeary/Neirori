import * as ort from 'onnxruntime-web/webgpu'
import { features, noise, phones, chunks } from './features'
import { istft } from './dsp.mjs'
export type Backend = 'webgpu' | 'wasm'
const clock = () => performance.now()
type Tensor = ort.Tensor
const tensor = (x: Float32Array, d: number[]) => new ort.Tensor('float32', x, d)
function mask(n: number, t: number) {
  const a = new Uint8Array(t)
  a.fill(1, 0, Math.min(t, n))
  return new ort.Tensor('bool', a, [1, t, 1])
}
let root = '',
  models = ''
export function paths(base: string, m: string) {
  root = base
  models = m
}
async function asset(path: string) {
  const r = await fetch(
    path.startsWith('models/') ? new URL(path.slice(7), models) : new URL(path, root),
  )
  if (!r.ok) throw Error('无法加载 ' + path)
  return new Uint8Array(await r.arrayBuffer())
}
function drop(outputs: Record<string, Tensor>) {
  for (const t of Object.values(outputs)) t.dispose()
}
async function payload(dir: string) {
  const meta = await asset(dir + 'model.json'),
    settings = JSON.parse(new TextDecoder().decode(meta))
  const parts: string[] = settings.parts ?? ['weights.bin']
  if (!parts.length || parts.some((s) => !/^weights\.bin(\.\d{2})?$/.test(s)))
    throw Error('模型清单不完整。')
  const list = await Promise.all(parts.map((s) => asset(dir + s)))
  let blob = list[0]
  if (list.length > 1) {
    blob = new Uint8Array(list.reduce((a, v) => a + v.length, 0))
    let i = 0
    for (const bytes of list) {
      blob.set(bytes, i)
      i += bytes.length
    }
  }
  const spec = settings.files?.['weights.bin']
  if (spec && crypto.subtle) {
    const hash = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', blob)))
      .map((n) => n.toString(16).padStart(2, '0'))
      .join('')
    if (hash !== spec.sha256) throw Error('权重与模型版本不一致，请刷新页面。')
  }
  return { meta, settings, blob }
}
export class Engine {
  sessions: ort.InferenceSession[] = []
  cache?: Record<string, Tensor>
  private refs = new Map<string, Record<string, Tensor>>()
  private transient = false
  lex: any
  filter!: Float32Array
  meta: any
  status: any = {}
  constructor(
    public tier: string,
    public backend: Backend,
    public threads: number,
  ) {}
  async load() {
    const t0 = clock(),
      dir = 'models/' + this.tier + '/'
    ort.env.logLevel = new URLSearchParams(location.search).has('trace') ? 'verbose' : 'error'
    this.threads =
      globalThis.crossOriginIsolated && typeof SharedArrayBuffer !== 'undefined'
        ? Math.max(1, Math.min(8, this.threads))
        : 1
    ort.env.wasm.numThreads = this.threads
    if (this.backend === 'webgpu') {
      const gpu = (navigator as any).gpu
      const a = await gpu?.requestAdapter({ powerPreference: 'high-performance' })
      if (!a) throw Error('浏览器未提供 WebGPU 适配器，请选择 WASM。')
      ort.env.webgpu.adapter = a
      const info = a.info
      this.status.adapter = info
        ? {
            vendor: info.vendor,
            architecture: info.architecture,
            device: info.device,
            description: info.description,
            fallback: info.isFallbackAdapter,
          }
        : null
    }
    const names = ['voice_encoder', 'text_duration', 'dit_step']
    const [lex, { meta, settings, blob }, bank, vc, ...graphs] = await Promise.all([
      asset('lexicon_bi.json'),
      payload(dir),
      asset('mel.f32'),
      asset('models/vocos_tiny.onnx'),
      ...names.map((k) => asset(dir + k + '.onnx')),
    ])
    this.status.fetch = clock() - t0
    if (crypto.subtle) {
      for (const [i, name] of names.entries()) {
        const digest = await crypto.subtle.digest('SHA-256', graphs[i] as Uint8Array<ArrayBuffer>)
        const actual = Array.from(new Uint8Array(digest), (n) =>
          n.toString(16).padStart(2, '0'),
        ).join('')
        if (actual !== settings.files[name + '.onnx'].sha256)
          throw Error('Model graph checksum mismatch')
      }
    }
    this.lex = JSON.parse(new TextDecoder().decode(lex))
    this.meta = settings
    this.filter = new Float32Array(bank.buffer)
    const trace = new URLSearchParams(location.search).has('trace')
    const options: ort.InferenceSession.SessionOptions = {
      executionProviders: [this.backend],
      graphOptimizationLevel: 'all',
      logSeverityLevel: trace ? 0 : 3,
      ...(trace ? { logVerbosityLevel: 1, enableProfiling: true } : {}),
    }
    for (let i = 0; i < 3; i++) {
      const opts = { ...options, externalData: [{ path: 'weights.bin', data: blob }] }
      if (i === 0 && this.backend === 'webgpu')
        Object.assign(opts, { preferredOutputLocation: { kv: 'gpu-buffer' } })
      this.sessions.push(await ort.InferenceSession.create(graphs[i], opts))
    }
    this.sessions.push(await ort.InferenceSession.create(vc, options))
    this.status.cold = clock() - t0
    this.status.threads = this.threads
    this.status.backend = this.backend
    this.status.bytes = [lex, meta, bank, blob, vc, ...graphs].reduce((s, v) => s + v.byteLength, 0)
    return this.status
  }
  forget(key: string) {
    const ref = this.refs.get(key)
    if (!ref) return
    if (this.cache === ref) this.cache = undefined
    this.refs.delete(key)
    drop(ref)
  }
  async setReference(pcm: Float32Array, key?: string) {
    const known = key && this.refs.get(key)
    if (known && key) {
      if (this.transient && this.cache) drop(this.cache)
      this.transient = false
      this.cache = known
      this.refs.delete(key)
      this.refs.set(key, known)
      return { front: 0, kv: 0, total: 0, reuse: true }
    }
    const start = clock()
    const { mel, stats } = features(pcm, this.filter)
    const front = clock() - start
    await this.setFeatures(mel, stats)
    if (key) {
      this.refs.set(key, this.cache!)
      this.transient = false
      if (this.refs.size > 10) this.forget(this.refs.keys().next().value!)
    }
    return { front, kv: this.status.kv, total: clock() - start, reuse: false }
  }
  async setFeatures(mel: Float32Array, stats: Float32Array) {
    if (new URLSearchParams(location.search).has('bench'))
      Object.assign(this, { lastFeatures: { mel, stats } })
    const start = clock(),
      n = mel.length / 100
    if (!Number.isInteger(n) || n > 512 || n < 1) throw Error('参考帧长不合法')
    const rs = new Float32Array(51200)
    rs.set(mel)
    const k = Math.max(0, Math.floor((n - 384) / 2)) * 100
    const v = {
      ref: tensor(rs, [1, 512, 100]),
      rm: mask(n, 512),
      stats: tensor(stats, [1, 2]),
      prefix: tensor(rs.slice(k, k + 38400), [1, 384, 100]),
      pm: mask(n, 384),
    }
    const out = await this.sessions[0].run(v)
    if (this.cache && this.transient) drop(this.cache)
    this.cache = out
    this.transient = true
    if (this.backend === 'webgpu')
      await (await (ort.env.webgpu.device as any)).queue.onSubmittedWorkDone()
    this.status.kv = clock() - start
    this.status.kvLocation = out.kv.location
    this.status.kvRuns = (this.status.kvRuns ?? 0) + 1
    return this.status.kv
  }
  async speak(text: string, steps: number, seed: number, speed = 1, tau = this.meta.temperature) {
    const start = clock(),
      segments = chunks(text, this.lex),
      waves: Float32Array[] = []
    for (const [i, tokens] of segments.entries()) {
      const r = await this.synth(tokens, steps, seed + i, speed, tau)
      waves.push(r.pcm)
    }
    const pcm = new Float32Array(waves.reduce((n, x) => n + x.length, 0))
    let offset = 0
    for (const x of waves) {
      pcm.set(x, offset)
      offset += x.length
    }
    const seconds = offset / 24000
    return {
      pcm,
      metrics: { seconds, rtf: (clock() - start) / 1000 / seconds, segments: waves.length },
    }
  }
  async synth(
    text: string | Int32Array,
    steps: number,
    seed: number,
    speed = 1,
    tau = this.meta.temperature,
  ) {
    if (!this.cache || ![2, 4].includes(steps)) throw Error('请先载入参考音频。')
    const begin = clock()
    const ids = new ort.Tensor(
      'int32',
      typeof text === 'string' ? phones(text, this.lex) : text,
      [1, 192],
    )
    const v = this.cache
    if (
      !Number.isFinite(speed) ||
      speed < 0.75 ||
      speed > 1.35 ||
      !Number.isFinite(tau) ||
      tau < 0.4 ||
      tau > 0.8
    )
      throw Error('请确认语速和自然度设置。')
    const jitter = noise(192, seed + 17289, 1)
    const cond = await this.sessions[1].run({
      ids,
      c: v.c,
      style: v.style,
      dnoise: tensor(jitter, [1, 192]),
      speed: tensor(Float32Array.of(speed), [1, 1]),
    })
    const dur = cond.duration.data as Float32Array
    const n = dur.reduce((s, v) => s + v, 0)
    if (!Number.isInteger(n) || n < 2 || n > 1536) throw Error('预计时长超出范围，请拆成两句。')
    const width = this.meta.width
    const expanded = tensor((cond.expanded.data as Float32Array).slice(0, n * width), [1, n, width])
    const z = (cond.anchor.data as Float32Array).slice(0, n * 100)
    const eps = noise(z.length, seed, tau)
    if (new URLSearchParams(location.search).has('bench'))
      Object.assign(this, { lastNoise: eps, lastDurationNoise: jitter })
    for (let i = 0; i < z.length; i++) z[i] += eps[i]
    const afterText = clock(),
      stepMs: number[] = []
    for (let j = 0; j < steps; j++) {
      const t0 = clock()
      const out = await this.sessions[2].run({
        ...v,
        expanded,
        z: tensor(z, [1, n, 100]),
        t: tensor(Float32Array.of(j / steps), [1, 1, 1]),
      })
      const velocity = out.velocity.data as Float32Array
      for (let i = 0; i < z.length; i++) z[i] += velocity[i] / steps
      stepMs.push(clock() - t0)
    }
    const afterDiT = clock()
    const mel = new Float32Array(z.length)
    for (let j = 0; j < n; j++) for (let k = 0; k < 100; k++) mel[k * n + j] = z[j * 100 + k] * 3 - 5
    const sp = await this.sessions[3].run({ mel: tensor(mel, [1, 100, n]) })
    const afterVoc = clock()
    const pcm = istft(sp.mag.data, sp.cos.data, sp.sin.data)
    const end = clock(),
      seconds = pcm.length / 24000
    return {
      pcm,
      mel,
      dur,
      metrics: {
        n,
        steps,
        speed,
        tau,
        seconds,
        front: afterText - begin,
        dit: afterDiT - afterText,
        stepMs,
        vocos: afterVoc - afterDiT,
        istft: end - afterVoc,
        total: end - begin,
        rtf: (end - begin) / 1000 / seconds,
      },
    }
  }
  async dispose() {
    for (const key of this.refs.keys()) this.forget(key)
    if (this.cache) drop(this.cache)
    this.cache = undefined
    this.transient = false
    for (const s of this.sessions) {
      if (new URLSearchParams(location.search).has('trace')) s.endProfiling()
      await s.release()
    }
    this.sessions = []
  }
}
