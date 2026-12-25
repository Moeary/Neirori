import { logMel } from './dsp.mjs'
import { chunks } from './phrases'
export { chunks }
export function phones(text: string, lex: any) {
  const seq = chunks(text, lex)
  if (seq.length !== 1) throw Error('请按短句合成。')
  return seq[0]
}
export function noise(n: number, seed = 91027, tau = 0.5) {
  let state = seed | 0
  const uniform = () => {
    state ^= state << 13
    state ^= state >>> 17
    state ^= state << 5
    return ((state >>> 0) + 0.5) / 4294967296
  }
  const v = new Float32Array(n)
  for (let j = 0; j < n; j += 2) {
    const a = Math.sqrt(-2 * Math.log(uniform())) * tau,
      b = 2 * Math.PI * uniform()
    v[j] = a * Math.cos(b)
    if (j + 1 < n) v[j + 1] = a * Math.sin(b)
  }
  return v
}
export async function decode(buf: ArrayBuffer) {
  const ctx = new OfflineAudioContext(1, 24000, 24000)
  const snd = await ctx.decodeAudioData(buf)
  if (snd.duration < 1.2) throw Error('请提供至少 1.2 秒的清晰单人语音。')
  const x = new Float32Array(snd.length)
  for (let c = 0; c < snd.numberOfChannels; c++) {
    const plane = snd.getChannelData(c)
    for (let i = 0; i < x.length; i++) x[i] += plane[i] / snd.numberOfChannels
  }
  if (!x.every(Number.isFinite) || !x.some((v) => Math.abs(v) > 0.003))
    throw Error('参考录音过于安静。')
  return x
}
function reflect(n: number, size: number) {
  return n < 0 ? -n : n >= size ? 2 * size - 2 - n : n
}
// Anti-alias low-pass, decimate 3x, then 48 ms normalized autocorrelation.
export function pitch(x: Float32Array, n: number) {
  const coeff = new Float64Array(97)
  let sum = 0
  for (let j = -48; j <= 48; j++) {
    const c =
      (j === 0 ? 0.315 : Math.sin(Math.PI * 0.315 * j) / (Math.PI * j)) *
      (0.42 + 0.5 * Math.cos((Math.PI * j) / 48) + 0.08 * Math.cos((Math.PI * j) / 24))
    coeff[j + 48] = c
    sum += c
  }
  const a = new Float64Array(Math.ceil(x.length / 3))
  for (let k = 0; k < a.length; k++) {
    let v = 0
    for (let j = -48; j <= 48; j++) v += x[reflect(k * 3 + j, x.length)] * coeff[j + 48]
    a[k] = v / sum
  }
  const f0 = new Float32Array(n),
    frame = new Float64Array(384),
    ac = new Float64Array(150)
  for (let k = 0; k < n; k++) {
    const b = Math.floor((k * 256) / 3) - 192
    let mu = 0,
      e = 0
    for (let j = 0; j < 384; j++) {
      const s = a[reflect(b + j, a.length)]
      frame[j] = s
      mu += s
      e += s * s
    }
    if (e / 384 < 0.004 ** 2) continue
    for (let j = 0; j < 384; j++) frame[j] -= mu / 384
    for (let l = 0; l < 150; l++) {
      let v = 0
      for (let j = l; j < 384; j++) v += frame[j] * frame[j - l]
      ac[l] = v
    }
    let lag = 0,
      score = 0.35 * ac[0]
    for (let l = 16; l <= 145; l++)
      if (ac[l] > score && ac[l] > ac[l - 1] && ac[l] >= ac[l + 1]) {
        score = ac[l]
        lag = l
      }
    if (lag) f0[k] = 8000 / lag
  }
  return f0
}
export function stats(pitch: Float32Array) {
  const log = Array.from(pitch)
    .filter((v) => v > 0)
    .map((v) => Math.log(v))
  if (!log.length) return Float32Array.of(0, 0.2)
  const mean = log.reduce((a, b) => a + b, 0) / log.length
  return Float32Array.of(
    mean - 5.2,
    Math.sqrt(log.reduce((s, v) => s + (v - mean) ** 2, 0) / log.length),
  )
}
export function features(x: Float32Array, filter: Float32Array) {
  const len = Math.floor(x.length / 256) + 1
  const half = Math.max(0, Math.floor((len - 512) / 2)),
    begin = Math.max(0, half - 2)
  const pcm = x.subarray(begin * 256, Math.min(x.length, (half + 514) * 256))
  const mel = logMel(pcm, filter.subarray(0, 51300), Float64Array.from(filter.subarray(51300)))
  const p = pitch(pcm, mel.length / 100)
  const start = half - begin,
    n = Math.min(len, 512)
  return { mel: mel.slice(start * 100, (start + n) * 100), stats: stats(p.slice(start, start + n)) }
}
