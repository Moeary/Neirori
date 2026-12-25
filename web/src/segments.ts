export function segment(input: string, quick = true) {
  const result: string[] = []
  let buf = '',
    cost = 0
  const emit = () => {
    if (/[\p{L}\p{N}]/u.test(buf)) result.push(buf)
    else if (result.length) result[result.length - 1] += buf
    buf = ''
    cost = 0
  }
  const units =
    input.match(/(?:[a-z]\.){2,}|[a-z]+(?:['’-][a-z]+)*|\d+(?:\.\d+)*%?|\r?\n+|./giu) || []
  for (const u of units) {
    buf += u
    const first = quick && !result.length
    const hard = /^[。！？!?；;\r\n.]/u.test(u),
      soft = /^[、，,:：—]/u.test(u)
    cost += /^[a-z0-9]/i.test(u)
      ? Math.max(2, u.length * 0.6)
      : /^\s|^[、，,.!?;。！：；？]/u.test(u)
        ? 0
        : 1
    if (hard || (soft && cost >= (first ? 7 : 17)) || cost >= (first ? 15 : 39)) emit()
  }
  emit()
  return result
}
export function gap(s: string) {
  return /\n\s*$/.test(s)
    ? 0.36
    : /[。！？.!?;；]["’”]?\s*$/.test(s)
      ? 0.21
      : /[,，:：、]\s*$/.test(s)
        ? 0.1
        : 0
}
// Complementary half-Hann windows, or a 14 ms taper into punctuation silence.
export function stitch(signal: Float32Array, tail: Float32Array, wait: number, last: boolean) {
  const n = Math.min(336, signal.length >> 1),
    rest = Math.round(wait * 24000)
  const cut = last ? signal.length : signal.length - n
  const out = new Float32Array(cut + (rest ? rest + tail.length : 0))
  out.set(signal.subarray(0, cut), out.length - cut)
  for (let j = 0; j < n; j++) {
    const k = 0.5 - 0.5 * Math.cos((Math.PI * j) / (n - 1))
    const i = out.length - cut + j
    out[i] *= k
    if (tail.length > j) out[rest ? j : i] += tail[j] * (1 - k)
    if (last) out[out.length - n + j] *= 1 - k
  }
  return { pcm: out, tail: last ? new Float32Array() : signal.slice(-n) }
}
