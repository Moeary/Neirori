import { readFileSync as read, writeFileSync as write } from 'node:fs'
import { istft, logMel } from '../../neirori/studio/src/dsp.mjs'
import assert from 'node:assert/strict'
const load = (n) => new Float32Array(Uint8Array.from(read(n + '.f32')).buffer)
function cmp(a, b) {
  assert.equal(a.length, b.length)
  let max = 0,
    mse = 0,
    n = 0
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i] - b[i])
    max = Math.max(max, d)
    mse += d * d
    n += d >= 1e-4
  }
  return { count: a.length, max, rmse: Math.sqrt(mse / a.length), above_1e4: n }
}
const f = load('../../web/mel'),
  report = []
for (let i = 0; i < 3; i++) {
  const dir = '../../artifacts/dsp/' + i + '/',
    x = (k) => load(dir + k)
  const pcm = istft(x('mag'), x('cos'), x('sin'))
  const mel = logMel(x('pcm'), f.subarray(0, 51300), f.subarray(51300))
  report.push({ id: i, istft: cmp(pcm, x('torch')), logmel: cmp(mel, x('mel')) })
}
console.log(report)
write('../../artifacts/dsp.json', JSON.stringify(report, null, 2))
assert(report.every((x) => x.istft.max <= 2e-7 && x.logmel.max <= 1e-6))
