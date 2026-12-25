import { readFileSync as read } from 'node:fs'
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { chunks } from '../../neirori/studio/src/phrases.ts'
import { encode } from '../../neirori/studio/src/frontend_bi.mjs'
const raw = read('../../web/lexicon_bi.json'),
  lex = JSON.parse(raw),
  p = JSON.parse(read(new URL('./contract.json', import.meta.url)))
const h = createHash('sha256')
let n = 0
for (const s of [
  ...p.probes,
  ...Object.keys(lex.words),
  ...lex.cmu.split('\n').map((x) => x.split(' ')[0]),
]) {
  const ids = encode(s, lex)
  assert(ids.every((i) => Number.isInteger(i) && i > 0 && i < lex.vocab.length))
  h.update(new Uint16Array([...ids, 65535]))
  n++
}
const sha = h.digest('hex')
assert.equal(n, p.n)
assert.equal(sha, p.sha)
const stress = [
  '在陌生的城市，我通常会先沿着河边走一走。',
  'The book on the table belongs to a friend of mine.',
  '今天的 meeting 延后到 3:30，please be there on time.',
]
const reports = []
for (const text of stress) {
  const first = chunks(text, lex)
  assert.equal(first.length, 1)
  assert.deepEqual([...first[0]].filter(Boolean), encode(text, lex))
  const input = (text + ' ').repeat(28)
  const parts = chunks(input, lex)
  assert(
    parts.length > 1 &&
      parts.every((p) => p.length === 192 && p[0] === 1 && [...p].filter(Boolean).at(-1) === 3),
  )
  const phones = (a) => a.filter((n) => n !== 0 && n !== 1 && n !== 3 && ![207, 208, 209].includes(n))
  assert.deepEqual(phones(parts.flatMap((p) => [...p])), phones(encode(input, lex)))
  reports.push({ text, segments: parts.length })
}
const result = { n, sha, lexBytes: raw.length, vocab: lex.vocab.length, reports }
console.log(result)
