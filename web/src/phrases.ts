import { words } from './frontend_bi.mjs'

// Keep phonemes and word-internal syllables together. Give punctuation precedence
// over the context ceiling so a clause is never cut just to fill the buffer.
export function chunks(text: string, lex: any) {
  const all = words(text, lex) as [string, number[], number][]
  const weak = lex.vocab.indexOf('<w>'),
    sp = lex.vocab.indexOf('<sp>'),
    lp = lex.vocab.indexOf('<lp>')
  if (weak !== 207 || sp !== 208 || lp !== 209) throw Error('请刷新双语词典和模型。')
  const result: Int32Array[] = []
  for (let i = 0; i < all.length; ) {
    let end = i,
      len = 2,
      cost = 0,
      stop = -1,
      phrase = -1
    while (end < all.length) {
      const [, p, g] = all[end],
        extra = p.length + (end === i ? 0 : 1)
      const frames =
        p.reduce((n, x) => n + (x < 27 ? 5 : x < 207 ? 16 : 8), 0) +
        (end === i ? 0 : g === lp ? 26 : g === sp ? 13 : 0)
      if (end > i && (len + extra > 182 || cost + frames > 870)) break
      if (len + extra > 192) throw Error('有一个单词太长，请在其中加入空格。')
      if (cost >= 220) {
        if (g === lp) stop = end
        else if (g === sp) phrase = end
      }
      cost += frames
      len += extra
      end++
    }
    if (end < all.length) end = stop > i ? stop : phrase > i ? phrase : end
    const ids = [1]
    for (let j = i; j < end; j++) {
      if (j !== i) ids.push(all[j][2])
      ids.push(...all[j][1])
    }
    ids.push(3)
    const a = new Int32Array(192)
    a.set(ids)
    result.push(a)
    i = end
  }
  return result
}
