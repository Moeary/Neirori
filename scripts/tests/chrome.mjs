import { createRequire } from 'node:module'
import assert from 'node:assert/strict'
import { resolve } from 'node:path'
import { mkdir, writeFile, readFile } from 'node:fs/promises'
const studioRequire = createRequire(new URL('../../neirori/studio/package.json', import.meta.url))
const { chromium } = studioRequire('playwright-core')
const visualOnly = process.env.VISUAL_ONLY === '1'
const out = '../../artifacts',
  ss = out + '/screenshots'
await mkdir(ss, { recursive: true })
const { STUDIO_URL: server, STUDIO_PLAIN_URL: noHeaders } = process.env
assert(server && noHeaders, 'Run pixi run -e web test-web to start the test servers')
const browser = await chromium.launch({
  channel: 'chrome',
  headless: true,
  args: [
    '--force_high_performance_gpu',
    '--use-angle=d3d11',
    '--disable-background-networking',
    '--use-fake-device-for-media-stream',
    '--use-fake-ui-for-media-stream',
    '--use-file-for-fake-audio-capture=' + resolve('public/presets/mira.wav'),
    '--autoplay-policy=no-user-gesture-required',
  ],
})
const errors = [],
  report = []
try {
  const page = await browser.newPage({
    viewport: { width: 1440, height: 900 },
    locale: 'en-US',
    acceptDownloads: true,
  })
  page.setDefaultTimeout(90000)
  const click = (s) => page.locator(s).first().click()
  const wait = (state) =>
    page.waitForFunction((s) => document.getElementById('status')?.dataset.state === s, state)
  const change = async (id, x) => {
    if ((await page.inputValue(id)) !== x) {
      await page.selectOption(id, x)
      await wait('ready')
    }
  }
  page.on('console', (e) => {
    if (e.type() === 'error') {
      errors.push(e.text())
      console.log('Browser error', e.text().slice(0, 300))
    }
  })
  page.on('pageerror', (e) => {
    errors.push(e.message)
    console.log(e.message)
  })
  page.on('requestfailed', (r) => console.log('request failed', r.url(), r.failure()))
  page.on('worker', (w) => w.on('close', () => {}))
  await page.goto(server)
  await page.waitForSelector('#library .pick')
  await page.waitForTimeout(300)
  console.log('initial', await page.innerText('.metrics'))
  const shot = async (file) => {
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth))
    await page.evaluate(() => window.scrollTo(0, 0))
    await page.waitForTimeout(100)
    await page.screenshot({ path: ss + '/' + file + '.png', animations: 'disabled' })
  }
  await wait('ready')
  await shot('desktop-en')
  const before = await page.inputValue('#script')
  await click('#lang')
  assert.equal(await page.inputValue('#script'), before)
  await click('[data-ex="0"]')
  await shot('desktop-zh')
  await page.setViewportSize({ width: 390, height: 844 })
  await shot('mobile-zh')
  await click('#lang')
  await click('[data-ex="1"]')
  await shot('mobile-en')
  await page.setViewportSize({ width: 1440, height: 900 })
  if (!visualOnly) {
    const get = async (s) => page.innerText('#' + s)
    const measure = async (tag, finished = true) => {
      await click('#go')
      await page.waitForSelector('#download[href]')
      const bytes = await page.evaluate(async () => {
        const a = await (await fetch(document.getElementById('download').href)).arrayBuffer()
        return [a.byteLength, new DataView(a).getUint32(40, true)]
      })
      assert(bytes[0] > 10000 && bytes[0] === bytes[1] + 44)
      if (finished) await wait('done')
      const r = {
        tag,
        backend: await get('actual'),
        path: await page.getAttribute('body', 'data-audio'),
        cache: await get('cache'),
        ttfa: await get('ttfa'),
        rtf: await get('rtf'),
        progress: await get('progress'),
        samples: bytes[1] / 2,
      }
      console.log(r)
      report.push(r)
      return r
    }
    await click('#full')
    await click('.voice:nth-child(2) .preview')
    await page.waitForTimeout(300)
    await click('.voice:nth-child(2) .pick')
    for (const backend of ['webgpu', 'wasm4', 'wasm1'])
      for (const tier of ['small', 'tiny']) {
        await change('#backend', backend)
        await change('#tier', tier)
        assert.equal(await page.inputValue('#backend'), backend)
        await page.fill('#script', '你好，今天阳光很好。Hello, world.')
        const r = await measure(tier + '-' + backend)
        assert.equal(r.backend, { webgpu: 'WebGPU', wasm4: 'WASM ×4', wasm1: 'WASM ×1' }[backend])
        assert.equal(r.path, 'worklet')
      }
    await change('#backend', 'wasm4')
    await click('#two')
    await page.fill('#script', '快步走过小桥。')
    await measure('tiny-2-step')
    await page.setInputFiles('#file', 'public/presets/mira.wav')
    await page.fill('#name', 'Ocean')
    await click('#newvoice button')
    await page.waitForSelector('#library .delete')
    await page.reload()
    await wait('ready')
    await click('#mine')
    await click('.pick')
    assert.match(await get('library'), /Ocean/)
    await page.fill('#script', 'Open the blue door.')
    await click('#full')
    await measure('stored')
    const [download] = await Promise.all([page.waitForEvent('download'), click('#download')])
    await download.saveAs(out + '/download.wav')
    assert.equal((await readFile(out + '/download.wav')).subarray(0, 4).toString(), 'RIFF')
    await click('.delete')
    await click('#mic')
    await page.waitForSelector('.recording')
    await page.waitForTimeout(3400)
    await click('#mic')
    await page.fill('#name', 'Mic')
    await click('#newvoice button')
    await page.waitForSelector('.delete')
    await click('.delete')
    await click('#stock')
    await click('#stream')
    await click('#long')
    await click('[data-ex="5"]')
    const longMixed = await page.inputValue('#script')
    await page.fill('#script', (longMixed + '\n').repeat(Math.ceil(3400 / longMixed.length)))
    await click('#go')
    await page.waitForSelector('.now')
    await click('#pause')
    await wait('paused')
    assert((await page.locator('#reading span').count()) > 70)
    await click('#lang')
    await click('#lang')
    assert.equal(
      await page.inputValue('#script'),
      (longMixed + '\n').repeat(Math.ceil(3400 / longMixed.length)),
    )
    const i = await page.innerText('.now')
    await page.waitForTimeout(1100)
    assert.equal(await page.innerText('.now'), i)
    const [played, generated] = (await get('progress')).match(/\d+/g).map(Number)
    assert(played === 0 && generated <= 2)
    await click('#pause')
    await page.waitForFunction(() => document.querySelector('#reading span:nth-child(2).now'))
    await click('#stop')
    await wait('ready')
    assert.equal(await page.locator('#download[href]').count(), 0)
    await change('#backend', 'wasm4')
    await click('#long')
    await click('[data-ex="4"]')
    const result = measure('long-en')
    await page.waitForSelector('#reading .now')
    await page.waitForTimeout(900)
    await shot('stream')
    const long = await result
    assert(long.samples > 30 * 24000)
    const nums = long.progress.match(/\d+/g)
    assert(+nums[0] > 4 && new Set(nums).size === 1)
    const [longDownload] = await Promise.all([page.waitForEvent('download'), click('#download')])
    await longDownload.saveAs(out + '/long.wav')
    await page.fill('#script', 'Another short test.')
    assert.match((await measure('reuse')).cache, /reused/)
    await click('#long')
    await click('[data-ex="4"]')
    await click('#full')
    const book = await measure('full-long', false)
    assert(book.samples > 42 * 24000 && book.path === 'worklet')
    await wait('playing')
    await wait('done')
    assert.equal(await page.getAttribute('#status', 'data-state'), 'done')
    await page.goto(noHeaders + '?single&queue')
    await wait('ready')
    await change('#backend', 'wasm1')
    assert(!(await page.evaluate(() => crossOriginIsolated)))
    await page.fill('#script', 'Listen to the wind.')
    assert.equal((await measure('fallback')).path, 'queue')
    await page.goto(noHeaders)
    await page.waitForFunction(
      () => crossOriginIsolated && document.querySelector('#status')?.dataset.state === 'ready',
    )
  }
  assert.deepEqual(errors, [])
} finally {
  await writeFile(
    out + (visualOnly ? '/chrome-visual.json' : '/chrome.json'),
    JSON.stringify({ version: browser.version(), errors, report }, null, 2),
  )
  await browser.close()
}
