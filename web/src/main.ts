import './style.css'
import { icon, renderArt } from './art'
import { en, zh, labels, names, examples } from './copy'
import { transaction, clip, voicePCM, type Voice } from './library'
import { wav } from './dsp.mjs'
import { Player } from './player'
const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T
const all = (s: string) => Array.from(document.querySelectorAll<HTMLElement>(s))
const v = (id: string) => $<HTMLInputElement>(id).value
const set = (id: string, value: string) => {
  $(id).textContent = value
}
const show = (id: string, on: boolean) => {
  $(id).hidden = !on
}
const label = (id: string, key: string) => {
  $(id).title = t(key)
  $(id).setAttribute('aria-label', t(key))
}
const query = new URLSearchParams(location.search)
const isolated = crossOriginIsolated && typeof SharedArrayBuffer !== 'undefined'
const langDefault = navigator.language.toLowerCase().startsWith('zh')
let cn = langDefault
const t = (k: string) => (cn ? zh : en)[k]
let stage = 'loading',
  stock = true,
  steps = 4,
  stream = true,
  busy = false,
  paused = false,
  ready = false,
  cache = '',
  mode = '',
  selected: Voice
let voices: Voice[] = [],
  saved: Voice[] = [],
  pending: Float32Array,
  rec: MediaRecorder | undefined
let worker: Worker, player: Player | undefined, config: any
let played = 0,
  made = 0,
  total = 0,
  ttfa = 0,
  work = 0,
  seconds = 0,
  begin = 0,
  run = 0
let waves: Float32Array[] = [],
  durations: number[] = []
const script = $<HTMLTextAreaElement>('script'),
  dialog = $<HTMLDialogElement>('dialog')
const audio = new Audio(),
  demo = new Audio()
let note = 0
const notify = (k: string) => {
  set('toast', t(k))
  show('toast', true)
  clearTimeout(note)
  note = window.setTimeout(() => show('toast', false), 4500)
}
function metrics() {
  set('status', t(stage))
  set('cache', cache ? t(cache) : 'KV —')
  set('actual', mode)
  set('ttfa', 'TTFA ' + (ttfa ? Math.round(ttfa) + ' ms' : '—'))
  set(
    'rtf',
    'RTF ' +
      (seconds && work
        ? (work / seconds).toFixed(3) + ' · ' + (seconds / work).toFixed(1) + '×'
        : '—'),
  )
  set('progress', total > 1 ? t('progress') + ' ' + played + ' / ' + made + ' / ' + total : '')
  $('pause').querySelector('span')!.textContent = t(paused ? 'resume' : 'pause')
  $('pause').querySelector('i')!.innerHTML = icon(paused ? 'play' : 'pause')
  $('status').dataset.state = stage
}
function switchTab(a: string, b: string, on: boolean) {
  for (const [id, value] of [
    [a, on],
    [b, !on],
  ] as const) {
    $(id).classList.toggle('on', value)
    $(id).setAttribute('aria-pressed', String(value))
  }
}
function translate() {
  document.documentElement.lang = cn ? 'zh-CN' : 'en'
  document.title = 'Neirori · ' + t('title')
  for (const e of all('[data-t]')) e.textContent = t(e.dataset.t!)
  $('lang').querySelector('span')!.textContent = cn ? 'English' : '中文'
  script.placeholder = t('placeholder')
  for (const id of ['tier', 'speed', 'tau', 'script', 'name', 'backend', 'download', 'play'])
    label(
      id,
      (
        {
          tier: 'model',
          name: 'voiceName',
          backend: 'controls',
          download: 'wav',
          play: 'preview',
        } as any
      )[id] || id,
    )
  $('name').setAttribute('placeholder', t('voiceName'))
  const opts = $<HTMLSelectElement>('tier').options
  opts[0].textContent = 'Small · 33.2 MB'
  opts[1].textContent = 'Tiny · 21.4 MB'
  $('tier').title = 'Neirori-V1-' + (v('tier') === 'small' ? 'Small' : 'Tiny')
  $('mic').querySelector('span')!.textContent = t(rec ? 'finish' : 'record')
  renderVoices()
  if (busy) setBusy(true)
  metrics()
  count()
}
function count() {
  set('count', script.value.length.toLocaleString('en') + ' / 16,000')
}
function draw(x?: Float32Array) {
  const el = $<HTMLCanvasElement>('wave')
  const w = (el.width = Math.max(200, el.clientWidth * 2)),
    h = (el.height = 72),
    c = el.getContext('2d')!
  const cs = getComputedStyle(document.documentElement)
  const idleColor = cs.getPropertyValue('--wave-idle').trim() || '#cbd5e1'
  const activeColor = cs.getPropertyValue('--wave-active').trim() || '#0284c7'
  c.clearRect(0, 0, w, h)
  // Crisp center zero-axis hairline
  c.strokeStyle = idleColor
  c.globalAlpha = 0.55
  c.lineWidth = 1
  c.beginPath()
  c.moveTo(0, h / 2)
  c.lineTo(w, h / 2)
  c.stroke()
  c.globalAlpha = 1
  c.lineWidth = 2.5
  c.lineCap = 'butt'
  c.strokeStyle = x ? activeColor : idleColor
  for (let i = 2; i < w; i += 6) {
    let y = 0
    if (x) {
      for (
        let k = Math.floor(((i - 2) * x.length) / w);
        k < Math.min(x.length, ((i + 4) * x.length) / w);
        k++
      )
        y = Math.max(y, Math.abs(x[k]))
      y = Math.max(2, (h / 2 - 4) * Math.min(1, y * 1.9))
    } else y = 2 + (0.5 + 0.5 * Math.sin(i * 0.09)) * (4 + 7 * Math.abs(Math.sin(i * 0.17)))
    c.beginPath()
    c.moveTo(i, h / 2 - y)
    c.lineTo(i, h / 2 + y)
    c.stroke()
  }
}
let preview = ''
function stopDemo() {
  demo.pause()
  if (demo.src) URL.revokeObjectURL(demo.src)
  preview = ''
  for (const el of all('.preview')) el.innerHTML = icon('play')
}
function renderVoices() {
  const box = $('library')
  box.replaceChildren()
  switchTab('stock', 'mine', stock)
  if (!stock && !saved.length) {
    const p = document.createElement('p')
    p.textContent = t('empty')
    p.className = 'empty'
    box.append(p)
  }
  for (const [i, o] of (stock ? voices : saved).entries()) {
    const card = document.createElement('div')
    card.className = 'voice' + (selected === o ? ' active' : '')
    const name = stock && !cn ? names[i] : o.name
    const pick = document.createElement('button')
    pick.className = 'pick'
    const isEnPreset = stock && (i === 2 || i === 3)
    const badgeCode = stock ? (isEnPreset ? 'EN' : 'ZH') : 'MY'
    pick.innerHTML =
      '<div class="vbadge' +
      (isEnPreset ? ' en' : '') +
      '">' +
      badgeCode +
      '</div><div class="bio"><b></b><small></small></div>'
    pick.querySelector('b')!.textContent = name
    pick.querySelector('small')!.textContent = stock
      ? cn
        ? o.desc!
        : labels[i]
      : o.seconds.toFixed(1) + ' s'
    pick.title = t('choose') + ' · ' + name
    pick.setAttribute('aria-pressed', String(selected === o))
    pick.onclick = () => {
      if (busy) return
      stopDemo()
      selected = o
      cache = ''
      metrics()
      renderVoices()
    }
    const listen = document.createElement('button')
    listen.className = 'preview'
    listen.title = t('preview') + ' · ' + name
    listen.setAttribute('aria-label', listen.title)
    listen.innerHTML = icon(preview === o.id ? 'pause' : 'play')
    listen.onclick = async () => {
      if (busy) return
      const same = preview === o.id
      stopDemo()
      audio.pause()
      if (same) return
      try {
        preview = o.id
        const pcm = await voicePCM(o)
        if (preview !== o.id) return
        demo.src = URL.createObjectURL(new Blob([wav(pcm)], { type: 'audio/wav' }))
        listen.innerHTML = icon('pause')
        await demo.play()
      } catch {
        stopDemo()
        notify('audio')
      }
    }
    card.append(pick, listen)
    if (!stock) {
      const del = document.createElement('button')
      del.innerHTML = icon('trash')
      del.title = t('remove')
      del.className = 'delete'
      del.onclick = async () => {
        if (busy) return
        try {
          await transaction('del', o)
          stopDemo()
          saved = saved.filter((a) => a !== o)
          worker?.postMessage({ type: 'forget', id: o.id })
          if (o === selected) {
            selected = saved[0] || voices[0]
            stock = !saved.length
            cache = ''
          }
          renderVoices()
          metrics()
        } catch {
          notify('error')
        }
      }
      card.append(del)
    }
    box.append(card)
  }
}
demo.onended = stopDemo
async function upload(file: Blob) {
  if (busy || !file) return
  try {
    pending = await clip(file)
    set('dtitle', t('store'))
    set('info', t('detail'))
    show('newvoice', true)
    $<HTMLInputElement>('name').value = ''
    dialog.showModal()
    $('name').focus()
  } catch {
    notify('audio')
  }
}
$('newvoice').onsubmit = async (e) => {
  e.preventDefault()
  const name = v('name').trim()
  if (!name) return
  const o = { id: crypto.randomUUID(), name, pcm: pending, seconds: pending.length / 24000 }
  try {
    await transaction('put', o)
    saved.push(o)
    stock = false
    selected = o
    cache = ''
    renderVoices()
    metrics()
    dialog.close()
  } catch {
    notify('error')
  }
}
$('upload').onclick = () => $('file').click()
$('file').onchange = () => {
  const input = $<HTMLInputElement>('file')
  void upload(input.files![0])
  input.value = ''
}
$('voices').ondragover = (e) => {
  e.preventDefault()
  $('voices').classList.add('drag')
}
$('voices').ondragleave = () => $('voices').classList.remove('drag')
$('voices').ondrop = (e) => {
  e.preventDefault()
  $('voices').classList.remove('drag')
  void upload(e.dataTransfer!.files[0])
}
$('mic').onclick = async () => {
  if (rec) {
    if (rec.state === 'recording') rec.stop()
    return
  }
  let source: MediaStream | undefined
  try {
    stopDemo()
    audio.pause()
    source = await navigator.mediaDevices.getUserMedia({ audio: true })
    const recorder = (rec = new MediaRecorder(source)),
      data: Blob[] = []
    recorder.ondataavailable = (e) => data.push(e.data)
    recorder.onstop = () => {
      source!.getTracks().forEach((tr) => tr.stop())
      rec = undefined
      $('mic').classList.remove('recording')
      $('mic').querySelector('span')!.textContent = t('record')
      void upload(new Blob(data, { type: recorder.mimeType }))
    }
    recorder.start()
    $('mic').classList.add('recording')
    $('mic').querySelector('span')!.textContent = t('finish')
    setTimeout(() => {
      if (recorder.state === 'recording') recorder.stop()
    }, 15000)
  } catch {
    source?.getTracks().forEach((tr) => tr.stop())
    rec = undefined
    notify('micError')
  }
}
function setBusy(value: boolean) {
  busy = value
  for (const el of all(
    '.examples button,.modes button,.grid button,#clear,#voices button,select,input[type=range]',
  ))
    (el as HTMLButtonElement).disabled = value
  show('go', !value)
  show('pause', value)
  show('stop', value)
  show('script', !value)
  show('reading', value)
  $<HTMLButtonElement>('go').disabled = !ready
}
function onPlayback(m: any) {
  if (!busy) return
  if (m.error) return fail()
  if (m.playing != null) {
    if (!ttfa) ttfa = performance.now() - begin
    stage = paused ? 'paused' : 'playing'
    const current = $('reading').children[m.playing] as HTMLElement
    all('#reading .now').forEach((x) => x.classList.remove('now'))
    current.classList.add('now')
    $('reading').scrollTop = Math.max(0, current.offsetTop - $('reading').clientHeight * 0.32)
  }
  if (m.played != null) {
    played = m.played + 1
    set('time', fmt(durations.slice(0, played).reduce((a, b) => a + b, 0)))
    worker.postMessage({ type: 'ack' })
    if (played === total) {
      player?.close()
      player = undefined
      stage = 'done'
      setBusy(false)
      $<HTMLButtonElement>('play').disabled = false
    }
  }
  metrics()
}
function publish() {
  const x = new Float32Array(waves.reduce((n, a) => n + a.length, 0))
  let k = 0
  for (const a of waves) {
    x.set(a, k)
    k += a.length
  }
  waves = []
  draw(x)
  const url = URL.createObjectURL(new Blob([wav(x)], { type: 'audio/wav' }))
  audio.src = url
  $<HTMLAnchorElement>('download').href = url
  $('download').setAttribute('aria-disabled', 'false')
  if (!stream) set('time', fmt(x.length / 24000))
}
function fail() {
  stage = 'retry'
  player?.close()
  player = undefined
  waves = []
  paused = false
  setBusy(false)
  metrics()
  notify('retry')
}
function init() {
  const seq = ++run
  worker?.terminate()
  delete document.body.dataset.backend
  ready = false
  mode = ''
  stage = 'loading'
  cache = ''
  setBusy(false)
  metrics()
  const backend = v('backend'),
    gpu = backend === 'webgpu'
  worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' })
  function failure() {
    if (seq !== run) return
    if (!ready && gpu) {
      notify('fallback')
      $<HTMLSelectElement>('backend').value = isolated ? 'wasm4' : 'wasm1'
      init()
      return
    }
    if (!ready) {
      worker.terminate()
      mode = ''
    }
    fail()
  }
  worker.onerror = () => {
    failure()
  }
  worker.onmessage = ({ data: m }) => {
    if (seq !== run) return
    if (m.error) {
      failure()
      return
    }
    if (m.ready) {
      ready = true
      stage = 'ready'
      mode = m.ready.backend === 'webgpu' ? 'WebGPU' : 'WASM ×' + m.ready.threads
      document.body.dataset.backend = mode
      $<HTMLButtonElement>('go').disabled = false
    } else if (!busy) return
    if (m.sections) {
      total = m.sections.length
      $('reading').replaceChildren(
        ...m.sections.map((s: string) => {
          const el = document.createElement('span')
          el.textContent = s
          return el
        }),
      )
    }
    if (m.ref) {
      cache = m.ref.reuse ? 'cache' : 'new'
      work += m.ref.total / 1000
      if (!paused) stage = 'synth'
    }
    if (m.pcm) {
      made++
      durations.push(m.pcm.length / 24000)
      work += m.work
      seconds += m.seconds
      waves.push(m.pcm)
      player!.add(m.pcm, m.id)
      if (made === total) publish()
      else draw(m.pcm)
    }
    metrics()
  }
  const path = query.get('models') || config.root
  worker.postMessage({
    type: 'load',
    tier: v('tier'),
    backend: gpu ? 'webgpu' : 'wasm',
    threads: backend === 'wasm1' ? 1 : 4,
    base: document.baseURI,
    models: new URL(path.replace(/\/?$/, '/'), document.baseURI).href,
  })
}
function fmt(n: number) {
  return Math.floor(n / 60) + ':' + String(Math.floor(n % 60)).padStart(2, '0')
}
$('go').onclick = async () => {
  if (rec) {
    notify('recording')
    return
  }
  if (!ready || busy) return
  if (!/[\p{L}\p{N}]/u.test(script.value)) return notify('text')
  begin = performance.now()
  const seq = run
  stopDemo()
  audio.pause()
  if (audio.src) URL.revokeObjectURL(audio.src)
  $('download').removeAttribute('href')
  $('download').setAttribute('aria-disabled', 'true')
  $<HTMLButtonElement>('play').disabled = true
  played = made = total = seconds = ttfa = work = 0
  waves = []
  durations = []
  paused = false
  stage = 'wait'
  cache = ''
  $('seek').style.width = '0'
  set('time', '0:00')
  set('reading', script.value)
  setBusy(true)
  metrics()
  try {
    const current = (player = new Player(onPlayback))
    const [pcm] = await Promise.all([voicePCM(selected), current.start()])
    if (seq !== run || !busy) return
    document.body.dataset.audio = current.node ? 'worklet' : 'queue'
    worker.postMessage({
      type: 'speak',
      text: script.value,
      pcm,
      id: selected.id,
      stream,
      steps,
      tau: +v('tau') / 100,
      speed: +v('speed') / 100,
    })
  } catch {
    if (seq === run) fail()
  }
}
$('pause').onclick = () => {
  paused = !paused
  void player?.pause(paused)
  stage = paused ? 'paused' : ttfa ? 'playing' : 'synth'
  metrics()
}
$('stop').onclick = () => {
  player?.close()
  player = undefined
  waves = []
  paused = false
  played = made = total = 0
  setBusy(false)
  if ($('download').getAttribute('href')) $<HTMLButtonElement>('play').disabled = false
  init()
}
$('play').onclick = () => {
  stopDemo()
  if (audio.paused) void audio.play()
  else audio.pause()
}
audio.onplay = () => ($('play').innerHTML = icon('pause'))
audio.onpause = () => ($('play').innerHTML = icon('play'))
audio.ontimeupdate = () => {
  if (!isNaN(audio.duration)) {
    set('time', fmt(audio.ended ? audio.duration : audio.currentTime))
    $('seek').style.width = (audio.currentTime * 100) / audio.duration + '%'
  }
}
$('lang').onclick = () => {
  cn = !cn
  translate()
}
let dark = false
function applyTheme(next: boolean) {
  dark = next
  document.documentElement.dataset.theme = dark ? 'dark' : 'light'
  const btn = document.getElementById('theme')
  if (btn) btn.querySelector('i')!.innerHTML = icon(dark ? 'sun' : 'moon')
  try {
    localStorage.setItem('neirori-theme', dark ? 'dark' : 'light')
  } catch {}
  draw()
}
document.getElementById('theme')?.addEventListener('click', () => applyTheme(!dark))
$('about').onclick = () => {
  show('newvoice', false)
  set('dtitle', t('about'))
  set('info', t('help'))
  dialog.showModal()
}
$('close').onclick = () => dialog.close()
$('clear').onclick = () => {
  script.value = ''
  script.focus()
  count()
}
$('long').onclick = () => show('menu', $('menu').hidden)
document.addEventListener('click', (e) => {
  if (!(e.target as Element).closest('.picker')) show('menu', false)
})
for (const el of all('[data-ex]'))
  el.onclick = () => {
    script.value = examples[+el.dataset.ex!]
    script.scrollTop = 0
    script.focus()
    count()
    show('menu', false)
    if (+el.dataset.ex! >= 3) $('stream').click()
  }
$('stock').onclick = () => {
  stock = true
  renderVoices()
}
$('mine').onclick = () => {
  stock = false
  renderVoices()
}
for (const el of ['two', 'four'])
  $(el).onclick = () => {
    steps = el === 'two' ? 2 : 4
    switchTab('two', 'four', steps === 2)
  }
for (const el of ['stream', 'full'])
  $(el).onclick = () => {
    stream = el === 'stream'
    switchTab('stream', 'full', stream)
  }
function sliders() {
  set('sval', (+v('speed') / 100).toFixed(2) + '×')
  set('tval', (+v('tau') / 100).toFixed(2))
  for (const id of ['speed', 'tau']) {
    const el = $<HTMLInputElement>(id)
    el.style.setProperty('--level', (100 * (+el.value - +el.min)) / (+el.max - +el.min) + '%')
  }
}
$('tier').onchange = () => {
  $('tier').title = 'Neirori-V1-' + (v('tier') === 'small' ? 'Small' : 'Tiny')
  const c = config[v('tier')]
  $(c.steps === 2 ? 'two' : 'four').click()
  $<HTMLInputElement>('tau').value = String(c.tau * 100)
  sliders()
  init()
}
$('backend').onchange = init
$('speed').oninput = $('tau').oninput = sliders
script.oninput = count
async function boot() {
  if (!isolated && 'serviceWorker' in navigator && !query.has('single') && window.top === window) {
    try {
      if (!navigator.serviceWorker.controller && !sessionStorage.getItem('coi')) {
        sessionStorage.setItem('coi', '1')
        await navigator.serviceWorker.register('./coi-serviceworker.js')
        await navigator.serviceWorker.ready
        location.reload()
        return
      }
    } catch {}
  }
  try {
    const savedTheme = localStorage.getItem('neirori-theme')
    if (savedTheme === 'dark') applyTheme(true)
  } catch {}
  for (const el of all('[data-icon]')) el.innerHTML = icon(el.dataset.icon!)
  if (dark) {
    const tbtn = document.getElementById('theme')
    if (tbtn) tbtn.querySelector('i')!.innerHTML = icon('sun')
  }
  const backend = $<HTMLSelectElement>('backend')
  backend.options[1].disabled = !isolated
  backend.options[0].disabled = !(navigator as any).gpu
  backend.value = !(navigator as any).gpu ? (isolated ? 'wasm4' : 'wasm1') : 'webgpu'
  script.value = examples[cn ? 0 : 1]
  renderArt()
  translate()
  draw()
  sliders()
  ;[config, voices] = await Promise.all(
    ['models.config.json', 'presets/voices.json'].map((p) => fetch('./' + p).then((r) => r.json())),
  )
  selected = voices[0]
  renderVoices()
  init()
  try {
    saved = await transaction('all')
    if (!stock) renderVoices()
  } catch {
    notify('error')
  }
}
void boot().catch(fail)
