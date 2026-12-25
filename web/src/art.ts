// A pleated wave drawn with continuous cubic ribbons. No remote assets.
export function renderArt() {
  const el = document.querySelector<HTMLCanvasElement>('#art')!,
    d = Math.min(devicePixelRatio, 2)
  const w = el.clientWidth,
    h = el.clientHeight
  el.width = w * d
  el.height = h * d
  const c = el.getContext('2d')!
  c.scale((w * d) / 940, (h * d) / 220)
  for (let j = 0; j < 3; j++) {
    const g = c.createLinearGradient(0, 0, 920, 40)
    const colors = [
      ['#97a7ff00', '#92bafa', '#8178ff', '#724bfa', '#9963f2', '#d395f4', '#ffe3db'],
      ['#b6afff00', '#b094eb', '#ac8afd', '#8e5ffe', '#663af0', '#7966fc', '#9cbdfa'],
      ['#fccdf700', '#efa6e9', '#ffaaa5', '#feaf81', '#ff866f', '#eb8fd9', '#fce6fe'],
    ][j]
    colors.forEach((s, i) => g.addColorStop(i / 6, s))
    c.strokeStyle = g
    for (let i = 0; i <= 108; i++) {
      const t = i / 108
      c.globalAlpha = (j === 2 ? 0.39 : 0.49) * Math.pow(Math.sin(t * Math.PI), 0.52)
      c.lineWidth = j === 2 ? 0.86 : 1.06
      c.beginPath()
      c.moveTo(-5, 142 + t * 23)
      if (!j) {
        c.bezierCurveTo(120, 220 - 104 * t, 186, 7 + 170 * t, 323, 98 + 27 * t)
        c.bezierCurveTo(495, 227 - 130 * t, 531, -131 + 219 * t, 683, 63 + 97 * t)
        c.bezierCurveTo(795, 209 + 42 * t, 801, 139 - 137 * t, 954, 60 + 92 * t)
      } else if (j === 1) {
        c.bezierCurveTo(168, 200 - 73 * t, 235, 15 + 83 * t, 387, 85 + 83 * t)
        c.bezierCurveTo(532, 159 + 104 * t, 559, 163 - 168 * t, 682, 108 - 54 * t)
        c.bezierCurveTo(790, 55 + 31 * t, 831, 24 + 166 * t, 954, 89 + 30 * t)
      } else {
        c.bezierCurveTo(143, 92 + 75 * t, 202, 70 + 32 * t, 345, 160 - 50 * t)
        c.bezierCurveTo(463, 234 - 84 * t, 553, 69 - 44 * t, 662, 96 + 33 * t)
        c.bezierCurveTo(766, 122 + 82 * t, 811, 208 - 201 * t, 954, 85 - 20 * t)
      }
      c.stroke()
    }
  }
}
const paths: Record<string, string> = {
  book: 'M12 6Q7 3 2 5V19Q7 17 12 20Q17 17 22 19V5Q17 3 12 6V20',
  shield: 'M12 2L21 6V11Q21 18 12 22Q3 18 3 11V6ZM8 12L11 15L16 9',
  lang: 'M2 6H14M8 3V6M12 6Q10 14 3 17M5 9Q7 13 11 15M13 21L17.5 10L22 21M15 17H20',
  type: 'M4 8V5H20V8M12 5V20M8 20H16',
  trash: 'M3 6H21M9 6V3H15V6M6 6L7 21H17L18 6M10 10V17M14 10V17',
  down: 'M6 9L12 15L18 9',
  tune: 'M4 7H8M12 7H20M4 17H13M17 17H20M12 7A2 2 0 1 1 8 7A2 2 0 1 1 12 7M17 17A2 2 0 1 1 13 17A2 2 0 1 1 17 17',
  waves: 'M2 10V14M6 6V18M10 2V22M14 7V17M18 4V20M22 10V14',
  pulse: 'M2 12H6L9 4L14 20L17 12H22',
  up: 'M12 16V3M7 8L12 3L17 8M4 14V20H20V14',
  mic: 'M9 6A3 3 0 0 1 15 6V12A3 3 0 0 1 9 12ZM5 11A7 7 0 0 0 19 11M12 18V22',
  save: 'M12 3V16M7 11L12 16L17 11M4 16V21H20V16',
  play: 'M7 4L20 12L7 20Z',
  pause: 'M7 5H10V19H7ZM15 5H18V19H15Z',
  stop: 'M6 6H18V18H6Z',
  check: 'M4 12L10 18L20 6',
}
export const icon = (name: string) =>
  '<svg viewBox="0 0 24 24" aria-hidden="true" stroke="currentColor" fill="' +
  (['play', 'pause', 'stop'].includes(name) ? 'currentColor' : 'none') +
  '" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.8"><path d="' +
  paths[name] +
  '"/></svg>'
