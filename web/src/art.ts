// Minimal stroke icon set for the Neirori audio workbench. Zero decorative AI waves.
export function renderArt() {
  // Intentionally empty: clean workstation layout without decorative hero canvas.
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
  moon: 'M20 14.5A8 8 0 0 1 9.5 4A8.5 8.5 0 1 0 20 14.5Z',
  sun: 'M12 3V5M12 19V21M4.9 4.9L6.3 6.3M17.7 17.7L19.1 19.1M3 12H5M19 12H21M4.9 19.1L6.3 17.7M17.7 6.3L19.1 4.9M12 8A4 4 0 1 1 12 16A4 4 0 1 1 12 8Z',
}

export const icon = (name: string) =>
  '<svg viewBox="0 0 24 24" aria-hidden="true" stroke="currentColor" fill="' +
  (['play', 'pause', 'stop'].includes(name) ? 'currentColor' : 'none') +
  '" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.85"><path d="' +
  paths[name] +
  '"/></svg>'
